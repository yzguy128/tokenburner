"""Conservative discovery of a local engine from its listening port.

The HTTP API can confirm that an endpoint answers, but it cannot tell Tokenburner
where a local process lives. This module uses /proc only as supporting evidence;
it never starts, stops, or changes an engine.
"""
import ipaddress
import os
import re
from dataclasses import dataclass
from pathlib import Path

import engine_process


@dataclass(frozen=True)
class Discovery:
    """Enough evidence to offer a first engine and its existing launcher."""
    name: str
    folder: str
    launcher: str
    models: tuple = ()

    @property
    def ready(self):
        return bool(self.name and self.folder and self.launcher)


KNOWN_NAMES = {"pyroclast": "Pyroclast", "llama-server": "llama.cpp", "vllm": "vLLM"}


def local(host):
    """Whether process inspection is meaningful for this endpoint host."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def process_details(pid):
    """(command line, native executable, working directory), or None if unreadable."""
    try:
        command = tuple(os.fsdecode(word) for word in
                        Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if word)
        executable = os.readlink(f"/proc/{pid}/exe")
        cwd = os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return None
    return command, executable, cwd


def launcher_for(pid, cwd):
    """The one readable shell script that can be tied to this process, if any."""
    try:
        table = engine_process.process_table()
    except OSError:
        return ""
    candidates, seen = [], set()
    current = pid
    while current in table and current not in seen:
        seen.add(current)
        candidates.append(engine_process.marked(current))
        candidates.extend(engine_process.scripts(current))
        current = table[current][0]
    paths = set()
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_absolute():
            path = Path(cwd) / path
        if path.suffix.lower() != ".sh" or not path.is_file() or not os.access(path, os.R_OK):
            continue
        paths.add(os.path.realpath(path))
    return paths.pop() if len(paths) == 1 else ""


def inside(path, folder):
    """Whether path is folder or one of its descendants."""
    try:
        return os.path.commonpath((str(path), str(folder))) == str(folder)
    except ValueError:
        return False


def usable_folder(path):
    return path.is_dir() and path != Path(path.anchor) and path != Path.home().resolve()


def git_root(path, file=False):
    """The nearest Git work tree containing path, if there is one."""
    current = path.parent if file else path
    for parent in (current, *current.parents):
        if (parent / ".git").exists():
            return parent
    return None


def folder_for(executable, cwd, launcher):
    """A specific engine folder supported by the executable and launcher evidence."""
    executable_path = Path(os.path.realpath(executable))
    cwd_path = Path(os.path.realpath(cwd))
    launcher_path = Path(os.path.realpath(launcher))
    roots = {git_root(executable_path, True), git_root(cwd_path), git_root(launcher_path, True)}
    roots = {root for root in roots if root and usable_folder(root)}
    if len(roots) == 1:
        root = roots.pop()
        # An interpreter can live outside the engine. The launcher and either
        # the executable or its working directory must still identify the repo.
        if inside(launcher_path, root) and (inside(executable_path, root) or inside(cwd_path, root)):
            return str(root)
        return ""
    if roots:
        return ""  # nested or conflicting repositories are not safe to guess
    candidates = set()
    if (usable_folder(cwd_path) and inside(executable_path, cwd_path)
            and inside(launcher_path, cwd_path)):
        candidates.add(cwd_path)
    launcher_folder = launcher_path.parent
    if (usable_folder(launcher_folder)
            and (inside(executable_path, launcher_folder) or inside(cwd_path, launcher_folder))):
        candidates.add(launcher_folder)
    return str(candidates.pop()) if len(candidates) == 1 else ""


def name_for(executable, command, folder):
    """A provisional display name from strong executable or script evidence."""
    program = Path(executable).name.lower()
    if program in KNOWN_NAMES:
        return KNOWN_NAMES[program]
    if re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", program):
        if "-m" in command:
            index = command.index("-m")
            program = command[index + 1].replace(".", " ") if index + 1 < len(command) else ""
        else:
            script = next((word for word in command[1:] if word.endswith(".py")), "")
            program = Path(script).stem if script else ""
    if program in ("", "bash", "sh", "node", "python", "python3"):
        program = Path(folder).name
    return re.sub(r"[-_]+", " ", program).strip().title()


def discover(host, port, models=()):
    """Discovery for one unambiguous local listener, or None when setup is unsafe."""
    if not local(host):
        return None
    try:
        listeners = engine_process.listeners()
        pids = [pid for pid, ports in listeners.items() if port in ports]
        if len(pids) != 1:
            return None
        details = process_details(pids[0])
        if not details:
            return None
        command, executable, cwd = details
        launcher = launcher_for(pids[0], cwd)
        if not launcher:
            return None
        folder = folder_for(executable, cwd, launcher)
        if not folder:
            return None
        name = name_for(executable, command, folder)
        if not name:
            return None
    except (OSError, ValueError):
        return None
    return Discovery(name, folder, launcher, tuple(models or ()))
