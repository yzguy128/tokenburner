"""Which launchers run now, on which port, and how to stop them.

Nothing is written down: every launcher is started with its own path in the environment variable
TOKENBURNER_LAUNCHER, all its children inherit that, and /proc shows it. So the port may be any,
and the app may be closed and opened again while an engine runs.
"""
import os
import re
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from engine_model import words_of

MARK = "TOKENBURNER_LAUNCHER"


@dataclass(frozen=True)
class Running:
    launcher: str
    pid: int      # the process that listens, or the launcher itself while nothing listens yet
    port: int     # 0 while nothing listens yet
    pids: tuple   # everything that belongs to it


def process_table():
    """{pid: (parent, start time)} of the live processes; together, pid and start time are unique."""
    found = {}
    for pid in filter(str.isdecimal, os.listdir("/proc")):
        try:  # <pid> (<name, with spaces>) <state> <parent> ...
            with open(f"/proc/{pid}/stat", "rb") as stat:
                fields = stat.read().rsplit(b")", 1)[1].split()
            if fields[0] not in b"ZX":
                found[int(pid)] = int(fields[1]), int(fields[19])
        except (OSError, ValueError, IndexError):
            continue  # it ended meanwhile
    return found


def tree(pid, table):
    """pid and everything below it."""
    found, queue = [], [pid]
    while queue:
        current = queue.pop()
        if current in table and current not in found:
            found.append(current)
            queue.extend(child for child, (parent, _) in table.items() if parent == current)
    return found


def listeners():
    """{pid: {ports}} of the programs that listen on TCP, as far as this user may see them."""
    found = {}

    def add(pid, address):
        port = address.rsplit(":", 1)[-1]
        if port.isdecimal():
            found.setdefault(int(pid), set()).add(int(port))

    def output(*command):
        return subprocess.run(command, capture_output=True, text=True, timeout=3).stdout
    try:
        for line in output("ss", "-H", "-ltnp").splitlines():
            for pid in re.findall(r"pid=(\d+)", line):
                add(pid, line.split()[3])
        return found
    except (OSError, subprocess.SubprocessError, IndexError):
        found.clear()
    try:
        pid = 0
        for line in output("lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-Fpn").splitlines():
            if line.startswith("p"):
                pid = line[1:]
            elif line.startswith("n"):
                add(pid, line)
    except (OSError, subprocess.SubprocessError):
        pass
    return found


def answers(port):
    """Whether anything listens on this port of this computer."""
    for kind, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(kind) as probe:
                probe.settimeout(.2)
                if probe.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            continue
    return False


def program(pid):
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def port_user(port):
    """"name (PID n)" of the program on a port, "another program" if it cannot be told, or "" for a free port."""
    pid = next((pid for pid, ports in listeners().items() if port in ports), None)
    if pid:
        return f"{program(pid)} (PID {pid})"
    return "another program" if answers(port) else ""


def marked(pid):
    """The launcher in a process's environment, or None."""
    try:
        for entry in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
            if entry.startswith(MARK.encode() + b"="):
                return os.fsdecode(entry.split(b"=", 1)[1])
    except OSError:
        pass  # another user's, or gone
    return None


MARKS = {}  # (pid, start time) -> marked()
SETTLED = 60  # seconds after which a process no longer becomes another program


def marks(table):
    """{pid: launcher} of the marked processes. What an old process has in its environment is read once."""
    now = time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK")
    kept, found = MARKS.copy(), {}
    for pid, (_, start) in table.items():
        launcher = kept[pid, start] if (pid, start) in kept else marked(pid)
        if now - start > SETTLED * os.sysconf("SC_CLK_TCK"):
            MARKS[pid, start] = launcher
        if launcher:
            found[pid] = launcher
    for key in kept:
        if table.get(key[0], (0, None))[1] != key[1]:
            MARKS.pop(key, None)
    return found


def scripts(pid):
    """Absolute paths of the .sh files in a process's command line."""
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        names = [os.fsdecode(word) for word in words if word.endswith(b".sh")]
        return {os.path.realpath(os.path.join(os.readlink(f"/proc/{pid}/cwd"), name)) for name in names} if names else set()
    except OSError:
        return set()


def running(launchers, ports=None):
    """[Running] of these launchers. ports: {launcher: the port its script names}, to tell the server from its helpers."""
    ports, table, open_ports = ports or {}, process_table(), listeners()
    members, own = {}, os.getpid()
    for pid, launcher in marks(table).items():
        if launcher in launchers and pid != own:
            members.setdefault(launcher, []).append(pid)
    # Started by hand in a terminal: a listening program below bash with the launcher's name.
    known, paths = {pid for pids in members.values() for pid in pids}, {os.path.realpath(p): p for p in launchers}
    for pid in open_ports:
        above = pid
        while above in table and above > 1 and pid not in known and pid != own:
            launcher = next((paths[s] for s in scripts(above) if s in paths), None)
            if launcher:
                family = [p for p in tree(above, table) if p != own]
                members.setdefault(launcher, []).extend(p for p in family if p not in known)
                known.update(family)
            above = table[above][0]
    found = []
    for launcher, pids in members.items():
        listening = sorted((port != ports.get(launcher), port, pid) for pid in pids for port in open_ports.get(pid, ()))
        port, pid = listening[0][1:] if listening else (0, min(pids, key=lambda p: table[p][1]))
        found.append(Running(launcher, pid, port, tuple(sorted(pids))))
    return sorted(found, key=lambda item: item.launcher)


CONTEXT = "--ctx", "--ctx-size", "-c", "--max-model-len", "--context-length", "--max-ctx"


def context(pids):
    """The context length in tokens that a program was started with, or 0 if its command line does not tell."""
    for pid in pids:
        try:
            words = [os.fsdecode(word) for word in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")]
        except OSError:
            continue  # another user's, or gone
        for word, after in zip(words, [*words[1:], ""]):
            name, mark, value = word.partition("=")
            value = value if mark else after
            if name in CONTEXT and (found := re.fullmatch(r"(\d{1,9})([kK]?)", value)) and int(found[1]):
                return int(found[1]) * (1024 if found[2] else 1)
    return 0


def using(folder):
    """["name (PID n)"] of the programs that run from a folder, whoever started them."""
    root, found = os.path.realpath(folder) + "/", []
    for pid in process_table():
        try:
            words = [os.fsdecode(w) for w in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")]
            paths = [os.readlink(f"/proc/{pid}/exe"), words[0]]
        except OSError:
            continue  # another user's, or gone
        if re.match(r"(python|bash|sh$|node)", os.path.basename(paths[0])):
            paths += words[1:2]  # the script it runs
        if any(p.startswith("/") and (p.startswith(root) or os.path.realpath(p).startswith(root)) for p in paths):
            found.append(f"{program(pid)} (PID {pid})")
    return found


def stop(launcher, grace=10, limit=10):
    """End everything that belongs to a launcher: politely first, by force after grace seconds.

    A port closes before the program has given its graphics memory back, so this waits for the
    processes themselves. Returns the PIDs that are still there.
    """
    targets = {}  # pid -> start time

    def alive():
        table = process_table()
        for item in running({launcher}):  # also what was started meanwhile
            targets.update((pid, table[pid][1]) for pid in item.pids if pid in table)
        return [pid for pid, start in targets.items() if pid in table and table[pid][1] == start]
    for number, seconds in (signal.SIGTERM, grace), (signal.SIGKILL, limit):
        sent, end = set(), time.monotonic() + seconds
        while left := alive():
            for pid in set(left) - sent:
                sent.add(pid)
                try:
                    os.kill(pid, number)
                except OSError:
                    pass  # gone already, or not ours: then it is reported
            if time.monotonic() > end:
                break
            time.sleep(.1)
        else:
            return []
    return sorted(left)


def launcher_port(path, models):
    """The port a launcher's script asks for, or 0. Nothing of it is run."""
    named = 0
    try:
        if Path(path).stat().st_size > 1024 * 1024:
            return 0
        for words in words_of(path, models):
            docker = any(Path(word).name in ("docker", "podman") for word in words[:3])
            for index, word in enumerate(words):
                flag, equals, value = word.partition("=")
                value = value if equals else words[index + 1] if index + 1 < len(words) else ""
                if flag == "--port" or docker and flag in ("-p", "--publish"):
                    # docker publishes [address:]port:port inside
                    value = value.split(":")[-2] if docker and ":" in value else value
                elif flag in ("--bind", "--listen", "--host", "--addr", "--http") and re.search(r":\d+$", value):
                    value = value.rsplit(":", 1)[1]
                elif equals and re.fullmatch(r"(\w+_)?PORT", flag):
                    named = named or (int(value) if value.isdecimal() else 0)
                    continue
                else:
                    continue
                if value.isdecimal() and 0 < int(value) < 65536:
                    return int(value)
    except (OSError, UnicodeError):
        return 0
    return named if named < 65536 else 0


# Terminal -> its options before the command. {title} and {folder} are filled in.
TERMINALS = (
    ("ptyxis", "--new-window", "--title", "{title}", "--working-directory", "{folder}", "--"),
    ("gnome-terminal", "--title", "{title}", "--working-directory", "{folder}", "--"),
    ("konsole", "--workdir", "{folder}", "-p", "tabtitle={title}", "-e"),
    ("xfce4-terminal", "--title", "{title}", "--working-directory", "{folder}", "-x"),
    ("kitty", "--title", "{title}", "--directory", "{folder}"),
    ("alacritty", "--title", "{title}", "--working-directory", "{folder}", "-e"),
    ("foot", "--title", "{title}", "--working-directory", "{folder}"),
    ("xterm", "-T", "{title}", "-e"),
    ("x-terminal-emulator", "-e"),
)


def in_terminal(which, title, folder, command):
    """The command line that runs command in the first terminal which(name) finds."""
    for name, *options in TERMINALS:
        if which(name):
            return [name, *(o.replace("{title}", title).replace("{folder}", str(folder)) for o in options), *command]
    raise OSError("No terminal program found. Install one, for example gnome-terminal, konsole or xterm.")
