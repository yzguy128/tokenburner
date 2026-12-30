"""Look for new commits in the GitHub repositories the user named. Only update() changes an engine's files."""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

TRACKERS = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "tokenburner/repos"
BACKUPS = TRACKERS.with_name("backups")
LAST = TRACKERS.with_name("last-updates.json")  # engine -> what undo() needs to take its last update back
UPSTREAM, INSTALLED = "refs/tokenburner/upstream", "refs/tokenburner/installed"
LIMIT = 50  # commits listed at most


@dataclass(frozen=True)
class Source:
    """The repository of an engine."""
    name: str
    folder: Path  # the engine's clone; without one, a list of commits in TRACKERS
    url: str = ""
    branch: str = ""  # "": the repository's usual one
    have: str = "HEAD"  # the installed commit


def github(address):
    """(repository, branch or "") of a GitHub address, or None for an empty one."""
    address = address.strip()
    if not address:
        return None
    found = re.fullmatch(r"(?:(?:https?://)?(?:www\.)?github\.com/|(?:ssh://)?git@github\.com[:/])"
                         r"([A-Za-z0-9][A-Za-z0-9-]*)/([\w.-]+?)(?:\.git)?(?:/tree/([\w.][\w./-]*?))?/?", address, re.A)
    if not found or not found[2].strip("."):
        raise ValueError("Enter a GitHub address like https://github.com/owner/engine")
    return f"https://github.com/{found[1]}/{found[2]}", found[3] or ""


def watched(name, folder, address):
    """The source of an engine the user added, from the address of its repository."""
    url, branch = github(address)
    if folder and (Path(folder) / ".git").exists():
        return Source(name, Path(folder), url, branch)
    slug = re.sub(r"[^\w.-]", "+", "+".join(filter(None, (*url.split("/")[-2:], branch))))
    return Source(name, TRACKERS / slug, url, branch, INSTALLED)


def origin(folder):
    """The GitHub address a cloned folder came from, or ""."""
    source = Source("", Path(folder))
    if not (source.folder / ".git").exists():
        return ""
    try:
        url, branch = github(git(source, "remote", "get-url", "origin", check=False).stdout) or ("", "")
    except ValueError:
        return ""
    # Another branch than the repository's usual one has to be named.
    follows, usual = (git(source, "rev-parse", "--abbrev-ref", name, check=False).stdout.strip()
                      for name in ("@{upstream}", "origin/HEAD"))
    if url and follows.startswith("origin/") and usual.startswith("origin/") and follows != usual:
        branch = follows.removeprefix("origin/")
    return url + (f"/tree/{branch}" if branch else "")


@dataclass(frozen=True)
class Commit:
    id: str
    short: str
    author: str
    when: str
    title: str
    notes: str


def git(source, *args, timeout=60, check=True):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true", "LC_ALL": "C.UTF-8"}
    done = subprocess.run(["git", "-C", str(source.folder), *args], capture_output=True, text=True,
                          errors="replace", timeout=timeout, env=env, stdin=subprocess.DEVNULL)
    if check and done.returncode:
        raise RuntimeError(done.stderr.strip() or done.stdout.strip() or f"git {args[0]} failed")
    return done.stdout.strip() if check else done


def fetch(source):
    """Ask the developer's repository for new commits. Changes no files of the engine."""
    branch = f"+{f'refs/heads/{source.branch}' if source.branch else 'HEAD'}:{UPSTREAM}"
    if source.have == "HEAD":
        git(source, "fetch", "--quiet", "--no-tags", source.url, branch, timeout=120)
        return
    # Without a clone nobody knows which commit is installed: count from the first look on. Only commits are loaded.
    new = not (source.folder / ".git").exists()
    if new:
        source.folder.mkdir(parents=True, exist_ok=True)
        git(source, "init", "--quiet")
        git(source, "remote", "add", "origin", source.url)
    first = git(source, "rev-parse", "-q", "--verify", source.have, check=False).returncode != 0
    try:
        git(source, "fetch", "--quiet", "--no-tags", "--filter=tree:0", *(("--depth=1",) if first else ()),
            "origin", branch, timeout=120)
    except (RuntimeError, subprocess.SubprocessError):
        if new:
            shutil.rmtree(source.folder, ignore_errors=True)
        raise
    if first:
        mark_installed(source, UPSTREAM)


def mark_installed(source, commit):
    """Remember the installed commit of an engine that is no git clone."""
    git(source, "update-ref", source.have, commit)


def new_commits(source):
    """Commits of the last fetch that this copy does not have, newest first."""
    if not (source.folder / ".git").exists() or git(source, "rev-parse", "-q", "--verify", UPSTREAM, check=False).returncode:
        return ()
    text = git(source, "log", f"-{LIMIT}", "--format=%H%x01%h%x01%an%x01%cr%x01%s%x01%b%x02", f"{source.have}..{UPSTREAM}")
    return tuple(Commit(*(part.strip() for part in entry.split("\x01")))
                 for entry in text.split("\x02") if entry.strip())


def jobs():
    """How many compilers may run at once."""
    count = (os.cpu_count() or 4) - 1
    try:  # each may take 2 GB
        count = min(count, int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 2**21)
    except (OSError, TypeError):
        pass
    return max(1, count)


def build_command(folder, launchers=()):
    """The command that compiles an engine again the way it was built before, or "" if that cannot be told."""
    folder = Path(folder)
    text = ""
    for launcher in launchers:
        try:
            text += Path(launcher).read_text(errors="replace")
        except OSError:
            continue
    modules = "git submodule update --init --recursive && " if (folder / ".gitmodules").exists() else ""
    root, built = folder.resolve(), []
    for cache in folder.glob("*/CMakeCache.txt"):
        home = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", cache.read_text(errors="replace"), re.M)
        if home and Path(home[1]).is_relative_to(root):  # not one of a folder that was moved or copied
            built.append((len(Path(home[1]).parts), cache.parent))
    if built:  # the one the launchers use, or the first of those whose code is nearest to the top: the others are parts of it
        built = [build for _, build in sorted(built)]
        used = next((b for b in built if f"{folder.name}/{b.name}/" in text), built[0])
        return f"{modules}cmake --build {shlex.quote(used.name)} --config Release --parallel {jobs()}"
    if (folder / "Cargo.toml").exists() and (folder / "target/release").exists():
        return f"{modules}cargo build --release"
    return ""


def no_build_command(folder):
    """Why build_command() has nothing to suggest."""
    folder = Path(folder)
    if any((folder / name).exists() for name in ("CMakeLists.txt", "Cargo.toml")):
        return "Left empty: this engine was not built in this folder yet, so the app does not know with which options."
    own = [name for name in ("setup.sh", "build.sh", "install.sh", "Makefile") if (folder / name).is_file()]
    return "Left empty: the app does not know how this engine is built." + (
        f" It has {' and '.join(own)}; its guide on GitHub tells more." if own else " Its guide on GitHub tells more.")


def update(source, commit, launchers=()):
    """Move an engine's clone to commit and keep local changes, local commits and launchers.

    If they do not fit together, everything is put back and RuntimeError says why.
    Returns the folder with copies of the launchers and the name git keeps the old state under.
    """
    if source.have != "HEAD":
        raise RuntimeError(f"{source.name} is no git clone. Update it the way you installed it.")
    for state in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
        if (source.folder / git(source, "rev-parse", "--git-path", state)).exists():
            raise RuntimeError(f"A git merge or rebase is unfinished in {source.folder}. Finish it first.")
    before = git(source, "rev-parse", "HEAD")
    tracked = set(git(source, "ls-files", "-z").split("\0"))
    added = git(source, "diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", f"{before}...{commit}").split("\0")
    if in_way := [name for name in added if name and name not in tracked and os.path.lexists(source.folder / name)]:
        raise RuntimeError("The update brings files that you already have under the same name. Nothing was changed. "
                           "Rename yours first: " + ", ".join(in_way[:8]))
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**6:06}"
    keep = BACKUPS / f"{re.sub(r'[^A-Za-z0-9_.-]', '-', source.name)}-{stamp}"
    keep.mkdir(parents=True)
    saved = {}
    for number, launcher in enumerate(map(Path, launchers), 1):
        if launcher.is_file():
            saved[launcher] = launcher.read_bytes(), launcher.stat().st_mode & 0o777
            shutil.copy2(launcher, keep / f"{number}-{launcher.name}")
    edits = git(source, "stash", "create", "before the update")  # empty without local changes
    ref = f"refs/tokenburner/backup/{stamp}"
    git(source, "update-ref", ref, edits or before)
    try:
        if edits:
            git(source, "reset", "--quiet", "--hard")  # kept in ref
        if git(source, "merge-base", "--is-ancestor", before, commit, check=False).returncode == 0:
            git(source, "merge", "--quiet", "--ff-only", commit, timeout=300)
        else:
            git(source, "rebase", "--quiet", commit, timeout=300)
        if edits:
            git(source, "stash", "apply", "--quiet", edits)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        clash = git(source, "diff", "--name-only", "--diff-filter=U", check=False).stdout.split("\n")
        git(source, "rebase", "--abort", check=False)
        try:
            git(source, "reset", "--quiet", "--hard", before)
            if edits:
                git(source, "stash", "apply", "--quiet", "--index", edits)
        except (OSError, RuntimeError, subprocess.SubprocessError) as worse:
            raise RuntimeError(f"The update failed, and putting everything back did too: {worse}\n"
                               f"Your state is kept in {source.folder} as {ref}.") from exc
        names = ", ".join(filter(None, clash))
        raise RuntimeError(("Your changes conflict with the update in: " + names if names else f"The update failed: {exc}")
                           + "\nEverything was put back as it was.") from exc
    finally:
        for launcher, (content, mode) in saved.items():
            if not launcher.is_file() or launcher.read_bytes() != content:
                launcher.parent.mkdir(parents=True, exist_ok=True)
                launcher.write_bytes(content)
                launcher.chmod(mode)
    return keep, ref


def restore(source, before, ref):
    """Undo update(): back to the commit before it, with the local changes it kept in ref."""
    git(source, "reset", "--quiet", "--hard", before)
    if git(source, "rev-parse", ref) != before:
        git(source, "stash", "apply", "--quiet", "--index", ref)


def programs(folder):
    """The programs and libraries that a build in this folder has made and the next one replaces."""
    folder = Path(folder)
    found = []
    for build in sorted(cache.parent for cache in folder.glob("*/CMakeCache.txt")):
        for place, folders, names in os.walk(build):
            folders[:] = [name for name in folders if name != "CMakeFiles"]
            found += [Path(place) / name for name in names]
    found += (folder / "target/release").glob("*")
    return [path for path in found if path.is_symlink() and ".so" in path.name or path.is_file() and is_program(path)]


def is_program(path):
    with open(path, "rb") as file:
        return file.read(4) == b"\x7fELF" and (os.access(path, os.X_OK) or ".so" in path.name)


def copy(source, target):
    """Copy a file or link in the place of another. A running program, or another name of the same file, keeps the old one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tokenburner")
    temp.unlink(missing_ok=True)
    shutil.copy2(source, temp, follow_symlinks=False)
    os.replace(temp, target)


def last_updates():
    """What is known about the last update of each engine. A damaged file only loses the way back."""
    try:
        saved = json.loads(LAST.read_text())
        return {name: item for name, item in saved.items()
                if all(isinstance(item[key], str) for key in ("folder", "before", "after", "ref", "keep")) and isinstance(item["built"], bool) and isinstance(item["test"], bool)}
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return {}


def remember(name, item):
    """Save what is known about the last update of an engine, or forget it with None."""
    known = last_updates()
    known.pop(name, None)
    if item:
        known[name] = item
    LAST.parent.mkdir(parents=True, exist_ok=True)
    temp = LAST.with_name(LAST.name + ".new")
    temp.write_text(json.dumps(known, indent=2))
    temp.replace(LAST)


def update_engine(source, commit, launchers=(), build=False):
    """update(), and keep what undo() needs. build: the programs are built anew after this, so the present ones are kept too."""
    before = git(source, "rev-parse", "HEAD")
    spare = BACKUPS / f"programs-{time.time_ns()}"
    if build:
        # Copied first: without room for them nothing is updated.
        try:
            for path in programs(source.folder):
                copy(path, spare / path.relative_to(source.folder))
        except OSError as exc:
            shutil.rmtree(spare, ignore_errors=True)
            raise RuntimeError(f"Could not keep a copy of the present program: {exc}. Nothing was updated.") from exc
    try:
        keep, ref = update(source, commit, launchers)
    except BaseException:
        shutil.rmtree(spare, ignore_errors=True)
        raise
    if spare.exists():
        spare.rename(keep / "programs")
    old = last_updates().get(source.name)
    remember(source.name, {"folder": str(source.folder), "before": before, "after": git(source, "rev-parse", "HEAD"),
                           "ref": ref, "keep": str(keep), "built": build, "test": False})
    if old:  # the programs of one update back are enough
        shutil.rmtree(Path(old["keep"]) / "programs", ignore_errors=True)
    return keep, ref


def undoable(name):
    """The last update of an engine, if the engine is still where that update left it."""
    item = last_updates().get(name)
    if item:
        try:
            if git(Source(name, Path(item["folder"])), "rev-parse", "HEAD") == item["after"]:
                return item
        except (OSError, RuntimeError, subprocess.SubprocessError):
            pass
    return None


def undo(name):
    """Take the last update of an engine back: its code, the user's changes and the programs as they were.

    What was changed since the update stays in git under the name that is returned.
    """
    if not (item := undoable(name)):
        raise RuntimeError(f"{name} was changed since its last update, so that cannot be undone here.")
    source = Source(name, Path(item["folder"]))
    ref = f"refs/tokenburner/backup/undone-{time.time_ns()}"
    git(source, "update-ref", ref, git(source, "stash", "create", "before the undo") or "HEAD")
    restore(source, item["before"], item["ref"])
    kept = Path(item["keep"]) / "programs"
    try:
        if item["built"] and (source.folder / ".gitmodules").is_file():  # a build may have moved them along
            git(source, "submodule", "--quiet", "update", "--recursive", "--no-fetch", timeout=300)
        for path in [path for path in kept.rglob("*") if path.is_symlink() or path.is_file()]:
            copy(path, source.folder / path.relative_to(kept))
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"The code is back as it was, but not all of the rest: {exc}\n"
                           f"Build {name} again" + (f", or copy the old program from {kept}." if kept.is_dir() else ".")) from exc
    remember(name, None)
    shutil.rmtree(kept, ignore_errors=True)
    return ref


def built(name):
    """The build after an update is done: the engine's next start gets a test question."""
    if item := last_updates().get(name):
        remember(name, {**item, "test": True})


if __name__ == "__main__":  # for the terminal in which an engine is built
    try:
        {"built": built, "undo": undo}[sys.argv[1]](sys.argv[2])
    except (OSError, RuntimeError, subprocess.SubprocessError) as problem:
        sys.exit(str(problem))
