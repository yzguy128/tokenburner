"""Look for new commits in the GitHub repositories the user named. Only update() changes an engine's files."""
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

TRACKERS = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "tokenburner/repos"
BACKUPS = TRACKERS.with_name("backups")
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


def build_command(folder, launchers=()):
    """The command that compiles an engine again the way it was built before, or "" if that cannot be told."""
    folder = Path(folder)
    jobs = os.cpu_count() or 4
    try:  # a compiler may take 2 GB
        jobs = min(jobs - 1, int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 2**21)
    except (OSError, TypeError):
        pass
    text = ""
    for launcher in launchers:
        try:
            text += Path(launcher).read_text(errors="replace")
        except OSError:
            continue
    modules = "git submodule update --init --recursive && " if (folder / ".gitmodules").exists() else ""
    built = sorted(cache.parent for cache in folder.glob("*/CMakeCache.txt")
                   if f"CMAKE_HOME_DIRECTORY:INTERNAL={folder.resolve()}\n" in cache.read_text(errors="replace"))
    if built:  # the one the launchers use, or the first
        used = next((b for b in built if f"{folder.name}/{b.name}/" in text), built[0])
        return f"{modules}cmake --build {shlex.quote(used.name)} --config Release --parallel {max(1, jobs)}"
    if (folder / "Cargo.toml").exists() and (folder / "target/release").exists():
        return f"{modules}cargo build --release"
    return ""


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
