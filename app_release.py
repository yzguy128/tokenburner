"""Is there a newer release of this app, what does it bring, and how does it get here? Only install() changes the app's files."""
import json
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import engine_update
from engine_update import UPSTREAM, git

VERSION = "1.6.0"  # the release this copy is; its tag on GitHub has a v before it
REPO = "yzguy128/tokenburner"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
ALL = f"https://api.github.com/repos/{REPO}/releases?per_page=30"
PAGE = f"https://github.com/{REPO}/releases/latest"
SOURCE = engine_update.Source("Tokenburner", Path(__file__).resolve().parent, f"https://github.com/{REPO}")


def numbers(version):
    """(1, 2) for "1.2", "v1.2" and "1.2.0"; None for anything else."""
    if not isinstance(version, str) or not re.fullmatch(r"v?\d{1,9}(\.\d{1,9}){0,3}", version, re.ASCII):
        return None
    parts = [int(n) for n in version.removeprefix("v").split(".")]
    while parts and not parts[-1]:
        parts.pop()
    return tuple(parts)


def ask(url):
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Tokenburner"})
    with urllib.request.urlopen(request, timeout=10) as answer:
        return json.loads(answer.read(4 * 1024 * 1024))


def newer(url=LATEST):
    """The version of a newer release, "" if there is none, or None if GitHub could not be asked."""
    try:
        tag = ask(url)["tag_name"]
    except Exception:  # offline, blocked, too many questions, or an answer that makes no sense
        return None
    found = numbers(tag)
    if found is None:
        return None
    return tag.removeprefix("v") if found > numbers(VERSION) else ""


def plain(notes):
    """What is new, from the notes of a release: without Markdown, and without how to install it by hand."""
    text = re.split(r"^#+ *(?:Update|Install|Tested)\b", (notes or "").replace("\r", ""), maxsplit=1, flags=re.M)[0]
    text = re.sub(r"^#+ *New *$", "", text, flags=re.M)
    text = re.sub(r"\[([^\]\n]+)\]\([^)\n]*\)", r"\1", re.sub(r"\*\*|`", "", text))
    return re.sub(r"^#+ *", "", re.sub(r"^[-*] ", "•  ", text, flags=re.M), flags=re.M).strip()


def news():
    """[(version, date, what is new)] of the releases after this one, newest first."""
    try:
        found = [(numbers(item["tag_name"]), item["tag_name"].removeprefix("v"), str(item.get("published_at"))[:10], plain(item.get("body")))
                 for item in ask(ALL) if numbers(item["tag_name"]) and not item.get("draft") and not item.get("prerelease")]
    except Exception as exc:  # as in newer()
        raise RuntimeError(f"Could not read the release notes from GitHub: {exc}") from exc
    return [item[1:] for item in sorted(found, reverse=True) if item[0] > numbers(VERSION)]


def prepare(version, source=SOURCE, own=VERSION):
    """Fetch a release and return its commits that this copy does not have. The app's files stay as they are."""
    if not (source.folder / ".git").exists():
        adopt(source, own)
    git(source, "fetch", "--quiet", "--no-tags", source.url, f"+refs/tags/v{version}:{UPSTREAM}", timeout=120)
    return engine_update.new_commits(source)


def adopt(source, own):
    """Turn a copy from the zip into a git clone at its own release, so that git can tell the user's changes from ours."""
    try:
        git(source, "init", "--quiet", "--initial-branch=main")
        git(source, "config", "core.fileMode", "false")  # unpacking may lose the modes
        git(source, "remote", "add", "origin", source.url)
        git(source, "fetch", "--quiet", "--no-tags", "origin", f"+refs/tags/v{own}:refs/tokenburner/own", timeout=120)
        git(source, "reset", "--quiet", "--mixed", "refs/tokenburner/own")
        if missing := [name for name in git(source, "ls-files", "--deleted", "-z").split("\0") if name]:
            git(source, "checkout-index", "--quiet", "--", *missing)  # what the zip leaves out is no change of the user's
    except (OSError, RuntimeError, subprocess.SubprocessError):
        shutil.rmtree(source.folder / ".git", ignore_errors=True)
        raise


def problem(source):
    """Why the copy on disk cannot start, or ""."""
    done = subprocess.run([sys.executable, "-B", "-c", "import tokenburner"], cwd=source.folder, capture_output=True, text=True,
                          errors="replace", timeout=60, stdin=subprocess.DEVNULL)
    return (done.stderr.strip().splitlines() or ["it ended without a message"])[-1] if done.returncode else ""


def install(commit, source=SOURCE):
    """Move this copy to a commit and keep the user's changes. If the result cannot start, everything is put back."""
    before = git(source, "rev-parse", "HEAD")
    keep, ref = engine_update.update(source, commit)
    keep.rmdir()  # for copies of launchers; the app has none
    try:
        why = problem(source)
    except (OSError, subprocess.SubprocessError) as exc:
        why = str(exc)
    if why:
        engine_update.restore(source, before, ref)
        raise RuntimeError(f"The new version does not start here: {why}\nThe version you had was put back.")
