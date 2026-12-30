"""Is there a newer release of this app? Only asks GitHub; nothing is downloaded or changed."""
import json
import re
import urllib.request

VERSION = "1.1"  # the release this copy is; its tag on GitHub is v1.1
REPO = "yzguy128/tokenburner"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"


def numbers(version):
    """(1, 2) for "1.2", "v1.2" and "1.2.0"; None for anything else."""
    if not isinstance(version, str) or not re.fullmatch(r"v?\d{1,9}(\.\d{1,9}){0,3}", version, re.ASCII):
        return None
    parts = [int(n) for n in version.removeprefix("v").split(".")]
    while parts and not parts[-1]:
        parts.pop()
    return tuple(parts)


def newer(url=LATEST):
    """The version of a newer release, "" if there is none, or None if GitHub could not be asked."""
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Tokenburner"})
    try:
        with urllib.request.urlopen(request, timeout=10) as answer:
            tag = json.loads(answer.read(1024 * 1024))["tag_name"]
    except Exception:  # offline, blocked, too many questions, or an answer that makes no sense
        return None
    found = numbers(tag)
    if found is None:
        return None
    return tag.removeprefix("v") if found > numbers(VERSION) else ""
