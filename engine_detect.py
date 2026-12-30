"""Work out which engine a Bash launcher starts, without running any of it."""
import json
import os
import re
import shlex
from fnmatch import fnmatchcase
from pathlib import Path

WRAPPERS = {"exec", "env", "nohup", "sudo", "time", "command", "nice", "setsid", "bash", "sh",
            "if", "then", "else", "elif", "do", "while", "until", "!", "{", "uvx"}
DATA = (".gguf", ".log", ".jinja", ".bin", ".safetensors", ".basalt", ".json", ".txt", ".pack", ".md")
# Values that name a model or a log say nothing about the engine.
LABELS = {"-m", "-md", "-a", "--model", "--model-path", "--model-id", "--alias",
          "--served-model-name", "--log-file", "--title"}
LABEL_NAMES = re.compile(r"MODEL|LOG|ALIAS|NAME|TITLE", re.I)
SPACE = "\ue000"
HERE = r'"?\$(?:0|BASH_SOURCE|\{BASH_SOURCE(?:\[0\])?\}|\{0\})"?'


def match_path(text, terms):
    """Category for one path. Folders win over the program name.

    Carnelian's program is called strata and Valinor's is llama-server, so the
    engine's own folder is the better evidence.
    """
    # A chosen folder is exact evidence; the innermost one counts.
    inside = [(len(term), name) for name, words in terms.items() for term in words if term.startswith("/")
              and (text.lower() + "/").startswith(term.lower().rstrip("/") + "/")]
    if inside:
        return max(inside)[1]
    home = str(Path.home())
    if text.startswith(home + "/"):
        text = text[len(home):]
    parts = [p for p in text.lower().split("/") if p]
    if "models" in parts:
        parts = parts[:parts.index("models")]
    for part in [*reversed(parts[:-1]), *parts[-1:]]:
        found = [(len(term), name) for name, words in terms.items() for term in words
                 if part == term or (part.startswith(term) and not part[len(term)].isalnum())]
        if found:
            return max(found, key=lambda item: item[0])[1]
    return None


def commands(path, env=None, exported=None):
    """Simple commands as word lists, with plain variables filled in.

    Nothing is evaluated: a test never decides which branch runs. A case does,
    when its subject is known. env holds variables set by a calling script;
    names this script exports are added to the set exported, values to env.
    """
    source = path.read_text().replace("\\\n", " ")
    folder = str(path.parent).replace(" ", SPACE)  # may land outside quotes
    source = re.sub(r"\$\(dirname (?:-- )?" + HERE + r"\)", lambda _: folder, source)
    source = re.sub(r'\$\(cd (?:-- )?"?([^"()$]+)"? (?:>/dev/null )?&& pwd(?: -P)?\)',
                    lambda m: m[1], source)
    values = env if env is not None else {}
    values["HOME"] = str(Path.home())
    exported = exported if exported is not None else set()
    cases = []  # [subject, branch is taken, variables set so far when the subject is unknown]

    def default(m):
        value = values.get(m[1] or m[4])
        if value is None or (value == "" and m[2] == ":-"):
            return m[3] if m[3] is not None else m[0] if value is None else value
        return value

    def assign(name, value):
        # Fallbacks such as DRAFT=off sit behind tests, so they never replace a real value.
        old = values.get(name)
        if old and "$" not in old and (value in ("", "off") or "$" in value):
            return
        if cases and cases[-1][2] is not None and cases[-1][2].setdefault(name, value) != value:
            value = "$" + name  # differs per branch: unknown
        values[name] = value

    def expand(word):
        for _ in range(6):
            new = re.sub(r"\$\{(\w+(?:\[0\])?)(?:(:?-)([^{}]*))?\}|\$(\w+)", default, word)
            if new == word:
                break
            word = new
        return os.path.expanduser(word.replace(SPACE, " "))

    for line in source.splitlines():
        line = re.sub(r"(^|\s)#.*", "", line).strip()
        if not line:
            continue
        if found := re.match(r"case\s+(.+?)\s+in$", line):
            subject = expand(re.sub(r"[\"']", "", found[1]))
            known = subject and "$" not in subject
            cases.append([subject if known else None, not known, None if known else {}])
            continue
        if cases:
            if line == "esac":
                cases.pop()
                continue
            if found := re.match(r"\(?([^()\s]+(?:\s*\|\s*[^()\s]+)*)\)(.*)", line):
                if cases[-1][0] is not None:
                    patterns = re.sub(r"[\"'\s]", "", found[1]).split("|")
                    # False: not this branch, None: an earlier branch was taken.
                    if cases[-1][1] is not None:
                        cases[-1][1] = any(fnmatchcase(cases[-1][0], p) for p in patterns)
                line = found[2]
            taken = all(case[1] for case in cases)
            if line.endswith(";;") and cases[-1][0] is not None and cases[-1][1]:
                cases[-1][1] = None
            if not taken:
                continue
        try:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=";|&()")
            lexer.commenters = ""
            lexer.whitespace_split = True
            words = list(lexer)
        except ValueError:  # a quoted string that spans lines
            words = re.sub(r"[\"']", "", line).split()
        command, array = [], None
        for word in [*words, ";"]:
            if word and not word.strip(";|&()"):
                array = command[-1][:-1] if word == "(" and command and re.fullmatch(r"\w+=", command[-1]) else None
                if command[:1] == ["for"] and command[2:3] == ["in"] and command[3:]:
                    choices = [w for w in command[3:] if "$" not in w]
                    if choices:
                        values[command[1]] = next((w for w in choices if os.path.exists(w)), choices[0])
                if command and command[0] not in ("echo", "printf"):
                    yield command
                command = []
                continue
            assigned = re.match(r"(\w+)=(.*)", word, re.S)
            word = expand(word)
            if array:
                assign(array + "[0]", word)
                array = None
            before = [w for w in command if w not in WRAPPERS]
            if assigned and (not before or "=" in before[-1]
                             or before[0] in ("export", "local", "declare", "readonly")):
                assign(assigned[1], expand(assigned[2]))
            if command[:1] == ["export"]:
                exported.add(word.split("=")[0])
            command.append(word)


def load_config(word, folders):
    """First engine profile called word in folders, or an empty dict."""
    for folder in folders:
        try:
            config = Path(folder, word)
            if config.is_file() and config.stat().st_size < 1024 * 1024:
                data = json.loads(config.read_text())
                if isinstance(data, dict) and isinstance(data.get("exe"), str):
                    return data
        except (OSError, ValueError):
            continue
    return {}


def config_engine(word, folders, terms):
    return match_path(load_config(word, folders).get("exe", ""), terms)


def detect_engine(path, terms, routes, models, depth=0):
    """Category name, or None when nothing matches or the evidence conflicts.

    terms maps a category to its lowercase folder/program names. routes maps
    the ids understood by run-engine.sh to categories.
    """
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            return None
        parsed = list(commands(path))
    except (OSError, UnicodeError):
        return None
    configs, started, mentioned = set(), set(), set()
    cwd = path.parent
    for words in parsed:
        for index, word in enumerate(words):
            if word.endswith(".json"):
                configs.add(config_engine(word, (cwd, path.parent, models), terms))
            if Path(word).name == "run-engine.sh" and words[index + 1:]:
                configs.add(routes.get(words[index + 1]))
            name, _, value = word.partition("=")
            if (index and words[index - 1] in LABELS
                    or value and (name in LABELS or LABEL_NAMES.search(name))):
                continue
            value = value if re.fullmatch(r"-*[\w-]+", name) and value else word
            if not value.lower().endswith(DATA) and not value.startswith("-"):
                mentioned.add(match_path(value, terms))
        rest = list(words)
        while rest and (rest[0] in WRAPPERS or rest[0].startswith("-") or re.match(r"\w+=", rest[0])):
            rest.pop(0)
        if rest[:2] == ["uv", "run"]:
            rest = rest[2:]
        if not rest:
            continue
        if rest[0] == "cd":
            target = next((w for w in rest[1:] if not w.startswith("-")), "")
            cwd = Path(os.path.normpath(cwd / target))
            continue
        program = rest[0]
        if re.fullmatch(r"python[\d.]*", Path(program).name):
            if "-m" in rest[:-1]:
                program = rest[rest.index("-m") + 1]
                started.add(match_path(program, terms))
                if (cwd / program.split(".")[0]).is_dir():
                    started.add(match_path(str(cwd / program), terms))
                continue
            program = next((w for w in rest[1:] if not w.startswith("-")), program)
        full = os.path.normpath(cwd / program) if "/" in program else program
        if full.endswith(".sh") and depth < 3 and Path(full) != path:
            nested = detect_engine(full, terms, routes, models, depth + 1)
            if nested:
                started.add(nested)
                continue
        started.add(match_path(full, terms))
    for evidence in configs, started, mentioned:
        evidence.discard(None)
        if evidence:
            return evidence.pop() if len(evidence) == 1 else None
    return None
