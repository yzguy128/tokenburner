"""Tell launchers apart that start the same model: by their engine's folder, their script's name, or the script's folder."""
import re
from pathlib import Path

# Words in script names that say nothing about what is started.
FILLERS = {"launch", "launcher", "start", "run", "serve", "server", "script", "sh", "bash"}


def words(text):
    return [word.strip(".") for word in re.split(r"[^\w.]+|_", text) if word.strip(".")]


def shown(text):
    """The words of a text, also written together: Q4_K_M is also q4km."""
    parts = [part.lower() for part in re.split(r"[\W_]+", text) if part]
    return {"".join(parts[i:j]) for i in range(len(parts)) for j in range(i + 1, min(len(parts), i + 6) + 1)}


def differences(texts, known):
    """What sets each text apart: its words without those that all share, that are shown already, or that say nothing."""
    lists = [words(text) for text in texts]
    common = set.intersection(*({word.lower() for word in found} for found in lists))

    def says_something(word):
        plain = re.sub(r"\W", "", word.lower())
        return word.lower() not in common | FILLERS and plain not in known \
            and not (len(plain) >= 4 and plain.isalpha() and any(name.startswith(plain) for name in known))
    return [" ".join(filter(says_something, found)) for found in lists]


def tell_apart(launchers, text=""):
    """{launcher: words that make it unique} for launchers that otherwise look the same.

    launchers maps each script's path to its engine's folder, or None. text is what is shown of all of them already.
    At most one gets "": the plain one among its variants.
    """
    paths = sorted(launchers)
    known = shown(text)
    stems = [Path(path).stem for path in paths]
    by_engine = differences([Path(launchers[path] or "").name for path in paths], known)
    by_script = differences(stems, known)
    by_folder = differences([str(Path(path).parent) for path in paths], known)
    for tags in (by_engine, by_script, by_folder,
                 [" ".join(filter(None, pair)) for pair in zip(by_script, by_engine)],
                 [" ".join(filter(None, pair)) for pair in zip(by_folder, by_script)], stems):
        if len({tag.lower() for tag in tags}) == len(paths):
            return dict(zip(paths, tags))
    return {path: path for path in paths}
