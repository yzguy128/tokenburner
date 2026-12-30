"""Read a launcher's model, quant, drafter and vision support from its files' names."""
import os
import json
import re
import time
from functools import lru_cache
from pathlib import Path

from engine_detect import WRAPPERS, commands, load_config

MODEL_FLAGS = {"-m", "--model", "--model-path", "--native", "-hf", "-hfr", "--hf-repo"}
DRAFT_FLAGS = {"-md", "--model-draft", "--draft-model", "--draft", "--mtp", "--spec-type",
               "--speculative-config", "--speculative-model", "--speculative-algorithm",
               "--spec-draft-model", "-hfd", "--hf-repo-draft"}
VISION_FLAGS = {"--mmproj", "-mm", "--eyes", "--mm-projector", "--mmproj-url"}
DRAFTERS = (("DSpine", r"dspine"), ("DFlash2", r"dflash-?2"), ("DFlash", r"dflash"),
            ("EAGLE-3", r"eagle-?3"), ("EAGLE", r"eagle"), ("MTP", r"mtp|nextn"),
            ("N-gram", r"n-?gram|lookup"))
# Short names the panel already uses for these families.
FAMILIES = {"nemochonk nano": "NemoChonk", "qwen3.8 flash next": "Flash-Next"}
MAKERS = {"ad": "AtomicChat", "ud": "UD", "gsq": "GSQ"}
QUANT = re.compile(r"i?q\d+(?:_\w+)?|i?q\d+k?[smlx]{0,3}|[tn]q\d\w*|(?:mx|nv)?fp\d+(?:_\w+)?|b?f(?:16|32)|"
                   r"awq|gptq|exl[23]|int[48]|w\d+a\d+|\d+(?:\.\d+)?-?bit", re.I)
SIZE = re.compile(r"(?:\d+x)?\d+(?:\.\d+)?[bm]", re.I)
NOISE = re.compile(r"gguf|safetensors|preview|instruct|it|chat|uncensored|hf|rco|restored|pack|eb|"
                   r"[ae]\d+(?:\.\d+)?b|m\d+|trunk\d+|[\d.]+bpw|pleq\w+|\d{5}|of", re.I)


def quant_name(text):
    text = text.upper()
    if packed := re.fullmatch(r"(I?Q\d)(K)?([SMLX]+)", text):  # q4km, iq4xs
        return "_".join(part for part in packed.groups() if part)
    return text.replace("_MOE", " MoE").replace("BIT", "-bit").replace("--", "-")


def split_name(text):
    """(title, details) for a model file, folder or repository name."""
    text = re.sub(r"\.(gguf|safetensors|basalt)$", "", text.rstrip("/").rsplit("/", 1)[-1], flags=re.I)
    family, size, maker, extra, quant = [], "", "", [], ""
    for token in re.split(r"[-:\s]+", text):
        if not token:
            continue
        if QUANT.fullmatch(token):
            quant = quant or quant_name(token)
        elif SIZE.fullmatch(token):
            size = size or token.upper()
        elif token.lower() in MAKERS:
            maker = MAKERS[token.lower()]
        elif not NOISE.fullmatch(token):
            (extra if size else family).append(token)
    family = " ".join(family)
    family = FAMILIES.get(family.lower(), family[:1].upper() + family[1:])
    return " ".join(p for p in (family, size) if p) if family else "", " ".join(
        p for p in (maker, *extra, quant) if p), bool(quant)


def is_companion(path):
    return re.match(r"(mtp|dflash|dspine|mmproj)[-.\d]|.*-(dflash|mmproj)\.gguf$", path.name, re.I)


def model_name(value):
    """Best (title, details) from a path: its name, the file inside, then the folder."""
    path = Path(value)
    names = [value]
    if path.is_dir():
        names = [p.name for p in sorted(path.glob("*.gguf")) if not is_companion(p)][:1] + names
    if "/" in value:
        names.append(path.parent.name)
    title, details, quant = "", "", False
    for name in names:
        other = split_name(name)
        title = title or other[0]
        if not quant and other[2]:
            details, quant = other[1:]
        elif other[2] and other[0] == title and len(other[1]) > len(details):
            details = other[1]  # the folder also names the variant
        details = details or other[1]
    return title, details


def usable(value):
    """False for switched-off, unresolved, numeric and missing local files."""
    if value.lower() in ("", "off", "none", "auto", "no", "false") or "$" in value or value.isdecimal():
        return False
    return not value.startswith("/") or os.path.exists(value)


def drafter(values):
    values = [v for v in values if usable(v)]
    text = " ".join(values)
    for value in values:
        if value.startswith("/") and os.path.isdir(value):
            text += " " + " ".join(p.name for p in Path(value).glob("*.gguf")
                                   if is_companion(p) and "mmproj" not in p.name.lower())
    text = text.replace(str(Path.home()), "")
    for name, pattern in DRAFTERS:
        if re.search(r"(?<![a-z])(?:" + pattern + ")", text, re.I):
            return name
    return "Draft model" if any(v.endswith((".gguf", ".pack")) for v in values) else ""


@lru_cache(maxsize=64)
def has_mtp(file, _changed):
    with file.open("rb") as stream:  # names of the tensors, after the vocabulary
        return bool(re.search(rb"\.nextn\.|\bmtp\.", stream.read(32 * 1024 * 1024)))


def own_drafter(model):
    """Drafter Pyroclast finds by itself: beside the model, or inside its file."""
    path = Path(model)
    folder = path if path.is_dir() else path.parent
    if found := drafter([str(folder)]):
        return found
    files = [path] if path.is_file() else [p for p in sorted(folder.glob("*.gguf")) if not is_companion(p)][:1]
    try:
        return "MTP" if files and has_mtp(files[0], files[0].stat().st_mtime_ns) else ""
    except OSError:
        return ""


READ = {}  # (script, models) -> when it was read, the scripts as they were then, and what scripts_of() found


def scripts_of(path, models):
    """What read_scripts() finds. Asked for the same launcher many times in a row, so it is kept for a few seconds."""
    def stamps(files):
        return [(file, file.stat().st_mtime_ns, file.stat().st_size) for file in files]
    key = str(path), str(models)
    now = time.monotonic()
    if kept := READ.get(key):  # other threads ask too
        read, files, found = kept
        try:
            if now - read < 10 and stamps(file for file, *_ in files) == files:
                return found
        except OSError:
            pass
    before = stamps([Path(path)])
    found = list(read_scripts(path, models))
    if len(READ) >= 256:
        READ.clear()
    READ[key] = now, before + stamps(dict.fromkeys(script for script, _, _ in found[1:])), found
    return found


def read_scripts(path, models, env=None, args=(), depth=0):
    """(script, variables it is given, [(folder, command line)]) for a script and those it hands over to.

    args are what the script is called with. An engine profile (JSON) that a command names adds its arguments as a line.
    """
    path, exported, cwd = Path(path), set(), Path(path).parent
    given = {**(env or {}), **{str(n): arg for n, arg in enumerate(args, 1) if "$" not in arg}}
    values, lines, nested = dict(given), [], []
    for words in commands(path, values, exported):
        words = [w for word in words for w in (args if word in ("$@", "$*") else [word])]
        lines.append((cwd, words))
        rest = list(words)
        while rest and (rest[0] in WRAPPERS or rest[0].startswith("-") or re.match(r"\w+=", rest[0])):
            rest.pop(0)
        if rest[:1] == ["cd"] and rest[1:]:
            cwd = Path(os.path.normpath(cwd / rest[-1]))
        for index, word in enumerate(rest):
            if word.endswith(".json"):
                config = load_config(word, (cwd, path.parent, models))
                if isinstance(config.get("args"), list):
                    lines.append((cwd, [str(a) for a in config["args"]]))
                    vision = config.get("vision")
                    if isinstance(vision, dict) and vision.get("mmproj"):
                        lines.append((cwd, ["--mmproj", str(vision["mmproj"])]))
            script = Path(os.path.normpath(cwd / word))
            if word.endswith(".sh") and (not index or rest[index - 1] == "--") and depth < 3 \
                    and script != path and script.is_file() and script.stat().st_size < 1024 * 1024:
                passed = {k: values[k] for k in exported if k in values}
                passed.update(w.split("=", 1) for w in words[:len(words) - len(rest)] if re.match(r"\w+=", w))
                nested.append((script, passed, rest[index + 1:]))
    yield path, given, lines
    for script, passed, arguments in nested:
        yield from read_scripts(script, models, passed, arguments, depth + 1)


def words_of(path, models):
    """Command lines of a script and the scripts and profiles it hands over to."""
    for _, _, lines in scripts_of(path, models):
        for _, words in lines:
            yield words


BUILT = re.compile(r"(/.+?)/(?:target/(?:release|debug)|build[^/]*(?:/bin)?(?:/Release)?)/[^/]+")


def built_programs(path, models):
    """The paths of programs in build folders that a launcher starts, also through other scripts and profiles. They need not exist."""
    try:
        if Path(path).stat().st_size > 1024 * 1024:
            return
        for script, _, lines in scripts_of(path, models):
            for cwd, words in lines:
                for word in words:
                    if word.endswith(".json"):
                        word = load_config(word, (cwd, script.parent, models)).get("exe", "")
                    if "/" in word and "$" not in word and BUILT.fullmatch(program := os.path.normpath(cwd / word)):
                        yield program
    except (OSError, UnicodeError):
        pass


def program_folder(path, models):
    """The folder of the engine whose built program a launcher starts, or None."""
    return next((Path(BUILT.fullmatch(program)[1]) for program in built_programs(path, models)
                 if os.path.isfile(program) and os.access(program, os.X_OK)), None)


SLOT_FLAGS = "--parallel", "-np", "--n-parallel", "--slots", "--max-num-seqs", "--max-running-requests"
# These have options of the same name that count something else.
NOT_ENGINES = {"cmake", "make", "ninja", "ctest", "mpirun", "mpiexec", "parallel", "docker-compose"}


def launcher_slots(path, models):
    """How many chats at once a launcher's script asks for, or 0. Nothing of it is run."""
    try:
        if Path(path).stat().st_size > 1024 * 1024:
            return 0
        for words in words_of(path, models):
            if any(Path(word).name in NOT_ENGINES for word in words[:3]):
                continue
            for index, word in enumerate(words):
                flag, equals, value = word.partition("=")
                value = value if equals else words[index + 1] if index + 1 < len(words) else ""
                if (flag in SLOT_FLAGS or equals and flag == "OLLAMA_NUM_PARALLEL") and re.fullmatch(r"[1-9]\d{0,3}", value):
                    return int(value)
    except (OSError, UnicodeError):
        pass
    return 0


# Heretic and "derestricted" models are made by abliteration too: the direction for refusals is taken out of the weights.
FREED = {"abliterated": r"abliterat|heretic|derestricted", "uncensored": r"uncensored|decensored|unbound|unfiltered"}


def freed(text):
    """"abliterated", "uncensored" or "" by the words in a text. The first says more, so it wins."""
    return next((kind for kind, words in FREED.items() if re.search(words, text, re.I)), "")


@lru_cache(maxsize=256)
def freed_by_description(file, _changed):
    """What a GGUF file says of itself, in the general.* fields at its start."""
    with file.open("rb") as stream:
        head = stream.read(32 * 1024)
    return freed(head.split(b"tokenizer.")[0].decode("latin-1")) if head.startswith(b"GGUF") else ""


def freed_model(path, files, models):
    """"abliterated", "uncensored" or "": what a launcher's model is labelled as, by its name, folders or own description."""
    if not files:  # not on this disk, like a model the engine downloads
        found = launcher_flags(path, models, {})
        model = next((v for v in found["model"] if "$" not in v), "") if isinstance(found, dict) else ""
        return freed("/".join(model.rstrip("/").split("/")[-2:]))
    kinds = set()
    for file in files:
        kinds.add(freed(str(file.relative_to(models)) if file.is_relative_to(models) else f"{file.parent.name}/{file.name}"))
        try:
            if file.suffix == ".gguf":
                kinds.add(freed_by_description(file, file.stat().st_mtime_ns))
        except OSError:
            continue
    return next((kind for kind in FREED if kind in kinds), "")


def weights(value, companion=None):
    """The files behind a model argument: a file, all parts of a split file, or those in a folder.

    companion is a pattern for the names to take from a folder; without it, the model itself.
    """
    path = Path(value)
    if path.is_dir():
        files = sorted(path.glob("*.gguf")) or sorted(path.glob("*.safetensors"))
        return [p for p in files if (re.match(companion, p.name, re.I) if companion else not is_companion(p))]
    if split := re.search(r"-\d{5}(-of-\d{5}\.\w+)$", path.name):
        return sorted(p for p in path.parent.iterdir()
                      if re.fullmatch(re.escape(path.name[:split.start()]) + r"-\d{5}" + re.escape(split[1]), p.name))
    return [path] if path.is_file() else []


def launcher_files(path, models, routes=None, finds_drafter=False):
    """{"Model": files, "Draft": files, "Vision": files} a launcher loads, as far as its script says.

    routes maps the ids of run-engine.sh to such dictionaries.
    """
    found = launcher_flags(path, models, routes or {})
    if not isinstance(found, dict):
        return found and routes[found]
    model = next((v for v in found["model"] if "$" not in v and usable(v)), None)
    if not model:
        return {}
    pick = {"Model": weights(model), "Draft": [], "Vision": []}
    for value in filter(usable, found["draft"]):
        pick["Draft"] = pick["Draft"] or weights(value, r"(mtp|dflash|dspine)")
    if not pick["Draft"] and finds_drafter and "off" not in found["draft"]:
        folder = Path(model) if Path(model).is_dir() else Path(model).parent
        pick["Draft"] = weights(folder, r"(mtp|dflash|dspine)")
    for value in filter(usable, found["vision"]):
        pick["Vision"] = pick["Vision"] or weights(value, r"mmproj")
    return pick


def launcher_flags(path, models, profiles):
    """Values given for model, draft and vision; the id for a script that calls a known route; or None."""
    found = {"model": [], "draft": [], "vision": []}
    kinds = {**dict.fromkeys(MODEL_FLAGS, "model"), **dict.fromkeys(DRAFT_FLAGS, "draft"),
             **dict.fromkeys(VISION_FLAGS, "vision")}
    try:
        if Path(path).stat().st_size > 1024 * 1024:
            return None
        for words in words_of(path, models):
            for index, word in enumerate(words):
                follows = words[index + 1] if index + 1 < len(words) else ""
                if Path(word).name == "run-engine.sh" and follows in profiles:
                    return follows
                flag, equals, value = word.partition("=")
                value = value if equals else follows
                if flag == "-m" and not (value.endswith(".gguf") or "/" in value):
                    continue  # python -m, curl -m
                if flag in kinds and value:
                    found[kinds[flag]].append(value)
                elif index and (Path(words[index - 1]).name, word) in (("vllm", "serve"), ("ollama", "run")) \
                        and follows and not follows.startswith("-"):
                    found["model"].append(follows)
    except (OSError, UnicodeError):
        return None
    return found


def describe_model(path, models, profiles=(), finds_drafter=False):
    """(title, details) like the built-in profiles, or None if no model is named.

    profiles are the known run-engine.sh routes. finds_drafter is set for an
    engine that loads a drafter it finds without being told to.
    """
    found = launcher_flags(path, models, profiles)
    if not isinstance(found, dict):
        return found and profiles[found]
    model = next((v for v in found["model"] if "$" not in v), None)
    title, details = model_name(model) if model else ("", "")
    if not title:
        return None
    draft = drafter(found["draft"])
    if not draft and finds_drafter and "off" not in found["draft"]:
        draft = own_drafter(model)
    parts = [details, draft, "Vision" if any(map(usable, found["vision"])) else ""]
    return title, "  ·  ".join(p for p in parts if p)


def config_model_files(config_path: Path, models_root: Path) -> list[Path]:
    """Model files that a JSON engine profile names; of a pack directory, every file in it."""

    try:
        data = json.loads(config_path.read_text())
    except (OSError, ValueError):
        return []
    models_root = models_root.resolve()
    found: set[Path] = set()

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if not key.startswith("_"):
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str) and value.startswith("/"):
            candidate = Path(value)
            try:
                candidate.resolve().relative_to(models_root)
            except (OSError, ValueError):
                return
            if candidate.is_dir():
                try:
                    found.update(
                        item for item in candidate.rglob("*") if item.is_file()
                    )
                except OSError:
                    pass
            else:
                found.add(candidate)

    visit(data)
    return sorted(found)
