#!/usr/bin/env python3
"""A control panel for local LLM engines: start, stop, switch and watch the Bash launchers you import."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import gi

# The processor draws: this window hardly moves, and a graphics driver takes more memory than everything else in the app.
OWN_DRAWING = "GSK_RENDERER" not in os.environ
if OWN_DRAWING:
    os.environ["GSK_RENDERER"] = "cairo"

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gdk, GdkPixbuf, Gio, GLib, GObject, Gtk

import app_release
import engine_build
import engine_icon
import engine_launch
import engine_load
import engine_page
import engine_process
import engine_review
import engine_tune
import engine_update
import engine_discover
from engine_detect import detect_engine, match_path
from engine_gpu import launcher_layout
from engine_model import (built_programs, describe_model, freed_model, launcher_files, launcher_slots, program_folder, scripts_of,
                          words_of)
from engine_names import tell_apart

APP_NAME = "Tokenburner"
APP_ID = "io.github.tokenburner"
APP_DIR = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "tokenburner"
MODELS = Path(os.environ.get("TOKENBURNER_MODELS") or Path.home() / "models")
POLL_SECONDS = 3
UNLOAD_SECONDS = 5  # between two models: the driver gives graphics memory back only after the processes are gone
READ_SECONDS = 60  # between readings of launchers and engine folders in which no change was seen
UPDATE_SECONDS = 3600  # between looks at the engines' repositories
RELEASE_SECONDS = 24 * 3600  # between looks for a new release of this app

IMPORT_FILE = CONFIG / "launchers.json"
CATEGORY_FILE = CONFIG / "engines.json"  # added engines, and which engine each launcher belongs to
SLOTS_FILE = CONFIG / "slots.json"  # slots, for the launchers where the user chose
CONTEXT_FILE = CONFIG / "contexts.json"  # context lengths in tokens, for the launchers where the user chose
SEEN_FILE = CONFIG / "seen-contexts.json"  # context lengths that launchers last ran with by themselves
TUNED_FILE = CONFIG / "tuned.json"  # what tuning found, written by engine_tune.py
TUNING = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "tokenburner/tuning"  # tunings at work, and their logs
NAMES_FILE = CONFIG / "names.json"  # names, for the launchers where the user wrote one
FAVORITES_FILE = CONFIG / "favorites.json"  # the launchers with a star
LONGEST_NAME = 60
CONTEXTS = 512, 10_000_000  # tokens that can be chosen
MOST_SLOTS = 16  # the end of the slider; an engine may allow fewer
SLOT_SETTINGS = "TOKENBURNER_SLOTS", "PYROCLAST_SLOTS"  # what a script may use to receive the choice
LOGO_DIR = CONFIG / "logos"
ENGINE_ICONS = APP_DIR / "icons/engines"  # to choose from, for engines without a logo of their own
OTHER = "Other"
LAUNCHERS = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "tokenburner/launchers"  # for new ones, if there is no better place
MODELS_PAGE = "https://huggingface.co/models?pipeline_tag=text-generation&library={}&sort=trending"
FALLBACK_FILE = CONFIG / "default-model.json"  # the launcher to go back to when another one is idle
MINUTES = 1, 24 * 60  # of idle time that can be chosen
STUCK = 300  # seconds in which an answer did not get on before the app says so
FAVORITES = ""  # the page of the launchers with a star; no engine can have this name
# $1 folder, $2 command, $3 Python, $4 engine_update.py, $5 engine
REBUILD = '''cd -- "$1" || exit 1
printf '%s\\n\\n' "$2"
if bash -c "$2"; then "$3" "$4" built "$5"; printf '\\nThe rebuild is done. You can start the engine again. Tokenburner then asks it a test question.\\n'
else
  printf '\\nThe rebuild FAILED. The new code is in place, but the program may be old or incomplete.\\n'
  read -rp "Put the version back that you had before the update? [Y/n] " answer || answer=n
  case "$answer" in
    [nN]*) printf 'Left as it is. Undo update on the page of the engine still puts it back.\\n';;
    *) if "$3" "$4" undo "$5"; then printf 'Done. The version from before the update is back.\\n'; fi;;
  esac
fi
read -rp "Press Enter to close."'''
BUSY_TUNING = "A model is being tuned. Wait for it, or stop the tuning first."
LOADING = "Loading in the terminal. Check there for startup details."

IMPORTS = set()
CATEGORIES = {}  # name -> {"logo": file name in LOGO_DIR or "", "match": [lowercase names], "repo": GitHub address or "", "build": command or "",
                 # "monitor": address of a web page or ""}
ASSIGNED = {}    # launcher -> category
DESCRIBED = {}   # launcher -> what refresh() last read from it
NAMES = {}       # launcher -> the user's own name for it
STARRED = set()  # launchers on the page Favorites
VARIANTS = {}    # launcher -> words that tell it from others on its page with the same model


def load_imports():
    try:
        items = json.loads(IMPORT_FILE.read_text())
    except FileNotFoundError:
        return set()
    if not isinstance(items, list) or not all(
            isinstance(p, str) and p.startswith("/") and p.endswith(".sh") and "\0" not in p
            for p in items):
        raise ValueError("Invalid imported launcher list")
    return set(items)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(data, out, indent=2)
            out.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_imports(paths):
    write_json(IMPORT_FILE, sorted(paths))
    IMPORTS.clear()
    IMPORTS.update(paths)


def load_categories():
    try:
        data = json.loads(CATEGORY_FILE.read_text())
    except FileNotFoundError:
        return {}, {}
    try:
        categories, assigned = data["categories"], data["assigned"]
        valid = all(isinstance(c["logo"], str) and Path(c["logo"]).name == c["logo"]
                    and all(isinstance(m, str) and m for m in c["match"])
                    and isinstance(c.get("repo", ""), str) and isinstance(c.get("build", ""), str)
                    and isinstance(c.get("monitor", ""), str)
                    for c in categories.values()) and all(
                        isinstance(v, str) for v in assigned.values())
    except (AttributeError, KeyError, TypeError):
        valid = False
    if not valid:
        raise ValueError(f"Invalid engine category file: {CATEGORY_FILE}")
    return categories, assigned


def edit_categories(change):
    """Apply change(categories, assigned) to the saved copy, then to memory."""
    categories, assigned = load_categories()
    change(categories, assigned)
    write_json(CATEGORY_FILE, {"categories": categories, "assigned": assigned})
    for live, saved in ((CATEGORIES, categories), (ASSIGNED, assigned)):
        live.clear()
        live.update(saved)


def engine_names():
    return sorted(CATEGORIES, key=str.lower)


def watched_source(name, match, repo):
    """Where to look for new commits of an added engine, or None without an address."""
    folder = next((word for word in match if word.startswith("/")), None)
    return engine_update.watched(name, folder, repo) if repo else None


def update_sources():
    """The repositories to look at: those of the engines with an address."""
    added = (watched_source(name, item["match"], item.get("repo", "")) for name, item in CATEGORIES.copy().items())
    return tuple(filter(None, added))


def detected_family(path):
    """Category the script's own commands point to, or Other."""
    terms = {name: item["match"] for name, item in CATEGORIES.items()}
    folder = program_folder(path, MODELS)  # the surest sign: the program itself
    return folder and match_path(str(folder), terms) or detect_engine(path, terms, {}, MODELS) or OTHER


def save_logo(source):
    """Copy a picture into the app, so moving the original does no harm."""
    source = Path(source)
    svg = source.suffix.lower() == ".svg"
    # Decoding also proves that the file is a picture GTK can show.
    picture = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(source), 256, 256, True)
    LOGO_DIR.mkdir(parents=True, exist_ok=True)
    target = LOGO_DIR / f"logo-{time.time_ns()}{'.svg' if svg else '.png'}"
    if svg:
        shutil.copyfile(source, target)
    else:
        picture.savev(str(target), "png", [], [])
    return target.name


def save_engine(old, name, words, logo_source, launcher=None, repo="", monitor=""):
    """Add a category, or change old. logo_source None keeps the logo, "" clears it."""
    engine_update.github(repo)  # refuses anything but a GitHub address
    monitor = engine_page.address(monitor)
    name = " ".join(name.split())
    if not name:
        raise ValueError("Enter a name.")
    taken = {n.lower() for n in (*engine_names(), OTHER) if n != old}
    if name.lower() in taken:
        raise ValueError(f"{name} already exists.")
    match = {w.strip() for w in words.split(",") if w.strip()}
    match = sorted({os.path.abspath(os.path.expanduser(w)) if w.startswith(("/", "~")) else w.lower() for w in match})
    if not match:
        match = sorted({name.lower().replace(" ", mark) for mark in ("-", "_", "")})
    for word in match:
        if word.startswith("/"):
            if not Path(word).is_dir():
                raise ValueError(f"Folder not found: {word}")
            owner = next((n for n, item in CATEGORIES.items() if n != old and any(
                w.startswith("/") and os.path.realpath(w) == os.path.realpath(word) for w in item["match"])), None)
            if owner:
                raise ValueError(f"This folder already belongs to the engine {owner}.")
            if Path(word) in (Path("/"), Path.home(), MODELS):
                raise ValueError(f"{word} holds more than one engine. Choose the engine's own folder.")
        elif re.search(r"[\s/]", word):
            raise ValueError("Choose a folder, or enter single program names without spaces or slashes.")
    previous = CATEGORIES[old]["logo"] if old else ""
    logo = previous if logo_source is None else save_logo(logo_source) if logo_source else ""

    def change(categories, assigned):
        if old:
            categories.pop(old, None)
            for path, category in assigned.items():
                if category == old:
                    assigned[path] = name
        categories[name] = {"logo": logo, "match": match, "repo": repo.strip(), "monitor": monitor,
                            "build": CATEGORIES[old].get("build", "") if old else ""}
        if launcher:
            assigned[launcher] = name
    try:
        edit_categories(change)
    except (OSError, ValueError):
        if logo and logo != previous:
            (LOGO_DIR / logo).unlink(missing_ok=True)
        raise
    if previous and previous != logo:
        (LOGO_DIR / previous).unlink(missing_ok=True)
    return name


def family(key):
    return ASSIGNED.get(key) or detected_family(key)


def script_text(key):
    try:
        path = Path(key)
        return path.read_text() if path.is_file() and path.stat().st_size <= 1024 * 1024 else ""
    except (OSError, UnicodeError):
        return ""


def launcher_scripts(key):
    """The paths of a launcher and the scripts it hands over to."""
    try:
        return tuple(dict.fromkeys(str(script) for script, _, _ in scripts_of(key, MODELS))) if script_text(key) else ()
    except (OSError, UnicodeError):
        return (key,)


def code_of(key):
    """The text of a launcher and the scripts it hands over to, without comments."""
    return re.sub(r"(^|\s)#.*", "", "\n".join(map(script_text, launcher_scripts(key))), flags=re.M)


def engine_folder(key):
    """The engine folder a launcher names itself, read from common ways to write one. The script is not run."""
    path, text = Path(key), script_text(key)
    base = path.parent
    if re.search(r'^SCRIPT_DIR=.*dirname.*/\.\.', text, re.M):
        base = base.parent
    match = re.search(
        r'^(?:export\s+)?(?:(?:\w+_)?REPO|ENGINE_DIR)=["\']?'
        r'(?:\$\{\w+:-)?((?:\$\{SCRIPT_DIR\}|[^}"\'\n#])+)', text, re.M)
    if match:
        folder = re.sub(r'\$(?:SCRIPT_DIR\b|\{SCRIPT_DIR\})', lambda _: str(base), match[1])
        if "$" not in folder:
            return Path(os.path.abspath(path.parent / os.path.expanduser(folder.strip())))
    match = re.search(r'^\s*(?:exec\s+)?["\']?(/[^\n"\']+?)/(?:build/bin/llama-server|'
                      r'target/release/pyroclast|build[^/\s]*/strata|strata|llama-server|pyroclast)'
                      r'(?=["\'\s]|$)', text, re.M)
    return Path(match[1]) if match else program_folder(key, MODELS)


def is_pyroclast(key):
    """Pyroclast finds drafters by itself and tells how many chats it answers."""
    folder = engine_folder(key)
    return bool(folder and (folder / "target/release/pyroclast").is_file())


def takes_slots(key):
    """Whether the script passes the chosen number of slots on to the engine."""
    code = code_of(key)
    return any(re.search(r"\$\{?" + name + r"\b", code) for name in SLOT_SETTINGS)


def slots_text(n):
    return f"{n} slot{'s' if n > 1 else ''}"


def load_slots():
    """Slots by launcher. A damaged file only loses the choices."""
    try:
        saved = json.loads(SLOTS_FILE.read_text())
        return {key: n for key, n in saved.items() if type(n) is int and 1 <= n <= 9999}
    except (OSError, ValueError, AttributeError):
        return {}


def load_contexts(file=None):
    """Context lengths by launcher. A damaged file only loses the choices."""
    try:
        return {key: n for key, n in json.loads((file or CONTEXT_FILE).read_text()).items() if type(n) is int and CONTEXTS[0] <= n <= CONTEXTS[1]}
    except (OSError, ValueError, AttributeError):
        return {}


def context_length(text):
    """Tokens from what a user writes: 32768, 32,768 or 32k. 0 for an empty text, which leaves it to the script."""
    text = re.sub(r"[\s,._']", "", text).lower()
    if not text:
        return 0
    found = re.fullmatch(r"(\d{1,8})(k?)", text)
    n = int(found[1]) * (1024 if found[2] else 1) if found else 0
    if not CONTEXTS[0] <= n <= CONTEXTS[1]:
        raise ValueError(f"Write a number of tokens from {CONTEXTS[0]} to {CONTEXTS[1]:,}, such as 32768 or 32k.")
    return n


def engine_kind(key):
    """"pyroclast", "llama", "vllm", or "" for an engine whose settings the app does not know."""
    if is_pyroclast(key):
        return "pyroclast"
    try:
        names = {Path(word).name for words in words_of(key, MODELS) for word in words[:4]}
    except (OSError, UnicodeError):
        return ""
    return "llama" if "llama-server" in names else "vllm" if "vllm" in names else ""


def context_setting(key):
    """(variable that hands a context length to the script or "", [lengths the script chooses itself])"""
    code = code_of(key)
    name = next((m[1] for m in re.finditer(r"\$\{?(\w*(?:CTX|CONTEXT|MAX_MODEL_LEN)\w*):?[-+]", code)
                 if not re.search(rf"^\s*(?:export\s+)?{m[1]}=(?![\"']?\$\{{{m[1]}\b)", code, re.M)), "")
    if name:
        return name, sorted({int(n) for n in re.findall(rf"\$\{{{name}:?-(\d{{3,8}})\}}", code)})
    try:
        for words in words_of(key, MODELS):
            for index, word in enumerate(words):
                flag, equals, value = word.partition("=")
                value = value if equals else words[index + 1] if index + 1 < len(words) else ""
                if flag in engine_process.CONTEXT and re.fullmatch(r"\d{3,8}", value):
                    return "", [int(value)]
    except (OSError, UnicodeError):
        pass
    fixed = any(re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", code) for flag in engine_process.CONTEXT)
    return "LLAMA_ARG_CTX_SIZE" if engine_kind(key) == "llama" and not fixed else "", []


def fingerprint(key):
    """Changes when the script, the engine's program or the model does: then what tuning found may no longer hold."""
    files = [*launcher_scripts(key), *sorted(set(built_programs(key, MODELS))), *(str(p) for group in loaded_files(key).values() for p in group)]
    return hashlib.sha1(repr([(file, stamp(file)) for file in files]).encode()).hexdigest()


def load_names():
    """The user's names by launcher. A damaged file only loses the names."""
    try:
        saved = json.loads(NAMES_FILE.read_text())
        return {key: name for key, name in saved.items() if isinstance(name, str) and name and tidy_name(name) == name}
    except (OSError, ValueError, AttributeError):
        return {}


def load_favorites():
    """The launchers with a star. A damaged file only loses the stars."""
    try:
        saved = json.loads(FAVORITES_FILE.read_text())
        return {key for key in saved if isinstance(key, str)} if isinstance(saved, list) else set()
    except (OSError, ValueError):
        return set()


def save_favorite(key, on):
    """Give a launcher a star, or take it away."""
    keys = load_favorites() - {key} | ({key} if on else set())
    write_json(FAVORITES_FILE, sorted(keys))
    STARRED.clear()
    STARRED.update(keys)


def favorites():
    """The launchers of the page Favorites, by engine and name."""
    return sorted(STARRED & IMPORTS, key=lambda key: (group_order(family(key)), profile(key)))


def tidy_name(text):
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:LONGEST_NAME].strip()


def save_name(key, text):
    """Remember the user's name for a launcher. An empty one, or the app's own, brings the app's own back."""
    name = tidy_name(text)
    names = {**load_names(), key: name}
    if not name or name == guessed_profile(key)[0]:
        del names[key]
    write_json(NAMES_FILE, names)
    NAMES.clear()
    NAMES.update(names)
    name_variants()


def guessed_profile(key):
    """The (title, details) the app finds itself."""
    title, details = DESCRIBED.get(key) or imported_model(key) or (Path(key).stem, "")
    return title + (f" · {VARIANTS[key]}" if VARIANTS.get(key) else ""), details or str(Path(key).parent)


def profile(key):
    if isinstance(key, engine_review.Endpoint):
        return "Manual engine", str(key)
    title, details = guessed_profile(key)
    return (NAMES[key], f"{title}  ·  {details}") if key in NAMES else (title, details)


def name_variants():
    """Give launchers that would look the same in the list a few words that tell them apart."""
    VARIANTS.clear()
    alike = {}
    for key in IMPORTS - NAMES.keys():
        alike.setdefault((family(key), *guessed_profile(key)), []).append(key)
    for (engine, *texts), keys in alike.items():
        if len(keys) > 1:
            VARIANTS.update(tell_apart({key: engine_folder(key) for key in keys}, " ".join((engine, *texts))))


def imported_model(key):
    """(title, details) read from a launcher, or None."""
    return describe_model(key, MODELS, (), is_pyroclast(key))


def loaded_files(key):
    """{"Model" | "Draft" | "Vision": files} that a launcher loads."""
    return launcher_files(key, MODELS, {}, is_pyroclast(key)) or {}


def same_model(key):
    """The other launchers in the list that load the same model files."""
    files = {os.path.realpath(p) for p in loaded_files(key).get("Model", ())}
    return [other for other in sorted(IMPORTS) if other != key and files
            and files & {os.path.realpath(p) for p in loaded_files(other).get("Model", ())}]


def already_imported(path):
    """The launcher in the list that is this file, also through a link, or None."""
    return next((key for key in IMPORTS if os.path.realpath(key) == os.path.realpath(path)), None)


def import_target(path, page):
    """The engine a script imported on an engine's page belongs to: the one it starts, or else that page's."""
    found = detected_family(path)
    return found if found != OTHER else page


def import_text(path, page):
    """What is known about a script before it is imported on an engine's page, and what in the list resembles it."""
    found = detected_family(path)
    lines = [f"Engine: {page}" if found == page else
             f"Engine: the script does not show which one it starts, so it is added to {page}" if found == OTHER else
             f"Engine: this script starts {found}, not {page}, so it is added to {found}"]
    model = imported_model(path)
    lines.append("Model: " + ("  ·  ".join(p for p in model if p) if model else "none found, so the list shows the script's name"))
    port = engine_process.launcher_port(path, MODELS)
    lines.append(f"Port: {port or 'none found, so it is shown once the engine runs'}")
    slots = launcher_slots(path, MODELS)
    lines.append(f"Slots: {slots or 'none found, so the engine decides'}" + (
        ". You can change them with a slider." if takes_slots(path) else ", fixed in the script." if slots else ""))

    def names(keys):
        return ", ".join(f"{profile(key)[0]} ({Path(key).name})" for key in keys)
    copies = [key for key in sorted(IMPORTS) if script_text(path) and script_text(key) == script_text(path)]
    if copies:
        lines.append(f"\nThe list already has a launcher with the same content: {names(copies)}")
    elif shared := same_model(path):
        lines.append(f"\nThe same model is already used by: {names(shared)}")
    return "\n".join(lines)


KITS = {"hip": "your AMD graphics card, with ROCm", "cuda": "your NVIDIA graphics card, with CUDA",  # what a build will use, for beginners
        "vulkan": "your graphics card, with Vulkan", "cpu": "your processor, which is slower than a graphics card"}


def new_engine_place():
    """The folder to propose for a new engine: beside the others, if most of them share one."""
    folders = [str(Path(word).parent) for item in CATEGORIES.values() for word in item["match"] if word.startswith("/")]
    most = max(folders, key=folders.count, default="")
    return Path(most) if most and folders.count(most) * 2 >= len(folders) and os.access(most, os.W_OK) else Path.home()


def new_launcher_place():
    """The folder for a launcher that the app writes: where most of the others are, or its own."""
    folders = [str(Path(key).parent) for key in sorted(IMPORTS)]
    most = max(folders, key=folders.count, default="")
    return Path(most) if most and folders.count(most) * 2 >= len(folders) and os.access(most, os.W_OK) else LAUNCHERS


def free_port(first):
    """The first port from this one on that no program and no launcher uses."""
    used = {engine_process.launcher_port(key, MODELS) for key in IMPORTS} | {port for ports in engine_process.listeners().values() for port in ports}
    return next(port for port in range(first, 65536) if port not in used and not engine_process.answers(port))


def engine_versions(folders):
    """{folder: (short commit, "+" with local edits, title, age)} of the folders that are git clones."""
    found = {}
    for folder in folders:
        try:
            if not (folder / ".git").exists():
                continue
            def git(*args):
                return subprocess.run(["git", "--no-optional-locks", "-C", str(folder), *args], capture_output=True,
                                      text=True, errors="replace", timeout=20, check=True).stdout.strip()
            short, title, age = git("log", "-1", "--format=%h%x01%s%x01%cr").split("\x01")
            found[folder] = short, "+" if git("status", "--porcelain", "-uno") else "", title, age
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    return found


def category_folders(name, keys):
    """[(label, folder)] of the engines behind one page."""
    chosen = [Path(word) for word in CATEGORIES.get(name, {}).get("match", ()) if word.startswith("/")]
    return [(folder.name, folder) for folder in dict.fromkeys([*chosen, *map(engine_folder, keys)]) if folder]


def remove_entries(keys, category=None):
    """Take launchers, and an engine, off the app's lists. Changes nothing else on disk."""
    save_imports(load_imports() - set(keys))

    def change(categories, assigned):
        categories.pop(category, None)
        for path in [p for p, name in assigned.items() if p in keys or name == category]:
            del assigned[path]
    edit_categories(change)


def removal_text(keys, category=None):
    """What removing launchers, or an engine with its launchers, takes away, what stays, and how to undo it."""
    names = sorted(Path(key).name for key in keys)
    if not category:
        return (f"Removed from the list: {', '.join(names)}\n\nKept on disk: the launcher script, the engine and the model.\n\n"
                f"To undo this, import the script again on the page of {family(keys[0])}.")
    listed = "\n".join(f"•  {name}" for name in names[:10]) + (f"\n•  and {len(names) - 10} more" if len(names) > 10 else "")
    own = f"its {len(names)} launchers" if len(names) > 1 else "its launcher"
    lines = ["Removed from the list: " + (f"the engine and {own}\n{listed}" if names else "the engine. It has no launchers.")]
    item = CATEGORIES.get(category, {})
    lost = [what for field, what in (("logo", "logo"), ("repo", "GitHub address"), ("monitor", "monitor page"), ("build", "build command"))
            if item.get(field)]
    if lost:
        lines.append("Forgotten: its " + (", ".join(lost[:-1]) + " and " if lost[1:] else "") + lost[-1])
    lines.append("Kept on disk: the engine's folder, launcher scripts and models.")
    lines.append("To undo this, " + ("add the engine again" + (" and import its launchers on its page." if names else ".") if category != OTHER else
                                     "import the scripts again on an engine's page."))
    return "\n\n".join(lines)


def chats_text(load):
    if not load:
        return ""
    return ((f"{slots_text(load.slots)} · " if load.slots else "") + f"{load.busy} busy"
            + (f" · {load.waiting} waiting" if load.waiting else ""))


def load_fallback():
    """(launcher to go back to or "", minutes without a chat before that). A damaged file only turns it off."""
    try:
        saved = json.loads(FALLBACK_FILE.read_text())
        key, minutes = saved["launcher"], saved["minutes"]
        if isinstance(key, str) and type(minutes) is int and MINUTES[0] <= minutes <= MINUTES[1]:
            return key, minutes
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "", 30


def save_fallback(key, minutes):
    write_json(FALLBACK_FILE, {"launcher": key, "minutes": minutes})


def by_favorite(keys):
    """Launchers for a list to choose from: the favorites first."""
    return sorted(keys, key=lambda key: (key not in STARRED, group_order(family(key)), profile(key)))


def model_picker(keys, name):
    picker = Gtk.DropDown.new_from_strings([("★  " if key in STARRED else "") + "  ·  ".join((family(key), *profile(key))) for key in keys])
    picker.update_property([Gtk.AccessibleProperty.LABEL], [name])
    return picker


def gpu_layout(key):
    """GPU count and distribution mode a launcher asks for."""
    return launcher_layout(key, MODELS)


CARDS_PER_ROW = 4  # in the memory meters
GPU_MAKERS = {"nvidia": ("0x10de", r"(?<!ggml_)cuda|nvidia"), "amd": ("0x1002", r"\brocm|\bhip_|\brocr_|\bhsa_")}  # PCI number, words in scripts (llama.cpp's ROCm build reads GGML_CUDA_ settings too)


def gpu_makers(drm=Path("/sys/class/drm")):
    """Which of the supported makers' cards this computer has."""
    numbers = set()
    for file in drm.glob("renderD*/device/vendor"):
        try:
            numbers.add(file.read_text().strip())
        except OSError:
            continue
    return [name for name, (number, _) in GPU_MAKERS.items()
            if number in numbers or name == "nvidia" and shutil.which(NvidiaGpus.COMMAND[0])]


def gpu_maker(key, makers):
    """Whose cards a launcher uses, by the CUDA or ROCm in its script. Vulkan runs on both, so then the computer's
    own card decides, as it does for a script that names nothing or several. "" if nothing tells."""
    code = code_of(key)
    named = [name for name, (_, words) in GPU_MAKERS.items() if re.search(words, code, re.I)]
    if len(named) == 1:
        return named[0]
    return next((name for name in makers if name in named), (makers or named or [""])[0])


def gpu_icons(key):
    count, mode = gpu_layout(key)
    layout = box(True, 1)
    layout.set_valign(Gtk.Align.CENTER)
    layout.set_size_request(110, -1)
    cards = box(gap=4)
    cards.set_halign(Gtk.Align.CENTER)
    layout.append(cards)
    description = f"{count} GPU" + ("s" if count != 1 else "")
    if not count:
        description = "GPU settings could not be inferred from the launcher"
    if mode:
        description += " · " + mode
    layout.set_tooltip_text("Configured: " + description)
    layout.update_property([Gtk.AccessibleProperty.LABEL], [description])
    maker = gpu_maker(key, gpu_makers())
    if count and not maker:
        cards.append(label(f"{count} GPU" + ("s" if count != 1 else ""), "subtle"))
        return layout
    for index in range(count if count <= 4 else 1):
        if index and mode in ("Tensor Parallel", "Layer Split"):
            cards.append(label("||" if mode == "Tensor Parallel" else "+", "accent strong"))
        card = Gtk.Image.new_from_file(str(APP_DIR / f"icons/{maker}-gpu.svg"))
        card.set_pixel_size(34)
        cards.append(card)
    if count > 4:
        cards.append(label(f"× {count}", "strong"))
    return layout


def describe(key):
    count, mode = gpu_layout(key)
    hardware = "1 GPU" if count == 1 else f"{count} GPUs · {mode}"
    return "  ·  ".join((family(key), *profile(key), hardware if count else "GPU mode unknown"))


def monitor_page(key, port):
    """The web page the user named for watching this launcher's engine, or ""."""
    return CATEGORIES.get(family(key), {}).get("monitor", "").replace(engine_page.PORT, str(port))


def dashboard(key):
    """The dashboard program that comes with a launcher's engine, or its terminal view, or None. Known for Pyroclast."""
    if not is_pyroclast(key):
        return None
    tools = engine_folder(key) / "tools"
    return next((script for script in (tools / "dashboard.py", tools / "monitor.py") if script.is_file()), None)


def launcher_tooltip(key):
    port = engine_process.launcher_port(key, MODELS)
    return (f"Launcher: {key}\nEngine folder: {engine_folder(key) or 'Not detected'}\n"
            f"Port: {port or 'known once it runs'}")


def stamp(path):
    """Changes when a file does."""
    try:
        found = os.stat(path)
        return found.st_mtime_ns, found.st_size
    except OSError:
        return None


def available(key):
    return Path(key).is_file() and os.access(key, os.R_OK)


CSS = b"""
window, .panel {background:#080c0d; color:#edf0f1;}
headerbar {background:#202122; color:#edf0f1; border-bottom:1px solid #292e30;}
.side {background:#0d1112; padding:24px 14px; border-right:1px solid #262c2e;}
.eyebrow, .metric {font-family:monospace;}
.eyebrow {font-size:12px; font-weight:bold; letter-spacing:1px; color:#acb5b9; margin:0 8px 6px;}
.heading {font-size:26px; font-weight:800; letter-spacing:-0.6px;}
.strong {font-weight:bold; font-size:15px;}
.choice-title {font-size:18px; font-weight:700; letter-spacing:-0.2px;}
.subtle {color:#a3aeb3; font-size:13px;}
.accent {color:#ff995e;}
.good {color:#5fd38a;}
.panel button {background:#202628; box-shadow:none; text-shadow:none; border:1px solid #343b3d;
  border-radius:5px; padding:6px 13px; color:#edf0f1; font-weight:bold;}
.panel button:hover {background:#30383b;}
.panel button:focus-visible {outline:2px solid #ff9758; outline-offset:1px;}
.panel button:disabled {opacity:0.52;}
.panel button.nav {background:transparent; color:#c2cbcf; border:none; padding:10px; font-size:15px;}
.panel button.nav:hover {background:#181e20;}
.panel button.chosen {background:#202527; color:white; box-shadow:inset 3px 0 #ff8643;}
.panel button.go {background:#ff8a47; color:#17100b; border:none; min-width:68px;}
.panel button.go:hover {background:#ffa66f;}
.panel button.quiet {background:transparent; border:none; color:#aab2b5; padding:6px; font-size:13px;}
.panel button.quiet:hover {background:#321c19; color:#ff9483;}
.panel menubutton.folders button {background:transparent; border:none; color:#aab2b5; padding:4px;}
.panel menubutton.folders button:hover {background:#30383b;}
.panel button.icon {padding:4px;}
.panel button.icon:hover {background:#30383b;}
.panel button.rename {padding:2px; min-height:0; min-width:0; color:#6d787d;}
.panel button.rename:hover {color:#edf0f1;}
.panel entry.name {min-height:26px; padding:0 8px; font-weight:bold;}
popover.panel {background:transparent;}
popover.panel > contents, popover.panel > arrow {background:#12191b; border:1px solid #343b3d; color:#edf0f1;}
.panel button.choice {padding:14px; font-weight:normal;}
.panel button.default {border:1px solid #2a3134; border-left:3px solid #2a3134; border-radius:4px; padding:7px 10px;}
.panel button.default.live {border-left-color:#ff8745;}
.panel button.default.live image, .panel button.default.live .commit {color:#ff995e;}
.panel button.small {padding:1px 6px; min-height:0; font-size:12px; color:#ff995e;}
.panel button.star {padding:4px; margin:0 -6px; min-height:0; min-width:0; color:#7f8a8f;}
.panel button.star:hover {background:#30383b; color:#edf0f1;}
.panel button.starred, .panel button.starred:hover {color:#ff995e;}
.panel button.release {color:#ff995e; border-color:#74452b;}
.commit {font-family:monospace; font-size:10.5px; font-weight:normal; color:#7f8a8f;}
.panel scale.slots {padding:4px 6px;}
.panel scale.slots trough {background:#303738; border:none; min-height:5px; border-radius:3px;}
.panel scale.slots highlight {background:#ff8745; border:none; margin:0; min-width:5px; min-height:5px; border-radius:3px;}
.panel scale.slots slider {background:#edf0f1; border:none; box-shadow:none; min-width:13px; min-height:13px; margin:-4px; border-radius:7px;}
.surface {background:#0d1213; border:1px solid #252c2e; border-radius:7px;}
.welcome-card {padding:18px;}
.panel radio:checked {background:#ff8745; border-color:#ff8745; color:#17100b;}
.suggestion {background:#1a120d; border:1px solid #a35a31; border-radius:7px; padding:14px;}
.suggestion .command {font-family:monospace; font-size:13px; background:#080c0d; border-radius:4px; padding:10px;}
.live {background:#101415; border-left:3px solid #ff8745;}
.panel textview, .panel textview text {background:#0d1213; color:#edf0f1;}
.panel separator {background:#262c2e; min-height:1px;}
.panel progressbar trough {background:#303738; border:none; min-height:5px;}
.panel progressbar progress {background:#ff8745; border:none; min-height:5px; min-width:5px;}
.panel .memory {padding:12px 14px;}
.panel .memory progressbar trough, .panel .memory progressbar progress {min-height:8px; border-radius:4px;}
.panel .memory progressbar trough {min-width:100px;}
.panel .memory .metric {font-size:11px;}
.panel .memory .percent {color:#ff995e; font-weight:bold;}
"""


def amd_gpus(drm=Path("/sys/class/drm")):
    """[(name, reader)] of the cards the amdgpu driver tells about, without a small built-in one."""
    found = []
    for node in sorted(drm.glob("renderD*"), key=lambda p: int(p.name.removeprefix("renderD"))):
        device = node / "device"
        try:
            total = int((device / "mem_info_vram_total").read_text())
        except (OSError, ValueError):
            continue
        if total > 0:
            found.append((total, device))
    largest = max((total for total, _ in found), default=0)
    return [(f"PCI {device.resolve().name}", lambda device=device: memory_usage(device))
            for total, device in found if total >= largest / 4]


class NvidiaGpus:
    """nvidia-smi is slow, so a thread asks it and the meters show the last answer."""
    COMMAND = ("nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits")

    def __init__(self):
        self.last = self.ask() if shutil.which(self.COMMAND[0]) else []
        if self.last:
            threading.Thread(target=self.watch, daemon=True).start()

    def ask(self):
        """[(name, (used, total) or None)] in bytes."""
        try:
            text = subprocess.run(self.COMMAND, capture_output=True, text=True, timeout=10, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        cards = []
        for line in text.splitlines():
            name, *memory = (part.strip() for part in line.rsplit(",", 2))
            known = len(memory) == 2 and all(part.isdecimal() for part in memory) and int(memory[1])
            cards.append((name, (int(memory[0]) * 2**20, int(memory[1]) * 2**20) if known else None))
        return cards

    def watch(self):
        while True:
            time.sleep(2)
            self.last = self.ask() or [(name, None) for name, _ in self.last]

    def readers(self):
        return [(name, lambda i=i: self.last[i][1] if i < len(self.last) else None) for i, (name, _) in enumerate(self.last)]


def memory_usage(device=None, meminfo=Path("/proc/meminfo")):
    """Return used and total bytes, counting reclaimable RAM as available."""
    try:
        if device is None:
            fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
            total = int(fields["MemTotal"].split()[0]) * 1024
            used = total - int(fields["MemAvailable"].split()[0]) * 1024
        else:
            total = int((device / "mem_info_vram_total").read_text())
            used = int((device / "mem_info_vram_used").read_text())
        if total > 0 and 0 <= used <= total:
            return used, total
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return None


def group_order(name):
    return name == OTHER, name.lower()


def emblem(name, size):
    logo = LOGO_DIR / (CATEGORIES.get(name, {}).get("logo") or "missing")
    if logo.is_file():
        image = Gtk.Image.new_from_file(str(logo))
    else:
        image = Gtk.Image.new_from_icon_name("utilities-terminal-symbolic")
    image.set_pixel_size(size)
    return image


def star_image(size):
    """The picture of the page Favorites, in a space as large as an engine's logo."""
    image = Gtk.Image.new_from_icon_name("starred-symbolic")
    image.set_pixel_size(round(size * .7))
    image.set_size_request(size, size)
    return style(image, "accent")


def wordmark(height):
    """The app's logo with its name in it."""
    # A picture takes the size of its file, so the file is read at the size wanted.
    image = Gtk.Picture.new_for_paintable(Gdk.Texture.new_for_pixbuf(
        GdkPixbuf.Pixbuf.new_from_file_at_scale(str(APP_DIR / "icons/wordmark.svg"), -1, height, True)))
    image.set_alternative_text(APP_NAME)
    image.set_can_shrink(False)
    row = box()  # a picture given more width would also ask for more height
    row.set_margin_start(8)
    row.set_margin_bottom(14)
    row.append(image)
    return row


def style(widget, classes):
    for name in classes.split():
        widget.add_css_class(name)
    return widget


def box(vertical=False, gap=0, pad=0, classes=""):
    widget = Gtk.Box(orientation=Gtk.Orientation.VERTICAL if vertical else Gtk.Orientation.HORIZONTAL,
                     spacing=gap)
    widget.set_margin_top(pad)
    widget.set_margin_bottom(pad)
    widget.set_margin_start(pad)
    widget.set_margin_end(pad)
    return style(widget, classes)


def label(text, classes="", expand=False):
    return style(Gtk.Label(label=text, xalign=0, hexpand=expand), classes)


def button(text, callback, classes=""):
    widget = Gtk.Button(label=text, valign=Gtk.Align.CENTER)
    widget.connect("clicked", lambda _: callback())
    return style(widget, classes)


def clear(widget):
    while child := widget.get_first_child():
        widget.remove(child)


class EngineApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID)
        self.busy = False
        self.pending = ("", 0)  # launcher that was just started, until when it is waited for
        self.running = {}  # launcher -> engine_process.Running
        self.served = set()  # launchers seen with an open port since they were started
        self.manual = None  # Endpoint for AI assistance, when no launcher is imported
        self.manual_draft, self.manual_error, self.manual_checking = "", "", False
        self.discovery = None  # local engine evidence offered for a confirmed first setup
        self.manual_models = ()
        self.manual_slots = 0  # live slots reported by the manually connected endpoint
        self.selected = None
        self.state = None
        self.slots = load_slots()
        self.lengths, self.seen = load_contexts(), load_contexts(SEEN_FILE)
        self.tuned, self.tuned_stamp = engine_tune.load_tuned(TUNED_FILE), stamp(TUNED_FILE)
        self.tunings = {}  # launcher -> state of a tuning that is not over, or that the user has not seen the end of
        self.tuning = ""  # the launcher that is being tuned now
        self.fingerprints = {}  # launcher -> fingerprint(), as of the last reading
        self.editing = None  # the field in which a name is being written
        NAMES.update(load_names())
        STARRED.update(load_favorites())
        self.stars = {}  # launcher -> its star button on this page
        self.undoable = {}  # engine -> its last update, while that can be undone
        self.again = False  # start the app again once it has ended
        self.contexts = {}  # (launcher, PID) -> context length of a running engine; 0 if it does not tell
        self.watches = {}  # (launcher, PID) -> engine_load.Watch of a running engine with an open port
        self.fallback = load_fallback()
        self.builds = {}  # job file -> an engine from GitHub that is being built
        self.stay = set()  # (launcher, PID) that the user keeps although it is idle
        self.return_lines = {}  # launcher -> the line about going back to the default model
        self.read = 0, None, None, None  # when the launchers were read, their files, the stamps of these, what was found
        self.chats_labels = {}
        self.versions = {}  # engine folder -> engine_versions()
        self.updates = {}  # engine -> new commits
        self.pages = set()  # (PID, address) of the web pages that answered

    def do_activate(self):
        if self.get_active_window():
            self.get_active_window().present()
            return
        Gtk.Window.set_default_icon_name(APP_ID)
        Gtk.Settings.get_default().set_property("gtk-application-prefer-dark-theme", True)
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), provider, 700)
        self.window = Gtk.ApplicationWindow(application=self, title=APP_NAME,
                                            default_width=1040, default_height=780)
        self.window.connect("close-request", lambda *_: self.busy)
        self.panel = box(classes="panel")
        self.window.set_child(self.panel)
        side = box(True, 8, classes="side")
        side.set_size_request(236, -1)
        side.set_hexpand(False)
        self.panel.append(side)
        side.append(wordmark(58))
        self.top = box(True)  # the page Favorites, once there are any
        side.append(self.top)
        self.engines_title = label("LOCAL ENGINES", "eyebrow")
        side.append(self.engines_title)
        self.nav = box(True, 4)
        engines = Gtk.ScrolledWindow(vexpand=True, min_content_height=120)
        engines.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        engines.set_child(self.nav)
        side.append(engines)
        self.release = button("", self.show_release_notes, "release")
        self.release.set_visible(False)
        side.append(self.release)
        self.add_button = button("Add engine…", self.add_engine)
        side.append(self.add_button)
        self.default = button("", self.choose_fallback, "nav default")
        line = box(gap=10)
        sign = Gtk.Image.new_from_file(str(APP_DIR / "icons/idle-protection.svg"))
        sign.set_pixel_size(16)
        line.append(sign)
        names = box(True, 1)
        names.set_hexpand(True)
        self.default_name, self.default_state = label("Idle Protection…"), label("", "commit")
        for text in self.default_name, self.default_state:
            text.set_ellipsize(3)
            text.set_max_width_chars(12)  # it fills the sidebar, but does not widen it
            names.append(text)
        line.append(names)
        self.default.set_child(line)
        side.append(self.default)
        side.append(label("STORAGE", "eyebrow"))
        self.storage = Gtk.ProgressBar()
        side.append(self.storage)
        self.space = label("", "subtle metric", True)
        lines = box(True, 4)
        lines.append(self.space)
        lines.append(label(f"Version {app_release.VERSION}", "subtle metric"))
        side.append(lines)
        main = box(True, 17, 24)
        main.set_hexpand(True)
        self.panel.append(main)
        self.server = box(True, classes="surface")
        main.append(self.server)
        self.head = box(gap=8)
        main.append(self.head)
        self.news = box(True, 6)
        main.append(self.news)
        self.rows = box(True, classes="surface")
        self.rows.set_valign(Gtk.Align.START)
        self.scroll = Gtk.ScrolledWindow(vexpand=True, min_content_height=210)
        self.scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.scroll.set_child(self.rows)
        main.append(self.scroll)
        self.status = label("", "subtle")
        self.status.set_wrap(True)
        self.status.set_max_width_chars(70)
        main.append(self.status)
        footer = style(Gtk.Grid(column_spacing=24, row_spacing=12, column_homogeneous=True), "memory surface")
        footer.set_margin_top(14)
        footer.set_margin_bottom(14)
        main.append(footer)
        self.meters = []
        cards = [*amd_gpus(), *NvidiaGpus().readers()]
        for index, (card, read) in enumerate([("", memory_usage), *cards]):
            name = f"GPU {index - 1} VRAM" if index else "SYSTEM RAM"
            meter = box(True, 6)
            heading = box(gap=8)
            heading.append(label(name, "metric", True))
            percent = label("", "metric percent")
            heading.append(percent)
            meter.append(heading)
            bar = Gtk.ProgressBar()
            bar.update_property([Gtk.AccessibleProperty.LABEL], [name])
            meter.append(bar)
            value = label("", "subtle metric")
            meter.append(value)
            if card:
                meter.set_tooltip_text(card)
            row, column = divmod(max(0, index - 1), CARDS_PER_ROW)
            footer.attach(meter, column + 1 if index else 0, row, 1, 1)  # the cards beside the RAM, in rows
            self.meters.append((read, bar, percent, value))
        self.refresh_memory()
        GLib.timeout_add_seconds(1, self.refresh_memory)
        try:
            IMPORTS.update(load_imports())
        except (OSError, ValueError) as exc:
            self.ask("Cannot read imported launchers", str(exc), "Close", None)
        try:
            categories, assigned = load_categories()
            CATEGORIES.update(categories)
            ASSIGNED.update(assigned)
        except (OSError, ValueError) as exc:
            self.ask("Cannot read engine categories", str(exc), "Close", None)
        self.refresh(force=True)
        GLib.timeout_add_seconds(POLL_SECONDS, self.refresh)
        threading.Thread(target=self.watch_updates, daemon=True).start()
        if not os.environ.get("TOKENBURNER_NO_RELEASE_CHECK"):
            threading.Thread(target=self.watch_release, daemon=True).start()
        # This fork does not look for releases: installing one would replace the fork's own changes.
        threading.Thread(target=self.watch_chats, daemon=True).start()
        threading.Thread(target=self.watch_pages, daemon=True).start()
        self.window.present()
        if OWN_DRAWING:  # GTK has read it; engines and dashboards started from here choose for themselves
            os.environ.pop("GSK_RENDERER", None)

    def watch_pages(self):
        """Look for the web pages of running engines: often at first, then once a minute, and no more once one is there."""
        asked = {}  # (PID, address) -> when first and when last
        while True:
            wanted = {}
            for key, item in self.running.copy().items():
                if item.port:
                    wanted[item.pid, engine_page.main_page(item.port)] = True
                    if address := monitor_page(key, item.port):
                        wanted[item.pid, address] = False
            asked = {page: times for page, times in asked.items() if page in wanted}
            for page, website in wanted.items():
                now = time.monotonic()
                first, last = asked.get(page, (now, 0))
                if page in self.pages or page in asked and now - last < (5 if now - first < 120 else 60):
                    continue
                asked[page] = first, now
                if engine_page.answers(page[1], website):
                    GLib.idle_add(self.show_page, page)
            time.sleep(1)

    def show_page(self, page):
        self.pages.add(page)
        if not self.busy:
            self.refresh(force=True)
        return False

    def watch_chats(self):
        """Ask the running engines how many chats they answer."""
        while True:
            for key, item in self.running.copy().items():
                if not item.port:
                    continue
                watch = self.watches.get((key, item.pid))
                if not watch or watch.port != item.port:
                    watch = self.watches[key, item.pid] = engine_load.Watch(item.port)
                watch.look()
                if (key, item.pid) not in self.contexts and (watch.page or watch.tries > 3):  # it is ready to answer
                    self.contexts[key, item.pid] = engine_process.context((item.pid, *item.pids)) or engine_load.context(item.port)
                    self.remember_length(key, self.contexts[key, item.pid])
            for known in [known for known in self.contexts if known[1] not in {item.pid for item in self.running.values()}]:
                self.contexts.pop(known, None)
            for known in [known for known in self.watches if known[1] not in {item.pid for item in self.running.values()}]:
                self.watches.pop(known, None)
            GLib.idle_add(self.show_chats)
            time.sleep(2)

    def chats_now(self, key, item):
        watch = self.watches.get((key, item.pid))
        return chats_text(watch.load) if watch and item.port else ""

    def details(self, key, item):
        """The third line of the card of a running engine: facts that stay the same while it runs."""
        length = self.contexts.get((key, item.pid)) or engine_process.context((item.pid, *item.pids))
        facts = [f"Context {length:,} tokens" if length else "", f"PID {item.pid}"]
        return "   ·   ".join(fact for fact in facts if fact)

    def show_chats(self):
        for key, item in self.running.items():
            if key in self.chats_labels:
                for field, text in ((self.chats_labels[key], self.chats_now(key, item)), (self.detail_lines[key], self.details(key, item)),
                                    (self.return_lines[key], self.return_text(key, item))):
                    if field.get_text() != text:
                        field.set_text(text)
                        field.set_visible(bool(text))
        self.show_fallback()
        self.return_to_default()
        return False

    def default_waits(self):
        """Whether another model runs in the place of the default model."""
        key = self.fallback[0]
        return bool(not self.tuning and key in IMPORTS and self.running and key not in self.running and available(key))

    def return_text(self, key, item):
        """What the card of a running engine says about a chat that hangs, or about going back to the default model."""
        watch = self.watches.get((key, item.pid))
        if not watch:
            return ""
        if self.tuning:
            return ""
        if (stuck := watch.stuck()) >= STUCK:
            return f"⚠ An answer has not moved on for {stuck / 60:.0f} minutes. The engine may hang."
        if not self.default_waits():
            return ""
        name, minutes = profile(self.fallback[0])[0], self.fallback[1]
        if (key, item.pid) in self.stay:
            return f"Stays on. No return to {name}."
        if not watch.page:
            return f"No return to {name}: this engine does not tell when it is idle." if watch.tries > 3 else ""
        left = minutes * 60 - watch.idle()
        return f"Returns to {name} " + (f"in {max(1, round(left / 60))} min" if watch.idle() else f"after {minutes} min without a chat")

    def idle_enough(self, known):
        """Whether these running engines all tell that nobody has used them for the chosen time."""
        watches = [self.watches.get(entry) for entry in known]
        return all(watch and entry not in self.stay and watch.idle() >= self.fallback[1] * 60 for entry, watch in zip(known, watches))

    def return_to_default(self):
        """Stop what is idle and start the default model again. Never while the user is in the middle of something."""
        if self.busy or self.pending[0] or self.editing or self.tuning or not self.default_waits() \
                or any(isinstance(w, Gtk.Dialog) and w.get_visible() for w in Gtk.Window.list_toplevels()):
            return
        target, known = self.fallback[0], [(key, item.pid) for key, item in self.running.items()]
        if not self.idle_enough(known):
            return

        def job():
            for entry in known:  # once more, right before
                watch = self.watches.get(entry)
                if not watch or not watch.look():
                    return False
            if not self.idle_enough(known):
                return False
            for key, _ in known:
                if left := engine_process.stop(key):
                    raise RuntimeError(f"{profile(key)[0]} did not stop completely (PID {', '.join(map(str, left))}). Check its terminal.")
            time.sleep(UNLOAD_SECONDS)
            return True

        def done(stopped):
            if stopped:
                self.launch(target)
        self.work(f"Nobody used the model for {self.fallback[1]} minutes. Returning to {profile(target)[0]}…", job, done)

    def keep_running(self, key, item):
        """Leave an idle model on until it is stopped, or take that back."""
        self.stay ^= {(key, item.pid)}
        self.refresh(force=True)

    def choose_fallback(self):
        """The window for idle protection."""
        dialog, content, error = self.form("Idle Protection", "Save")
        about = label("When another model is running and nobody uses it for a while, the app stops it and starts this one again. "
                      f"It works while {APP_NAME} is open, and with engines that tell when they are idle: Pyroclast, llama.cpp and vLLM.", "subtle")
        about.set_wrap(True)
        about.set_max_width_chars(56)
        content.append(about)
        keys = by_favorite(IMPORTS)
        if not keys:
            self.status.set_text("Import a launcher first, then choose an engine for idle protection.")
            dialog.destroy()
            return
        first = box(gap=10)
        first.append(label("Enable idle protection", expand=True))
        switch = Gtk.Switch(active=self.fallback[0] in keys, valign=Gtk.Align.CENTER)
        switch.update_property([Gtk.AccessibleProperty.LABEL], ["Enable idle protection"])
        first.append(switch)
        content.append(first)
        picker = model_picker(keys, "Idle Protection")
        likely = [self.fallback[0], *favorites(), *self.running]  # a first proposal; nothing is on before Save
        picker.set_selected(next(keys.index(key) for key in (*likely, *keys) if key in keys))
        content.append(picker)
        line = box(gap=10)
        line.append(label("Return after"))
        minutes = Gtk.SpinButton.new_with_range(*MINUTES, 5)
        minutes.set_value(self.fallback[1])
        minutes.update_property([Gtk.AccessibleProperty.LABEL], ["Minutes without a chat"])
        line.append(minutes)
        line.append(label("minutes without a chat"))
        content.append(line)
        for part in picker, line:
            switch.bind_property("active", part, "sensitive", GObject.BindingFlags.SYNC_CREATE)
        content.append(error)

        def response(_, result):
            if result == Gtk.ResponseType.OK:
                minutes.update()
                chosen = keys[picker.get_selected()] if switch.get_active() else "", minutes.get_value_as_int()
                try:
                    save_fallback(*chosen)
                except OSError as exc:
                    error.set_text(str(exc))
                    return
                self.fallback = chosen
                self.show_fallback()
                self.refresh(force=True)
            dialog.destroy()
        dialog.connect("response", response)
        dialog.present()

    def fallback_state(self):
        """(what the return to the default model does now, whether it is at work)"""
        key, minutes = self.fallback
        if key not in IMPORTS:
            return "Off", False
        if not available(key):
            return "Script missing", False
        if key in self.running:
            return "Running", True
        if not self.running:
            return f"Back after {minutes} min idle", True
        entries = [(name, item.pid) for name, item in self.running.items()]
        watches = [self.watches.get(entry) for entry in entries]
        if any(entry in self.stay for entry in entries):
            return "Paused by Stay", False
        if any(watch and not watch.page and watch.tries > 3 for watch in watches):
            return "No chat info", False
        if any(watch and watch.load and watch.load.busy + watch.load.waiting for watch in watches):
            return "Waiting · chat running", True
        left = minutes * 60 - min(watch.idle() if watch else 0 for watch in watches)
        return f"Back in {max(1, round(left / 60))} min", True

    def show_fallback(self):
        key, minutes = self.fallback
        on = key in IMPORTS
        state, live = self.fallback_state()
        self.default_name.set_text(profile(key)[0] if on else "Idle Protection…")
        self.default_state.set_text(state)
        (self.default.add_css_class if live else self.default.remove_css_class)("live")
        self.default.set_tooltip_text(f"Returns to {describe(key)} after {minutes} minutes without a chat" if on else
                                      "Choose a model the app goes back to when another one is idle")

    def watch_release(self):
        """Look for a new release of this app: at the start and once a day, or again after an hour without an answer."""
        while True:
            version = app_release.newer()
            if version is not None:
                GLib.idle_add(self.show_release, version)
            time.sleep(UPDATE_SECONDS if version is None else RELEASE_SECONDS)

    def show_release(self, version):
        self.release.set_label(f"{APP_NAME} {version} is out")
        self.release.set_tooltip_text(f"You have {app_release.VERSION}. Shows what is new.")
        self.release.set_visible(bool(version))
        return False

    def show_release_notes(self):
        """What newer releases of this app bring, as show_commits() does for an engine."""
        self.work("Reading what is new…", app_release.news, self.show_news)

    def show_news(self, news):
        self.status.set_text("")
        if not news:
            self.status.set_text("There is no newer release any more.")
            return
        version = news[0][0]
        dialog = Gtk.Dialog(transient_for=self.window, modal=True, title=f"New in {APP_NAME}", default_width=680, default_height=560)
        dialog.add_css_class("panel")
        dialog.add_button("Open on GitHub", Gtk.ResponseType.HELP)
        dialog.add_button("Close", Gtk.ResponseType.CANCEL)
        dialog.add_button("Update…", Gtk.ResponseType.APPLY).add_css_class("suggested-action")
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        content = box(True, 12, 20)
        dialog.get_content_area().append(content)
        content.append(label(f"{APP_NAME} {version} is out", "strong"))
        content.append(label(f"You have {app_release.VERSION}, in {APP_DIR}", "subtle"))
        notes = box(True, 14, 4)
        for index, (number, date, text) in enumerate(news):
            if index:
                notes.append(Gtk.Separator())
            notes.append(label(f"{number}  ·  {date}", "subtle metric"))
            body = label(text or "No notes for this release.")
            body.set_wrap(True)
            body.set_wrap_mode(2)
            body.set_max_width_chars(70)
            body.set_selectable(True)
            notes.append(body)
        scroll = Gtk.ScrolledWindow(vexpand=True, min_content_height=260)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_child(notes)
        content.append(scroll)

        def response(_, result):
            if result == Gtk.ResponseType.HELP:
                self.open_page(app_release.PAGE)
                return
            dialog.destroy()
            if result == Gtk.ResponseType.APPLY:
                self.work(f"Fetching {APP_NAME} {version}…", lambda: app_release.prepare(version), fetched)

        def fetched(commits):
            self.status.set_text("")
            if commits:
                self.review_update(app_release.SOURCE, commits, version)
            else:
                self.ask(f"Restart {APP_NAME}?", f"{APP_NAME} {version} is already in {APP_DIR}. It is used after a restart. "
                         "Running engines keep running.", "Restart", self.restart)
        dialog.connect("response", response)
        dialog.present()

    def update_app(self, version, commit):
        def done(_):
            self.status.set_text(f"{APP_NAME} {version} is installed. Restarting…")
            self.restart()
        self.work(f"Updating to {APP_NAME} {version}…", lambda: app_release.install(commit.id), done)

    def restart(self):
        """Close the app and start the copy on disk. Engines run in terminals of their own and are found again."""
        self.again = True
        self.quit()

    def watch_updates(self):
        """Ask the repositories once an hour; notice within seconds what was updated."""
        asked, read, seen, folders = None, 0, None, set()
        while True:
            look = asked is None or time.monotonic() - asked >= UPDATE_SECONDS
            # Git writes these files with every commit, pull and checkout. Local edits do not show there, so look once a minute too.
            now = (sorted(IMPORTS), json.dumps(CATEGORIES, sort_keys=True), stamp(engine_update.LAST),
                   [stamp(folder / ".git" / name) for folder in sorted(folders) for name in ("HEAD", "logs/HEAD", "index")])
            if not look and now == seen and time.monotonic() - read < READ_SECONDS:
                time.sleep(5)
                continue
            seen, read = now, time.monotonic()
            if look:
                asked = time.monotonic()
            found = {}
            for source in update_sources():
                try:
                    if look:
                        try:
                            engine_update.fetch(source)
                        except (OSError, RuntimeError, subprocess.SubprocessError):
                            pass  # offline: what the last look found still counts
                    found[source.name] = engine_update.new_commits(source)
                except (OSError, RuntimeError, TypeError, subprocess.SubprocessError):
                    continue
            groups = {name: [] for name in CATEGORIES.copy()}
            for key in IMPORTS.copy():
                groups.setdefault(family(key), []).append(key)
            folders = {folder for name, keys in groups.items() for _, folder in category_folders(name, keys)}
            undoable = {name: item for name in engine_update.last_updates() if name in groups and (item := engine_update.undoable(name))}
            GLib.idle_add(self.show_updates, found, engine_versions(folders), undoable)
            time.sleep(5)

    def show_updates(self, found, versions, undoable):
        # The age of a commit changes all the time; only new commits are worth a redraw.
        def key(updates):
            return {name: [c.id for c in commits] for name, commits in updates.items()}
        changed = (key(found) != key(self.updates)
                   or {k: v[:3] for k, v in versions.items()} != {k: v[:3] for k, v in self.versions.items()}
                   or undoable.keys() != self.undoable.keys())
        self.updates, self.versions, self.undoable = found, versions, undoable
        if changed and not self.busy:
            self.render()
        return False

    def update_rows(self, category):
        """A line when the engine of this page has new commits."""
        source = next((s for s in update_sources() if s.name == category), None)
        commits = self.updates.get(category)
        if not (source and commits):
            return
        more = f"   +{len(commits)-1} more" if len(commits) > 1 else ""
        line = label(f"New {category} commit  {commits[0].short}   {commits[0].title}{more}", "accent", True)
        line.set_ellipsize(3)
        item = Gtk.Button(child=line)
        item.set_tooltip_text("Show the commit notes")
        item.connect("clicked", lambda _: self.show_commits(source))
        self.news.append(item)

    def show_commits(self, source):
        commits = self.updates.get(source.name)
        if not commits:
            return
        dialog = Gtk.Dialog(transient_for=self.window, modal=True, title=f"New in {source.name}",
                            default_width=680, default_height=560)
        dialog.add_css_class("panel")
        dialog.add_button("Close", Gtk.ResponseType.CANCEL)
        # A clone tells which commit is installed, a download does not.
        download = source.have != "HEAD"
        if download:
            dialog.add_button("Mark as installed", Gtk.ResponseType.OK).add_css_class("suggested-action")
        review = dialog.add_button("Compare with AI…" if download else "Update…", Gtk.ResponseType.APPLY)
        if not download:
            review.add_css_class("suggested-action")
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        content = box(True, 12, 20)
        dialog.get_content_area().append(content)

        def wrapped(text, classes="", selectable=False):
            item = label(text, classes)
            item.set_wrap(True)
            item.set_wrap_mode(2)
            item.set_max_width_chars(70)
            item.set_selectable(selectable)
            return item

        count = f"{engine_update.LIMIT} or more" if len(commits) >= engine_update.LIMIT else str(len(commits))
        content.append(label(f"{count} new commit" + ("s" if len(commits) > 1 else ""), "strong"))
        content.append(wrapped(
            f"From {source.url}\n" + (f"Update {source.name} the way you installed it, then choose Mark as installed."
                                      if download else f"Installed in {source.folder}"),
            "subtle", True))
        notes = box(True, 14, 4)
        for index, commit in enumerate(commits):
            if index:
                notes.append(Gtk.Separator())
            entry = box(True, 4)
            entry.append(wrapped(commit.title, "strong", True))
            entry.append(label(f"{commit.short}  ·  {commit.author}  ·  {commit.when}", "subtle metric"))
            if commit.notes:
                entry.append(wrapped(commit.notes, "", True))
            notes.append(entry)
        scroll = Gtk.ScrolledWindow(vexpand=True, min_content_height=260)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_child(notes)
        content.append(scroll)

        def response(_, result):
            dialog.destroy()
            if result == Gtk.ResponseType.APPLY:
                self.review_update(source, commits)
            if result != Gtk.ResponseType.OK:
                return
            try:
                engine_update.mark_installed(source, commits[0].id)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                self.status.set_text(f"Could not save the installed commit: {exc}")
                return
            self.updates[source.name] = ()
            self.render()
            self.status.set_text(f"{source.name} is marked as installed at {commits[0].short}.")
        dialog.connect("response", response)
        dialog.present()

    def review_update(self, source, commits, version=""):
        """Let the running model compare an update with the local changes, then ask the user what to do.

        version: the update is this release of the app itself.
        """
        clone = source.have == "HEAD"
        launchers = [] if version else sorted(key for key in IMPORTS if family(key) == source.name)
        folder = source.folder if clone else next((f for _, f in category_folders(source.name, launchers)), None)
        build = "" if version else CATEGORIES[source.name].get("build", "") or (engine_update.build_command(folder, launchers) if clone else "")
        servers, compared, chats, suggested = [], [], [], [""]

        dialog = Gtk.Dialog(transient_for=self.window, modal=True, title=f"Update {source.name}", default_width=700)
        dialog.add_css_class("panel")
        if not version:
            copy = dialog.add_button("Copy instructions", Gtk.ResponseType.HELP)
            copy.set_tooltip_text("For a coding assistant that can run commands: where everything is, and what it must not do")
        cancel = dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        choices = []
        if clone:
            choices = [dialog.add_button("Update and restart", Gtk.ResponseType.APPLY)] if version else [
                dialog.add_button("Pull only", Gtk.ResponseType.APPLY), dialog.add_button("Pull and rebuild", Gtk.ResponseType.OK)]
            choices[-1].add_css_class("suggested-action")
            for choice in choices:
                choice.set_sensitive(False)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        content = box(True, 10, 20)
        dialog.get_content_area().append(content)

        def wrapped(text, classes=""):
            item = label(text, classes)
            item.set_wrap(True)
            item.set_wrap_mode(2)
            item.set_max_width_chars(74)
            return item
        content.append(wrapped(f"{commits[0].short}  {commits[0].title}", "strong"))
        facts = wrapped("Comparing with your local changes…", "subtle")
        content.append(facts)
        help_area, who = self.helper("compare this update with your changes", lambda *found: (servers.append(found), advise()))
        content.append(help_area)
        advice = wrapped("")
        advice.set_selectable(True)
        advice.set_valign(Gtk.Align.START)
        low = 230 if build or version or not clone else 130  # leaves room for the suggested build command
        scroll = Gtk.ScrolledWindow(vexpand=True, visible=False)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_child(advice)
        content.append(scroll)
        command = Gtk.Entry(text=build, placeholder_text="Enter the build command")
        command.update_property([Gtk.AccessibleProperty.LABEL], ["Build command"])
        error = wrapped("", "accent")
        if version:
            content.append(wrapped(f"{APP_NAME} closes and opens again with {version}. Running engines, your settings and your local changes stay. "
                                   "If the new version cannot start, the one you have is put back.", "subtle"))
        elif clone:
            content.append(label("Build command, run in the engine folder", "subtle"))
            if not build:
                content.append(wrapped("The build command could not be detected. Check the GitHub repository for instructions, "
                                       "then enter the command here to continue."))
                page = source.url + (f"/tree/{source.branch}" if source.branch else "")
                link = button(page, lambda: self.open_page(page), "quiet")
                link.set_tooltip_text("Open the repository in the browser")
                link.set_halign(Gtk.Align.START)
                content.append(link)
                hint = wrapped("", "subtle")
                found_command = wrapped("", "command")

                def take():
                    command.set_text(suggested[0])
                    use.set_label("Entered below")
                    use.set_sensitive(False)
                use = button("Use this command", take, "go")
                use.set_halign(Gtk.Align.START)
                suggestion = style(Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, visible=False), "suggestion")
                title = label("", "strong accent")
                for item in (title, found_command, hint, use):
                    suggestion.append(item)
                content.append(suggestion)
            content.append(command)
            content.append(wrapped("Pull only: new code, no compiling.   Pull and rebuild: new code, then this command in a terminal.\n"
                                   f"Both stop {source.name} first if it runs, and keep your launchers and local changes.", "subtle"))
        content.append(error)
        closed = []

        def show(item, text):
            if not closed:
                item.set_text(text)
            return False

        def answered(text):
            """Show the whole answer without scrolling where possible: the advice itself is its last line."""
            if not closed:
                advice.set_text(text)
                scroll.set_visible(True)
                height = advice.measure(Gtk.Orientation.VERTICAL, scroll.get_width())[1]
                scroll.set_min_content_height(max(low, min(height, 440 if low == 230 else low)))
            return False

        def suggest(title_text, hint_text, text=""):
            """The box for a build command from the engine's guide. It is only used if the user takes it."""
            if not closed:
                suggested[0] = text
                title.set_text(title_text)
                hint.set_text(hint_text)
                found_command.set_text(text)
                found_command.set_visible(bool(text))
                use.set_visible(bool(text))
                suggestion.set_visible(True)
            return False

        def decide():
            if not closed:
                for choice in choices:
                    choice.set_sensitive(True)
            return False

        def look():
            try:
                found = engine_review.compare(source, commits[0].id)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                GLib.idle_add(show, facts, f"Cannot compare: {exc}")
                GLib.idle_add(help_area.set_visible, False)
                return  # without knowing the local changes nothing is updated
            GLib.idle_add(show, facts, engine_review.summary(found).replace("this engine", APP_NAME if version else "this engine"))
            GLib.idle_add(ready, found)

        def ready(found):
            compared.append(found)
            if servers:
                advise()
            else:
                decide()  # the user may start a model, or do without
            return False

        def advise():
            """Ask the model, once both it and the comparison are there."""
            if not servers or not compared or closed:
                return
            name, port = profile(servers[0][0])[0], servers[0][1]
            chats.append(chat := engine_review.Chat(port))
            where = f"at {port}" if isinstance(port, engine_review.Endpoint) else f"on port {port}"
            who.set_text(f"{name} {where} is reading the update…")
            scroll.set_min_content_height(low)
            scroll.set_visible(True)

            def run():
                try:
                    answer = engine_review.ask_patiently(chat, [
                        engine_review.for_model(source, commits, compared[0], launchers, MODELS, build, folder, limit, bool(version))
                        for limit in engine_review.LIMITS], lambda text: GLib.idle_add(show, advice, text))
                    GLib.idle_add(answered, answer)
                    GLib.idle_add(show, who, f"Advice from {name}. It can be wrong; the choice is yours.")
                except Exception as exc:  # whatever a server answers, the user can still decide
                    GLib.idle_add(show, who, f"No complete advice from the model: {exc}")
                GLib.idle_add(decide)
                if build or version or not clone or closed:
                    return
                GLib.idle_add(suggest, "Looking for a build command…", f"{name} is reading the engine's guide.")
                try:
                    found = engine_build.suggest(source, commits[0].id, gpu_makers(),
                                                 [p for key in launchers for p in built_programs(key, MODELS)],
                                                 lambda prompts: chat.ask(prompts, lambda _: None))
                except Exception:  # as above
                    found = "", ""
                text, place = found
                if text:
                    GLib.idle_add(suggest, "Build command suggested by your local model",
                                  f"{name} found it in the engine's guide. It can be wrong, so compare it with the instructions."
                                  + (f" It builds in {place}, the folder your launchers use." if place else ""), text)
                else:
                    GLib.idle_add(suggest, "No build command found", f"{name} found none in the engine's guide.")
            threading.Thread(target=run, daemon=True).start()

        def response(_, result):
            if result == Gtk.ResponseType.HELP:
                self.window.get_clipboard().set(engine_review.for_agent(
                    source, commits, launchers, MODELS, command.get_text().strip(), folder))
                error.set_text("Copied. Paste it into your coding assistant.")
                return
            wanted = command.get_text().strip()
            if result == Gtk.ResponseType.OK and not wanted:
                error.set_text("Enter the command that builds this engine.")
                return
            dialog.destroy()
            if version and result == Gtk.ResponseType.APPLY:
                self.update_app(version, commits[0])
            elif result in (Gtk.ResponseType.OK, Gtk.ResponseType.APPLY):
                self.update_engine(source, commits[0], launchers, wanted if result == Gtk.ResponseType.OK else "")

        def close(_):
            closed.append(True)
            for chat in chats:  # hang up, so the model does not write on for nobody
                chat.cancel()
        dialog.connect("destroy", close)
        dialog.connect("response", response)
        dialog.set_focus(cancel)  # not the command: a stray key would replace it
        dialog.present()
        threading.Thread(target=look, daemon=True).start()

    def update_engine(self, source, commit, launchers, build=""):
        """Stop an engine and move it to commit; with a build command, compile it in a terminal."""
        if self.tuning:
            self.status.set_text(BUSY_TUNING)
            return

        def job():
            for key in launchers:
                if left := engine_process.stop(key):
                    raise RuntimeError(f"{profile(key)[0]} did not stop completely (PID {', '.join(map(str, left))}). Nothing was updated.")
            if users := engine_process.using(source.folder):
                raise RuntimeError(f"Still running from {source.folder}: {', '.join(users[:4])}. Stop it first. Nothing was updated.")
            return engine_update.update_engine(source, commit.id, launchers, bool(build))

        def done(result):
            keep, _ = result
            self.updates[source.name] = ()
            self.undoable = {**self.undoable, source.name: engine_update.last_updates().get(source.name)}
            self.render()
            text = f"{source.name} is now at {commit.short}. Copies of its launchers: {keep}"
            if build:
                try:
                    edit_categories(lambda categories, _: categories[source.name].update(build=build))
                    subprocess.Popen(engine_process.in_terminal(
                        shutil.which, f"Rebuild {source.name}", source.folder,
                        ["bash", "-c", REBUILD, "rebuild", str(source.folder), build,
                         sys.executable, str(APP_DIR / "engine_update.py"), source.name]), start_new_session=True)
                    text += "\nRebuilding in the terminal. Wait for it before you start the engine."
                except (OSError, ValueError, KeyError) as exc:
                    text += f"\nThe rebuild did not start: {exc}"
            else:
                text += "\nThe program itself is unchanged until you rebuild it. Undo update puts the code back."
            self.status.set_text(text)
        self.work(f"Updating {source.name}…", job, done)

    def undo_update(self, name):
        if self.tuning:
            self.status.set_text(BUSY_TUNING)
            return
        item = self.undoable.get(name)
        launchers = [key for key in self.running if family(key) == name]

        def job():
            for key in launchers:
                if left := engine_process.stop(key):
                    raise RuntimeError(f"{profile(key)[0]} did not stop completely (PID {', '.join(map(str, left))}). Nothing was changed.")
            if users := engine_process.using(Path(item["folder"])):
                raise RuntimeError(f"Still running from {item['folder']}: {', '.join(users[:4])}. Stop it first. Nothing was changed.")
            return engine_update.undo(name)

        def done(ref):
            self.undoable = {key: value for key, value in self.undoable.items() if key != name}
            self.render()
            self.status.set_text(f"{name} is as it was before the update. What changed since then is kept in git as {ref}.")
        programs = (Path(item["keep"]) / "programs").is_dir()
        self.ask(f"Undo the last update of {name}?",
                 f"This puts back commit {item['before'][:9]}" + (
                     ", your local changes from before the update, and the program that was built then." if programs else
                     " and your local changes from before the update. " + (
                         "No copy of the old program was found, so build it again afterwards." if item["built"] else
                         "The program itself was not rebuilt by the update."))
                 + (f"\n\nThis stops:\n{self.stopping_text(launchers)}" if launchers else "")
                 + "\n\nLauncher scripts outside the engine's folder and models are not touched.",
                 "Undo update", lambda: self.work(f"Undoing the update of {name}…", job, done))

    def test_update(self, key, port):
        """Ask an engine that was just rebuilt an easy question, and offer the way back if the answer is wrong."""
        name = family(key)
        self.undoable[name]["test"] = False
        item = engine_update.last_updates().get(name)
        if not item or not item["test"]:  # asked already
            return
        engine_update.remember(name, {**item, "test": False})
        self.status.set_text(f"{name} was updated. Asking it a test question…")

        def told(text, wrong=False):
            self.status.set_text(text)
            if wrong and self.undoable.get(name) and not self.busy:
                self.ask(f"{name} gave a wrong answer", f"{text}\n\nSmall models can fail at this too. If it answered well before the update, undo it.",
                         "Undo update…", lambda: GLib.idle_add(lambda: self.undo_update(name) and False))
            return False

        def job():
            try:
                answer, right = engine_review.test_question(port)
            except Exception as exc:  # whatever a server answers
                GLib.idle_add(told, f"The test question to {name} got no answer: {exc}")
                return
            GLib.idle_add(told, f"{name} answered the test question after its update correctly." if right else
                          f"Asked “{engine_review.QUESTION}”, {name} answered: {answer[:200]}", not right)
        threading.Thread(target=job, daemon=True).start()

    def stopping_text(self, keys):
        """What is about to be stopped, and whether it is answering someone right now."""
        lines = []
        for key in keys:
            item = self.running[key]
            watch = self.watches.get((key, item.pid))
            found = watch.look() if watch and watch.page else None
            busy = found.busy + found.waiting if found else 0
            lines.append(f"{describe(key)}  (" + (f"port {item.port}, " if item.port else "") + f"PID {item.pid})"
                         + (f"\n⚠ It is answering {busy} chat{'s' if busy > 1 else ''} right now. Stopping cuts {'them' if busy > 1 else 'it'} off."
                            if busy else ""))
        return "\n".join(lines)

    def refresh_memory(self):
        for read, bar, percent, value in self.meters:
            usage = read()
            if usage is None:
                bar.set_fraction(0)
                percent.set_text("—")
                value.set_text("Unavailable")
                continue
            used, total = usage
            bar.set_fraction(used / total)
            percent.set_text("<1%" if 0 < used < total / 100 else f"{used / total:.0%}")
            amount = f"{used / 2**20:.0f} MiB" if used < 2**30 else f"{used / 2**30:.1f}"
            value.set_text(f"{amount} / {total / 2**30:.1f} GiB")
        return True

    def read_launchers(self, force=False):
        """(ports, layouts) of the launchers. Read again after a change of a script, and once a minute for all else they name."""
        when, files, stamps, found = self.read
        if not force and found and time.monotonic() - when < READ_SECONDS and stamps == [stamp(file) for file in files]:
            return found
        ports = {key: engine_process.launcher_port(key, MODELS) for key in IMPORTS}
        DESCRIBED.clear()
        DESCRIBED.update((key, imported_model(key)) for key in IMPORTS)
        name_variants()
        self.fingerprints = {key: fingerprint(key) for key in self.tuned if key in IMPORTS}
        layouts = tuple((key, gpu_layout(key), available(key), family(key), profile(key)) for key in sorted(IMPORTS))
        files = list(dict.fromkeys(file for key in sorted(IMPORTS) for file in (key, *launcher_scripts(key))))
        self.read = time.monotonic(), files, [stamp(file) for file in files], (ports, layouts)
        return ports, layouts

    def manual_form(self):
        """The first-use way to offer an engine that Tokenburner did not start."""
        row = box(gap=8)
        row.set_hexpand(True)
        entry = Gtk.Entry(text=self.manual_draft, placeholder_text="127.0.0.1:8080", hexpand=True)
        entry.update_property([Gtk.AccessibleProperty.LABEL], ["Engine IP:port"])
        entry.set_tooltip_text("OpenAI-compatible engine address. Tokenburner uses it for AI assistance only.")
        entry.set_sensitive(not self.manual_checking)
        entry.connect("changed", lambda item: setattr(self, "manual_draft", item.get_text()))
        entry.connect("activate", lambda _: self.connect_manual(entry))
        row.append(entry)
        use = button("Checking…" if self.manual_checking else "Connect", lambda: self.connect_manual(entry), "go")
        use.set_sensitive(not self.manual_checking)
        use.set_tooltip_text("Check the engine and use it for AI assistance")
        row.append(use)
        area = box(True, 4)
        area.append(row)
        if self.manual_error:
            error = label(self.manual_error, "accent")
            error.set_wrap(True)
            area.append(error)
        return area

    def welcome(self):
        """The first-use cards: welcome, connect to an engine, or add one manually."""
        area = box(True, 14, 20)
        area.set_hexpand(True)

        def icon(name):
            image = Gtk.Image.new_from_icon_name(name)
            image.set_pixel_size(24)
            image.set_halign(Gtk.Align.START)
            return style(image, "accent")

        def note(text):
            item = label(text, "subtle")
            item.set_wrap(True)
            item.set_wrap_mode(2)
            item.set_max_width_chars(74)
            return item

        def card(title, icon_name=None, heading=False):
            item = box(True, 10, classes="surface welcome-card")
            item.set_hexpand(True)
            title_widget = label(title, "heading" if heading else "choice-title")
            if icon_name:
                row = box(gap=8)
                row.set_valign(Gtk.Align.CENTER)
                row.append(icon(icon_name))
                row.append(title_widget)
                item.append(row)
            else:
                item.append(title_widget)
            return item

        introduction = card(f"Welcome to {APP_NAME}", heading=True)
        introduction.append(note(
            "Tokenburner is a local AI-assisted app to help you try new engines and manage engine/model launchers."))
        area.append(introduction)

        running = card("Connect to an already running local engine", "utilities-terminal-symbolic")
        if self.manual:
            running.append(label("Manual engine connected", "strong"))
            running.append(note(f"AI assistance is available at {self.manual}. "
                                "Tokenburner will not start or stop this engine."))
            found = getattr(self, "discovery", None)
            setup = None
            if found and found.ready:
                running.append(label(f"Engine detected: {found.name}", "strong"))
                details = f"{found.folder}\nLauncher: {found.launcher}"
                if found.models:
                    details += "\nModels: " + ", ".join(found.models)
                running.append(note(details))
                setup = button("Set up engine", lambda: self.setup_detected(), "go")
                setup.set_halign(Gtk.Align.START)
            else:
                running.append(note("Tokenburner could not identify a unique local launcher; "
                                    "AI assistance is still available."))
            actions = box(gap=8)
            if setup:
                actions.append(setup)
            disconnect = button("Disconnect", self.disconnect_manual, "quiet")
            disconnect.set_halign(Gtk.Align.START)
            actions.append(disconnect)
            running.append(actions)
        else:
            running.append(note("Enter its IP address and port for AI assistance. "
                                "Tokenburner won’t start or stop this engine."))
            running.append(self.manual_form())
        area.append(running)

        managed = card("Add your first engine", "folder-symbolic")
        managed.append(note("Add it by providing a GitHub link or tell Tokenburner where it is on disk."))
        add = button("Add engine…", self.add_engine, "go")
        add.set_halign(Gtk.Align.START)
        managed.append(add)
        area.append(managed)
        return area

    def connect_manual(self, entry):
        """Check an entered endpoint away from the GTK thread, then offer it to AI helpers."""
        self.manual_draft = entry.get_text().strip()
        try:
            endpoint = engine_review.parse_endpoint(self.manual_draft)
        except ValueError as exc:
            self.manual_error = str(exc)
            self.refresh(force=True)
            return
        self.manual_checking, self.manual_error = True, ""
        self.discovery, self.manual_models = None, ()
        self.manual_slots = 0
        self.refresh(force=True)

        def run():
            try:
                models = engine_review.Chat(endpoint).check()
            except Exception as exc:
                GLib.idle_add(self.manual_done, endpoint, str(exc) or exc.__class__.__name__)
                return
            try:
                found = engine_discover.discover(endpoint.host, endpoint.port, models)
            except Exception:
                found = None  # setup is optional; a failed probe must not break AI assistance
            try:
                load, _ = engine_load.load(endpoint.port, host=endpoint.host)
            except Exception:
                load = None  # live slots are optional too
            GLib.idle_add(self.manual_done, endpoint, "", found, models, load.slots if load else 0)
        threading.Thread(target=run, daemon=True).start()

    def manual_done(self, endpoint, error="", found=None, models=(), live_slots=0):
        self.manual_checking = False
        if error:
            self.manual_error = f"Could not connect to {endpoint}: {error}"
            self.discovery, self.manual_models = None, ()
            self.manual_slots = 0
        else:
            self.manual, self.manual_draft, self.manual_error = endpoint, str(endpoint), ""
            self.discovery, self.manual_models = found, tuple(models)
            self.manual_slots = live_slots
        self.refresh(force=True)
        return False

    def disconnect_manual(self):
        self.manual, self.manual_draft, self.manual_error = None, "", ""
        self.discovery, self.manual_models = None, ()
        self.manual_slots = 0
        self.refresh(force=True)

    def refresh(self, force=False):
        disk = shutil.disk_usage(MODELS if MODELS.is_dir() else Path.home())
        self.storage.set_fraction(disk.used / disk.total)
        self.space.set_text(f"{disk.free / 2**30:,.0f} GiB free")
        if self.busy:
            return True
        self.watch_builds()
        self.watch_tuning()
        ports, layouts = self.read_launchers(force)
        running = {item.launcher: item for item in engine_process.running(IMPORTS, ports)}
        if self.pending[0] and (self.pending[0] in running or time.monotonic() > self.pending[1]):
            if self.pending[0] not in running:
                self.status.set_text("It ended before it could be seen running. Check its terminal.")
            self.pending = ("", 0)
        serving = {key for key in running if running[key].port or key in self.served}
        if serving - self.served and self.status.get_text() == LOADING:
            self.status.set_text("")
        for key in serving:
            if running[key].port and self.undoable.get(family(key), {}).get("test"):
                self.test_update(key, running[key].port)
        self.served = serving
        state = ([(key, item.pid, item.port) for key, item in running.items()], self.pending, layouts,
                 self.manual, self.manual_error, self.manual_checking, self.discovery, self.manual_models, self.tuning, self.tuned_stamp,
                 tuple(self.tunings))
        if not force and state == self.state:
            return True
        self.state, self.running = state, running
        if self.selected is None and favorites():
            self.selected = FAVORITES
        if self.selected is None and running:
            self.selected = family(next(iter(running)))
        clear(self.server)
        self.chats_labels, self.detail_lines, self.return_lines = {}, {}, {}
        (self.server.add_css_class if running else self.server.remove_css_class)("live")
        for key, item in running.items():
            self.server.append(self.running_row(key, item))
        first_use = not IMPORTS and not CATEGORIES and not self.builds and not running and not self.pending[0]
        self.server.set_visible(not first_use)
        if not running and self.tuning:
            info = box(gap=14, pad=16)
            words = box(True, 4)
            words.set_hexpand(True)
            words.append(label(f"Tuning {profile(self.tuning)[0]}", "strong"))
            words.append(label("The engine is restarting for the next test.", "subtle"))
            info.append(words)
            info.append(button("Stop tuning…", self.stop_tuning))
            self.server.append(info)
        elif not running and not first_use:
            info = box(True, 4, 16)
            if self.manual and not IMPORTS:
                title, text = "Manual engine connected", (
                    f"AI assistance is available at {self.manual}. Tokenburner will not start or stop this engine.")
                info.append(label(title, "strong"))
                text = label(text, "subtle")
                text.set_wrap(True)
                info.append(text)
                info.append(button("Disconnect", self.disconnect_manual, "quiet"))
            else:
                title, text = "No engine running", "Start one from the list below."
                if self.pending[0]:
                    title, text = "Starting engine…", profile(self.pending[0])[0]
                elif not IMPORTS:  # one may run, but only those of imported launchers are noticed
                    title, text = "No engine detected by Tokenburner", (
                        "An engine is already running? Enter its IP:port to use it for AI assistance.\n"
                        "To manage engines yourself, add one and create or import its launcher.")
                info.append(label(title, "strong"))
                text = label(text, "subtle")
                text.set_wrap(True)
                info.append(text)
                if not IMPORTS and not self.pending[0]:
                    info.append(self.manual_form())
            self.server.append(info)
        self.render()
        return True

    def running_row(self, key, item):
        """What a launcher runs, on which port, and its Stop button."""
        row = box(gap=14, pad=16)
        row.append(emblem(family(key), 39))
        info = box(True, 4)
        info.set_hexpand(True)
        row.append(info)
        title = label(describe(key), "strong")
        title.set_ellipsize(3)
        title.set_tooltip_text(describe(key) + "\n" + launcher_tooltip(key))
        info.append(title)
        active = box(gap=12)
        active.append(label("● Serving" if item.port else "● No open port any more" if key in self.served else
                            "● Loading, no open port yet", "accent metric"))
        self.chats_labels[key] = label(self.chats_now(key, item), "metric")
        self.chats_labels[key].set_tooltip_text("Slots: how many chats this engine can answer at once, and how many it is answering now")
        active.append(self.chats_labels[key])
        if item.port:
            where = label(f"localhost:{item.port}", "subtle metric")
            where.set_ellipsize(3)
            active.append(where)
        info.append(active)
        self.detail_lines[key] = label(self.details(key, item), "subtle metric")
        self.detail_lines[key].set_ellipsize(3)
        info.append(self.detail_lines[key])
        note = self.return_lines[key] = label(self.return_text(key, item), "subtle")
        note.set_ellipsize(3)
        note.set_visible(bool(note.get_text()))
        line = box(gap=8)
        line.append(note)
        info.append(line)
        if self.default_waits():
            stays = (key, item.pid) in self.stay
            keep = button("Allow return" if stays else "Stay", lambda: self.keep_running(key, item), "quiet small")
            keep.set_tooltip_text("Let the idle protection model come back when this one is idle" if stays else
                                  "Keep this model on, also when nobody uses it")
            line.append(keep)
        row.append(gpu_icons(key))
        # Only what answered: many engines have no web page at all.
        pages = {"Open": engine_page.main_page(item.port), "Monitor": monitor_page(key, item.port)} if item.port else {}
        if pages.get("Monitor") == pages.get("Open") or dashboard(key):  # its own dashboard shows the same and more
            pages.pop("Open", None)
        for name, url in pages.items():
            if (item.pid, url) in self.pages:
                page = button(name, lambda url=url: self.open_page(url), "quiet")
                page.set_tooltip_text(f"Open {url} in the browser")
                row.append(page)
        # A page the user named comes before the engine's own dashboard.
        if not monitor_page(key, item.port) and (script := dashboard(key)):
            watch = button("Monitor", lambda: self.open_dashboard(key), "quiet")
            watch.set_tooltip_text(f"Open the dashboard that comes with {family(key)}\n{script}")
            row.append(watch)
        if self.tuning:
            row.append(button("Stop tuning…", self.stop_tuning))
        else:
            row.append(button("Stop", lambda: self.change(None, (key,))))
        return row

    def open_dashboard(self, key):
        script = dashboard(key)
        if key not in self.running or not script:
            self.status.set_text("The engine or its dashboard is gone.")
            return
        port = self.running[key].port or engine_process.launcher_port(key, MODELS)
        command = ["env", *([f"PYROCLAST_PORT={port}"] if port else []), sys.executable, str(script)]
        try:
            if script.name != "dashboard.py":  # draws in a terminal
                command = engine_process.in_terminal(shutil.which, f"Monitor {family(key)}", script.parent.parent, command)
            subprocess.Popen(command, cwd=script.parent.parent, start_new_session=True)
        except OSError as exc:
            self.status.set_text(str(exc))

    def helper(self, purpose, ready=lambda key, port: None, required=False):
        """A line for a window: which running model helps there. If none runs, the user can start one right here.

        ready(key, address) is called once, when a model is there. The address is a port or a manual Endpoint.
        required: the window does not go on without one.
        Returns the area and its text.
        """
        area, text = box(True, 8), label("", "accent")
        text.set_wrap(True)
        text.set_wrap_mode(2)
        text.set_max_width_chars(56)
        area.append(text)
        keys = by_favorite(key for key in IMPORTS if available(key))
        line = box(gap=8)
        problem, asked = [""], [""]
        if keys:
            picker = model_picker(keys, "Model to start")
            picker.set_hexpand(True)
            line.append(picker)

            def start():
                asked[0] = keys[picker.get_selected()]
                self.launch(asked[0])
                problem[0] = "" if self.pending[0] == asked[0] else self.status.get_text()
                look()
            line.append(button("Start model", start))
        area.append(line)
        closed = []

        def look():
            """Whether to look again."""
            if closed:
                return False
            server = next(((key, item.port) for key, item in self.running.items() if item.port), None)
            loading = self.pending[0] or next(iter(self.running), "")
            if not server and not loading and not IMPORTS and self.manual:
                server = (self.manual, self.manual)
            line.set_visible(bool(keys) and not server and not loading)
            if server:
                closed.append(True)
                if isinstance(server[1], engine_review.Endpoint):
                    text.set_text(f"● Manual engine at {server[1]} is connected and can help.")
                else:
                    text.set_text(f"● {profile(server[0])[0]} is running and can help.")
                ready(*server)
                return False
            if loading:
                text.set_text(f"{profile(loading)[0]} is loading. This can take a few minutes; its terminal shows more.")
            elif asked[0]:
                text.set_text(problem[0] or f"{profile(asked[0])[0]} did not start. Its terminal says why.")
            elif required:
                text.set_text(f"A model has to run first, to {purpose}. " + ("Start one here." if keys else
                              "Create a launcher for an engine in your list, and start it." if CATEGORIES or IMPORTS else ""))
            elif not IMPORTS:
                text.set_text(f"No model is running to {purpose}. Enter its IP:port in the main window, or go on without it.")
            else:
                text.set_text(f"No model is running to {purpose}. " + ("Start one, or go on without it." if keys else
                              "You have no launchers yet, so go on without it."))
            return True

        def begin(_):
            if look():
                GLib.timeout_add(1000, look)
        area.connect("map", begin)
        area.connect("destroy", closed.append)
        return area, text

    def open_folder(self, folder):
        """Show a folder in the file manager."""
        if not Path(folder).is_dir():
            self.status.set_text(f"{folder} is not there any more.")
            return

        def opened(launcher, result):
            try:
                launcher.launch_finish(result)
            except GLib.Error as exc:
                self.status.set_text(f"Could not open {folder}: {exc.message}")
        Gtk.FileLauncher.new(Gio.File.new_for_path(str(folder))).launch(self.window, None, opened)

    def folder_button(self, name, keys):
        """The icon that opens an engine's folder, or a menu if its launchers use several. None without a folder."""
        folders = [(tag, folder) for tag, folder in category_folders(name, keys) if folder.is_dir()]
        if not folders:
            return None
        if len(folders) == 1:
            widget = button("", lambda: self.open_folder(folders[0][1]), "quiet icon")
            widget.set_tooltip_text(f"Open the engine's folder\n{folders[0][1]}")
        else:
            widget, menu, entries = Gtk.MenuButton(valign=Gtk.Align.CENTER), Gtk.Popover(), box(True, 2)
            menu.add_css_class("panel")

            def choose(folder):
                menu.popdown()
                self.open_folder(folder)
            for tag, folder in folders:
                entry = button(tag, lambda folder=folder: choose(folder), "quiet")
                entry.set_tooltip_text(str(folder))
                entries.append(entry)
            menu.set_child(entries)
            widget.set_popover(menu)
            widget.add_css_class("folders")
            widget.set_tooltip_text("Open an engine folder")
        widget.set_icon_name("folder-open-symbolic")
        widget.update_property([Gtk.AccessibleProperty.LABEL], [f"Open the folder of {name}"])
        return widget

    def open_page(self, url):
        Gtk.UriLauncher.new(url).launch(self.window, None, None)

    def render(self):
        if self.editing:
            return  # would take the field away while the user types; edit_name() draws again after it
        self.show_fallback()
        groups = {name: [] for name in CATEGORIES}
        for key in IMPORTS:
            groups.setdefault(family(key), []).append(key)
        starred = favorites()
        if self.selected not in groups and not (self.selected == FAVORITES and starred):
            self.selected = next(iter(sorted(groups, key=group_order)), None)
        for area in self.top, self.nav, self.head, self.news, self.rows:
            clear(area)
        self.engines_title.set_text(f"LOCAL ENGINES ({len(groups)})")
        self.stars = {}
        self.chosen = None
        first_use = not IMPORTS and not CATEGORIES and not self.builds and not self.running and not self.pending[0]
        self.add_button.set_visible(bool(groups))  # until then the page itself has this button
        self.default.set_visible(bool(groups))  # nothing to protect yet
        self.server.set_visible(not first_use)
        self.head.set_visible(not first_use)
        self.news.set_visible(not first_use)
        if first_use:
            self.rows.remove_css_class("surface")
            self.rows.append(self.welcome())
            return
        self.rows.add_css_class("surface")
        if starred:
            self.top.append(self.favorites_entry(starred))
        for item in self.builds.values():
            line = box(gap=10, pad=10)
            sign = Gtk.Image.new_from_icon_name("folder-download-symbolic")
            sign.set_pixel_size(32)
            line.append(sign)
            names = box(True, 1)
            title = label(item["name"])
            title.set_ellipsize(3)
            names.append(title)
            names.append(label("building in its terminal" if item["state"] == "build" else "downloading", "commit"))
            line.append(names)
            self.nav.append(line)
        for name, keys in sorted(groups.items(), key=lambda group: group_order(group[0])):
            item = button("", lambda n=name: self.select(n),
                          "nav chosen" if name == self.selected else "nav")
            line = box(gap=10)
            line.append(emblem(name, 32))
            title = label(name)
            title.set_ellipsize(3)
            names = box(True, 1)
            names.set_hexpand(True)
            names.append(title)
            tips, engines = [], [(tag, folder, self.versions.get(folder)) for tag, folder in category_folders(name, keys)
                                 if folder in self.versions or folder.is_dir()]
            for tag, folder, version in engines:
                place = box(gap=5)
                names.append(place)
                if not version:  # no git clone, so there is no commit to show
                    if len(engines) > 1:
                        place.append(label(tag, "commit"))
                    continue
                short, edited, subject, age = version
                # The folder "Name-x" on the page Name is "x"; the full name is in the tooltip.
                brief = re.sub(rf"(?i)^{re.escape(name)}[-_ ]", "", tag)
                note = label(f"{brief} {short}{edited}" if len(engines) > 1 else short + edited, "commit")
                note.set_ellipsize(2)
                place.append(note)
                tips.append(f"{tag}: {short}, {age}{', with local edits' if edited else ''}\n{subject}")
            if tips:
                item.set_tooltip_text("\n\n".join(tips))
            line.append(names)
            if any(key in self.running for key in keys):
                line.append(label("●", "accent"))
            if self.updates.get(name):
                new = label("↑", "accent strong")
                new.set_tooltip_text("New commits are available")
                line.append(new)
            line.append(label(str(len(keys)), "subtle metric"))
            item.set_child(line)
            self.nav.append(item)
            if name == self.selected:
                self.chosen = item
        if not groups and self.builds:
            self.head.append(label("Your first engine is on its way", "heading"))
            wait = box(True, 12, 14)
            wait.append(label("Its terminal shows the progress. You need not do anything there.\n"
                              "When it is done, Tokenburner helps you choose a model.", "subtle"))
            self.rows.append(wait)
            return
        if not groups:
            self.head.append(label("No engines yet", "heading"))
            start = box(True, 12, 14)
            start.append(label("Add an engine first. It gets a page of its own, where you create or import its launchers:\n"
                               "the Bash scripts that each start it with one model.", "subtle"))
            first = button("Add engine…", self.add_engine, "go")
            first.set_halign(Gtk.Align.START)
            start.append(first)
            self.rows.append(start)
            return
        chosen = self.selected == FAVORITES
        ids = tuple(starred if chosen else groups[self.selected])
        self.head.append(star_image(35) if chosen else emblem(self.selected, 35))
        self.head.append(label("Favorites" if chosen else self.selected, "heading"))
        if not chosen and self.selected in CATEGORIES:
            edit = button("", lambda n=self.selected: self.edit_engine(n), "quiet icon")
            edit.set_icon_name("document-edit-symbolic")
            edit.set_tooltip_text("Edit engine…")
            edit.update_property([Gtk.AccessibleProperty.LABEL], [f"Edit the engine {self.selected}"])
            self.head.append(edit)
        if not chosen and (opens := self.folder_button(self.selected, ids)):
            self.head.append(opens)
        self.head.append(box(classes="spring"))
        self.head.get_last_child().set_hexpand(True)
        self.update_rows(self.selected)
        if self.undoable.get(self.selected):
            back = button("Undo update…", lambda n=self.selected: self.undo_update(n), "quiet")
            back.set_tooltip_text("Put back the code and the program from before the last update")
            self.head.append(back)
        if self.selected in CATEGORIES:
            self.head.append(button("Create launcher…", lambda n=self.selected: self.create_launcher(n)))
            self.head.append(button("Import launcher…", lambda n=self.selected: self.import_launcher(n)))
        if not chosen:
            self.head.append(self.trash(ids, self.selected, self.selected))
        if not ids:
            empty = box(True, 12, 14)
            empty.append(label(f"No launchers yet. A launcher is a small script that starts {self.selected} with one model.\n"
                               "Choose Create launcher… above to let the app write one, or import one that you have.", "subtle"))
            self.rows.append(empty)
        listed = ids if chosen else sorted(ids, key=profile)
        slots = any(takes_slots(k) or launcher_slots(k, MODELS) for k in listed)
        columns = {}

        def place(row, column, widget=None):
            """Put widget in row, as wide as this column is in every other row; without one, keep its space."""
            widget = widget or box()
            if column not in columns:
                columns[column] = Gtk.SizeGroup(mode=Gtk.SizeGroupMode.HORIZONTAL)
            columns[column].add_widget(widget)
            row.append(widget)

        for index, key in enumerate(listed):
            if index:
                self.rows.append(Gtk.Separator())
            row = box(gap=12, pad=14)
            row.set_size_request(-1, 40)
            self.rows.append(row)
            name, detail = profile(key)
            row.append(self.star(key, name))
            if chosen:  # launchers of different engines
                row.append(emblem(family(key), 28))
                detail = f"{family(key)}  ·  {detail}"
            info = box(True, 3)
            info.set_valign(Gtk.Align.CENTER)
            info.set_hexpand(True)
            title, subtitle, files = label(name, "strong", True), label(detail, "subtle"), loaded_files(key)
            heading = box(gap=4)
            title.set_hexpand(False)
            heading.append(title)
            pencil = button("", lambda k=key, h=heading: self.edit_launcher(k, h), "quiet icon rename")
            pencil.set_icon_name("document-edit-symbolic")
            pencil.set_tooltip_text("Change the name and the context length")
            pencil.update_property([Gtk.AccessibleProperty.LABEL], [f"Change the name and the context length of {name}"])
            heading.append(pencil)
            heading.append(self.tune_button(key, name))
            info.append(heading)
            second = box(gap=7)
            second.append(subtitle)
            if kind := freed_model(key, files.get("Model", ()), MODELS):
                sign = Gtk.Picture.new_for_filename(str(APP_DIR / f"icons/{kind}.svg"))
                sign.set_can_shrink(False)  # drawn for exactly its own size; scaling blurs it
                sign.set_valign(Gtk.Align.CENTER)
                sign.set_halign(Gtk.Align.START)
                sign.set_tooltip_text(f"Labelled as {kind} by its name or description")
                sign.update_property([Gtk.AccessibleProperty.LABEL], [f"Labelled as {kind}"])
                second.append(sign)
            info.append(second)
            for field in (title, subtitle):
                field.set_ellipsize(3 if DESCRIBED.get(key) else 2)
                field.set_max_width_chars(44 if DESCRIBED.get(key) else 32)
            row.set_tooltip_text(launcher_tooltip(key))
            row.append(info)
            if slots:
                place(row, "slots", self.slots_slider(key) if takes_slots(key) else self.fixed_slots(key))
            place(row, "cards", gpu_icons(key))
            parts = {kind: sum(p.stat().st_size for p in group) for kind, group in files.items() if group}
            size = sum(parts.values())
            ready = available(key)
            usage = label(f"{size / 2**30:.1f} GiB" if ready else "Missing files", "subtle metric")
            usage.set_tooltip_text("\n".join(f"{kind}: {n / 2**30:.1f} GiB" for kind, n in parts.items())
                                   + "".join(f"\nAlso used by {profile(other)[0]} ({Path(other).name})" for other in same_model(key)))
            if not (ready and size):
                usage.set_text("Bash" if ready else "Missing script")
                usage.set_tooltip_text(row.get_tooltip_text())
            usage.set_xalign(1)
            if family(key) == OTHER:  # it has no engine yet
                move = button("", lambda k=key: self.assign_engine(k), "quiet")
                move.set_icon_name("document-edit-symbolic")
                move.set_valign(Gtk.Align.CENTER)
                move.set_tooltip_text("Choose the engine this launcher belongs to")
                move.update_property([Gtk.AccessibleProperty.LABEL], ["Choose engine"])
                script = box(gap=2)
                script.set_hexpand(False)  # the label may fill this column, but not widen it
                usage.set_hexpand(True)
                script.append(move)
                script.append(usage)
                usage = script
            place(row, "size", usage)
            if key in self.running:
                running = label("● Running" if self.running[key].port else "● Loading", "accent metric")
                running.set_xalign(.5)
                place(row, "action", running)
            else:
                go = button("Switch" if self.running else "Start", lambda k=key: self.change(k), "go")
                go.set_sensitive(ready and not self.pending[0] and not self.tuning)
                go.set_valign(Gtk.Align.CENTER)
                place(row, "action", go)
            if not chosen:  # the star takes it off this page; removing it from the app belongs to its engine's page
                place(row, "trash", self.trash((key,), "  ·  ".join((family(key), *profile(key)))))

    def favorites_entry(self, keys):
        """The page Favorites in the list of engines."""
        item = button("", lambda: self.select(FAVORITES), "nav chosen" if self.selected == FAVORITES else "nav")
        item.set_margin_bottom(10)
        line = box(gap=10)
        line.append(star_image(32))
        line.append(label("Favorites", expand=True))
        if any(key in self.running for key in keys):
            line.append(label("●", "accent"))
        line.append(label(str(len(keys)), "subtle metric"))
        item.set_child(line)
        return item

    def star(self, key, name):
        """Puts a launcher on the page Favorites, or takes it off."""
        on = key in STARRED
        star = button("", lambda: self.choose_favorite(key, not on), "quiet star starred" if on else "quiet star")
        star.set_icon_name("starred-symbolic" if on else "non-starred-symbolic")
        does = "Remove from Favorites" if on else "Add to Favorites"
        star.set_tooltip_text(does)
        star.update_property([Gtk.AccessibleProperty.LABEL], [f"{does}: {name}"])
        self.stars[key] = star
        return star

    def choose_favorite(self, key, on):
        try:
            save_favorite(key, on)
        except OSError as exc:
            self.status.set_text(f"Could not save the favorite: {exc}")
            return
        if self.selected == FAVORITES and not favorites():
            self.selected = family(key)
        self.render()
        if key in self.stars:  # drawn again; the keyboard goes on from here
            self.stars[key].grab_focus()
        self.status.set_text(f"{profile(key)[0]} is " + ("now in Favorites." if on else "no longer in Favorites."))

    def trash(self, keys, name, category=None):
        """Takes an entry, or an engine with all its entries, off the list. Never deletes files."""
        icon = button("", lambda: self.remove(keys, name, category), "quiet")
        icon.set_icon_name("window-close-symbolic")  # no trash can: no file is deleted
        icon.set_valign(Gtk.Align.CENTER)
        running = any(key in self.running for key in keys)
        icon.set_sensitive(not running and not self.pending[0] and self.tuning not in keys)
        what = "this engine" if category else "this launcher"
        icon.set_tooltip_text(f"Stop the model before removing {what}" if running else
                              f"Remove {what} from the app. Nothing is deleted from disk.")
        icon.update_property([Gtk.AccessibleProperty.LABEL], [f"Remove {name} from the app"])
        return icon

    def remove(self, keys, name, category=None):
        def confirm():
            try:
                remove_entries(keys, category)
            except (OSError, ValueError) as exc:
                self.refresh(force=True)
                self.status.set_text(f"Could not remove {name}: {exc}")
                return
            self.refresh(force=True)
            self.status.set_text(f"Removed {name} from {APP_NAME}. Its files are still on disk.")
        self.ask(f"Remove {name} from {APP_NAME}?", removal_text(keys, category), "Remove", confirm, "destructive-action")

    def fixed_slots(self, key):
        """The slots a script sets itself, or None. The app never changes a script."""
        if not (n := launcher_slots(key, MODELS)):
            return None
        note = label(slots_text(n), "commit")
        note.set_xalign(.5)
        note.set_valign(Gtk.Align.CENTER)
        note.set_tooltip_text("Set in the script. To choose the slots here, write ${TOKENBURNER_SLOTS:-" + str(n) + "} there instead of the number.")
        return note

    def slots_slider(self, key):
        """How many chats this model answers at the same time from its next start on."""
        now = self.slots.get(key) or launcher_slots(key, MODELS) or 1  # until the user chooses, the script does
        side = box(True, 0)
        side.set_valign(Gtk.Align.CENTER)
        slider = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 1, max(MOST_SLOTS, now), 1)
        slider.set_draw_value(False)
        slider.set_round_digits(0)
        slider.set_value(now)
        slider.set_size_request(124, -1)
        slider.add_css_class("slots")
        slider.update_property([Gtk.AccessibleProperty.LABEL], ["Slots"])
        slider.set_tooltip_text("Slots: how many chats this model answers at the same time, for example subagents.\n"
                                "With more slots each writes slower, and they share the context memory. An engine may allow fewer.")
        # The wheel scrolls the list, also with the pointer on a slider.
        for control in list(slider.observe_controllers()):
            if isinstance(control, Gtk.EventControllerScroll):
                slider.remove_controller(control)
        side.append(slider)
        note = label(slots_text(now), "commit")
        note.set_xalign(.5)
        side.append(note)

        def moved(_):
            n = round(slider.get_value())
            if n != (self.slots.get(key) or now):
                note.set_text(slots_text(n))
                self.choose_slots(key, n)
        slider.connect("value-changed", moved)
        return side

    def remember_length(self, key, tokens):
        """Keep the context length that a script chose itself, to show it while the engine is stopped."""
        if tokens and key not in self.lengths and self.seen.get(key) != tokens:
            self.seen = {**self.seen, key: tokens}
            try:
                write_json(SEEN_FILE, self.seen)
            except OSError:
                pass  # only a convenience

    def current_length(self, key, own):
        """The context length that applies to a launcher, or 0 if nothing tells. own: the lengths its script can choose itself."""
        if key in self.lengths:
            return self.lengths[key]
        if item := self.running.get(key):
            if tokens := self.contexts.get((key, item.pid)) or engine_process.context((item.pid, *item.pids)):
                return tokens
        if len(own) == 1:
            return own[0]
        seen = self.seen.get(key, 0)
        return seen if not own or seen in own else 0  # the script may have changed since

    edit_window = None

    def edit_launcher(self, key, heading):
        """A small window on the card for the name and the context length. Enter or Save keeps them, Escape or a click elsewhere does not."""
        if self.editing:
            return
        before, (variable, own) = profile(key)[0], context_setting(key)
        window = self.edit_window
        if not window:
            # One for all cards, which stays: GTK crashes if the pointer was over a window that is removed when a card is drawn again.
            window = self.edit_window = Gtk.Popover(position=Gtk.PositionType.BOTTOM)
            window.add_css_class("panel")
            window.set_parent(self.panel)
        self.editing = window  # nothing is drawn again meanwhile
        content = box(True, 8, 10)
        content.set_size_request(300, -1)
        window.set_child(content)
        content.append(label("Name", "subtle"))
        entry = Gtk.Entry(text=before, max_length=LONGEST_NAME, placeholder_text=guessed_profile(key)[0])
        entry.set_tooltip_text("Leave it empty for the name the app finds itself.")
        entry.update_property([Gtk.AccessibleProperty.LABEL], ["Name"])
        content.append(entry)
        content.append(label("Context length in tokens", "subtle"))
        now = self.current_length(key, own) if variable or key not in self.lengths else next(iter(own), 0)
        shown = f"{now:,}" if now else ""
        length = Gtk.Entry(text=shown,
                           placeholder_text=("Script's own: " + " or ".join(f"{n:,}" for n in own)) if own else "Chosen by the engine", sensitive=bool(variable))
        length.update_property([Gtk.AccessibleProperty.LABEL], ["Context length in tokens"])
        content.append(length)

        def note(text, classes="subtle"):
            item = label(text, classes)
            item.set_wrap(True)
            item.set_wrap_mode(2)
            item.set_max_width_chars(40)
            content.append(item)
            return item
        note("A longer context needs more graphics memory. Clear the field to let the script decide. A change counts from the next start on." if variable else
             (f"The script sets it itself. To choose it here, write ${{TOKENBURNER_CTX:-{own[0]}}} there instead of the number." if own else
              "The app cannot tell how this script sets it. To choose it here, use ${TOKENBURNER_CTX:-32768} in the script, after the engine's option."))
        error = note("", "accent")
        error.set_visible(False)

        def save():
            try:
                tokens = context_length(length.get_text()) if variable and length.get_text() != shown else self.lengths.get(key, 0)
                told = []
                if tidy_name(entry.get_text()) != before:
                    save_name(key, entry.get_text())
                    same = [k for k in IMPORTS if k != key and family(k) == family(key) and profile(k)[0] == profile(key)[0]]
                    told.append(f"The name is now {profile(key)[0]}." + (" Another launcher here has the same name." if same else ""))
                if tokens != self.lengths.get(key, 0):
                    changed = {**self.lengths, key: tokens}
                    if not tokens:
                        del changed[key]
                    write_json(CONTEXT_FILE, changed)
                    self.lengths = changed
                    told.append(("The script decides the context length again" if not tokens else f"The context length is {tokens:,} tokens")
                                + " from the next start on." + (" Stop and start the model to change it now." if key in self.running else ""))
                if told:
                    self.status.set_text(" ".join(told))
            except (OSError, ValueError) as exc:
                error.set_text(str(exc) if isinstance(exc, ValueError) else f"Could not save: {exc}")
                error.set_visible(True)
                return
            window.popdown()
        keep = button("Save", save, "go")
        keep.set_halign(Gtk.Align.END)
        content.append(keep)
        for field in entry, length:
            field.connect("activate", lambda _: save())

        def closed(_):
            window.disconnect(ending)
            self.editing = None

            def redraw():
                self.refresh(force=True)
                if self.busy:  # then refresh() does nothing
                    self.render()
                return False
            GLib.idle_add(redraw)
        ending = window.connect("closed", closed)
        found, place = heading.compute_bounds(self.panel)
        if found:
            spot = Gdk.Rectangle()
            spot.x, spot.y = int(place.get_x()), int(place.get_y())
            spot.width, spot.height = int(place.get_width()), int(place.get_height())
            window.set_pointing_to(spot)
        window.popup()
        entry.grab_focus()  # selects the old name

    def tune_state(self, key):
        """"now", "waiting" for one that was interrupted, "tuned", "changed" since it was tuned, or "" """
        if key == self.tuning:
            return "now"
        if self.tunings.get(key, {}).get("status") == "running":
            return "waiting"
        if key not in self.tuned:
            return ""
        return "tuned" if self.tuned[key].get("fingerprint") == self.fingerprints.get(key) else "changed"

    def tune_button(self, key, name):
        """The gauge beside a launcher's name: whether it is tuned, and the way to do it."""
        state = self.tune_state(key)
        gauge = button("", lambda: self.show_tuning(key), "quiet icon rename")
        sign = Gtk.Image.new_from_file(str(APP_DIR / f"icons/{'tuned' if state == 'tuned' else 'tune' if not state else 'tune-again'}.svg"))
        sign.set_pixel_size(16)
        gauge.set_child(sign)
        text = {"now": "Tuning now", "waiting": "Tuning was interrupted. Click to go on.", "": "Tune: find the fastest settings for this model",
                "tuned": "Tuned" + (f" on {self.tuned[key].get('date', '')}. {engine_tune.headline(self.tuned[key])}" if state == "tuned" else ""),
                "changed": "The script, the engine or the model changed since this was tuned, so it starts with its usual settings. Click to tune it again."}[state]
        gauge.set_tooltip_text(text)
        gauge.update_property([Gtk.AccessibleProperty.LABEL], [f"{text}: {name}"])
        gauge.set_sensitive(available(key) and not self.pending[0] and (not self.tuning or key == self.tuning))
        return gauge

    def show_tuning(self, key):
        state = self.tune_state(key)
        if state == "now":
            self.stop_tuning()
        elif state == "waiting":
            self.offer_to_go_on(key)
        elif state == "tuned":
            self.show_tuned(key)
        else:
            self.offer_tuning(key)

    def tuning_plan(self, key):
        """What engine_tune.py needs to know about a launcher."""
        cards, _ = gpu_layout(key)
        kind = engine_kind(key)
        before = next(iter(self.running), "")
        item = self.running.get(key)
        known = self.contexts.get((key, item.pid)) if item else 0
        own = context_setting(key)[1]
        return {"launcher": key, "name": describe(key), "kind": kind, "port": engine_process.launcher_port(key, MODELS),
                "context": self.lengths.get(key) or known or min(own, default=0), "env": self.environment(key, tuned=False),
                "candidates": engine_tune.candidates(kind, cards, code_of(key)), "fingerprint": fingerprint(key), "tuned_file": str(TUNED_FILE),
                "stop": list(self.running), "restore": before and {"launcher": before, "name": describe(before), "env": self.environment(before)} or None}

    def offer_tuning(self, key):
        """Say what tuning does before it starts."""
        if self.tuning or self.pending[0]:
            self.status.set_text(BUSY_TUNING if self.tuning else "An engine is starting. Wait until it runs.")
            return
        plan = self.tuning_plan(key)
        tests = min(engine_tune.MOST_TESTS, len(plan["candidates"]))
        if not tests:
            self.ask(f"{profile(key)[0]} cannot be tuned yet", "The app found no setting that it can change from outside.\n\n" + (
                "This vLLM script does not pass options on. Write ${TOKENBURNER_OPTIONS:-} at the end of its vllm serve line, then try again."
                if plan["kind"] == "vllm" else "Either the script sets all of them itself, or the app does not know this engine. It knows Pyroclast, llama.cpp and vLLM."),
                "Close", None)
            return
        starts = tests + 3 + (plan["kind"] == "pyroclast")
        several = gpu_layout(key)[0] > 1
        dialog, content, _ = self.form(f"Tune {profile(key)[0]}?", "Start tuning")
        dialog.set_default_size(600, -1)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)

        def part(title, *lines):
            area = box(True, 4)
            area.append(label(title, "strong"))
            for line in lines:
                item = label(line, "subtle")
                item.set_wrap(True)
                item.set_wrap_mode(2)
                item.set_max_width_chars(74)
                area.append(item)
            content.append(area)
        part("What it does",
             f"Finds the settings with which this model reads prompts (prefill) and writes answers (decode) fastest on your {'cards' if several else 'card'}. "
             f"It tries up to {tests} changes, one at a time. Your model sees every result and proposes the next test; the measurements decide what is kept.",
             "It also times each step of prefill and decode, to show where cards wait for each other or work in sequence." if plan["kind"] == "pyroclast" else
             "This engine does not tell how long its single steps take, so only its speed and the activity of the graphics cards are measured.")
        part("How long it takes", f"The engine starts up to {starts} times. At 1 to 3 minutes each, that is {starts} to {3 * starts} minutes. "
             "A model that loads slowly takes longer.")
        part("What happens meanwhile",
             *(["This stops first:\n" + self.stopping_text(self.running)] if self.running else []),
             "No model is available for chats, and idle protection is paused. Do not use the graphics cards for anything else, or the results are wrong.",
             "The work runs in a terminal window. You can close this app, and after a restart of the computer tuning can go on where it was.")
        part("At the end", "The tuned model starts, and you see its speed before and after. Your script is not changed.")

        def response(_, result):
            dialog.destroy()
            if result == Gtk.ResponseType.OK:
                self.start_tuning(key, plan)
        dialog.connect("response", response)
        dialog.present()

    def start_tuning(self, key, plan):
        busy = [name for name, item in self.running.items() if (watch := self.watches.get((name, item.pid))) and (found := watch.look())
                and found.busy + found.waiting]
        if busy:
            self.status.set_text(f"{profile(busy[0])[0]} is answering a chat. Start tuning when it is done.")
            return
        try:
            self.run_tuning(engine_tune.begin(TUNING, plan))
        except OSError as exc:
            engine_tune.state_file(TUNING, key).unlink(missing_ok=True)
            self.status.set_text(f"Tuning did not start: {exc}")

    def run_tuning(self, path):
        (path.parent / "cancel").unlink(missing_ok=True)
        subprocess.Popen(engine_process.in_terminal(shutil.which, "Tokenburner is tuning", APP_DIR,
                                                    [sys.executable, str(APP_DIR / "engine_tune.py"), "run", str(path)]), cwd=APP_DIR, start_new_session=True)
        self.status.set_text("Tuning starts in its own terminal…")
        self.tuning_until = time.monotonic() + 15  # it needs a moment to take its lock
        self.refresh(force=True)

    tuning_until = 0

    def watch_tuning(self):
        """See how a tuning gets on, and show how it ended."""
        if (now := stamp(TUNED_FILE)) != self.tuned_stamp:
            self.tuned, self.tuned_stamp = engine_tune.load_tuned(TUNED_FILE), now
            self.read = 0, None, None, None
        states = engine_tune.states(TUNING)
        self.tunings = {key: state for key, state in states.items() if key in IMPORTS and (state.get("status") == "running" or not state.get("seen"))}
        at_work = next((key for key, state in self.tunings.items() if state.get("status") == "running"), "")
        working = at_work and (engine_tune.alive(TUNING) or time.monotonic() < self.tuning_until)
        if working:
            latest = max((key for key, state in self.tunings.items() if state.get("status") == "running"), key=lambda key: self.tunings[key].get("at", 0))
            self.tuning = latest
            self.status.set_text(f"Tuning {profile(latest)[0]}  ·  {self.tunings[latest].get('step', '')}")
            return
        if self.tuning:
            self.status.set_text("")
        self.tuning = ""
        if self.editing or any(isinstance(w, Gtk.Dialog) and w.get_visible() for w in Gtk.Window.list_toplevels()):
            return
        for key, state in self.tunings.items():
            if state.get("status") != "running":
                try:
                    engine_tune.write_json(engine_tune.state_file(TUNING, key), {**state, "seen": True})
                except OSError:
                    pass
                del self.tunings[key]
                GLib.idle_add(self.tuning_ended, key, state)
                break  # one window at a time

    def tuning_ended(self, key, state):
        name = profile(key)[0]
        if state["status"] == "done" and key in self.tuned:
            self.show_tuned(key, finished=True)
            note = f"{name} is tuned", engine_tune.headline(self.tuned[key])
        else:
            title = f"Tuning {name} was stopped" if state["status"] == "cancelled" else f"{name} was not tuned"
            self.ask(title, str(state.get("step", "")) + f"\n\nThe logs are in {engine_tune.state_file(TUNING, key).parent}", "Close", None)
            note = title, str(state.get("step", ""))
        if not self.window.is_active():
            notice = Gio.Notification.new(note[0])
            notice.set_body(note[1])
            self.send_notification("tuning", notice)
        return False

    def show_tuned(self, key, finished=False):
        """Speed before and after, what was changed, and where the time goes."""
        entry, name = self.tuned[key], profile(key)[0]
        before, after = entry["before"], entry["after"]
        title = f"{name} is tuned"
        dialog = Gtk.Dialog(transient_for=self.window, modal=True, title=title, default_width=600)
        dialog.add_css_class("panel")
        content = box(True, 14, 20)
        dialog.get_content_area().append(content)
        content.append(label(title, "strong"))

        def note(text, classes="subtle"):
            item = label(text, classes)
            item.set_wrap(True)
            item.set_wrap_mode(2)
            item.set_max_width_chars(74)
            return item
        content.append(note(("Tuning is done. " + ("The tuned model is running. " if key in self.running else "") if finished else f"Tuned on {entry.get('date', '')}. ")
                            + ("" if after else engine_tune.headline(entry)), ""))
        grid = Gtk.Grid(column_spacing=28, row_spacing=8)
        for column, text in enumerate(("", "Before", "After", "Change") if after else ("", "Speed")):
            grid.attach(label(text, "subtle"), column, 0, 1, 1)
        rows = [(f"Prefill, {int(n) // 1024}K prompt", n) for n in before["prefill"]] + [("Decode", "")]
        for row, (text, size) in enumerate(rows, 1):
            old = before["prefill"][size] if size else before["decode"]
            new = after and (after["prefill"].get(size) if size else after["decode"])
            cells = [(text, ""), (f"{old:,.0f} tok/s", "metric")]
            if new:
                cells += [(f"{new:,.0f} tok/s", "metric"), (f"{new / old - 1:+.1%}", "metric good" if new > old else "metric")]
            for column, (value, classes) in enumerate(cells):
                item = label(value, classes)
                item.set_xalign(1 if column else 0)
                grid.attach(item, column, row, 1, 1)
        content.append(grid)
        if entry["settings"]:
            content.append(note("Changed: " + ", ".join(f"{k}={v}" for k, v in entry["settings"].items()) + ". The app sets this at every start from here; your script is as it was."))
        details = box(True, 6)
        for line in [*entry.get("findings", ()), *entry.get("route", ())]:
            details.append(note(line))
        if details.get_first_child():
            scroll = Gtk.ScrolledWindow(max_content_height=220, propagate_natural_height=True)
            scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            scroll.set_child(details)
            more = Gtk.Expander(label="Where the time goes", child=scroll, expanded=not finished)
            content.append(more)
        if not finished:
            dialog.add_button("Forget tuning", Gtk.ResponseType.REJECT)
            dialog.add_button("Tune again…", Gtk.ResponseType.APPLY)
        dialog.add_button("Close", Gtk.ResponseType.CLOSE).add_css_class("suggested-action")
        dialog.set_default_response(Gtk.ResponseType.CLOSE)

        def response(_, result):
            dialog.destroy()
            if result == Gtk.ResponseType.APPLY:
                self.offer_tuning(key)
            elif result == Gtk.ResponseType.REJECT:
                try:
                    write_json(TUNED_FILE, {k: v for k, v in self.tuned.items() if k != key})
                except OSError as exc:
                    self.status.set_text(f"Could not forget it: {exc}")
                    return
                self.refresh(force=True)
                self.status.set_text(f"{name} uses its usual settings from its next start on.")
        dialog.connect("response", response)
        dialog.present()

    def stop_tuning(self):
        key = self.tuning
        state = self.tunings.get(key, {})

        def confirm():
            try:
                (engine_tune.state_file(TUNING, key).parent / "cancel").touch()
                self.status.set_text("Stopping the tuning…")
            except OSError as exc:
                self.status.set_text(f"Could not stop the tuning: {exc}")
        self.ask("Stop tuning?", f"{profile(key)[0]}\n{state.get('step', '')}\n\nThe results so far are lost. What ran before starts again with its old settings.",
                 "Stop tuning", confirm, "destructive-action")

    def offer_to_go_on(self, key):
        """A tuning whose process is gone, for example because the computer was restarted."""
        state = self.tunings[key]
        done = sum(item.get("kind") == "trial" for item in state.get("starts", ()))
        dialog, content, error = self.form(f"Go on tuning {profile(key)[0]}?", "Go on")
        text = label(f"Tuning was interrupted after {done} test{'s' if done != 1 else ''}. It can go on from there. "
                     "The engine is restarted for every test, as before." + (f"\n\nThis stops:\n{self.stopping_text(self.running)}" if self.running else ""), "subtle")
        text.set_wrap(True)
        text.set_max_width_chars(56)
        content.append(text)
        content.append(error)
        dialog.add_button("Discard", Gtk.ResponseType.REJECT)
        path = engine_tune.state_file(TUNING, key)

        def response(_, result):
            try:
                if result == Gtk.ResponseType.OK:
                    if state["spec"]["fingerprint"] != fingerprint(key):
                        error.set_text("The script, the engine or the model changed meanwhile, so the results no longer fit. Discard them and tune again.")
                        return
                    plan = {**state["spec"], "stop": list(self.running)}
                    engine_tune.write_json(path, {**state, "spec": plan})
                    self.run_tuning(path)
                elif result == Gtk.ResponseType.REJECT:
                    path.unlink(missing_ok=True)
                    self.refresh(force=True)
            except OSError as exc:
                error.set_text(str(exc))
                return
            dialog.destroy()
        dialog.connect("response", response)
        dialog.present()

    def choose_slots(self, key, n):
        self.slots[key] = n
        try:
            write_json(SLOTS_FILE, self.slots)
        except OSError as exc:
            self.status.set_text(f"Could not save the choice: {exc}")
        else:
            self.status.set_text(f"{profile(key)[0]} uses {slots_text(n)} from its next start on."
                                 + (" Stop and start it to change it now." if key in self.running else ""))

    def import_launcher(self, page):
        chooser = Gtk.FileDialog(title=f"Import a launcher for {page}")
        scripts = Gtk.FileFilter()
        scripts.set_name("Bash launchers (*.sh)")
        scripts.add_pattern("*.sh")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(scripts)
        chooser.set_filters(filters)
        chooser.set_default_filter(scripts)

        def chosen(dialog, result):
            try:
                path = dialog.open_finish(result).get_path()
            except GLib.Error as exc:
                if not exc.matches(Gtk.DialogError.quark(), Gtk.DialogError.DISMISSED):
                    self.status.set_text(str(exc))
                return
            if not path or not path.endswith(".sh") or not Path(path).is_file() or not os.access(path, os.R_OK):
                self.status.set_text("Choose a readable local .sh file.")
                return
            if known := already_imported(path):
                self.selected = family(known)
                self.refresh(force=True)
                self.status.set_text("Already in the list: " + "  ·  ".join(profile(known)))
                return
            self.ask("Import launcher?", f"{path}\n\n{import_text(path, page)}\n\nStart runs this script with Bash in its own directory. "
                     "Only import scripts you trust.",
                     "Import", lambda: self.add_launcher(path, import_target(path, page)))
        chooser.open(self.window, None, chosen)

    def create_launcher(self, page, welcome=""):
        """Write a launcher and start it, in four steps: the model, safe values, the port, and a last look.

        welcome: what to say first, to somebody who sees this right after the first engine was built.
        """
        titles = "Choose your model", "Launch parameters", "Choose the port", "Final review"
        dialog, content, error = self.form(f"Create a launcher for {page}", "Continue")
        dialog.set_default_size(600, -1)
        following = dialog.get_widget_for_response(Gtk.ResponseType.OK)
        following.add_css_class("go")
        back = dialog.add_button("Back", Gtk.ResponseType.REJECT)
        back.insert_before(following.get_parent(), following)
        folders = [folder for _, folder in category_folders(page, [key for key in sorted(IMPORTS) if family(key) == page]) if folder.is_dir()]
        folder = folders[0] if folders else Path.home()
        repo = CATEGORIES[page].get("repo", "")
        meters = [read for _, read in [*amd_gpus(), *NvidiaGpus().readers()]]
        cards = [usage[1] for read in meters if (usage := read())]
        closed, chats, models, programs, known = [], [], [], [], [None]  # models: the chosen one; known: the Server
        now = [0]  # the step

        def note(text="", classes="subtle"):
            item = label(text, classes)
            item.set_wrap(True)
            item.set_wrap_mode(2)
            item.set_width_chars(56)  # GTK makes the window as high as the narrowest text needs
            item.set_max_width_chars(74)
            return item

        def field(area, title, widget, text):
            area.append(label(title, ""))
            widget.set_halign(Gtk.Align.START)
            widget.update_property([Gtk.AccessibleProperty.LABEL], [title])
            area.append(widget)
            area.append(item := note(text))
            return item
        heading = label("", "strong")
        content.append(heading)
        steps = [box(True, 8) for _ in titles]
        for step in steps:
            content.append(step)
        content.append(error)
        remedy = button("", lambda: other_port())  # shown with an error about the port
        remedy.set_halign(Gtk.Align.START)
        remedy.set_visible(False)
        content.append(remedy)

        # Step 1: the model
        about = note()
        if welcome:
            steps[0].append(note(welcome, ""))
        steps[0].append(about)

        def choose():
            chooser = Gtk.FileDialog(title="Choose your model", accept_label="Choose")
            names = Gtk.FileFilter()
            names.set_name("Models (.gguf, .safetensors)")
            for ending in "gguf", "safetensors":
                names.add_suffix(ending)
            filters = Gio.ListStore.new(Gtk.FileFilter)
            filters.append(names)
            chooser.set_filters(filters)
            place = Path(models[0].path).parent if models else MODELS
            chooser.set_initial_folder(Gio.File.new_for_path(str(place if place.is_dir() else Path.home())))

            def chosen(_, result):
                try:
                    path = chooser.open_finish(result).get_path()
                    if closed:
                        return
                    if not path:
                        raise ValueError("Choose a file that is on this computer.")
                    models[:] = [engine_launch.chosen_model(path, known[0].kind if known[0] else "")]
                    error.set_text("")
                except GLib.Error as exc:
                    if not closed and not exc.matches(Gtk.DialogError.quark(), Gtk.DialogError.DISMISSED):
                        error.set_text(exc.message)
                    return
                except ValueError as exc:
                    error.set_text(str(exc))
                    return
                changed()
            chooser.open(dialog, None, chosen)
        line = box(gap=8)
        pick = button("Choose model…", choose, "go")
        site = button("No model yet? Find one on Hugging Face", lambda: self.open_page(
            MODELS_PAGE.format("safetensors" if known[0] and known[0].kind == "vllm" else "gguf")), "quiet")
        for item in pick, site:
            line.append(item)
        steps[0].append(line)

        # Step 2: how it starts
        values, own = box(True, 8), box(True, 8)  # for an engine the app knows, and for another
        steps[1].append(values)
        steps[1].append(own)
        values.append(note("These values are low on purpose, so that the model starts. Raise them in Tokenburner once you have seen it run."))
        length = Gtk.Entry(activates_default=True, width_chars=14)
        field(values, "Context length in tokens", length, "The longest chat, with everything the model reads and writes. More needs more graphics memory. The pencil on the launcher's card changes it later.")
        slots = Gtk.SpinButton.new_with_range(1, MOST_SLOTS, 1)
        slots.set_activates_default(True)
        field(values, "Chats at once", slots, "Several chats share the memory for the context, and each one gets slower.")
        counts = [n for n in (1, 2, 4, 8) if n <= max(len(cards), 1)]
        split = Gtk.DropDown.new_from_strings([str(n) for n in counts])
        several = box(True, 8)
        field(several, "Graphics cards", split, "How many cards the model is split over. One is the simplest, if the model fits on it.")
        values.append(several)
        placing = note()
        values.append(placing)
        own.append(unsure := note())
        editor = Gtk.TextView(monospace=True, wrap_mode=Gtk.WrapMode.WORD_CHAR, top_margin=10, bottom_margin=10, left_margin=10,
                              right_margin=10, accepts_tab=False)
        editor.update_property([Gtk.AccessibleProperty.LABEL], ["Command that starts the engine"])
        scroll = style(Gtk.ScrolledWindow(min_content_height=90, max_content_height=200, propagate_natural_height=True), "surface")
        scroll.set_child(editor)
        own.append(scroll)
        own.append(note('Write "$MODEL" where the engine expects the model and "$PORT" where it expects the port. The app fills them in.'))
        aid = box(gap=8)
        write = button("", lambda: ask(), "quiet")
        write.set_visible(False)
        aid.append(write)
        own.append(aid)

        def caution(area):
            """A warning about the memory, with a way out. Returns what updates it."""
            text, less = note("", "accent"), button("", lambda: use_less())
            less.set_halign(Gtk.Align.START)
            area.append(text)
            area.append(less)

            def update():
                why, tokens = memory()
                text.set_text(why)
                text.set_visible(bool(why))
                less.set_label(f"Use {tokens:,} tokens")
                less.set_visible(bool(tokens))
                fit()
            return update
        warn = caution(steps[1])

        # Step 3: the port
        port = Gtk.SpinButton.new_with_range(1024, 65535, 1)
        port.set_activates_default(True)
        where = field(steps[2], "Port", port, "")

        # Step 4: a last look
        grid = Gtk.Grid(column_spacing=18, row_spacing=6)
        steps[3].append(grid)
        warn_last = caution(steps[3])
        text = Gtk.TextView(monospace=True, editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR, top_margin=10, bottom_margin=10,
                            left_margin=10, right_margin=10)
        text.update_property([Gtk.AccessibleProperty.LABEL], ["Launcher script"])
        shown = style(Gtk.ScrolledWindow(min_content_height=150, max_content_height=200, propagate_natural_height=True), "surface")
        shown.set_child(text)
        steps[3].append(more := Gtk.Expander(label="Show the script", child=shown))
        steps[3].append(outcome := note())
        steps[3].append(label("To change the script later, ask your model", "strong"))
        steps[3].append(later := note())
        later.set_selectable(True)

        def fit(*_):
            """Make the window as high as what it shows now."""
            def resize():
                if not closed:
                    dialog.set_default_size(600, dialog.measure(Gtk.Orientation.VERTICAL, 600)[1])
                return False
            GLib.idle_add(resize)
            GLib.timeout_add(80, resize)  # new text has its final size only after it was drawn
        more.connect("notify::expanded", fit)

        def helper():
            """(name, address) of a model that runs and can look in the engine's guide, or None"""
            return next(((profile(key)[0], item.port) for key, item in self.running.items() if item.port),
                        (str(self.manual), self.manual) if self.manual and not IMPORTS else None)

        def command():
            return editor.get_buffer().props.text

        def layers():
            return 0 if cards and models[0].size > .85 * sum(cards) else 999

        def cards_used():
            return counts[split.get_selected()] if known[0].kind == "vllm" else 1

        def memory():
            """(what speaks against these values, a shorter context that should do)"""
            try:
                tokens = context_length(length.get_text()) if known[0].kind else 0
            except ValueError:
                return "", 0
            usage, ram = [found for read in meters if (found := read())], memory_usage() or (0, 0)
            total = [found[1] for found in usage], ram[1]
            # What runs now stops first. Its share is not known, so then only the size of the memory counts.
            free = total if self.running else ([found[1] - found[0] for found in usage], ram[1] - ram[0])
            return engine_launch.memory_problem(known[0], models[0], tokens, free, total, cards_used(), layers())

        def use_less():
            if tokens := memory()[1]:
                length.set_text(f"{tokens:,}")  # this updates the warning
                if now[0] == len(titles) - 1:
                    review()

        def check_memory(*_):
            error.set_text("")
            if models and known[0]:
                warn()
        length.connect("changed", check_memory)
        split.connect("notify::selected", check_memory)

        def script():
            return engine_launch.script(page, folder, known[0], models[0], port.get_value_as_int(), context_length(length.get_text()),
                                        slots.get_value_as_int(), cards_used(), layers(), command())

        def changed():
            """Show the chosen model, and set the safe values for it."""
            for chat in chats:
                chat.cancel()
            chosen = models[0] if models else None
            if chosen and known[0]:  # the engine was not known yet when the file was chosen
                try:
                    engine_launch.chosen_model(chosen.path, known[0].kind)
                except ValueError as exc:
                    error.set_text(str(exc))
                    models.clear()
                    chosen = None
            site.set_visible(not chosen)
            pick.set_label("Choose another…" if chosen else "Choose model…")
            (pick.remove_css_class if chosen else pick.add_css_class)("go")
            about.set_text("Show the app where the model is on your disk: a .gguf file, or any .safetensors file in the model's folder. "
                           "If it has several parts, choose any of them." if not chosen else
                           f"{chosen.name()}  ·  {chosen.size / 2**30:.1f} GiB\n{chosen.path.replace(str(Path.home()), '~')}" + (
                               f"\nIt is larger than the memory of your graphics cards ({sum(cards) / 2**30:.0f} GiB), so it may be slow or not start."
                               if cards and chosen.size > sum(cards) else ""))
            if chosen and known[0]:
                length.set_text(f"{engine_launch.safe_context(chosen):,}")
                slots.set_value(1)
                split.set_selected(counts.index(min(engine_launch.safe_cards(chosen, cards), counts[-1])))
                placing.set_text({"pyroclast": f"Graphics card: {page} chooses the largest one.",
                                  "llama": f"Graphics cards: {page} chooses how much of the model fits on them." if known[0].fits else
                                  "The whole model goes on the graphics cards." if layers() else
                                  "The model is too large for the graphics cards, so it runs on the processor."}.get(known[0].kind, ""))
                placing.set_visible(bool(placing.get_text()))
                if known[0].kind and (less := memory()[1]):
                    length.set_text(f"{less:,}")
                check_memory()
            show()

        def show(step=None):
            if step is not None:
                now[0] = step
                error.set_text("")
                remedy.set_visible(False)
            heading.set_text(f"Step {now[0] + 1} of {len(titles)}: {titles[now[0]]}")
            for index, area in enumerate(steps):
                area.set_visible(index == now[0])
            last = now[0] == len(titles) - 1
            back.set_visible(0 < now[0] < len(titles) - 1)  # the last page has a way back at every line
            following.set_label("Create Launcher and Start Model" if last else "Final Review" if now[0] == len(titles) - 2 else "Continue")
            dialog.set_response_sensitive(Gtk.ResponseType.OK, bool(models and known[0]))
            if last:
                review()
            fit()
            if now[0] == 1:
                (length if known[0].kind else editor).grab_focus()
            elif now[0] == 2:
                port.grab_focus()
            elif last:
                following.grab_focus()

        def review():
            while item := grid.get_first_child():
                grid.remove(item)
            chosen = models[0]
            file = str(next(path for path in engine_launch.new_files(new_launcher_place(), page, chosen) if not path.exists())).replace(str(Path.home()), "~")
            rows = [("Engine", page, None), ("Model", f"{chosen.name()}  ·  {chosen.size / 2**30:.1f} GiB\n{chosen.path.replace(str(Path.home()), '~')}", 0)]
            if known[0].kind:
                rows += [("Context length", f"{context_length(length.get_text()):,} tokens", 1), ("Chats at once", str(slots.get_value_as_int()), 1)]
                if several.get_visible():
                    rows.append(("Graphics cards", str(counts[split.get_selected()]), 1))
            else:
                rows.append(("Command", command().strip(), 1))
            rows += [("Port", str(port.get_value_as_int()), 2), ("Address", f"http://localhost:{port.get_value_as_int()}", None),
                     ("Script", file, None)]
            for row, (name, value, step) in enumerate(rows):
                name = label(name, "subtle")
                name.set_valign(Gtk.Align.START)
                grid.attach(name, 0, row, 1, 1)
                value = note(value, "")
                value.set_hexpand(True)
                value.set_width_chars(40)
                value.set_max_width_chars(48)
                grid.attach(value, 1, row, 1, 1)
                if step is not None and (not row or rows[row - 1][2] != step):
                    change = button("Change", lambda s=step: show(s), "small")
                    change.set_valign(Gtk.Align.START)
                    change.update_property([Gtk.AccessibleProperty.LABEL], [f"Change: {titles[step]}"])
                    grid.attach(change, 2, row, 1, 1)
            text.get_buffer().set_text(script().rstrip())
            warn_last()
            later.set_text(f"Once it runs, connect your favorite harness, such as OpenCode, to http://localhost:{port.get_value_as_int()}/v1 and ask the model "
                           f"to edit {file}. Then restart the engine with Tokenburner for the changes to take effect.")
            agreed[:] = self.running
            outcome.set_text((f"This stops first:\n{self.stopping_text(self.running)}\n\n" if self.running else "")
                             + "The app saves the script, adds it to your list and starts it in a terminal window. Loading a large model can take some minutes.\n"
                             "Once it runs, you can raise the context length with the pencil on its card.")
        agreed = []  # what the last page said is stopped

        def port_problem():
            """Why the port cannot be used, or "". One of an engine that stops for the new one is fine."""
            number = port.get_value_as_int()
            if any(item.port == number for item in self.running.values()):
                return ""
            user = engine_process.port_user(number)
            if not user:
                return ""
            other = free_port(number + 1 if number < 65000 else 8080)
            remedy.set_label(f"Use port {other}")
            remedy.set_visible(True)
            return f"Port {number} is in use by {user}."

        def other_port():
            port.set_value(int(remedy.get_label().split()[-1]))
            show(now[0])

        def proceed():
            """Check this step and go on. Returns the next step."""
            port.update()
            slots.update()
            if now[0] == 1:
                if not known[0].kind and (why := engine_launch.command_problem(command())):
                    raise ValueError(why)
                if known[0].kind and not context_length(length.get_text()):
                    raise ValueError("Write the context length, such as 32768 or 32k.")
                most = engine_launch.needs(models[0])[0] if known[0].kind else 0
                if 0 < most < context_length(length.get_text()):
                    raise ValueError(f"This model can do at most {most:,} tokens.")
            elif now[0] == 2 and (why := port_problem()):
                raise ValueError(why)
            return now[0] + 1

        def ask():
            if not (found := helper()):
                unsure.set_text("No model is running any more.")
                return
            name, address = found
            write.set_sensitive(False)
            unsure.set_text(f"{name} is reading the engine's guide…")
            chats.append(chat := engine_review.Chat(address))

            def run():
                try:
                    answer = chat.ask([engine_launch.for_model(page, folder, programs, models[0], cards, limit) for limit in engine_review.LIMITS],
                                      lambda _: None)
                    notes, found = engine_launch.answered(answer)
                except Exception as exc:  # whatever an engine answers, the window goes on
                    notes, found = str(exc), ""
                GLib.idle_add(done, chat, name, notes, found)
            threading.Thread(target=run, daemon=True).start()

        def done(chat, name, notes, found):
            if not closed:
                write.set_sensitive(True)
                if not chat.cancelled:
                    if found:
                        editor.get_buffer().set_text(found)
                    unsure.set_text((f"Suggested by your local model, {name}. It can be wrong, so read it and compare it with the engine's guide."
                                     if found else f"{name} could not write a command.") + (f"\n{notes[:500]}" if notes else ""))
                    fit()
            return False

        def look():
            try:
                found = engine_launch.server(folders, (page, repo))
                first = free_port({"vllm": 8000, "pyroclast": 7878}.get(found.kind, 8080))
                built = [] if found.kind else sorted(str(p) for place in folders for p in engine_update.programs(place) if ".so" not in p.name)[:20]
            except Exception as exc:  # shown in the window
                GLib.idle_add(lambda: bool(closed or error.set_text(str(exc))) and False)
                return
            GLib.idle_add(looked, found, first, built)

        def looked(found, first, built):
            if not closed:
                known[0] = found
                programs.extend(built)
                port.set_value(first)
                where.set_text(f"Chat programs reach the model at this port on this computer. {first} is free; keep it if you have no reason for another one.")
                values.set_visible(bool(found.kind))
                own.set_visible(not found.kind)
                several.set_visible(found.kind == "vllm" and len(counts) > 1)
                if not found.kind:
                    command = engine_launch.guess(page, folder, programs)
                    editor.get_buffer().set_text(command)
                    unsure.set_text(f"The app does not know {page}, so this command is a guess. Compare it with the engine's guide." if command else
                                    f"The app does not know {page}. Write the command that starts it; the engine's guide tells how.")
                    if folders and (able := helper()):
                        write.set_label(f"Let {able[0]} write it")
                        write.set_visible(True)
                    if repo:
                        aid.append(button("Open the engine's page", lambda: self.open_page(repo), "quiet"))
                changed()
            return False

        def response(_, result):
            if result == Gtk.ResponseType.REJECT:
                show(now[0] - 1)
                return
            if result != Gtk.ResponseType.OK:
                dialog.destroy()
                return
            remedy.set_visible(False)
            try:
                if now[0] < len(titles) - 1:
                    show(proceed())
                    return
                if self.tuning or self.pending[0]:
                    raise ValueError(BUSY_TUNING if self.tuning else "Another engine is starting. Wait until it runs, then try again.")
                if why := port_problem() or engine_launch.problem(script()):
                    raise ValueError(why)
                path = engine_launch.save(new_launcher_place(), page, models[0], script())
            except ValueError as exc:
                error.set_text(str(exc))
                fit()
                return
            except OSError as exc:
                error.set_text(f"Could not save the launcher: {exc}")
                fit()
                return
            dialog.destroy()
            self.add_launcher(path, page, guide=False)
            if path in IMPORTS:
                self.change(path, agreed=agreed)

        def gone(_):
            closed.append(True)
            for chat in chats:
                chat.cancel()
        dialog.connect("destroy", gone)
        dialog.connect("response", response)
        show(0)
        changed()
        dialog.present()
        threading.Thread(target=look, daemon=True).start()

    def first_launcher(self, engine):
        """The guide to an engine's first launcher: what one is, and two ways to get it."""
        if engine not in CATEGORIES or any(family(key) == engine for key in IMPORTS):
            return
        self.guided = engine
        dialog, content, _ = self.form(f"Set up {engine}", "")
        dialog.get_widget_for_response(Gtk.ResponseType.OK).set_visible(False)
        dialog.get_widget_for_response(Gtk.ResponseType.CANCEL).set_label("Later")
        dialog.set_default_size(560, -1)
        about = label(f"{engine} is in your list. Next it needs a launcher: a small Bash script that starts it with one model. "
                      "Afterwards you start the model here with one click.", "subtle")
        about.set_wrap(True)
        about.set_max_width_chars(64)
        content.append(about)

        def choice(icon, title, text, action):
            line = box(gap=14)
            sign = Gtk.Image.new_from_icon_name(icon)
            sign.set_pixel_size(28)
            line.append(sign)
            words = box(True, 3)
            words.append(label(title, "strong"))
            note = label(text, "subtle")
            note.set_wrap(True)
            note.set_max_width_chars(54)
            words.append(note)
            line.append(words)
            item = Gtk.Button(child=line)
            item.add_css_class("choice")
            item.update_property([Gtk.AccessibleProperty.LABEL], [title])

            def clicked(_):
                dialog.destroy()
                action(engine)
            item.connect("clicked", clicked)
            content.append(item)
        choice("document-new-symbolic", "Create a launcher", "Choose your model, its settings and a port. The app writes the script and starts it.",
               self.create_launcher)
        choice("document-open-symbolic", "Import a launcher", "Use a .sh script that you have. It stays where it is and is not changed.", self.import_launcher)
        dialog.connect("response", lambda *_: dialog.destroy())
        dialog.present()

    guided = ""  # the engine whose first launcher the guide is about

    def launcher_ready(self, key):
        """The end of the guide: start the first launcher, or look at it first."""
        port = engine_process.launcher_port(key, MODELS)
        length = self.lengths.get(key) or next(iter(context_setting(key)[1]), 0)
        name, details = profile(key)
        facts = [f"Model: {name}" + (f"  ·  {details}" if details else ""), f"Script: {key.replace(str(Path.home()), '~')}", f"Port: {port or 'known once it runs'}"]
        if length:
            facts.append(f"Context: {length:,} tokens")
        self.ask(f"{family(key)} is ready", "\n".join(facts) + "\n\nIt starts in a terminal window, where you see what the engine says. Loading a large model can take "
                 "some minutes.\nThe pencil on its card changes the name and the context length, the gauge finds its fastest settings.",
                 "Start now", lambda: self.change(key))

    def add_launcher(self, path, engine, guide=True):
        try:
            save_imports(load_imports() | {path})
            edit_categories(lambda _, assigned: assigned.update({path: engine}))
        except (OSError, ValueError) as exc:
            self.refresh(force=True)
            self.status.set_text(f"Could not save launchers: {exc}")
            return
        self.selected = engine
        self.refresh(force=True)
        self.status.set_text(f"Imported into {engine}: {Path(path).name}")
        guided, self.guided = self.guided, ""
        if guided == engine and guide:
            self.launcher_ready(path)

    def setup_detected(self):
        """Offer to turn a discovered local engine into the first managed engine."""
        found = getattr(self, "discovery", None)
        if not found or not found.ready or IMPORTS or CATEGORIES:
            return
        models = f"\nModels: {', '.join(found.models)}" if found.models else ""
        self.ask("Set up detected engine?",
                 f"Engine: {found.name}\nFolder: {found.folder}\nLauncher: {found.launcher}{models}\n\n"
                 "This adds the engine and imports the existing launcher. It does not change the launcher or stop the engine.",
                 "Set up", lambda: self.save_detected(found))

    def save_detected(self, found):
        """Persist a confirmed discovery using the normal engine and launcher files."""
        previous = load_imports()
        try:
            save_imports(previous | {found.launcher})
            saved = save_engine(None, found.name, found.folder, None, launcher=found.launcher)
        except (OSError, ValueError) as exc:
            try:
                save_imports(previous)
            except OSError:
                pass
            self.status.set_text(f"Could not set up engine: {exc}")
            return
        # The running engine can supply the initial choice; an explicit choice wins.
        if (getattr(self, "manual_slots", 0) and takes_slots(found.launcher)
                and found.launcher not in self.slots):
            self.choose_slots(found.launcher, self.manual_slots)
        self.discovery = None
        self.selected = saved
        self.refresh(force=True)
        self.status.set_text(f"Added {saved} and imported {Path(found.launcher).name}.")

    def form(self, title, action):
        """Dialog with an error line. Returns (dialog, content, error label)."""
        dialog = Gtk.Dialog(transient_for=self.window, modal=True, title=title, default_width=480)
        dialog.add_css_class("panel")
        dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        dialog.add_button(action, Gtk.ResponseType.OK).add_css_class("suggested-action")
        dialog.set_default_response(Gtk.ResponseType.OK)
        content = box(True, 12, 20)
        dialog.get_content_area().append(content)
        content.append(label(title, "strong"))
        error = label("", "accent")
        error.set_wrap(True)
        error.set_max_width_chars(50)
        return dialog, content, error

    def assign_engine(self, key):
        dialog, content, error = self.form("Choose engine", "Save")
        script = label(key, "subtle")
        script.set_wrap(True)
        script.set_wrap_mode(2)
        script.set_max_width_chars(50)
        content.append(script)
        names = [*engine_names(), OTHER]
        options = [f"Detect automatically ({detected_family(key)})", *names]
        picker = Gtk.DropDown.new_from_strings(options)
        picker.update_property([Gtk.AccessibleProperty.LABEL], ["Engine"])
        if key in ASSIGNED and ASSIGNED[key] in names:
            picker.set_selected(names.index(ASSIGNED[key]) + 1)
        content.append(picker)

        def add():
            dialog.destroy()
            self.edit_engine(launcher=key)
        new = button("Add new engine…", add)
        new.set_halign(Gtk.Align.START)
        content.append(new)
        content.append(error)

        def response(_, result):
            if result != Gtk.ResponseType.OK:
                dialog.destroy()
                return
            index = picker.get_selected()

            def change(_, assigned):
                assigned.pop(key, None)
                if index:
                    assigned[key] = names[index - 1]
            try:
                edit_categories(change)
            except (OSError, ValueError) as exc:
                error.set_text(str(exc))
                return
            dialog.destroy()
            self.selected = family(key)
            self.refresh(force=True)
            self.status.set_text(f"{Path(key).name} is now in {self.selected}.")
        dialog.connect("response", response)
        dialog.present()

    def add_engine(self):
        """Ask where the engine is: on this computer, or on GitHub."""
        dialog, content, _ = self.form("Add engine", "")
        dialog.get_widget_for_response(Gtk.ResponseType.OK).set_visible(False)

        def choice(icon, title, about, action):
            line = box(gap=14)
            sign = Gtk.Image.new_from_icon_name(icon)
            sign.set_pixel_size(28)
            line.append(sign)
            words = box(True, 3)
            words.append(label(title, "strong"))
            note = label(about, "subtle")
            note.set_wrap(True)
            note.set_max_width_chars(48)
            words.append(note)
            line.append(words)
            item = Gtk.Button(child=line)
            item.add_css_class("choice")
            item.update_property([Gtk.AccessibleProperty.LABEL], [title])

            def clicked(_):
                dialog.destroy()
                action()
            item.connect("clicked", clicked)
            content.append(item)
        choice("folder-symbolic", "On this computer", "Choose the folder of an engine you already have.", self.edit_engine)
        choice("folder-download-symbolic", "From GitHub",
               "Paste its address. Your running model helps to check how it is built, and the app builds it where you want." if CATEGORIES else
               "New to this? Start here. Tokenburner downloads an engine and builds it for you.", self.get_engine)
        dialog.connect("response", lambda *_: dialog.destroy())
        dialog.present()

    def get_engine(self, address=""):
        """Ask for the address of a repository and look at it.

        The first engine needs no model: the app builds it by its own rules. Later ones need a running model that helps.
        """
        first = not CATEGORIES
        dialog, content, error = self.form("Set up your first engine" if first else "Get an engine from GitHub", "Continue")
        go = dialog.get_widget_for_response(Gtk.ResponseType.OK)

        def words(text):
            item = label(text, "subtle")
            item.set_wrap(True)
            item.set_max_width_chars(56)
            return item
        entry = Gtk.Entry(text=address, placeholder_text="https://github.com/ggml-org/llama.cpp", activates_default=True)
        entry.update_property([Gtk.AccessibleProperty.LABEL], ["GitHub address"])
        usual = None
        if first:
            go.add_css_class("go")
            own = address not in ("", engine_build.FIRST)
            content.append(words("An engine is the program that runs AI models on your computer. Tokenburner downloads one and builds it for you."))
            usual = Gtk.CheckButton(label="llama.cpp, recommended for your first engine", active=not own)
            other = Gtk.CheckButton(label="Another engine from GitHub", group=usual, active=own)
            about = words("Works with most computers and with the many models in the GGUF format.")
            about.set_margin_start(28)
            entry.set_margin_start(28)
            entry.set_visible(own)
            entry.set_placeholder_text("https://github.com/…")

            def picked(_):
                entry.set_visible(other.get_active())
                error.set_text("")
                if other.get_active():
                    entry.grab_focus()
            other.connect("toggled", picked)
            for item in usual, about, other, entry:
                content.append(item)
            content.append(words("When you continue, the app checks what your computer has for this. Nothing is downloaded or installed yet."))
        else:
            content.append(label("GitHub address", "subtle"))
            content.append(entry)
            content.append(words("When you continue, the app reads how the engine is built and checks your computer for the tools. Nothing is built or installed yet."))
            go.set_sensitive(False)
            content.append(self.helper("read the engine's guide and check the build command", lambda *_: go.set_sensitive(True), required=True)[0])
        content.append(error)
        closed = []

        def shown(plan, problem):
            if not closed:
                dialog.set_sensitive(True)
                if plan and first and (why := engine_build.obstacle(plan, gpu_makers(), str(Path.home()))):
                    usual.set_active(True)
                    problem = (f"{why} Start with llama.cpp, which is chosen now."
                               + ("" if engine_build.command(plan) else f" Once it runs a model, that model can help you add {plan.name}."))
                    plan = None
                error.set_text(problem)
                if plan:
                    dialog.destroy()
                    self.build_engine(plan, first)
            return False

        def look(text):
            try:
                GLib.idle_add(shown, engine_build.look(text), "")
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                GLib.idle_add(shown, None, str(exc))

        def response(_, result):
            if result != Gtk.ResponseType.OK:
                dialog.destroy()
                return
            error.set_text("Looking at the repository…")
            dialog.set_sensitive(False)
            threading.Thread(target=look, args=(engine_build.FIRST if first and usual.get_active() else entry.get_text(),), daemon=True).start()
        dialog.connect("destroy", closed.append)
        dialog.connect("response", response)
        dialog.present()

    def build_engine(self, plan, first=False, failed=None):
        """What a repository needs, where to put it and how it is built. The user decides.

        first: for somebody's first engine; the app decides, and the choices are under Details.
        failed: the job of an earlier try, whose download is used again.
        """
        dialog, content, error = self.form(f"Build {plan.name}", "Download and build")
        dialog.set_default_size(640, -1)
        area = dialog.get_content_area()
        area.remove(content)
        page = Gtk.ScrolledWindow(propagate_natural_height=True, max_content_height=600 if first else 500)  # fits a small screen, whatever the model writes
        page.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        page.set_child(content)
        area.append(page)
        foot = box(True, 8, 20)
        foot.set_margin_top(4)
        area.append(foot)
        go = dialog.get_widget_for_response(Gtk.ResponseType.OK)
        address = plan.url + (f"/tree/{plan.branch}" if plan.branch else "")
        proposal = failed["folder"] if failed else str(new_engine_place() / plan.name)
        tried = failed["tried"] if failed else []
        whole, summary = content, label("", "subtle")
        if first:
            if not failed:
                proposal = str(engine_build.free_folder(Path(proposal)))
            summary.set_wrap(True)
            summary.set_wrap_mode(2)
            summary.set_max_width_chars(74)
            whole.append(summary)
            content = box(True, 10)  # the choices, for Details
            content.set_margin_top(8)
        content.append(label(address, "subtle"))
        place = box(gap=8)
        folder = Gtk.Entry(text=proposal, hexpand=True)
        folder.update_property([Gtk.AccessibleProperty.LABEL], ["Folder for the engine"])

        def choose_folder():
            chooser = Gtk.FileDialog(title="Choose where to put the engine's folder", accept_label="Select")
            now = Path(os.path.expanduser(folder.get_text().strip() or "~")).parent
            chooser.set_initial_folder(Gio.File.new_for_path(str(now if now.is_dir() else Path.home())))

            def chosen(_, result):
                try:
                    path = chooser.select_folder_finish(result).get_path()
                except GLib.Error as exc:
                    if not exc.matches(Gtk.DialogError.quark(), Gtk.DialogError.DISMISSED):
                        error.set_text(f"Cannot use this folder: {exc.message}")
                    return
                if path:
                    folder.set_text(str(Path(path) / plan.name))
            chooser.select_folder(dialog, None, chosen)
        content.append(label("Put it in", "subtle"))
        place.append(folder)
        place.append(button("Choose folder…", choose_folder))
        content.append(place)
        picker = None
        if plan.backends:
            content.append(label("Build it for", "subtle"))
            picker = Gtk.DropDown.new_from_strings([engine_build.BACKENDS[key] for key in plan.backends])
            picker.update_property([Gtk.AccessibleProperty.LABEL], ["Build it for"])
            picker.set_selected(plan.backends.index(engine_build.simple_backend(plan, gpu_makers(), proposal, failed["avoid"] if failed else ()) if first else
                                                    engine_build.best_backend(plan, gpu_makers()) or plan.backends[0]))
            content.append(picker)
        whole.append(label("What it needs", "subtle"))
        needs = box(True, 4)
        whole.append(needs)
        content.append(label("Build command, run in the engine's folder", "subtle"))
        command = Gtk.Entry(placeholder_text="Leave it empty to download only")
        command.update_property([Gtk.AccessibleProperty.LABEL], ["Build command"])
        content.append(command)
        server, chats, finders, closed, turn = [], [], [], [], [0]
        if not first:
            help_area, who = self.helper("check this command against the engine's guide", lambda *found: (server.append(found), check(), ask()))
            content.append(help_area)
        advice = label("")
        advice.set_wrap(True)
        advice.set_wrap_mode(2)
        advice.set_max_width_chars(74)
        advice.set_selectable(True)
        advice.set_valign(Gtk.Align.START)
        advice.set_visible(False)
        content.append(advice)
        other = [""]
        use = button("Use the model's command", lambda: (command.set_text(other[0]), use.set_visible(False)))
        use.set_halign(Gtk.Align.START)
        use.set_visible(False)
        content.append(use)

        def told(number, text, mine="", done=""):
            """Show what the model wrote, unless something else was asked since."""
            if not closed and number == turn[0]:
                advice.set_text(text + (f"\n\nIts command:\n{mine}" if mine else ""))
                advice.set_visible(bool(text))
                other[0] = mine
                use.set_visible(bool(mine))
                if done:
                    who.set_text(done)
            return False

        def ask():
            """Let the model compare the command with the engine's guide. Hangs up on a question that is still open."""
            if not server or closed:
                return
            (key, port), name = server[0], profile(server[0][0])[0]
            for chat in chats:
                chat.cancel()
            chats[:] = [chat := engine_review.Chat(port)]
            turn[0] += 1
            number, now, makers = turn[0], proposed[0], gpu_makers()
            found = engine_build.tools(plan, backend(), folder.get_text().strip() or "/")
            prompts = [engine_build.for_model(plan, backend(), found, now, makers, limit) for limit in engine_review.LIMITS]
            told(number, "", done=f"{name} is reading the engine's guide. You need not wait for it.")

            def run():
                try:
                    text, wanted = engine_build.advised(engine_review.ask_patiently(
                        chat, prompts, lambda text: GLib.idle_add(told, number, text)))
                    GLib.idle_add(told, number, text, "" if wanted == now else wanted, f"Advice from {name}. It can be wrong; the choice is yours.")
                except Exception as exc:  # whatever a server answers, the user can still decide
                    GLib.idle_add(told, number, "", "", f"No advice from {name}: {exc}")
            threading.Thread(target=run, daemon=True).start()

        def close(_):
            closed.append(True)
            for chat in (*chats, *finders):  # so the model does not write on for nobody
                chat.cancel()
        dialog.connect("destroy", close)
        notes = []
        if not plan.kind:
            notes.append("The app does not know how this one is built. "
                         + (f"It has {' and '.join(plan.setup)}. " if plan.setup else "")
                         + "Read its guide on GitHub, and enter the command it names, or download only.")
        elif any(name.endswith(".sh") for name in plan.setup):
            notes.append(f"It also has {' and '.join(n for n in plan.setup if n.endswith('.sh'))}. Its guide on GitHub may ask for that instead.")
        elif not plan.backends and plan.kind == "cmake":
            notes.append("Its guide on GitHub may name options for your graphics card. Add them to the command.")
        for text in notes if not first else ():
            note = label(text, "subtle")
            note.set_wrap(True)
            note.set_max_width_chars(74)
            content.append(note)
        site = button("Open its GitHub page", lambda: self.open_page(address), "quiet")
        site.set_halign(Gtk.Align.START)
        content.append(site)
        show = Gtk.CheckButton(label="Open the engine's folder when it is done")
        if first:
            content.append(show)
            more = Gtk.Expander(label="Details", child=content, expanded=True)
            more.connect("notify::expanded", lambda *_: fit())
            whole.append(more)
            go.add_css_class("go")
            whole.append(label("A terminal opens and shows the progress. Building can take a while; you can leave it alone.", "subtle"))
        else:
            foot.append(show)
        foot.append(label("Building runs code from this repository with your user's rights. Go on only if you trust it.", "subtle"))
        foot.append(error)
        proposed = [""]

        def fit():
            """Make a beginner's window as high as what it shows now."""
            def resize():
                if not closed:
                    dialog.set_default_size(640, dialog.measure(Gtk.Orientation.VERTICAL, 640)[1])
                return False
            if first:
                GLib.idle_add(resize)
                GLib.timeout_add(80, resize)  # new text has its final size only after it was drawn

        def backend():
            return plan.backends[picker.get_selected()] if picker else ""

        install, seeking, fetched = {"kits": set()}, set(), set()
        suggested, outcome = [""], [""]

        def fetch(text, kits):
            """Install packages in a terminal, and watch until they are there."""
            if install["kits"]:
                return
            file, script = engine_build.fetch(text)
            try:
                subprocess.Popen(engine_process.in_terminal(shutil.which, "Install tools", Path.home(), script), start_new_session=True)
            except OSError as exc:
                file.unlink(missing_ok=True)
                outcome[0] = str(exc)
                check()
                return
            since, outcome[0] = time.time(), ""
            install["kits"] = set(kits)
            check()

            def watch():
                state = engine_build.fetch_state(file, since)
                if closed:
                    return False  # the terminal goes on by itself
                if state == "run":
                    return True
                file.unlink(missing_ok=True)
                install["kits"] = set()
                left = [tool for tool in engine_build.tools(plan, backend(), folder.get_text().strip() or "/") if not tool.found and tool.package in kits]
                fetched.update(set(kits) - {tool.package for tool in left})
                suggested[0] = ""
                outcome[0] = "" if not left else "The install did not finish. Try again, or run the command yourself." if state == "failed" else \
                    "The install finished, but this is still missing. Your system's packages may be too old or not the right ones."
                check()
                ask()
                return False
            GLib.timeout_add(1000, watch)

        def seek(tools):
            """Let the model choose from the packages this system has. Installs nothing."""
            (key, port), names = server[0], []
            seeking.update(tool.package for tool in tools)
            outcome[0] = ""
            finder = engine_review.Chat(port)
            finders.append(finder)
            check()

            def found(text, problem):
                if not closed:
                    seeking.clear()
                    suggested[0], outcome[0] = text, problem
                    check()
                return False

            def run():
                try:
                    names.extend(engine_build.packages(tools))
                    picked = engine_build.chosen(engine_review.ask_patiently(
                        finder, [engine_build.for_packages(plan, tools, names)], lambda _: None), names) if names else []
                    GLib.idle_add(found, engine_build.install_command(picked), "" if picked else
                                  "No fitting packages were found for this system. Use the maker's guide below.")
                except Exception as exc:  # whatever a server answers
                    GLib.idle_add(found, "", f"{profile(key)[0]} could not help: {exc}")
            threading.Thread(target=run, daemon=True).start()

        def check(*_):
            """Look for the tools again."""
            clear(needs)
            kit = KITS.get(backend())
            summary.set_text(("The code is already downloaded. " if failed else "") + f"{plan.name} goes in {folder.get_text().replace(str(Path.home()), '~')}"
                             + (f" and will use {kit}." if kit else "."))
            found = engine_build.tools(plan, backend(), folder.get_text().strip() or "/")
            missing = [tool for tool in found if not tool.found]
            fresh = [tool for tool in found if tool.found and tool.package in fetched]
            there = label("✓  " + "  ·  ".join(f"{tool.label} ({tool.note})" if tool.note else tool.label
                                              for tool in found if tool.found and tool not in fresh))
            there.set_wrap(True)
            there.set_max_width_chars(70)
            needs.append(there)
            for tool in fresh:
                needs.append(label(f"✓  {tool.label}  ·  installed", "good"))
            for tool in missing:
                if tool.package and tool.package in (install["kits"] | seeking):
                    line = box(gap=8)
                    line.append(Gtk.Spinner(spinning=True))
                    line.append(label(f"{tool.label}  ·  " + ("the model is looking for its packages…" if tool.package in seeking else
                                                               "installing. The terminal asks for your password."), "accent"))
                    needs.append(line)
                else:
                    needs.append(label(f"✗  {tool.label}  ·  " + (f"{tool.note}, not enough" if tool.note else "missing"), "accent"))
            if install["kits"]:
                ready[0] = False
                show_action()
                return
            if outcome[0] and missing:
                note = label(outcome[0], "accent")
                note.set_wrap(True)
                note.set_max_width_chars(70)
                needs.append(note)
            known, pages = engine_build.how_to_install(missing)
            hard = [tool for tool in missing if tool.package in engine_build.FAMILIES]
            easy = {tool.package for tool in missing if tool.package} - {tool.package for tool in hard}
            offers = [(known, easy, "")] if known else []
            if suggested[0] and hard:
                offers.append((suggested[0], {tool.package for tool in hard}, f"Suggested by {profile(server[0][0])[0]}. Check it first; it can be wrong."))
            for text, kits, about in offers:
                if first:
                    item = button("Install what is missing", lambda text=text, kits=kits: fetch(text, kits), "go")
                    item.set_halign(Gtk.Align.START)
                    needs.append(item)
                    shown = label(f"This opens a terminal, which asks for your password and runs:\n{text}", "subtle")
                    shown.set_wrap(True)
                    shown.set_max_width_chars(70)
                    shown.set_selectable(True)
                    needs.append(shown)
                    continue
                if about:
                    needs.append(label(about, "subtle"))
                line = box(gap=8)
                shown = label(text, "commit", True)
                shown.set_selectable(True)
                shown.set_wrap(True)
                shown.set_max_width_chars(56)
                line.append(shown)
                line.append(button("Copy", lambda text=text: self.window.get_clipboard().set(text), "quiet"))
                item = button("Install" if about else "Fetch", lambda text=text, kits=kits: fetch(text, kits))
                item.set_tooltip_text("Run this command in a terminal. It asks for your password there.")
                line.append(item)
                needs.append(line)
            for name, url in pages.items():
                line = box(gap=8)
                line.append(button(f"How to install: {name}", lambda url=url: self.open_page(url), "quiet"))
                needs.append(line)
            if hard and server and not seeking and not suggested[0]:
                item = button("Fetch with the model's help", lambda: seek(hard))
                item.set_tooltip_text("The running model looks for the right packages. You see them before anything is installed.")
                item.set_halign(Gtk.Align.START)
                needs.append(item)
            if first and not known and any(tool.package for tool in missing) and not pages:
                needs.append(label("Install these with your system's software manager, then choose Check again.", "subtle"))
            if missing:
                again = button("Check again", check, "quiet")
                again.set_halign(Gtk.Align.START)
                needs.append(again)
            ready[0] = not missing
            lacking[0] = any(tool.package for tool in missing)
            show_action()

        def show_action(*_):
            building = command.get_text().strip()
            go.set_label("Download only" if not building else "Download and build" if ready[0] else "Build anyway")
            # Not with half of its tools; and a beginner's build without them would only fail.
            go.set_sensitive(not (building and (install["kits"] or first and lacking[0] and building == proposed[0])))
            if first and building and (ready[0] or not go.get_sensitive()):
                go.set_label("Build" if failed else "Download and build")
            fit()
        ready, lacking = [True], [False]

        def propose(*_):
            """The command for the chosen graphics card, unless the user wrote one."""
            if command.get_text() == proposed[0]:
                proposed[0] = engine_build.command(plan, backend())
                command.set_text(proposed[0])
            suggested[0] = outcome[0] = ""
            check()
            ask()
        command.connect("changed", show_action)
        if picker:
            picker.connect("notify::selected", propose)
        propose()

        def response(_, result):
            if result != Gtk.ResponseType.OK:
                dialog.destroy()
                return
            build = command.get_text().strip()
            try:
                again = bool(failed) and folder.get_text().strip() == failed["folder"]
                path = Path(failed["folder"]) if again else engine_build.check_folder(folder.get_text())
                if any(item["folder"] == str(path) for item in self.builds.values()):
                    raise ValueError("An engine is being built there already.")
                taken = {name.lower() for name in (*engine_names(), OTHER, *(item["name"] for item in self.builds.values()))}
                name = next(name for name in (plan.name, *(f"{plan.name} {n}" for n in range(2, 99))) if name.lower() not in taken)
                job, script = engine_build.begin(name, address, plan.branch, path, build, build != proposed[0], show.get_active(),
                                                 [*tried, backend()] if first else None,
                                                 "" if not again else "same" if tried and tried[-1] == backend() else "new")
                try:
                    subprocess.Popen(engine_process.in_terminal(shutil.which, f"Build {name}", Path.home(), script), start_new_session=True)
                except OSError:
                    job.unlink()
                    raise
            except (OSError, ValueError) as exc:
                error.set_text(str(exc))
                return
            dialog.destroy()
            self.watch_builds()
            self.status.set_text(f"{name} is being {'built' if build else 'downloaded'} in the terminal. " + ("When it is done, the app helps you choose a model." if first else
                                    "The app adds it to the list when it is done. You can keep using your models."))
        dialog.connect("response", response)
        dialog.present()

    def watch_builds(self):
        """Show the engines that are being built, and add those that are done."""
        try:
            found = engine_build.jobs()
        except OSError:
            return
        shown = {job: (item["name"], item["state"]) for job, item in found.items()}
        changed = shown != {job: (item["name"], item["state"]) for job, item in self.builds.items()}
        self.builds = found
        if self.busy or self.editing or any(isinstance(w, Gtk.Dialog) and w.get_visible() for w in Gtk.Window.list_toplevels()):
            return
        for job, item in found.items():
            if item["state"] in ("wait", "start", "build"):
                continue
            del self.builds[job]
            self.end_build(item, engine_build.forget(job))
            break  # one window at a time
        else:
            if changed:
                self.render()

    def end_build(self, item, output=""):
        name, folder, state = item["name"], item["folder"], item["state"]
        first = item.get("first", False)

        def add():
            try:
                with tempfile.TemporaryDirectory(prefix="tokenburner-") as temp:
                    icon = engine_icon.find(folder, engine_update.github(item["repo"])[0].rsplit("/", 1)[1], temp)
                    saved = save_engine(None, name, folder, icon or None, None, item["repo"])
                if item["own"]:
                    edit_categories(lambda categories, _: categories[saved].update(build=item["build"]))
            except (OSError, ValueError, GLib.Error) as exc:
                self.status.set_text(f"Could not add {name}: {exc}\nIt is in {folder}. Add it with Add engine…, On this computer.")
                return
            self.selected = saved
            self.refresh(force=True)
            if item["show"]:
                self.open_folder(folder)
            if first and item["build"]:
                self.guided = saved
                self.create_launcher(saved, f"{saved} is built and ready. Now it needs a model. The app writes a launcher for it: "
                                     "a small script that starts the engine with this model, with one click.")
            else:
                self.first_launcher(saved)
            GLib.timeout_add(200, lambda: self.chosen and self.chosen.grab_focus() and False)  # scrolls the list to it
            self.status.set_text(f"{saved} is {'built' if item['build'] else 'downloaded'} and in the list. It is in {folder}.\n"
                                 + ("Its icon comes from the repository; Edit engine… changes it. " if icon else "") + ("Next, choose a model for it." if first else "Next, import a launcher: a Bash script that starts it with a model."))
        if state == "done":
            add()
            return
        self.render()
        if first:
            self.first_failed(item, *(engine_build.cause(output) if state != "stopped" else ("stopped", "Its terminal was closed before it was done.")))
            return
        if state == "download-failed" or not Path(folder, ".git").exists():
            self.status.set_text(f"{name} was not downloaded" + (". The terminal says why." if state != "stopped" else ": its terminal was closed."))
            return
        self.ask(f"{name} was not built",
                 ("The build failed. The first line with “error” in its terminal usually tells why." if state == "build-failed" else
                  "The terminal was closed before the build was done.")
                 + f"\n\nThe code is in {folder}. You can add the engine to the list anyway: then Edit engine… and the notices about "
                 "new commits work, and you can build it there by hand. Nothing is deleted either way.", "Add anyway", add)

    def first_failed(self, item, kind, why):
        """Say in plain words why somebody's first engine was not built, and offer another try."""
        name, folder = item["name"], Path(item["folder"])
        plan = None
        if item["state"] != "download-failed" and (folder / ".git").exists():
            url, branch = engine_update.github(item["repo"])
            try:
                plan = engine_build.plan_at(engine_update.Source("", folder, url), "HEAD", url, branch)
            except (OSError, RuntimeError, subprocess.SubprocessError):
                pass  # the download was not complete
        tried = item["tried"]
        if plan and plan.backends and kind in ("", "tool"):
            other = engine_build.simple_backend(plan, gpu_makers(), folder, tried)
            if other and other not in tried:
                why += f"\n\nTry again builds it in another way, which may work: for {KITS[other]}."
        elif plan:
            tried = tried[:-1]  # the same way again; the cause was something else

        def again():
            if not plan:
                self.get_engine(item["repo"])
                return
            self.build_engine(plan, True, {"folder": str(folder), "tried": item["tried"], "avoid": tried})
        self.ask(f"{name} was not {'built' if plan else 'downloaded'}",
                 why + (f"\n\nWhat was downloaded stays in {folder}, and is used again." if plan else ""), "Try again", again)

    def edit_engine(self, old=None, launcher=None):
        """Add an engine category, or edit one that was added before."""
        dialog, content, error = self.form("Edit engine" if old else "Add engine", "Save" if old else "Add")
        content.append(label("Name", "subtle"))
        name = Gtk.Entry(text=old or "", placeholder_text="vLLM", activates_default=True)
        name.update_property([Gtk.AccessibleProperty.LABEL], ["Name"])
        content.append(name)
        content.append(label("Engine folder", "subtle"))
        words = Gtk.Entry(text=", ".join(CATEGORIES[old]["match"]) if old else "",
                          placeholder_text="~/llama.cpp", activates_default=True, hexpand=True)
        words.update_property([Gtk.AccessibleProperty.LABEL], ["Engine folder"])
        words.set_tooltip_text("Launchers that start something in this folder are put under this engine.\n"
                               "Program names work too, separated by commas. Empty: the engine's name is looked for.")
        proposed = [""]  # the name that came from the chosen folder
        corrected = [""]  # the main folder, if the user chose one inside it

        def choose_folder():
            chooser = Gtk.FileDialog(title="Choose the engine's folder", accept_label="Select")
            now = next((w.strip() for w in words.get_text().split(",") if w.strip().startswith("/")), "")
            chooser.set_initial_folder(Gio.File.new_for_path(now if os.path.isdir(now) else str(Path.home())))

            def chosen(_, result):
                try:
                    path = chooser.select_folder_finish(result).get_path()
                except GLib.Error as exc:
                    if not exc.matches(Gtk.DialogError.quark(), Gtk.DialogError.DISMISSED):
                        error.set_text(f"Cannot use this folder: {exc.message}")
                    return
                if not path or "," in path:
                    error.set_text("Choose a local folder without a comma in its path.")
                    return
                picked, path = path, str(engine_launch.main_folder(path))
                corrected[0] = path if path != picked else ""
                # The new folder takes the place of the old one; program names stay.
                rest = [w.strip() for w in words.get_text().split(",") if w.strip() and not w.strip().startswith(("/", "~"))]
                words.set_text(", ".join([path, *rest]))
                words.set_position(-1)
                error.set_text("")
                if name.get_text().strip() in ("", proposed[0]):
                    name.set_text(Path(path).name)
                    proposed[0] = Path(path).name
                if not repo.get_text().strip():
                    repo.set_text(engine_update.origin(path))
            chooser.select_folder(dialog, None, chosen)
        place = box(gap=8)
        place.append(words)
        place.append(button("Choose folder…", choose_folder))
        content.append(place)
        about = label("", "subtle")
        about.set_wrap(True)
        about.set_wrap_mode(2)
        about.set_max_width_chars(56)
        content.append(about)

        def look(*_):
            """Tell whether the app finds the engine's program in the folder."""
            folders = [os.path.expanduser(w.strip()) for w in words.get_text().split(",") if w.strip().startswith(("/", "~"))]
            there = [folder for folder in folders if os.path.isdir(folder)]
            kind, _ = engine_launch.program(there, (name.get_text(), repo.get_text())) if there else ("", "")
            for style_class in "good", "accent", "subtle":
                about.remove_css_class(style_class)
            about.add_css_class("good" if kind else "accent" if there else "subtle")
            moved = "\nYou chose a folder inside the engine, so the app took its main folder." if corrected[0] and corrected[0] in there else ""
            about.set_text(f"✓  Found the program of {({'llama': 'llama.cpp', 'pyroclast': 'Pyroclast', 'vllm': 'vLLM'})[kind]}.{moved}" if kind else
                           "No program of llama.cpp, Pyroclast or vLLM was found here. Is this the engine's main folder, and is it built? "
                           "If it is another engine, you can add it; you then enter its start command yourself." + moved if there else
                           "Choose the engine's main folder, for example ~/llama.cpp. You need not look for a bin folder inside it.")
            GLib.timeout_add(80, fit)  # new text has its final size only after it was drawn

        def fit():
            if dialog.get_visible():
                dialog.set_default_size(480, dialog.measure(Gtk.Orientation.VERTICAL, 480)[1])
            return False
        content.append(label("GitHub repository (optional)", "subtle"))
        repo = Gtk.Entry(text=CATEGORIES[old].get("repo", "") if old else "",
                         placeholder_text="https://github.com/owner/engine", activates_default=True)
        repo.update_property([Gtk.AccessibleProperty.LABEL], ["GitHub repository"])
        repo.set_tooltip_text("Where the engine came from. The app looks there for new commits once an hour.\n"
                              "Add /tree/ and a name for another branch. Empty: no update notices.")
        content.append(repo)
        for field in words, name, repo:
            field.connect("changed", look)
        look()
        content.append(label("Monitor page (optional)", "subtle"))
        monitor = Gtk.Entry(text=CATEGORIES[old].get("monitor", "") if old else "",
                            placeholder_text="http://localhost:{port}/metrics", activates_default=True)
        monitor.update_property([Gtk.AccessibleProperty.LABEL], ["Monitor page"])
        monitor.set_tooltip_text("A web page to watch this engine, if it is not the engine's main page. {port} stands for the port\n"
                                 "the engine runs on. The Monitor button appears when the page answers.")
        content.append(monitor)
        content.append(label("Logo", "subtle"))
        line = box(gap=10)
        content.append(line)
        icons = box(gap=4)
        for picture in sorted(ENGINE_ICONS.glob("*.svg")):
            image = Gtk.Image.new_from_file(str(picture))
            image.set_pixel_size(34)
            item = Gtk.Button(child=image)
            for kind in ("quiet", "icon"):
                item.add_css_class(kind)
            item.set_tooltip_text(picture.stem.capitalize())
            item.update_property([Gtk.AccessibleProperty.LABEL], [f"Use the {picture.stem} icon"])
            item.connect("clicked", lambda _, path=str(picture): pick(path))
            icons.append(item)
        content.append(label("Or use one of these", "subtle"))
        content.append(icons)
        content.append(error)
        logo = {"source": None}  # None: unchanged, "": no logo

        def show():
            clear(line)
            if logo["source"]:
                image = Gtk.Image.new_from_file(logo["source"])
                image.set_pixel_size(48)
            else:
                image = emblem(old if old and logo["source"] is None else OTHER, 48)
            line.append(image)
            line.append(button("Choose picture…", choose))
            if logo["source"] or (old and logo["source"] is None and CATEGORIES[old]["logo"]):
                line.append(button("Clear", lambda: pick("")))

        def pick(source):
            logo["source"] = source
            error.set_text("")
            show()

        def choose():
            chooser = Gtk.FileDialog(title="Choose a logo")
            pictures = Gtk.FileFilter()
            pictures.set_name("Pictures")
            pictures.add_pixbuf_formats()
            filters = Gio.ListStore.new(Gtk.FileFilter)
            filters.append(pictures)
            chooser.set_filters(filters)

            def chosen(_, result):
                try:
                    path = chooser.open_finish(result).get_path()
                    GdkPixbuf.Pixbuf.new_from_file_at_scale(path or "", 48, 48, True)
                except GLib.Error as exc:
                    if not exc.matches(Gtk.DialogError.quark(), Gtk.DialogError.DISMISSED):
                        error.set_text(f"Cannot use this picture: {exc.message}")
                    return
                pick(path)
            chooser.open(dialog, None, chosen)
        show()

        def response(_, result):
            if result != Gtk.ResponseType.OK:
                dialog.destroy()
                return
            address = repo.get_text().strip()
            match = [os.path.abspath(os.path.expanduser(w.strip())) for w in words.get_text().split(",")
                     if w.strip().startswith(("/", "~"))]
            try:
                source = watched_source(name.get_text(), match, address)
            except ValueError as exc:
                error.set_text(str(exc))
                return

            def save(problem=""):
                if closed:
                    return False
                dialog.set_sensitive(True)
                try:
                    if problem:
                        raise ValueError(problem)
                    saved = save_engine(old, name.get_text(), words.get_text(), logo["source"], launcher, address, monitor.get_text())
                except (OSError, ValueError, GLib.Error) as exc:
                    error.set_text(str(exc))
                    return False
                dialog.destroy()
                self.selected = saved
                self.refresh(force=True)
                self.status.set_text(f"Saved engine: {saved}")
                if not old:
                    self.first_launcher(saved)
                return False

            def look():
                try:
                    engine_update.fetch(source)
                    problem = ""
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    problem = f"Cannot read {address}. Check the address and the connection, or leave it empty.\n{exc}"
                GLib.idle_add(save, problem)
            before = CATEGORIES[old] if old else {}
            if source and (address, match) != (before.get("repo", ""), [w for w in before.get("match", ()) if w.startswith("/")]):
                error.set_text("Looking at the repository…")
                dialog.set_sensitive(False)
                threading.Thread(target=look, daemon=True).start()
            else:
                save()
        closed = []
        dialog.connect("destroy", closed.append)
        dialog.connect("response", response)
        dialog.present()

    def select(self, name):
        self.selected = name
        self.render()
        self.scroll.get_vadjustment().set_value(0)

    def ask(self, title, details, action, confirm, kind="suggested-action"):
        dialog = Gtk.Dialog(transient_for=self.window, modal=True, title=title, default_width=600)
        if confirm is not None:
            dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        accept = dialog.add_button(action, Gtk.ResponseType.OK)
        accept.add_css_class(kind)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        content = box(True, 14, 20)
        dialog.get_content_area().append(content)
        heading = label(title, "strong")
        heading.set_wrap(True)
        content.append(heading)
        text = label(details)
        text.set_wrap(True)
        text.set_wrap_mode(2)
        text.set_selectable(True)
        text.set_valign(Gtk.Align.START)
        scroll = Gtk.ScrolledWindow(min_content_height=100, max_content_height=480, propagate_natural_height=True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_child(text)
        content.append(scroll)

        def response(_, result):
            dialog.destroy()
            if result == Gtk.ResponseType.OK and confirm:
                confirm()
        dialog.connect("response", response)
        dialog.present()

    def work(self, message, job, done):
        self.busy = True
        self.panel.set_sensitive(False)
        self.status.set_text(message)

        def finish(result, error):
            self.busy = False
            self.panel.set_sensitive(True)
            self.refresh(force=True)
            self.status.set_text(error or "")
            if not error:
                done(result)

        def run():
            try:
                result = job()
            except Exception as exc:
                GLib.idle_add(finish, None, str(exc))
            else:
                GLib.idle_add(finish, result, None)
        threading.Thread(target=run, daemon=True).start()

    def change(self, target, stopping=(), agreed=()):
        """Stop the launchers in stopping, or for a target everything that runs, then start target.

        agreed: the launchers that the user has already agreed to stop.
        """
        if self.tuning:
            self.status.set_text(BUSY_TUNING)
            return
        stopping = stopping or tuple(self.running)
        if not stopping:
            self.launch(target)
            return
        known = {key: self.running[key] for key in stopping if key in self.running}

        def stop():
            if target and not available(target):
                raise RuntimeError("The launcher is missing.")
            for key in known:
                if left := engine_process.stop(key):
                    raise RuntimeError(f"{profile(key)[0]} did not stop completely (PID {', '.join(map(str, left))}). Check its terminal.")
            if target:
                time.sleep(UNLOAD_SECONDS)

        def go():
            self.work(f"Stopping engine, then waiting {UNLOAD_SECONDS} seconds for its memory…" if target else "Stopping engine…", stop, lambda _: self.launch(target) if target else self.status.set_text("Engine stopped."))
        if set(known) <= set(agreed):
            go()
            return
        what = self.stopping_text(known)
        self.ask(f"Switch to {describe(target)}?" if target else "Stop engine?",
                 f"This stops:\n{what}\n\nRequests it is answering now are interrupted.", "Switch" if target else "Stop", go)

    def environment(self, key, tuned=True):
        """What the app hands to a launcher: slots and context length as chosen, and what tuning found while it still holds."""
        env = {name: str(self.slots[key]) for name in SLOT_SETTINGS} if key in self.slots and takes_slots(key) else {}
        if key in self.lengths and (name := context_setting(key)[0]):
            env[name] = str(self.lengths[key])
        if tuned and key in self.tuned and self.tuned[key].get("fingerprint") == fingerprint(key):
            env.update(engine_tune.environment(self.tuned[key]["settings"]))
        return env

    def launch(self, key):
        if self.tuning:
            self.status.set_text(BUSY_TUNING)
            return
        if self.pending[0] or not available(key):
            self.status.set_text("Cannot start: the launcher is missing or another one is starting.")
            return
        port = engine_process.launcher_port(key, MODELS)
        if port and (user := engine_process.port_user(port)):
            self.status.set_text(f"Cannot start: port {port} is in use by {user}.")
            return
        try:
            subprocess.Popen(engine_process.in_terminal(
                shutil.which, describe(key), Path(key).parent, engine_launch.command(key, engine_process.MARK, self.environment(key))),
                cwd=Path(key).parent, start_new_session=True)
        except OSError as exc:
            self.status.set_text(str(exc))
            return
        self.served.discard(key)
        self.pending = (key, time.monotonic() + 20)
        self.refresh(force=True)
        self.status.set_text(LOADING)


def main():
    app = EngineApp()
    code = app.run()
    if app.again:
        os.execv(sys.executable, [sys.executable, str(APP_DIR / "tokenburner.py")])
    return code


if __name__ == "__main__":
    raise SystemExit(main())
