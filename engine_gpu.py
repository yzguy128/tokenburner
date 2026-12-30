"""Read common launcher defaults without sourcing or executing shell code."""
import json
import re
from pathlib import Path

from engine_model import scripts_of


UNKNOWN = (0, "Unknown")
SINGLE = (1, "")
TP = "Tensor Parallel"
LAYER = "Layer Split"


def config_layout(path):
    try:
        config = json.loads(path.read_text())
        devices = config["gpu"]
        args = config.get("args", [])
        if not isinstance(devices, list) or not devices:
            return UNKNOWN
        if len(devices) == 1:
            return SINGLE
        if "--tensor-parallel" in args and int(args[args.index("--tensor-parallel") + 1]) > 1:
            return len(devices), TP
        return len(devices), "Peer Cache" if "--peer-device" in args else LAYER
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return UNKNOWN


def script_layout(path: Path, models: Path, overrides=None):
    try:
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            return UNKNOWN
        source = path.read_text()
    except (OSError, UnicodeError):
        return UNKNOWN
    # Resolve simple assignments and ${NAME:-default} forms only.
    values = dict(overrides or {})

    def expand(text):
        return re.sub(r"\$\{(\w+)(?::-([^}]*))?\}|\$(\w+)",
                      lambda m: values.get(m[1] or m[3], m[2] if m[2] is not None else m[0]), text)

    lines = []
    for line in source.replace("\\\n", " ").splitlines():
        line = re.split(r"(?:^|\s)#", line.strip(), 1)[0]
        if not line or line.startswith(("echo ", "printf ")):
            continue
        line = expand(line.replace('"', "").replace("'", ""))
        if line.startswith("unset "):
            for name in line.split()[1:]:
                values.pop(name, None)
        for key, value in re.findall(r"(?:^|\s)(\w+)=([^\s;()]+)", line):
            values[key] = value
        lines.append(line)
    text = "\n".join(lines)
    config = re.search(r"--config[= \t]+([^\s;()]+\.json)\b", text)
    if config:
        return config_layout(path.parent / config[1])

    def flag(names):
        match = re.search(r"(?:^|[\s(])(?:" + names + r")[= \t]+([^\s;()]+)", text)
        return match[1] if match else ""

    devices = flag("--gpu|--gpus|--device|-dev")
    visible = next((values[k] for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                                         "CUDA_VISIBLE_DEVICES") if k in values), "")
    split = flag("--split-mode|-sm")
    mode = flag("--gpu-mode")
    weights = flag("--tensor-split|-ts")
    width = flag("--tp|--tensor-parallel|--tensor-parallel-size|-tp")
    if split == "none" or (values.get("TP") == "0" and "--tp " in text):
        return SINGLE
    if width.isdecimal() and len(width) <= 2 and int(width):
        return (int(width), TP) if int(width) > 1 else SINGLE
    cards = (devices or visible or weights).count(",") + 1
    if mode in ("tensor", "tp"):
        return max(2, cards), TP
    if mode in ("split", "layer"):
        return max(2, cards), LAYER
    if mode == "peer":
        return max(2, cards), "Peer Cache"
    if mode == "pool":
        return max(2, cards), "Pool"
    if values.get("LLAMA_TP") == "1" or split in ("tensor", "tp"):
        return max(2, (devices or visible or weights).count(",") + 1), TP
    if split == "layer" or (weights and not split) or "--layer-split " in text:
        return max(2, (weights or devices or visible).count(",") + 1), LAYER
    if split == "row":
        return max(2, (weights or devices or visible).count(",") + 1), "Row Split"
    if re.fullmatch(r"[A-Za-z]+\d+(?:,[A-Za-z]+\d+)+", devices) and not split and values.get("LLAMA_TP") != "0":
        return cards, LAYER  # names like CUDA0,CUDA1 are llama.cpp's, which splits by layer unless told otherwise
    if re.fullmatch(r"(?:[A-Za-z]+:?)?\d+", devices or visible) or values.get("LLAMA_TP") == "0":
        return SINGLE
    return UNKNOWN


def launcher_layout(path, models):
    """GPU count and mode of a launcher, also when a script or an engine profile it hands over to sets them."""
    try:
        if Path(path).stat().st_size > 1024 * 1024:
            return UNKNOWN
        for script, given, lines in scripts_of(path, models):
            found = script_layout(script, models, given)
            if found[0]:
                return found
            for cwd, words in lines:
                for word in words:
                    if word.endswith(".json") and "$" not in word:
                        found = next((f for f in (config_layout(Path(folder, word)) for folder in (cwd, script.parent, models)) if f[0]), UNKNOWN)
                        if found[0]:
                            return found
    except (OSError, UnicodeError):
        pass
    return UNKNOWN
