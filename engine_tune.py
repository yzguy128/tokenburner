"""Find the fastest settings for one launcher, by restarting its engine with one change at a time and measuring.

Run as a program, `engine_tune.py run <state file>` does the work in a terminal of its own. It writes down every finished
step, so it goes on where it was after the app, the engine or the computer was restarted. Launcher scripts are never
changed: settings reach them as environment variables. Only settings from the fixed list below are ever tried. The model
that is being tuned sees every result and proposes the next test, but what is kept is decided by the measurements.
"""
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import engine_launch
import engine_process
from engine_review import spoken

MOST_TESTS = 10  # settings tried in one go
SIZES = 1024, 4096, 16384  # tokens of the prompts
ROUNDS = 3
RECORD = "record{:06d}: alpha beta gamma delta epsilon zeta eta theta.\n"  # about 14 tokens
WORDS = "Amber Birch Copper Delta Elm Fox Gold Harbor Ivy June Kite Lemon Maple North Ocean Pine".split()
WRITE = ("{}: write a detailed tutorial on implementing a binary search tree in Python, with tests, examples and "
         "explanations of deletion and traversal.")
LEAST_GAIN = .02  # less than this is not told from chance
LOADING = 1200  # seconds an engine may take to load
OPTIONS = "TOKENBURNER_OPTIONS"  # a script that uses it passes more options on to the engine


@dataclass(frozen=True)
class Setting:
    name: str      # an environment variable, or an option of the engine
    usual: str     # what the engine does without it
    values: tuple  # the others to try
    about: str
    pair: bool = False  # only with two or more cards
    flags: tuple = ()   # options with the same meaning: where a script has one, the variable does nothing


PYROCLAST = (
    Setting("PYROCLAST_BESIDE", "1", ("2", "0"), "prefill: experts run beside linear attention (0: one after the other, 2: the shared expert too)", True),
    Setting("PYROCLAST_READ_AHEAD", "3", ("1", "2", "0"), "decode: read the next weights while a pass waits (1: for the CPU, 2: for the other card, 3: both, 0: never)"),
    Setting("PYROCLAST_EXPERT_TAILS", "1", ("0",), "prefill: small expert groups get tiles of their own size", True),
    Setting("PYROCLAST_GDP_TP", "1", ("0",), "prefill: linear attention is split over the cards (0: both compute all of it)", True),
    Setting("PYROCLAST_SHARED_TP", "1", ("0",), "prefill: the shared expert is split over the cards (0: both compute all of it)", True),
    Setting("PYROCLAST_SHARE_HALVES", "1", ("0",), "decode: each card computes half of the shared expert (0: both compute all of it)", True),
    Setting("PYROCLAST_BESIDE_ATTENTION", "1", ("0",), "prefill: experts also run beside attention (0: one after the other)", True),
    Setting("PYROCLAST_CHAINS", "31", ("0",), "decode: small steps share one launch (0: one launch each)"),
    Setting("PYROCLAST_TP_INBOX", "vram", ("host",), "the cards write into each other's memory (host: by way of RAM)", True),
    Setting("PYROCLAST_AHEAD", "1", ("0",), "prefill: matrix kernels load their next step while they multiply"),
    Setting("PYROCLAST_RARE", "1", ("0",), "decode: the draft head also guesses rare words"),
    Setting("PYROCLAST_HEAD_TP", "1", ("0",), "the output projection is split over the cards (0: both compute all of it)", True),
)
LLAMA = (
    Setting("LLAMA_ARG_UBATCH", "512", ("1024", "2048", "256"), "prefill: tokens computed in one go", flags=("-ub", "--ubatch-size")),
    Setting("LLAMA_ARG_FLASH_ATTN", "auto", ("on", "off"), "flash attention", flags=("-fa", "--flash-attn")),
    Setting("LLAMA_ARG_SPLIT_MODE", "layer", ("row",), "how the cards share the model (layer: one after the other, row: both in every layer)", True,
            ("-sm", "--split-mode")),
)
VLLM = (
    Setting("--max-num-batched-tokens", "the engine's own", ("8192", "16384", "32768"), "prefill: tokens computed in one go", flags=("--max-num-batched-tokens",)),
)
SETTINGS = {"pyroclast": PYROCLAST, "llama": LLAMA, "vllm": VLLM}


def candidates(kind, cards, code):
    """[[name, value, about, usual]] to try for a launcher with this code. What the script sets itself is left alone."""
    found = []
    for item in SETTINGS.get(kind, ()):
        if item.pair and cards < 2 or any(re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", code) for flag in item.flags):
            continue
        if item.name.startswith("--"):
            if not re.search(r"\$\{?" + OPTIONS + r"\b", code):
                continue
        # NAME="${NAME:-1}" lets a value through, NAME=1 does not.
        elif any(not re.match(r'["\']?\$\{?' + item.name + r"\b", value) for value in re.findall(rf"(?<!\w){item.name}=(\S*)", code)):
            continue
        found += [[item.name, value, item.about, item.usual] for value in item.values]
    # Every setting once before second values: the first value of each is the most promising.
    first = {name: value for name, value, *_ in reversed(found)}
    return [c for c in found if first[c[0]] == c[1]] + [c for c in found if first[c[0]] != c[1]]


def environment(settings):
    """The environment variables that hand settings to a launcher."""
    options = [word for name, value in settings.items() if name.startswith("--") for word in (name, value)]
    return {**{name: value for name, value in settings.items() if not name.startswith("--")}, **({OPTIONS: " ".join(options)} if options else {})}


# What is written down

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(data, out, indent=1)
            out.flush()
            os.fsync(out.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def state_file(folder, launcher):
    return Path(folder) / hashlib.sha1(launcher.encode()).hexdigest()[:16] / "state.json"


def alive(folder):
    """Whether a tuning runs. The lock goes with its process, however that ends."""
    try:
        with open(Path(folder) / "lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def states(folder):
    """{launcher: state} of the tunings that were started."""
    found = {}
    for path in Path(folder).glob("*/state.json"):
        state = read_json(path)
        if isinstance(launcher := (state.get("spec") or {}).get("launcher"), str):
            found[launcher] = state
    return found


def begin(folder, spec):
    """Write down a new tuning and return its file. spec: see plan() in the app."""
    path = state_file(folder, spec["launcher"])
    (path.parent / "cancel").unlink(missing_ok=True)
    write_json(path, {"spec": spec, "status": "running", "step": "Starting…", "at": time.time(), "starts": [], "kept": {}, "next": None, "seen": False})
    return path


def load_tuned(path):
    """{launcher: {"settings", "fingerprint", "before", "after", "date", …}}. A damaged entry is left out."""
    return {key: item for key, item in read_json(path).items() if isinstance(item, dict) and isinstance(item.get("settings"), dict)
            and all(isinstance(v, str) for v in item["settings"].values())}


# Measuring

def document(tokens, word):
    """A prompt of about so many tokens. Its first word is new, so that nothing of it is in the engine's cache."""
    lines = "".join(map(RECORD.format, range(max(1, tokens // 14))))
    return f"{word}\n{lines}Reply with only the number of the last record."


def chat(port, prompt, most, extra=None, check=lambda: None, patience=600):
    """One chat. {"text", "read", "read_rate", "wrote", "write_rate", "first"}: the engine's own timings if it tells them, else the clock's."""
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=patience)
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": most, "temperature": 0, "seed": 42, "stream": True,
            "stream_options": {"include_usage": True}, **(extra or {})}
    text, usage, timings, first = "", {}, {}, None
    began = time.monotonic()
    try:
        link.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        with link.getresponse() as answer:
            if answer.status != 200:
                raise RuntimeError(f"The engine refused: {answer.status} {answer.read(300).decode(errors='replace')}")
            for line in answer:
                check()
                if time.monotonic() - began > patience:
                    raise RuntimeError("The engine took too long to answer.")
                if not line.startswith(b"data:") or (data := line[5:].strip()) == b"[DONE]":
                    continue
                part = json.loads(data)
                if part.get("error"):
                    raise RuntimeError(f"The engine stopped: {str(part['error'])[:300]}")
                usage, timings = part.get("usage") or usage, part.get("timings") or timings
                for choice in part.get("choices") or ():
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        first = first or time.monotonic()
                        text += delta.get("content") or ""
    finally:
        link.close()
    end = time.monotonic()
    first = first or end
    read = (usage.get("prompt_tokens") or 0) - ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    wrote = usage.get("completion_tokens") or 0
    return {"text": spoken(text), "first": first - began,
            "read": timings.get("prompt_n", read), "read_rate": timings.get("prompt_per_second") or read / max(first - began, 1e-6),
            "wrote": timings.get("predicted_n", wrote),
            "write_rate": timings.get("predicted_per_second") or max(wrote - 1, 0) / max(end - first, 1e-6)}


class Activity:
    """How busy every graphics card is while prompts are read and answers are written."""

    def __init__(self, drm=Path("/sys/class/drm")):
        self.files = sorted(drm.glob("card[0-9]*/device/gpu_busy_percent"))
        self.nvidia = None if self.files else shutil.which("nvidia-smi")
        self.phase, self.samples, self.ended = "", {"prefill": [], "decode": []}, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def look(self):
        try:
            if self.files:
                return [int(file.read_text()) for file in self.files]
            text = subprocess.run([self.nvidia, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5).stdout
            return [int(line) for line in text.split()]
        except (OSError, ValueError, subprocess.SubprocessError):
            return []

    def run(self):
        while not self.ended.wait(.05 if self.files else .5):
            phase = self.phase
            if phase and (found := self.look()) and phase == self.phase:
                self.samples[phase].append(found)

    def __enter__(self):
        if self.files or self.nvidia:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.ended.set()

    def told(self):
        """{phase: {"cards": [average %], "alone": share of the time in which only one card worked}}"""
        found = {}
        for phase, samples in self.samples.items():
            samples = [s for s in samples if len(s) == len(samples[0])]
            if len(samples) < 5:
                continue
            used = [i for i in range(len(samples[0])) if max(s[i] for s in samples) >= 20]
            alone = sum(sum(s[i] >= 50 for i in used) == 1 and sum(s[i] < 20 for i in used) == len(used) - 1 for s in samples)
            found[phase] = {"cards": [round(statistics.mean(s[i] for s in samples)) for i in used], "alone": alone / len(samples) if len(used) > 1 else 0}
        return found


def measure(port, context, kind, check=lambda: None, rounds=ROUNDS, sizes=SIZES, tell=lambda _: None):
    """{"prefill": {size: tokens/s}, "decode": tokens/s, "first": seconds to the first word, "noise", "right", "activity"}"""
    extra = {"reasoning_effort": "none"} if kind == "pyroclast" else {}
    sizes = [n for n in sizes if not context or n <= context // 2] or [min(sizes)]
    answer = chat(port, "What is 17 + 25? Answer with the number only.", 1024, extra, check)["text"]
    chat(port, document(sizes[-1], "Warm"), 8, extra, check)  # the first long prompt also fills caches
    read, wrote, first = {n: [] for n in sizes}, [], []
    with Activity() as activity:
        for index in range(rounds):
            tell(f"round {index + 1} of {rounds}")
            for at, size in enumerate(sizes):
                activity.phase = "prefill"
                found = chat(port, document(size, WORDS[(index * len(sizes) + at) % len(WORDS)]), 8, extra, check)
                activity.phase = ""
                read[size].append(found["read_rate"])
                if size == sizes[-1]:
                    first.append(found["first"])
            activity.phase = "decode"
            wrote.append(chat(port, WRITE.format(WORDS[index % len(WORDS)]), 400, extra, check)["write_rate"])
            activity.phase = ""
    if not all(map(all, (*read.values(), wrote))):
        raise RuntimeError("The engine did not tell how fast it is.")
    spread = max((max(v) - min(v)) / statistics.median(v) / 2 for v in (*read.values(), wrote))
    return {"prefill": {str(n): round(statistics.median(v), 1) for n, v in read.items()}, "decode": round(statistics.median(wrote), 1),
            "first": round(statistics.median(first), 3), "noise": round(spread, 4), "right": bool(re.search(r"(?<!\d)42(?!\d)", answer)),
            "activity": activity.told()}


def mean(values):
    return statistics.geometric_mean(values)


def gains(before, after):
    """(prefill, decode) after / before"""
    sizes = [n for n in before["prefill"] if n in after["prefill"]]
    return mean([after["prefill"][n] / before["prefill"][n] for n in sizes]), after["decode"] / before["decode"]


def better(before, after):
    """(whether to keep a setting, its gain). Reading and writing count the same, and neither may pay for the other."""
    read, write = gains(before, after)
    gain = mean([read, write]) - 1
    least = max(LEAST_GAIN, before["noise"], after["noise"])
    return max(read, write) - 1 > least and min(read, write) - 1 > -least and gain > 0 and after["right"] >= before["right"], gain


def average(one, other):
    """Two measurements of the same settings as one; their difference counts as noise."""
    drift = max(abs(g - 1) for g in gains(one, other))
    return {**one, "prefill": {n: round(mean([v, other["prefill"].get(n, v)]), 1) for n, v in one["prefill"].items()},
            "decode": round(mean([one["decode"], other["decode"]]), 1), "first": round((one["first"] + other["first"]) / 2, 3),
            "noise": round(max(one["noise"], other["noise"], drift / 2), 4)}


# What the engine says about its own steps

BLOCK = re.compile(r"^(chunk|decode) of (\d+) tokens(?: rank (\d+))?: GPU ([\d.]+) ms.*?host ([\d.]+) ms$")
STEP = re.compile(r"^  (\S.*?)\s+([\d.]+) ms\s+[\d.]+ %$")


def steps(log):
    """{"prefill" | "decode": {card: {"passes", "tokens", "gpu", "host", "steps": {name: ms}}}} from Pyroclast's PYROCLAST_STAMPS."""
    found, now = {}, None
    for line in log.splitlines():
        if block := BLOCK.match(line):
            phase = "prefill" if block[1] == "chunk" else "decode"
            now = found.setdefault(phase, {}).setdefault(block[3] or "0", {"passes": 0, "tokens": 0, "gpu": 0, "host": 0, "steps": {}})
            now["passes"] += 1
            now["tokens"] += int(block[2])
            now["gpu"] += float(block[4])
            now["host"] += float(block[5])
        elif now and (step := STEP.match(line)):
            now["steps"][step[1]] = now["steps"].get(step[1], 0) + float(step[2])
        else:
            now = None
    return found


def route(log):
    """What an engine says at its start about how it uses the cards."""
    found = []
    for pattern in (r"ready after .*", r"rank \d+ on device \d+: arena [^,]*, \d+ expert slots[^(,]*", r"\d+ experts stay in VRAM only[^\n]*",
                    r"offloaded \d+/\d+ layers to GPU"):
        found += [line.strip() for line in dict.fromkeys(re.findall(pattern, log))][:4]
    return found


def findings(timing, result, tests):
    """Lines about where the time goes, and what may be worth a look in the engine itself."""
    lines = []
    for phase, cards in timing.items():
        for card, item in sorted(cards.items()):
            if not item["gpu"]:
                continue
            most = sorted(item["steps"].items(), key=lambda step: -step[1])[:3]
            lines.append(f"{phase.capitalize()}, card {card}: {item['gpu'] / item['passes']:.1f} ms per pass. Longest steps: "
                         + ", ".join(f"{name} {ms / item['gpu']:.0%}" for name, ms in most) + ".")
            waits = sum(ms for name, ms in item["steps"].items() if "wait" in name)
            if waits > .05 * item["gpu"]:
                lines.append(f"{phase.capitalize()}, card {card}: {waits / item['gpu']:.0%} of the time is waiting for the other card, the CPU or RAM. "
                             "Work that could overlap may be running in sequence there.")
            if item["host"] > 1.15 * item["gpu"]:
                lines.append(f"{phase.capitalize()}, card {card}: {1 - item['gpu'] / item['host']:.0%} of a pass is outside the card's own steps, "
                             "such as launches and copies by the CPU.")
        work = [sum(ms for name, ms in item["steps"].items() if "wait" not in name) / item["passes"] for item in cards.values()]
        if len(work) > 1 and max(work) > 1.1 * min(work):
            lines.append(f"{phase.capitalize()}: one card works {max(work) / min(work) - 1:.0%} longer per pass than the other, which then waits.")
    for phase, item in (result.get("activity") or {}).items():
        if item["cards"]:
            lines.append(f"{phase.capitalize()}: the cards were busy " + " and ".join(f"{n}%" for n in item["cards"]) + " of the time"
                         + (f"; in {item['alone']:.0%} of the samples only one of them worked." if item["alone"] >= .05 else "."))
    if tests:
        slower = [t for t in tests if t.get("result") and not t["keep"] and t["gain"] < -LEAST_GAIN]
        kept = [t for t in tests if t.get("keep")]
        lines.append(f"{len(tests)} settings tested: {len(kept)} helped, {len(slower)} made it slower, "
                     f"{len(tests) - len(kept) - len(slower)} made no clear difference or did not start.")
    return lines


# The model's say

def speeds(result):
    return ", ".join(f"prefill {int(n) // 1024}K {v:,.0f} tok/s" for n, v in result["prefill"].items()) + f", decode {result['decode']:,.1f} tok/s"


def table(state):
    """The results so far as text."""
    lines = []
    for item in state["starts"]:
        if item["kind"] not in ("baseline", "trial"):
            continue
        name = "usual settings" if item["kind"] == "baseline" else "{}={}".format(*item["test"])
        lines.append(f"- {name}: " + (f"failed: {item['error'][:160]}" if item["error"] else speeds(item["result"])
                                      + ("" if item["kind"] == "baseline" else f" ({item['gain']:+.1%}, {'kept' if item['keep'] else 'not kept'})")))
    return "\n".join(lines)


def question(state, left):
    """Hands the results to the restarted model and asks what to test next."""
    choices = "\n".join(f"- {name}={value}   ({about}; usual: {usual})" for name, value, about, usual in left)
    notes = "\n".join(state.get("findings") or ()) or "none"
    return f"""You are the language model that is being tuned right now. The engine you run on was just restarted with a changed setting and measured. Help to choose the next test.

Results so far:
{table(state)}

Where the time goes:
{notes}

Settings that can be tested next, one at a time:
{choices}

Choose the one that most likely makes prefill or decode faster here. Measurements decide whether it is kept.
Answer with one short sentence of reasoning, then a last line with exactly: NEXT: NAME=VALUE
If nothing in the list is worth a test, the last line is: NEXT: DONE"""


def chosen(answer, left):
    """The [name, value] an answer asks for, "done", or None if it names nothing from the list."""
    said = re.findall(r"NEXT:\s*[*`]*\s*([^\s*`]+)", answer)
    if not said:
        return None
    if said[-1].upper().rstrip(".") == "DONE":
        return "done"
    return next(([name, value] for name, value, *_ in left if said[-1].rstrip(".,") == f"{name}={value}"), None)


# The work

class Cancelled(Exception):
    pass


class Tuner:
    poll, settle = .5, 2  # seconds between looks at the engine, and for the cards to give their memory back

    def __init__(self, path, tell=print):
        self.path, self.state = Path(path), read_json(path)
        self.spec, self.say, self.stopped = self.state["spec"], tell, False
        self.key = self.spec["launcher"]
        self.process = None  # the engine, when it has no terminal

    def tell(self, text, **more):
        """Say and write down what happens now."""
        self.state.update(step=text, at=time.time(), **more)
        write_json(self.path, self.state)
        try:
            self.say(text)
        except OSError:
            pass  # its terminal was closed; the work goes on

    def check(self):
        if self.stopped or (self.path.parent / "cancel").exists():
            raise Cancelled

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(min(.2, seconds))

    def stop(self, keys=None):
        for key in keys or (self.key,):
            if left := engine_process.stop(key):
                raise RuntimeError(f"{Path(key).name} did not stop completely (PID {', '.join(map(str, left))}).")
        if self.process:
            self.process.wait(10)
            self.process = None

    def running(self):
        return next(iter(engine_process.running({self.key}, {self.key: self.spec["port"]})), None)

    def start(self, settings, log, more=None, terminal=False):
        """Start the engine and wait until it answers. Returns its port."""
        port = self.spec["port"]
        if port and (user := engine_process.port_user(port)):
            raise RuntimeError(f"Port {port} is in use by {user}.")
        env = {**self.spec["env"], **environment(settings), **(more or {})}
        if terminal:
            try:
                subprocess.Popen(engine_process.in_terminal(shutil.which, self.spec["name"], Path(self.key).parent, engine_launch.command(
                    self.key, engine_process.MARK, env)), cwd=Path(self.key).parent, start_new_session=True)
            except OSError:
                terminal = False  # no terminal to be had: it runs without one
        if not terminal:
            with open(log, "wb") as out:
                self.process = subprocess.Popen(["bash", self.key], env={**os.environ, **env, engine_process.MARK: self.key}, stdin=subprocess.DEVNULL,
                                                stdout=out, stderr=subprocess.STDOUT, cwd=Path(self.key).parent, start_new_session=True)
        began, seen = time.monotonic(), False
        while time.monotonic() - began < LOADING:
            self.wait(self.poll)
            item = self.running()
            seen = seen or bool(item)
            if item and item.port and self.answers(item.port):
                return item.port
            if not item and (self.process.poll() is not None if self.process else seen or time.monotonic() - began > 30):
                text = "" if terminal else Path(log).read_text(errors="replace")
                raise RuntimeError(engine_launch.hint(text) or "The engine ended while it was starting. "
                                   + next((line.strip()[:200] for line in reversed(text.splitlines()) if line.strip()), ""))
        raise RuntimeError("The engine did not get ready in 20 minutes.")

    def answers(self, port):
        """Whether the model is loaded. Some engines open their port before that."""
        try:
            chat(port, "Say OK.", 4, check=self.check, patience=300)
            return True
        except (OSError, RuntimeError, ValueError, http.client.HTTPException):
            return False

    def measure(self, port, what):
        return measure(port, self.spec["context"], self.spec["kind"], self.check, self.spec.get("rounds", ROUNDS), self.spec.get("sizes", SIZES),
                       lambda part: self.tell(f"{what}: measuring, {part}"))

    def found(self, kind):
        return next((item["result"] for item in reversed(self.state["starts"]) if item["kind"] == kind and item["result"]), None)

    def best(self):
        """The measurement of what is kept so far."""
        return next((item["result"] for item in reversed(self.state["starts"]) if item.get("keep")), None) or self.found("baseline")

    def left(self):
        """What has not been tested."""
        done = [item["test"] for item in self.state["starts"] if item["kind"] == "trial"]
        return [c for c in self.spec["candidates"] if c[:2] not in done]

    def step(self):
        """(kind, settings, test) of the next start, or None when all is done."""
        starts, kept = self.state["starts"], self.state["kept"]
        kinds = [item["kind"] for item in starts]
        if self.spec["kind"] == "pyroclast" and "trace" not in kinds:
            return "trace", {}, None
        if "baseline" not in kinds:
            return "baseline", {}, None
        if "final" not in kinds and "recheck" not in kinds:
            trials, left = [item for item in starts if item["kind"] == "trial"], self.left()
            broken = len(trials) >= 3 and all(item["error"] for item in trials[-3:])
            if left and len(trials) < MOST_TESTS and not broken and self.state["next"] != "done":
                test = self.state["next"] if self.state["next"] in [c[:2] for c in left] else left[0][:2]
                return "trial", {**kept, test[0]: test[1]}, test
            if kept:
                return "recheck", {}, None
        if not starts or starts[-1]["kind"] != "final" or starts[-1]["settings"] != kept:
            return "final", dict(kept), None
        return None

    def perform(self, kind, settings, test):
        """Restart the engine with these settings, measure it, and write down what came of it."""
        number = sum(item["kind"] == "trial" for item in self.state["starts"]) + 1
        total = min(MOST_TESTS, len(self.spec["candidates"]))
        what = {"trace": "Timing every step", "baseline": "Usual settings", "recheck": "Usual settings again", "final": "Tuned model" if settings else "Your model",
                "trial": f"Test {number} of up to {total}"}[kind]
        item = {"kind": kind, "settings": settings, "test": test, "result": None, "error": ""}
        log = self.path.parent / f"{len(self.state['starts']):02d}-{kind}.log"
        self.tell(f"{what}: restarting the engine" + (" with {}={}".format(*test) if test else ""))
        self.stop()
        self.wait(self.settle)
        quiet = {"PYROCLAST_MONITOR": "0"} if self.spec["kind"] == "pyroclast" and kind != "final" else {}
        if kind == "trace":
            quiet.update(PYROCLAST_STAMPS="1", PYROCLAST_DECODE_STAMPS="64")
        try:
            port = self.start(settings, log, quiet, terminal=kind == "final" and self.spec.get("terminal", True))
            if kind == "trace":
                self.tell(f"{what}: reading and writing")
                extra = {"reasoning_effort": "none"}
                size = min(SIZES[-1], self.spec["context"] // 2 or SIZES[-1])
                for word in WORDS[:2]:
                    chat(port, document(size, word), 64, extra, self.check)
                time.sleep(self.poll)
                item["result"] = {"steps": steps(log.read_text(errors="replace")), "route": route(log.read_text(errors="replace"))}
            elif kind != "final" or settings:
                item["result"] = self.measure(port, what)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
            if kind not in ("trial", "trace"):
                raise
            item["error"] = str(exc) or exc.__class__.__name__
        if kind == "trial":
            item["keep"], item["gain"] = better(self.best(), item["result"]) if item["result"] else (False, 0)
            if item["keep"]:
                self.state["kept"] = settings
        self.state["starts"].append(item)
        self.state["next"] = None
        if kind in ("trace", "baseline"):
            self.state["findings"] = self.notes()
        if kind == "final" and settings:
            _, gain = better(self.before(), item["result"])
            if gain <= 0 or item["result"]["right"] < self.before()["right"]:  # the single gains were chance
                self.state["kept"] = {}
        if kind in ("trace", "baseline", "recheck") or kind == "trial" and item["error"]:
            self.tell(f"{what}: " + (f"failed. {item['error']}" if item["error"] else speeds(item["result"]) if kind != "trace" else "done"))
            if kind != "baseline":
                return
        if kind == "trial":
            self.tell(f"{what}: {speeds(item['result'])} ({item['gain']:+.1%}, {'kept' if item['keep'] else 'not kept'})")
        if kind in ("baseline", "trial"):
            self.consult(port)

    def consult(self, port):
        """Hand the results to the model that was just restarted and let it choose the next test."""
        left = self.left()
        if not left or sum(item["kind"] == "trial" for item in self.state["starts"]) >= MOST_TESTS:
            return
        self.tell("Your model is reading the results…")
        extra = {"reasoning_effort": "low"} if self.spec["kind"] == "pyroclast" else {}
        try:
            answer = chat(port, question(self.state, left), 1500, extra, self.check, 180)["text"]
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
            self.tell(f"Your model gave no advice ({exc}). Going on in the usual order.")
            return
        choice = chosen(answer, left)
        if choice == "done" and len(self.state["starts"]) < 6:
            choice = None  # too early to give up
        why = " ".join(answer.partition("NEXT:")[0].split())[:240]
        self.state["starts"][-1]["advice"] = why
        self.tell(f"Your model: {why or 'no reason given'}", next=choice)

    def before(self):
        baseline, again = self.found("baseline"), self.found("recheck")
        return average(baseline, again) if again else baseline

    def notes(self):
        trace, baseline = self.found("trace") or {}, self.found("baseline") or {}
        return findings(trace.get("steps") or {}, baseline, [item for item in self.state["starts"] if item["kind"] == "trial"])

    def finish(self):
        """Write down the outcome, so that the app starts the model this way from now on."""
        kept, final = self.state["kept"], self.state["starts"][-1]
        entry = {"settings": kept, "fingerprint": self.spec["fingerprint"], "before": self.before(), "after": final["result"] if kept else None,
                 "date": time.strftime("%Y-%m-%d"), "findings": self.notes(), "route": (self.found("trace") or {}).get("route", []),
                 "tests": sum(item["kind"] == "trial" for item in self.state["starts"])}
        tuned = read_json(self.spec["tuned_file"])
        write_json(self.spec["tuned_file"], {**tuned, self.key: entry})
        self.tell("Tuning is done. " + headline(entry), status="done", entry=entry)

    def restore(self):
        """After a failure or a stop: run again what ran before."""
        self.stop()
        before = self.spec.get("restore")
        if not before:
            return "The engine is stopped, as it was before."
        command = engine_launch.command(before["launcher"], engine_process.MARK, before["env"])
        try:
            if not self.spec.get("terminal", True):
                raise OSError
            subprocess.Popen(engine_process.in_terminal(shutil.which, before["name"], Path(before["launcher"]).parent, command),
                             cwd=Path(before["launcher"]).parent, start_new_session=True)
        except OSError:
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             cwd=Path(before["launcher"]).parent, start_new_session=True)
        return "The model that ran before is starting again with its old settings."

    def run(self):
        """Returns whether it came to an end by itself."""
        status, text = "", ""
        try:
            self.check()
            if not self.state["starts"] and self.spec["stop"]:
                self.tell("Stopping what runs now")
                self.stop(self.spec["stop"])
            while step := self.step():
                self.check()
                self.perform(*step)
            self.finish()
            return True
        except Cancelled:
            status, text = "cancelled", "Tuning was stopped. Nothing was changed."
        except Exception as exc:  # whatever happened, the user gets the engine back
            status, text = "failed", f"Tuning failed: {str(exc) or exc.__class__.__name__}"
        try:
            text += " " + self.restore()
        except (OSError, RuntimeError) as exc:
            text += f" The engine did not come back: {exc}"
        self.tell(text, status=status)
        return False


def headline(entry):
    """The outcome in one line."""
    if not entry["after"]:
        return "No other setting was measurably faster, so your model keeps its usual ones."
    read, write = gains(entry["before"], entry["after"])
    return f"Prefill {read - 1:+.1%}, decode {write - 1:+.1%}."


def main(path):
    folder = Path(path).resolve().parents[1]
    with open(folder / "lock", "w") as lock:
        for _ in range(20):  # the app looks at the lock too, for a moment
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.1)
        else:
            print("Another tuning is running.")
            return 1
        tuner = Tuner(path, lambda text: print(time.strftime("%H:%M:%S"), text, flush=True))
        if tuner.state.get("status") != "running":
            print("This tuning is over already.")
            return 1

        def stop(*_):
            tuner.stopped = True
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # the work goes on without its window
        print(f"Tuning {tuner.spec['name']}\nYou can close Tokenburner meanwhile. Press Ctrl+C to stop; your model then starts with its old settings.\n", flush=True)
        good = tuner.run()
    if good and (entry := tuner.state["entry"])["after"]:
        print(f"\nBefore: {speeds(entry['before'])}\nAfter:  {speeds(entry['after'])}")
    try:
        input("\nPress Enter to close this window. ")
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    return 0 if good else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "run":
        raise SystemExit("usage: engine_tune.py run <state file>")
    raise SystemExit(main(sys.argv[2]))
