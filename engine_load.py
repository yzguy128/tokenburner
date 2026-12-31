"""How many chats an engine answers now, from the status page it serves. Only asks this computer, and changes nothing."""
import http.client
import json
import re
import time
from dataclasses import dataclass

LARGEST = 4 * 1024 * 1024


@dataclass(frozen=True)
class Load:
    slots: int      # chats it answers at once; 0 if it does not say
    busy: int       # chats it answers now
    waiting: int    # chats that wait for a slot
    trace: str      # changes with every bit of work


def get(port, path, host="127.0.0.1"):
    """The text of a page, or None. Straight to the engine: no proxy, no redirect."""
    link = http.client.HTTPConnection(host, port, timeout=2)
    try:
        link.request("GET", path)
        with link.getresponse() as answer:
            return answer.read(LARGEST).decode(errors="replace") if answer.status == 200 else None
    finally:
        link.close()


def pyroclast(text):
    stats = json.loads(text)
    slots, active = int(stats["slots"]), int(stats["active"])
    busy = sum(a["state"] != "idle" for a in stats["agents"]) if slots > 1 else min(active, 1)
    return Load(slots, busy, max(0, active - busy), json.dumps({k: v for k, v in stats.items() if k not in ("now", "learnt")}))


def llama(text):
    slots = json.loads(text)
    if not slots:
        raise ValueError("no slots")
    return Load(len(slots), sum(s["is_processing"] is not False for s in slots), 0,
                json.dumps([(s.get("id"), s.get("id_task"), s.get("n_prompt_tokens_processed"), s.get("next_token")) for s in slots]))


def vllm(text):
    def total(name):
        found = re.findall(rf"^vllm:{name}(?:\{{[^\n]*\}})? ([-+.\deE]+)$", text, re.M)
        return sum(map(float, found)) if found else None
    busy, waiting = total("num_requests_running"), total("num_requests_waiting")
    if busy is None or waiting is None:
        raise ValueError("no vLLM")
    return Load(0, int(busy), int(waiting), str((total("prompt_tokens_total"), total("generation_tokens_total"))))


PAGES = (("/stats", pyroclast), ("/slots", llama), ("/metrics", vllm))


def load(port, pages=PAGES, host="127.0.0.1"):
    """(Load, the page that told it), or (None, None) if the engine does not tell."""
    for page in pages:
        try:
            if (text := get(port, page[0], host)) is not None:
                return page[1](text), page
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None, None


def context(port):
    """The context length in tokens as the server tells it, or 0. For an engine that chose it by itself."""
    for path, find in (("/props", lambda page: page["default_generation_settings"]["n_ctx"]),
                       ("/v1/models", lambda page: page["data"][0]["max_model_len"])):
        try:
            if (text := get(port, path)) and type(length := find(json.loads(text))) is int and length > 0:
                return length
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError):
            continue
    return 0


class Watch:
    """Follows one running engine: since when it is idle, or answers without getting on."""

    def __init__(self, port):
        self.port, self.page, self.tries, self.next = port, None, 0, 0
        self.load, self.changed = None, time.monotonic()

    def look(self):
        """Ask again. The page that answered once is the only one asked from then on."""
        now = time.monotonic()
        if not self.page and now < self.next:
            return self.load
        found, page = load(self.port, (self.page,) if self.page else PAGES)
        if page:
            self.page = page
        else:  # few engines get a status page later; do not fill the logs of the others
            self.tries += 1
            self.next = now + (10 if self.tries < 12 else 300)
        self.note(found, now)
        return found

    def note(self, found, now):
        """No answer counts as work: an engine that reads a long text may be too busy to say so."""
        if not found or not self.load or found != self.load:
            self.changed = now
        self.load = found

    def idle(self):
        """Seconds without a chat; 0 while it answers one or does not tell."""
        return time.monotonic() - self.changed if self.load and not self.load.busy + self.load.waiting else 0

    def stuck(self):
        """Seconds in which a chat did not get on."""
        return time.monotonic() - self.changed if self.load and self.load.busy else 0
