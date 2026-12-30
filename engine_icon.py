"""Find the icon of an engine among the files of its repository."""
import re
import subprocess
from pathlib import Path

import gi

gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf, GLib  # noqa: E402

KINDS = {"favicon": 4, "icon": 4, "logo": 3, "emblem": 3, "logomark": 3}
# Words that say nothing about whose icon it is. Any other word may name somebody else: hf-logo, mcp-logo.
PLAIN = {*KINDS, "app", "apple", "touch", "android", "chrome", "square", "only", "mark", "light", "dark", "transparent", "small", "large",
         "main", "project", "brand", "color", "x"}
FOREIGN = re.compile(r"(^|/)(tests?|fixtures|stories|themes|node_modules|vendor|third[-_]party|external|providers|[\w-]*-logos|mcp)/", re.I)
TRIES = 8


def words(text):
    return re.findall(r"[a-z]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text).lower())


def candidates(names, project):
    """The files that look like the project's own icon by their names, the likeliest first."""
    own, found = set(words(project)), []
    for name in names:
        path = Path(name)
        if path.suffix.lower() not in (".svg", ".png", ".ico", ".jpg", ".jpeg", ".webp") or FOREIGN.search(name):
            continue
        said = words(path.stem)
        if not said or not set(said) <= PLAIN | own or not (kinds := [KINDS[word] for word in said if word in KINDS] or [2] * (set(said) == own)):
            continue
        score = max(kinds) + 2 * bool(own & set(words(name))) + ("square" in said) * 2 + (path.suffix.lower() == ".svg") - .3 * len(path.parts)
        found.append((-score, len(name), name))
    return [name for *_, name in sorted(found)]


def look(path):
    """"good", "dark" if it needs a light tile to be seen in the app, or "" if it does not serve as an icon."""
    try:
        if path.is_symlink() or path.stat().st_size > 2_000_000:
            return ""
        picture = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(path), 48, 48, True)
    except (OSError, GLib.Error):
        return ""
    width, height = picture.get_width(), picture.get_height()
    if min(width, height) < 36:  # a banner
        return ""
    pixels, step, line = picture.get_pixels(), picture.get_n_channels(), picture.get_rowstride()
    solid = bright = 0
    for y in range(height):
        for x in range(width):
            spot = pixels[y * line + x * step:y * line + x * step + step]
            if step < 4 or spot[3] > 127:
                solid += 1
                bright += max(spot[:3]) > 100
    area = width * height
    return "good" if bright > area * .05 else "dark" if area * .05 < solid < area * .9 else ""


def find(folder, project, temp):
    """The path of a picture to use as the logo of an engine, or "". temp: a folder for a picture that has to be made."""
    folder = Path(folder)
    try:
        listed = subprocess.run(["git", "-C", str(folder), "ls-files", "-z"], capture_output=True, text=True, errors="replace", timeout=20)
        for name in candidates(listed.stdout.split("\0"), project)[:TRIES]:
            if kind := look(folder / name):
                return str(folder / name) if kind == "good" else on_tile(folder / name, Path(temp))
    except (OSError, subprocess.SubprocessError, GLib.Error):
        pass
    return ""


def on_tile(path, temp):
    (temp / "tile.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">'
                                   '<rect width="256" height="256" rx="48" fill="#f2f0ec"/></svg>')
    tile = GdkPixbuf.Pixbuf.new_from_file(str(temp / "tile.svg"))
    picture = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(path), 192, 192, True)
    width, height = picture.get_width(), picture.get_height()
    x, y = (256 - width) // 2, (256 - height) // 2
    picture.composite(tile, x, y, width, height, x, y, 1, 1, GdkPixbuf.InterpType.BILINEAR, 255)
    tile.savev(str(temp / "icon.png"), "png", [], [])
    return str(temp / "icon.png")
