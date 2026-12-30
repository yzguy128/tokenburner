#!/usr/bin/env bash
# Adds the app to your app menu. Run it again after moving this folder.
#   --desktop  also puts an icon on the desktop
#   --remove   takes both away again
set -euo pipefail
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
id="io.github.tokenburner"
entry="$data/applications/$id.desktop"
icon="$data/icons/hicolor/scalable/apps/$id.svg"
desktop="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
desktop="${desktop:-$HOME/Desktop}"
shortcut="$desktop/$id.desktop"

# An icon cache that another app left behind hides new icons until it is made again.
refresh_icons() {
  local theme="$data/icons/hicolor" tool
  [[ -d "$theme" ]] || return 0
  touch -- "$theme"  # a cache older than its folder is ignored
  [[ -f "$theme/icon-theme.cache" ]] || return 0
  for tool in gtk4-update-icon-cache gtk-update-icon-cache; do
    if command -v "$tool" >/dev/null && "$tool" -q -f -t "$theme" 2>/dev/null; then return 0; fi
  done
}

case "${1:-}" in
  ""|--desktop) ;;
  --remove)
    rm -f -- "$entry" "$icon" "$shortcut"
    refresh_icons
    echo "Removed. Your settings are still in ${XDG_CONFIG_HOME:-$HOME/.config}/tokenburner"
    exit 0 ;;
  *) echo "Usage: ./install.sh [--desktop | --remove]" >&2; exit 2 ;;
esac

python3 - <<'PY' || { echo "GTK 4.10 or newer with its Python bindings is needed; see README.md." >&2; exit 1; }
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk
raise SystemExit((Gtk.get_major_version(), Gtk.get_minor_version()) < (4, 10))
PY

mkdir -p "$(dirname "$entry")" "$(dirname "$icon")"
cp -- "$dir/icons/tokenburner.svg" "$icon"
refresh_icons
cat > "$entry" <<EOF
[Desktop Entry]
Type=Application
Name=Tokenburner
Comment=Start, stop and switch local LLM engines
Exec=python3 "$dir/tokenburner.py"
Icon=$id
StartupWMClass=$id
Categories=Development;
Terminal=false
EOF
echo "Installed. Look for Tokenburner in your app menu."

if [[ "${1:-}" == "--desktop" ]]; then
  if [[ ! -d "$desktop" || "$desktop" -ef "$HOME" ]]; then
    echo "There is no desktop folder, so no icon was put there." >&2
    exit 1
  fi
  cp -- "$entry" "$shortcut"
  chmod +x -- "$shortcut"
  # GNOME and Ubuntu start only icons that are marked as trusted.
  gio set "$shortcut" metadata::trusted true 2>/dev/null || true
  echo "Put an icon on the desktop. If it does not start, right-click it and choose Allow Launching."
fi
