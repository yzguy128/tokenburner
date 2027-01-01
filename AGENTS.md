# Guide for AI assistants

Tokenburner is a GTK 4 desktop app for Linux, written in Python without a build step. It starts, stops and switches
local LLM engines through Bash scripts ("launchers") that the user imports.

## Install it for a user

Work through these steps in order. Ask before running anything with `sudo`.

1. **Check the system.** It has to be Linux with a graphical desktop. The memory bars and card pictures support AMD
   cards (`amdgpu` driver) and NVIDIA cards (`nvidia-smi` must work). Intel cards are not supported.

2. **Check GTK.** This must print 4.10 or higher:

   ```bash
   python3 -c 'import gi; gi.require_version("Gtk","4.0"); from gi.repository import Gtk; print(f"{Gtk.get_major_version()}.{Gtk.get_minor_version()}")'
   ```

   If it fails, install the packages for the user's system. If GTK is older than 4.10, the system is too old; say so.
   Use the system's `python3`: inside a virtual or conda environment, `gi` is usually missing.

   | System | Command |
   |---|---|
   | Ubuntu 24.04+, Debian 13+ | `sudo apt install python3-gi gir1.2-gtk-4.0 git iproute2` |
   | Fedora | `sudo dnf install python3-gobject gtk4 git iproute` |
   | Arch | `sudo pacman -S python-gobject gtk4 git iproute2` |

3. **Choose a lasting place.** The app runs from its folder, so do not leave it in `/tmp` or Downloads.
   `~/Tokenburner` is a good choice. If the user does not have it yet:
   `git clone https://github.com/yzguy128/tokenburner ~/Tokenburner`

4. **Install.** Run this in that folder, without `sudo`:

   ```bash
   ./install.sh --desktop   # app menu and an icon on the desktop
   ./install.sh             # app menu only
   ```

   Run it again if the folder moves. On GNOME and Ubuntu the user may have to right-click the desktop icon once and
   choose **Allow Launching**. Plain GNOME shows no desktop icons at all without an extension; use the app menu there.

5. **Check it.** `python3 -m unittest discover -s tests` must end with `OK`. Then ask the user to open Tokenburner.

To uninstall, run `./install.sh --remove`. Settings stay in `~/.config/tokenburner`; delete them only if asked.

## Add the user's engines

A launcher is a Bash script, ending in `.sh`, that starts one engine with one model and stays in the foreground:

```bash
#!/usr/bin/env bash
export HIP_VISIBLE_DEVICES=0,1     # AMD; for NVIDIA use CUDA_VISIBLE_DEVICES
exec ~/llama.cpp/build/bin/llama-server \
  -m ~/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
  --port 8080 --split-mode layer --tensor-split 1,1
```

- Look up the real paths and the engine's real options. Do not guess them.
- Write the port, model and GPU options plainly. The app reads them from the text and never runs a script to find out.
- To let the user choose the slots (chats at once) in the app, pass `"${TOKENBURNER_SLOTS:-1}"` to the engine's own option:
  `--parallel` for llama.cpp, `--max-num-seqs` for vLLM. `"${TOKENBURNER_CTX:-32768}"` does the same for the context length.
- For vLLM, put `${TOKENBURNER_OPTIONS:-}` at the end of the line, so that **Tune** can try settings. llama.cpp needs nothing for this.
- Do not put the engine in the background, and use `docker run` without `-d`. Otherwise Stop cannot find it.
- Do not use `sudo` in a launcher: the app cannot follow another user's processes.
- Read scripts you did not write before importing them, and do not start a model without asking.
  It can fill the graphics memory and disturb what is running.

If nothing is set up yet and an engine is running, the welcome page can do it: **Connect** to its address, then **Set up engine**, if the app finds its launcher.

Otherwise the engine comes first: let the user choose **Add engine…**, **On this computer**, for its name, folder, GitHub address and logo, then
**Create launcher…** or **Import launcher…** on that engine's page. To do it for them, close the app first and edit the files in `~/.config/tokenburner`, keeping what is there:

`launchers.json`, absolute paths only, without `~`:

```json
["/home/me/launchers/qwen.sh"]
```

`engines.json`. `match` holds the engine's folder, and `repo`, `logo` and `monitor` may be empty.
`monitor` is a web page to watch the engine; `{port}` stands for the port it runs on.
The user can pick a logo or one of the app's icons later with **Edit engine…**:

```json
{
  "categories": {
    "llama.cpp": {"logo": "", "match": ["/home/me/llama.cpp"], "repo": "https://github.com/ggml-org/llama.cpp",
                  "monitor": "http://localhost:{port}/metrics"}
  },
  "assigned": {}
}
```

If the engine still has to be built from source, follow [BUILDING.md](BUILDING.md).

## Update an engine

The user can do this in the app: open the notice about new commits and choose **Update…**. If they ask you to do it,
have them choose **Copy instructions** there and follow that text. In any case:

- Compare the new commits with the local changes first. Then ask: pull only, pull and rebuild, or leave it?
- Copy the launchers and local changes to a safe place before you change anything. Launchers may be inside the engine's folder.
- Never use `git clean`, `git reset --hard`, `git checkout -f` or `git push`, and do not delete the folder to clone it again.
- Do not update an engine while it runs. If you run on that engine yourself, stopping it ends you too: let the app do it.

## When something is wrong

| Problem | Cause |
|---|---|
| `No module named 'gi'` | PyGObject is missing, or a virtual environment is active |
| "No terminal program found" | Install one listed in `README.md` |
| "Cannot start: port … is in use" | Another program has the port; the message names it. Ask before stopping it |
| "Loading, no open port yet" for a long time | The model is still loading, or the engine failed; read its terminal |
| No GPU bar | `amdgpu` is not in use, or `nvidia-smi` does not work |
| No card picture | The script does not say how many GPUs it uses |

## Change the code

| File | Purpose |
|---|---|
| `tokenburner.py` | The window, settings, and memory bars |
| `engine_process.py` | Finds and stops running engines, reads ports, picks a terminal |
| `engine_detect.py`, `engine_model.py`, `engine_gpu.py` | Read the engine, model and GPU layout from a launcher's text |
| `engine_names.py` | Adds words that tell launchers of the same model apart |
| `app_release.py` | The app's version, the look for a newer release, and the update to it. Raise `VERSION` before tagging a release |
| `engine_update.py` | Looks for new commits on GitHub, updates a clone, and undoes the last update |
| `engine_discover.py` | Finds the folder and launcher of an engine that runs already, for the first setup. Offers nothing if in doubt |
| `engine_launch.py` | Finds models, writes a user's first launcher, and explains why one of these ended |
| `engine_tune.py` | Finds the fastest settings for a launcher: restarts the engine with one change at a time, measures, and keeps what is faster |
| `engine_load.py` | Asks a running engine how many chats it answers, and tells how long it is idle |
| `engine_page.py` | Finds out if a web page answers |
| `engine_review.py` | Asks the running model to compare an update with local changes, and asks a rebuilt engine a test question |

- Never run anything a model answers. It reads commits from strangers; its text is only shown.
- An update must keep launchers, local changes and local commits, or put everything back.
- Never run a launcher to learn something about it. Only **Tune** starts one on its own, after the user agreed, and it only tries settings from its fixed list.
- Stop may only end processes that belong to the chosen launcher.
- Removing an entry in the app must not delete the user's files.
- Use only the Python standard library and GTK.
- Run the tests after every change, and add one for new behaviour.
