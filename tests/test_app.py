import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tokenburner as app  # noqa: E402
from engine_load import Load  # noqa: E402
from engine_process import MARK, Running  # noqa: E402

PICTURE = '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><path d="M0 0h9v9z"/></svg>'


class AppTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = self.root / "config"
        changes = patch.multiple(app, IMPORTS=set(), CATEGORIES={}, ASSIGNED={}, DESCRIBED={}, VARIANTS={}, NAMES={}, NAMES_FILE=config / "names.json", MODELS=self.root / "models",
                                 IMPORT_FILE=config / "launchers.json", CATEGORY_FILE=config / "engines.json",
                                 SLOTS_FILE=config / "slots.json", STARRED=set(), FAVORITES_FILE=config / "favorites.json", LOGO_DIR=config / "logos")
        changes.start()
        self.addCleanup(changes.stop)

    def launcher(self, text, name="go.sh"):
        path = self.root / name
        path.write_text(text + "\n")
        app.save_imports({*app.IMPORTS, str(path)})
        return str(path)

    def test_launcher_is_read_but_never_run(self):
        key = self.launcher(f'touch "{self.root}/ran"\nserver -m /x/Foo-7B-Q8_0.gguf --gpu 0')
        self.assertEqual(app.load_imports(), {key})
        self.assertEqual((app.family(key), app.gpu_layout(key)), ("Other", (1, "")))
        self.assertEqual(app.profile(key), ("Foo 7B", "Q8_0"))
        Path(key).write_text("server -sm layer -ts 1,1\n")
        self.assertEqual((app.profile(key), app.gpu_layout(key)), (("go", str(self.root)), (2, "Layer Split")))
        self.assertFalse((self.root / "ran").exists())

    def test_same_model_gets_unique_names(self):
        keys = [self.launcher("vllm serve org/Foo-7B-AWQ", name) for name in ("foo.sh", "foo-long-context.sh")]
        other = self.launcher("vllm serve org/Bar-7B-AWQ", "bar-fast.sh")
        app.name_variants()
        self.assertEqual([app.profile(k)[0] for k in (*keys, other)], ["Foo 7B", "Foo 7B · long context", "Bar 7B"])
        app.save_imports(app.IMPORTS - {keys[0]})
        app.name_variants()
        self.assertEqual(app.profile(keys[1])[0], "Foo 7B")

    def test_own_names(self):
        keys = [self.launcher("vllm serve org/Foo-7B-AWQ", name) for name in ("foo.sh", "foo-fast.sh", "foo-long.sh")]
        app.name_variants()
        app.save_name(keys[1], "  My \n quick  one ")
        self.assertEqual([app.profile(k)[0] for k in keys], ["Foo 7B", "My quick one", "Foo 7B · long"])
        self.assertIn("Foo 7B", app.profile(keys[1])[1])  # the model still shows
        self.assertEqual(app.load_names(), {keys[1]: "My quick one"})
        app.save_name(keys[2], "x" * 500)
        self.assertEqual(len(app.load_names()[keys[2]]), app.LONGEST_NAME)
        for back in ("", "   ", "Foo 7B"):
            app.save_name(keys[1], "Other")
            app.save_name(keys[1], back)
            self.assertNotIn(keys[1], app.load_names(), back)
        app.NAMES_FILE.write_text('{"/a.sh": 5, "/b.sh": "", "/c.sh": "fine"}')
        self.assertEqual(app.load_names(), {"/c.sh": "fine"})
        app.NAMES_FILE.write_text("[broken")
        self.assertEqual(app.load_names(), {})

    def test_manual_engine_profile_and_connection_state(self):
        endpoint = app.engine_review.Endpoint("127.0.0.1", 8080)
        self.assertEqual(app.profile(endpoint), ("Manual engine", "127.0.0.1:8080"))
        panel = SimpleNamespace(manual=None, manual_draft="", manual_error="", manual_checking=True, refresh=Mock())
        self.assertFalse(app.EngineApp.manual_done(panel, endpoint))
        self.assertEqual((panel.manual, panel.manual_draft, panel.manual_error, panel.manual_checking),
                         (endpoint, "127.0.0.1:8080", "", False))
        panel.refresh.assert_called_once_with(force=True)
        app.EngineApp.manual_done(panel, endpoint, "", None, ("model",), 4)
        self.assertEqual(panel.manual_slots, 4)
        app.EngineApp.disconnect_manual(panel)
        self.assertEqual((panel.manual, panel.manual_draft, panel.manual_error), (None, "", ""))
        self.assertEqual(panel.manual_slots, 0)

    def test_first_use_welcome_has_three_cards(self):
        panel = SimpleNamespace(manual=None, manual_draft="", manual_error="", manual_checking=False,
                                add_engine=Mock(), disconnect_manual=Mock(), connect_manual=Mock())
        panel.manual_form = lambda: app.EngineApp.manual_form(panel)
        labels, buttons = [], []

        def walk(item):
            if isinstance(item, app.Gtk.Label):
                labels.append(item.get_text())
            if isinstance(item, app.Gtk.Button):
                buttons.append(item.get_label())
            child = item.get_first_child()
            while child:
                walk(child)
                child = child.get_next_sibling()

        widget = app.EngineApp.welcome(panel)
        cards = []
        child = widget.get_first_child()
        while child:
            cards.append(child)
            child = child.get_next_sibling()
        self.assertEqual(len(cards), 3)
        walk(widget)
        self.assertIn(f"Welcome to {app.APP_NAME}", labels)
        self.assertIn("Tokenburner is a local AI-assisted app to help you try new engines and manage engine/model launchers.", labels)
        self.assertIn("Connect to an already running local engine", labels)
        self.assertIn("Add your first engine", labels)
        self.assertIn("Add it by providing a GitHub link or tell Tokenburner where it is on disk.", labels)
        self.assertEqual(buttons, ["Connect", "Add engine…"])

        panel.manual = app.engine_review.Endpoint("127.0.0.1", 7878)
        labels.clear()
        buttons.clear()
        walk(app.EngineApp.welcome(panel))
        self.assertIn("Manual engine connected", labels)
        self.assertIn("Disconnect", buttons)
        self.assertIn("Add engine…", buttons)

    def test_detected_engine_setup_asks_before_writing(self):
        found = SimpleNamespace(name="Pyroclast", folder="/engine", launcher="/engine/run.sh",
                                models=(), ready=True)
        panel = SimpleNamespace(discovery=found, ask=Mock(), save_detected=Mock())
        app.EngineApp.setup_detected(panel)
        panel.ask.assert_called_once()
        panel.ask.call_args.args[3]()
        panel.save_detected.assert_called_once_with(found)

    def test_detected_engine_setup_saves_category_and_launcher(self):
        engine = self.root / "Pyroclast_TP_rows"
        engine.mkdir()
        launcher = engine / "nemo-tp.sh"
        launcher.write_text('pyroclast serve --port 7878 --slots "${TOKENBURNER_SLOTS:-1}"\n')
        found = SimpleNamespace(name="Pyroclast", folder=str(engine), launcher=str(launcher),
                                models=("model",), ready=True)
        panel = SimpleNamespace(discovery=found, selected=None, refresh=Mock(), status=Mock(),
                                manual_slots=4, slots={}, running={})
        panel.choose_slots = lambda key, n: app.EngineApp.choose_slots(panel, key, n)
        app.EngineApp.save_detected(panel, found)
        self.assertEqual(app.IMPORTS, {str(launcher)})
        self.assertEqual(app.CATEGORIES["Pyroclast"]["match"], [str(engine)])
        self.assertEqual(app.ASSIGNED[str(launcher)], "Pyroclast")
        self.assertEqual(panel.selected, "Pyroclast")
        self.assertIsNone(panel.discovery)
        self.assertEqual(panel.slots[str(launcher)], 4)
        self.assertEqual(app.load_slots(), {str(launcher): 4})
        panel.refresh.assert_called_once_with(force=True)

    def test_detected_slots_preserve_an_explicit_choice(self):
        engine = self.root / "Pyroclast_TP_rows"
        engine.mkdir()
        launcher = engine / "nemo-tp.sh"
        launcher.write_text('pyroclast serve --slots "${TOKENBURNER_SLOTS:-1}"\n')
        found = SimpleNamespace(name="Pyroclast", folder=str(engine), launcher=str(launcher),
                                models=(), ready=True)
        panel = SimpleNamespace(discovery=found, selected=None, refresh=Mock(), status=Mock(),
                                manual_slots=4, slots={str(launcher): 3}, running={})
        app.write_json(app.SLOTS_FILE, panel.slots)
        app.EngineApp.save_detected(panel, found)
        self.assertEqual(panel.slots[str(launcher)], 3)
        self.assertEqual(app.load_slots(), {str(launcher): 3})

    def test_slots_slider_shows_the_detected_choice(self):
        key = self.launcher('srv --parallel "${TOKENBURNER_SLOTS:-1}"')
        panel = SimpleNamespace(slots={key: 4})
        side = app.EngineApp.slots_slider(panel, key)
        slider = side.get_first_child()
        self.assertIsInstance(slider, app.Gtk.Scale)
        self.assertEqual(slider.get_value(), 4)
        self.assertEqual(side.get_last_child().get_text(), "4 slots")

    def test_context_length_a_user_writes(self):
        for text, tokens in (("", 0), ("32768", 32768), ("32,768", 32768), ("32k", 32768), (" 128 K ", 131072)):
            self.assertEqual(app.context_length(text), tokens)
        for bad in ("lots", "12", "-5000", "99999999", "1.5k5"):
            with self.assertRaises(ValueError, msg=bad):
                app.context_length(bad)

    def test_how_a_script_takes_a_context_length(self):
        cases = (('CTX="${MY_CTX:-4096}"\nsrv --ctx "$CTX"', ("MY_CTX", [4096])),
                 ('if x; then C="${P_CTX:-8192}"; else C="${P_CTX:-4096}"; fi\nsrv --ctx "$C"', ("P_CTX", [4096, 8192])),
                 ('vllm serve x ${TOKENBURNER_CTX:+--max-model-len "$TOKENBURNER_CTX"}', ("TOKENBURNER_CTX", [])),
                 ("/x/llama-server -m a.gguf -c 8192", ("", [8192])), ("/x/llama-server -m a.gguf", ("LLAMA_ARG_CTX_SIZE", [])),
                 ('CTX=4096\nsrv --ctx "${CTX:-1}"', ("", [4096])), ("srv --port 1", ("", [])))
        for index, (text, found) in enumerate(cases):
            self.assertEqual(app.context_setting(self.launcher(text, f"{index}.sh")), found, text)

    def test_context_length_that_applies_now(self):
        item = SimpleNamespace(pid=5, pids=())
        panel = SimpleNamespace(lengths={}, running={}, contexts={}, seen={})
        now = lambda own: app.EngineApp.current_length(panel, "a", own)  # noqa: E731
        self.assertEqual((now([4096]), now([4096, 8192]), now([])), (4096, 0, 0))
        with patch.object(app, "write_json"):
            app.EngineApp.remember_length(panel, "a", 8192)
        self.assertEqual((now([4096, 8192]), now([1024, 2048]), now([])), (8192, 0, 8192))
        panel.running, panel.contexts = {"a": item}, {("a", 5): 4096}
        self.assertEqual(now([4096, 8192]), 4096)
        panel.lengths = {"a": 20000}
        self.assertEqual(now([4096, 8192]), 20000)
        app.EngineApp.remember_length(panel, "a", 20000)  # the user's choice, not the script's
        self.assertEqual(panel.seen, {"a": 8192})

    def test_what_a_launcher_is_given(self):
        key = self.launcher('srv --ctx "${MY_CTX:-4096}" --parallel "${TOKENBURNER_SLOTS:-1}"')
        entry = {"settings": {"PYROCLAST_BESIDE": "2"}, "fingerprint": app.fingerprint(key)}
        panel = SimpleNamespace(slots={key: 3}, lengths={key: 9000}, tuned={key: entry})
        every = app.EngineApp.environment(panel, key)
        self.assertEqual((every["TOKENBURNER_SLOTS"], every["MY_CTX"], every["PYROCLAST_BESIDE"]), ("3", "9000", "2"))
        self.assertNotIn("PYROCLAST_BESIDE", app.EngineApp.environment(panel, key, tuned=False))
        self.launcher('srv --changed --ctx "${MY_CTX:-4096}"')  # what was tuned is no longer this
        self.assertNotIn("PYROCLAST_BESIDE", app.EngineApp.environment(panel, key))
        panel.fingerprints, panel.tuning, panel.tunings = {key: app.fingerprint(key)}, "", {}
        self.assertEqual(app.EngineApp.tune_state(panel, key), "changed")
        entry["fingerprint"] = app.fingerprint(key)
        self.assertEqual(app.EngineApp.tune_state(panel, key), "tuned")

    def test_nothing_starts_or_stops_while_tuning(self):
        key = self.launcher("srv")
        panel = SimpleNamespace(tuning=key, running={}, status=Mock(), pending=("", 0), undoable={}, work=Mock(), ask=Mock())
        with patch.object(app.subprocess, "Popen") as start:
            app.EngineApp.launch(panel, key)
            app.EngineApp.change(panel, key)
            app.EngineApp.update_engine(panel, None, None, ())
            app.EngineApp.undo_update(panel, "x")
        for call in start, panel.work, panel.ask:
            call.assert_not_called()
        self.assertEqual(panel.status.set_text.call_count, 4)

    def test_stopping_is_asked_only_once(self):
        panel = SimpleNamespace(tuning="", running={"a": 1, "b": 1}, stopping_text=Mock(return_value=""), ask=Mock(), work=Mock())
        app.EngineApp.change(panel, self.launcher("srv"), agreed=["a", "b"])
        panel.ask.assert_not_called()
        panel.work.assert_called_once()
        app.EngineApp.change(panel, self.launcher("srv"), agreed=["a"])  # b was started after the user agreed
        panel.ask.assert_called_once()
        panel.work.assert_called_once()

    def test_guide_is_only_for_an_engine_without_launchers(self):
        app.save_engine(None, "Fast", "", None)
        panel = SimpleNamespace(form=Mock(side_effect=KeyError), guided="")
        with self.assertRaises(KeyError):
            app.EngineApp.first_launcher(panel, "Fast")
        self.assertEqual(panel.guided, "Fast")
        key = self.launcher("srv")
        with patch.dict(app.ASSIGNED, {key: "Fast"}):
            app.EngineApp.first_launcher(panel, "Fast")
        app.EngineApp.first_launcher(panel, "Gone")
        self.assertEqual(panel.form.call_count, 1)

    def test_favorites(self):
        keys = [self.launcher(f"vllm serve org/{name}-7B-AWQ", f"{name}.sh") for name in ("Foo", "Bar", "Baz")]
        app.save_engine(None, "vLLM", "", None)
        self.assertEqual(app.favorites(), [])
        for key in keys[:2]:
            app.save_favorite(key, True)
        self.assertEqual((app.favorites(), app.load_favorites()), ([keys[1], keys[0]], set(keys[:2])))
        app.save_favorite(keys[1], False)
        self.assertEqual((app.favorites(), app.load_favorites()), ([keys[0]], {keys[0]}))
        app.remove_entries((keys[0],))  # not shown any more once it is off the list
        self.assertEqual(app.favorites(), [])
        for damaged in ("[broken", '{"a": 1}', "5"):
            app.FAVORITES_FILE.write_text(damaged)
            self.assertEqual(app.load_favorites(), set(), damaged)
        app.FAVORITES_FILE.write_text('["/a.sh", 5, null]')
        self.assertEqual(app.load_favorites(), {"/a.sh"})

    def test_engine_lifecycle(self):
        key = self.launcher("vllm serve x")
        picture = self.root / "logo.svg"
        picture.write_text(PICTURE)
        app.save_engine(None, "vLLM", "", str(picture))
        self.assertEqual(app.family(key), "vLLM")
        for name in ("", "other", "VLLM"):
            with self.assertRaises(ValueError):
                app.save_engine(None, name, "", None)
        with self.assertRaisesRegex(ValueError, "GitHub"):
            app.save_engine("vLLM", "vLLM", "", None, repo="example.com/x")
        self.assertEqual(app.update_sources(), ())
        app.edit_categories(lambda _, assigned: assigned.update({key: "vLLM"}))
        app.save_engine("vLLM", "vLLM 2", "vllm", None, repo="https://github.com/vllm-project/vllm")
        self.assertEqual((app.family(key), [s.name for s in app.update_sources()]), ("vLLM 2", ["vLLM 2"]))
        self.assertEqual(app.load_categories(), (app.CATEGORIES, app.ASSIGNED))
        self.assertEqual(len(list(app.LOGO_DIR.iterdir())), 1)
        app.remove_entries((key,), "vLLM 2")
        self.assertEqual((app.IMPORTS, app.CATEGORIES, app.ASSIGNED), (set(), {}, {}))
        self.assertTrue(Path(key).exists() and picture.exists())

    def test_folder_decides_the_engine(self):
        folder = self.root / "engines/fast"
        (folder / "build").mkdir(parents=True)
        key = self.launcher(f'REPO="{folder}"\n"$REPO/build/server"')
        app.save_engine(None, "Mine", str(folder), None)
        self.assertEqual((app.family(key), app.engine_folder(key)), ("Mine", folder))
        with self.assertRaisesRegex(ValueError, "more than one engine"):
            app.save_engine(None, "All", str(Path.home()), None)

    def test_import_tells_what_is_already_there(self):
        folder = self.root / "engines/fast"
        folder.mkdir(parents=True)
        app.save_engine(None, "Fast", str(folder), None)
        for name in ("Foo-7B-Q8_0.gguf", "Bar-9B-Q8_0.gguf"):
            (self.root / name).write_text("")
        text = f'{folder}/server -m "{self.root}/%s" --port %d\n'
        first = self.launcher(text % ("Foo-7B-Q8_0.gguf", 8001), "first.sh")
        new, link = self.root / "new.sh", self.root / "link.sh"
        new.write_text(text % ("Foo-7B-Q8_0.gguf", 8002))
        link.symlink_to(first)
        self.assertEqual((app.already_imported(str(link)), app.already_imported(str(new))), (first, None))
        told = app.import_text(str(new), "Fast")
        for part in ("Engine: Fast", "Model: Foo 7B", "Port: 8002", "same model is already used by: Foo 7B (first.sh)"):
            self.assertIn(part, told)
        new.write_text(Path(first).read_text())
        self.assertIn("same content: Foo 7B (first.sh)", app.import_text(str(new), "Fast"))
        new.write_text(text % ("Bar-9B-Q8_0.gguf", 8001))
        self.assertNotIn("already", app.import_text(str(new), "Fast"))
        app.save_engine(None, "Slow", "", None)
        self.assertIn("starts Fast, not Slow, so it is added to Fast", app.import_text(str(new), "Slow"))
        self.assertEqual(app.import_target(str(new), "Slow"), "Fast")
        new.write_text("something --port 1\n")
        self.assertIn("so it is added to Slow", app.import_text(str(new), "Slow"))
        self.assertEqual(app.import_target(str(new), "Slow"), "Slow")
        with self.assertRaisesRegex(ValueError, "belongs to the engine Fast"):
            app.save_engine(None, "Copy", str(folder), None)
        app.save_engine("Fast", "Faster", str(folder), None)

    def test_launch_marks_the_engine_and_respects_a_used_port(self):
        key = self.launcher("server --port 8123", "my engine.sh")
        panel = SimpleNamespace(tuning="", lengths={}, tuned={}, pending=("", 0), slots={}, served=set(), refresh=Mock(), status=Mock())
        panel.environment = lambda key: app.EngineApp.environment(panel, key)
        with patch.object(app.shutil, "which", lambda name: name == "xterm"), patch.object(app.subprocess, "Popen") as start:
            with patch.object(app.engine_process, "port_user", lambda port: "nginx (PID 5)"):
                app.EngineApp.launch(panel, key)
            start.assert_not_called()
            panel.status.set_text.assert_called_with("Cannot start: port 8123 is in use by nginx (PID 5).")
            with patch.object(app.engine_process, "port_user", lambda port: ""):
                app.EngineApp.launch(panel, key)
        self.assertEqual(start.call_args.args[0][-4:], ["env", f"{MARK}={key}", "bash", key])
        self.assertEqual(panel.pending[0], key)

    def test_stop_ends_only_the_chosen_engine_and_switch_all(self):
        one, two = self.launcher("a", "a.sh"), self.launcher("b", "b.sh")
        panel = SimpleNamespace(tuning="", running={k: Running(k, 9, 8000, (9,)) for k in (one, two)}, launch=Mock(), status=Mock(),
                                stopping_text=lambda keys: "", ask=lambda *args: args[-1](), work=lambda _, job, done: done(job()))
        with patch.object(app.engine_process, "stop", return_value=[]) as stop, patch.object(app.time, "sleep") as sleep:
            app.EngineApp.change(panel, None, (one,))
            self.assertEqual([c.args for c in stop.call_args_list], [(one,)])
            panel.launch.assert_not_called()
            sleep.assert_not_called()
            sleep.side_effect = lambda _: (self.assertEqual(stop.call_count, 3), panel.launch.assert_not_called())
            app.EngineApp.change(panel, two)
            sleep.assert_called_once_with(app.UNLOAD_SECONDS)  # after the last stop, before the start
            self.assertEqual([c.args for c in stop.call_args_list], [(one,), (one,), (two,)])
            panel.launch.assert_called_once_with(two)
        with patch.object(app.engine_process, "stop", return_value=[77]), self.assertRaisesRegex(RuntimeError, "77"):
            app.EngineApp.change(panel, two)
        panel.launch.assert_called_once()

    def test_stopping_a_busy_engine_is_pointed_out(self):
        key = self.launcher("a", "a.sh")
        panel = SimpleNamespace(running={key: Running(key, 9, 8000, (9,))})
        for found, told in ((Load(4, 2, 1, ""), "answering 3 chats right now"), (Load(4, 1, 0, ""), "answering 1 chat right now"),
                            (Load(4, 0, 0, ""), ""), (None, "")):
            panel.watches = {(key, 9): SimpleNamespace(page=True, look=lambda: found)}
            text = app.EngineApp.stopping_text(panel, [key])
            self.assertIn(told, text)
            self.assertEqual("⚠" in text, bool(told))
        panel.watches = {}
        self.assertNotIn("⚠", app.EngineApp.stopping_text(panel, [key]))

    def returning(self, idle, **other):
        """The app with a default model while another one runs that nobody has used for idle seconds."""
        default, now = self.launcher("a", "a.sh"), self.launcher("b", "b.sh")
        app.IMPORTS.update((default, now))
        self.addCleanup(app.IMPORTS.clear)
        watch = SimpleNamespace(page=True, tries=0, look=Mock(return_value=True), idle=Mock(return_value=idle), stuck=lambda: 0)
        panel = SimpleNamespace(**{**dict(running={now: Running(now, 9, 8000, (9,))}, watches={(now, 9): watch}, fallback=(default, 30), stay=set(),
                                          busy=False, pending=("", 0), editing=None, tuning="", launch=Mock(), work=lambda _, job, done: done(job())), **other})
        for name in "default_waits", "idle_enough", "return_text":
            setattr(panel, name, getattr(app.EngineApp, name).__get__(panel))
        return panel, default, now, watch

    def go_back(self, panel):
        with patch.object(app.engine_process, "stop", return_value=[]) as stop, patch.object(app.Gtk.Window, "list_toplevels", return_value=[]), \
                patch.object(app.time, "sleep") as sleep:
            app.EngineApp.return_to_default(panel)
        self.assertEqual([call.args for call in sleep.call_args_list], [(app.UNLOAD_SECONDS,)] if stop.called else [])
        return [call.args[0] for call in stop.call_args_list]

    def test_returns_to_the_default_model_when_idle(self):
        panel, default, now, _ = self.returning(1801)
        self.assertEqual(self.go_back(panel), [now])
        panel.launch.assert_called_once_with(default)

    def test_stays_when_used_wanted_or_unknown(self):
        cases = {"used lately": (1700, {}), "no default": (9999, {"fallback": ("", 30)}), "nothing runs": (9999, {"running": {}}),
                 "busy app": (9999, {"busy": True}), "starting": (9999, {"pending": ("x", 1)}), "engine tells nothing": (9999, {"watches": {}})}
        for name, (idle, other) in cases.items():
            with self.subTest(name):
                panel, *_ = self.returning(idle, **other)
                self.assertEqual(self.go_back(panel), [])
                panel.launch.assert_not_called()
        panel, default, now, watch = self.returning(9999)
        panel.stay.add((now, 9))
        self.assertEqual(self.go_back(panel), [])
        self.assertIn("Stays on", panel.return_text(now, panel.running[now]))
        panel.stay.clear()
        panel.running[default] = Running(default, 10, 8001, (10,))  # it runs beside the other one
        self.assertEqual(self.go_back(panel), [])

    def test_a_chat_that_comes_at_the_last_moment_is_not_cut_off(self):
        panel, _, _, watch = self.returning(1801)
        watch.look.side_effect = lambda: setattr(watch, "idle", lambda: 0) or True
        self.assertEqual(self.go_back(panel), [])
        panel, _, _, watch = self.returning(1801)
        watch.look.return_value = None  # no answer
        self.assertEqual(self.go_back(panel), [])
        panel.launch.assert_not_called()

    def test_line_about_going_back(self):
        panel, default, now, watch = self.returning(600)
        name = app.profile(default)[0]
        self.assertEqual(panel.return_text(now, panel.running[now]), f"Returns to {name} in 20 min")
        watch.idle.return_value = 0
        self.assertEqual(panel.return_text(now, panel.running[now]), f"Returns to {name} after 30 min without a chat")
        watch.stuck = lambda: 360
        self.assertIn("not moved on for 6 minutes", panel.return_text(now, panel.running[now]))
        watch.stuck, watch.page, watch.tries = (lambda: 0), None, 5
        self.assertIn("does not tell", panel.return_text(now, panel.running[now]))

    def test_state_of_the_return(self):
        panel, default, now, watch = self.returning(600)
        def state():
            return app.EngineApp.fallback_state(panel)
        watch.load = Load(1, 0, 0, "")
        self.assertEqual(state(), ("Back in 20 min", True))
        watch.load = Load(1, 1, 0, "")
        self.assertEqual(state(), ("Waiting · chat running", True))
        panel.stay.add((now, 9))
        self.assertEqual(state(), ("Paused by Stay", False))
        panel.stay.clear()
        watch.page, watch.load, watch.tries = None, None, 4
        self.assertEqual(state(), ("No chat info", False))
        panel.running = {default: Running(default, 10, 8001, (10,))}
        self.assertEqual(state(), ("Running", True))
        panel.running = {}
        self.assertEqual(state(), ("Back after 30 min idle", True))
        Path(default).unlink()
        self.assertFalse(state()[1])
        panel.fallback = "", 30
        self.assertEqual(state(), ("Off", False))

    def test_default_model_is_saved_and_a_damaged_file_turns_it_off(self):
        with patch.object(app, "FALLBACK_FILE", self.root / "default.json"):
            self.assertEqual(app.load_fallback(), ("", 30))
            app.save_fallback("/x/a.sh", 45)
            self.assertEqual(app.load_fallback(), ("/x/a.sh", 45))
            for text in ("{", "[]", '{"launcher": 1, "minutes": 5}', '{"launcher": "/a.sh", "minutes": 0}', '{"launcher": "/a.sh", "minutes": true}'):
                app.FALLBACK_FILE.write_text(text)
                self.assertEqual(app.load_fallback(), ("", 30))

    def test_launchers_are_read_again_only_after_a_change(self):
        key = self.launcher("server --port 8001", "a.sh")
        app.IMPORTS.add(key)
        self.addCleanup(app.IMPORTS.clear)
        panel = SimpleNamespace(tuned={}, read=(0, None, None, None))
        read = app.EngineApp.read_launchers
        self.assertEqual(read(panel)[0], {key: 8001})
        with patch.object(app.engine_process, "launcher_port", side_effect=AssertionError):
            self.assertEqual(read(panel)[0], {key: 8001})
        Path(key).write_text("server --port 80022")
        self.assertEqual(read(panel)[0], {key: 0})
        Path(key).write_text("server --port 8002")
        self.assertEqual(read(panel)[0], {key: 8002})
        Path(key).unlink()
        self.assertFalse(read(panel)[1][0][2])

    def test_question_after_a_rebuild_is_asked_once(self):
        key = self.launcher("a", "a.sh")
        item = {"folder": "/x", "before": "b", "after": "a", "ref": "r", "keep": "/k", "built": True, "test": True}
        with patch.object(app.engine_update, "LAST", self.root / "last.json"), patch.object(app.threading, "Thread") as thread:
            app.engine_update.remember(app.family(key), item)
            for _ in range(2):  # the second time with what was read before the first
                app.EngineApp.test_update(SimpleNamespace(undoable={app.family(key): dict(item)}, status=Mock()), key, 8000)
            thread.assert_called_once()

    def test_card_picture_follows_the_hardware(self):
        plain = self.launcher("server --gpu 0", "a.sh")
        for number, (vendors, smi, makers, picture) in enumerate((
                (["0x1002", "0x1002"], None, ["amd"], "amd"),
                (["0x1002", "0x10de"], None, ["nvidia", "amd"], "nvidia"),
                (["0x8086", "0x1002"], None, ["amd"], "amd"),
                (["0x8086"], None, [], ""),
                ([], "/bin/nvidia-smi", ["nvidia"], "nvidia"),
                ([], None, [], ""))):
            drm = self.root / f"drm{number}"
            for index, vendor in enumerate(vendors):
                (drm / f"renderD{128 + index}/device").mkdir(parents=True)
                (drm / f"renderD{128 + index}/device/vendor").write_text(vendor + "\n")
            with patch.object(app.shutil, "which", lambda _: smi):
                self.assertEqual(app.gpu_makers(drm), makers)
            self.assertEqual(app.gpu_maker(plain, makers), picture)
        for text, makers, picture in (
                ("CUDA_VISIBLE_DEVICES=0 server", ["amd"], "nvidia"),
                ("server --device ROCm0", ["nvidia", "amd"], "amd"),
                ("export HIP_VISIBLE_DEVICES=0,1", [], "amd"),
                ("# cuda\nserver --device ROCm0 # not CUDA", ["nvidia", "amd"], "amd"),
                ("server --device Vulkan0", ["amd"], "amd"),
                ("server --device Vulkan0", ["nvidia"], "nvidia"),
                ("HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 server", ["amd"], "amd"),
                ("export GGML_CUDA_OOM_SPARE_MB=1024\nserver", ["amd"], "amd"),
                ("export GGML_CUDA_OOM_SPARE_MB=1024\nserver", ["nvidia"], "nvidia"),
                ("GGML_CUDA_OOM_SPARE_MB=1024 server --device CUDA0", ["amd"], "nvidia"),
                ("server chips.gguf", [], "")):
            self.assertEqual(app.gpu_maker(self.launcher(text, "c.sh"), makers), picture, text)
        for maker in app.GPU_MAKERS:
            self.assertTrue((app.APP_DIR / f"icons/{maker}-gpu.svg").is_file())

    def test_icons_that_come_with_the_app(self):
        icons = sorted(app.ENGINE_ICONS.glob("*.svg"))
        self.assertEqual(len(icons), 8)
        for icon in icons:
            app.save_engine(None, icon.stem, "", str(icon))
            self.assertEqual((app.LOGO_DIR / app.CATEGORIES[icon.stem]["logo"]).read_bytes(), icon.read_bytes())
        app.save_engine("chip", "chip", "", "")  # clearing deletes the app's copy only
        self.assertTrue(all(icon.is_file() for icon in icons))

    def test_dashboard_that_comes_with_an_engine(self):
        folder = self.root / "Pyroclast"
        for name in ("target/release", "tools"):
            (folder / name).mkdir(parents=True)
        key = self.launcher(f"exec {folder}/target/release/pyroclast --port 8123", "a.sh")
        self.assertIsNone(app.dashboard(key))
        (folder / "target/release/pyroclast").write_text("")
        self.assertIsNone(app.dashboard(key))
        panel = SimpleNamespace(running={key: Running(key, 9, 8124, (9,))}, status=Mock())
        for name in ("monitor.py", "dashboard.py"):
            script = folder / "tools" / name
            script.write_text("")
            self.assertEqual(app.dashboard(key), script)
            with patch.object(app.shutil, "which", lambda name: name == "xterm"), patch.object(app.subprocess, "Popen") as start:
                app.EngineApp.open_dashboard(panel, key)
            self.assertEqual(start.call_args.args[0][-4:], ["env", "PYROCLAST_PORT=8124", sys.executable, str(script)])
            self.assertEqual(len(start.call_args.args[0]) > 4, name == "monitor.py")
        self.assertIsNone(app.dashboard(self.launcher("server --port 1", "b.sh")))

    def test_engine_that_was_built_is_added(self):
        folder = self.root / "fast"
        (folder / ".git").mkdir(parents=True)
        item = {"name": "Fast", "folder": str(folder), "repo": "https://github.com/a/fast", "build": "make x", "own": True, "show": True, "state": "done"}
        panel = SimpleNamespace(status=Mock(), refresh=Mock(), render=Mock(), ask=Mock(), open_folder=Mock(), first_launcher=Mock(), selected=None)
        app.EngineApp.end_build(panel, item)
        panel.open_folder.assert_called_once_with(str(folder))
        self.assertEqual((panel.selected, app.CATEGORIES["Fast"]["match"], app.CATEGORIES["Fast"]["build"]), ("Fast", [str(folder)], "make x"))
        app.EngineApp.end_build(panel, {**item, "name": "Other", "state": "build-failed"})
        self.assertNotIn("Other", app.CATEGORIES)
        panel.ask.assert_called_once()
        app.EngineApp.end_build(panel, {**item, "name": "Other", "folder": "/nowhere", "state": "download-failed"})
        panel.ask.assert_called_once()

    def test_first_engine_goes_on_to_its_model_or_says_why_not(self):
        folder = self.root / "fast"
        (folder / ".git").mkdir(parents=True)
        item = {"name": "Fast", "folder": str(folder), "repo": "https://github.com/a/fast", "build": "make x", "own": False, "show": False,
                "state": "done", "first": True, "tried": ["hip"]}
        panel = SimpleNamespace(status=Mock(), refresh=Mock(), render=Mock(), ask=Mock(), create_launcher=Mock(), first_launcher=Mock(),
                                build_engine=Mock(), get_engine=Mock(), selected=None, guided="")
        panel.first_failed = lambda *found: app.EngineApp.first_failed(panel, *found)
        app.EngineApp.end_build(panel, item)
        self.assertEqual(panel.create_launcher.call_args.args[0], "Fast")
        panel.first_launcher.assert_not_called()
        plan = SimpleNamespace(backends=("hip", "vulkan", "cpu"))
        with patch.object(app.engine_build, "plan_at", return_value=plan), \
                patch.object(app.engine_build, "simple_backend", lambda plan, makers, folder, tried=(): "vulkan" if "hip" in tried else "hip"):
            for output, words, avoid in (("a.c: error: odd", "for your graphics card, with Vulkan", ["hip"]), ("No space left on device", "disk is full", [])):
                app.EngineApp.end_build(panel, {**item, "state": "build-failed"}, output)
                title, details, action, again = panel.ask.call_args.args
                self.assertEqual((title, action), ("Fast was not built", "Try again"))
                self.assertIn(words, details)
                again()
                self.assertEqual(panel.build_engine.call_args.args, (plan, True, {"folder": str(folder), "tried": ["hip"], "avoid": avoid}))
        app.EngineApp.end_build(panel, {**item, "folder": "/nowhere", "state": "download-failed"}, "Could not resolve host: github.com")
        self.assertIn("internet", panel.ask.call_args.args[1])
        panel.ask.call_args.args[3]()
        panel.get_engine.assert_called_once_with(item["repo"])

    def test_monitor_page_of_an_engine(self):
        key = self.launcher("vllm serve x")
        app.save_engine(None, "vLLM", "", None, monitor="/metrics")
        self.assertEqual(app.monitor_page(key, 8001), "http://localhost:8001/metrics")
        with self.assertRaisesRegex(ValueError, "web address"):
            app.save_engine("vLLM", "vLLM", "", None, monitor="file:///etc/passwd")
        app.save_engine("vLLM", "vLLM", "", None)
        self.assertEqual(app.monitor_page(key, 8001), "")

    def test_removal_tells_what_is_lost_and_kept(self):
        key = self.launcher("vllm serve x")
        app.save_engine(None, "vLLM", "", str(app.ENGINE_ICONS / "bolt.svg"), repo="https://github.com/a/b")
        told = app.removal_text((key,), "vLLM")
        for part in ("the engine and its launcher\n•  go.sh", "Forgotten: its logo and GitHub address\n", "Kept on disk", "add the engine again and import"):
            self.assertIn(part, told)
        self.assertNotIn("Forgotten", app.removal_text((key,)))
        self.assertIn("page of vLLM", app.removal_text((key,)))
        app.save_engine(None, "Bare", "", None)
        self.assertIn("It has no launchers", app.removal_text((), "Bare"))
        self.assertNotIn("Forgotten", app.removal_text((), "Bare"))

    def test_slots_need_a_script_that_uses_them(self):
        for text, expected in (('llama-server --parallel "${TOKENBURNER_SLOTS:-1}"', True), ("x --max-num-seqs $TOKENBURNER_SLOTS", True),
                               ('SLOTS="${PYROCLAST_SLOTS:-1}"  # chats', True), ("x --parallel 4 # ${TOKENBURNER_SLOTS}", False),
                               ("# ${TOKENBURNER_SLOTS}", False), ("x $TOKENBURNER_SLOTS_OLD", False)):
            self.assertEqual(app.takes_slots(self.launcher(text, "s.sh")), expected, text)

    def test_saved_slots(self):
        app.write_json(app.SLOTS_FILE, {"a": 1, "b": 16, "c": 10000, "d": 0, "e": "4", "f": True, "g": 7})
        self.assertEqual(app.load_slots(), {"a": 1, "b": 16, "g": 7})

    def test_import_tells_the_slots(self):
        for text, expected in (("srv --parallel 4", "Slots: 4, fixed in the script."), ("srv", "Slots: none found, so the engine decides"),
                               ('srv -np "${TOKENBURNER_SLOTS:-3}"', "Slots: 3. You can change them with a slider.")):
            self.assertIn(expected, app.import_text(self.launcher(text), "Any"), text)

    def test_graphics_memory(self):
        for name, total in (("renderD128", 24), ("renderD129", 2), ("renderD130", 24)):
            device = self.root / "drm" / name / "device"
            device.mkdir(parents=True)
            (device / "mem_info_vram_total").write_text(str(total * 2**30))
            (device / "mem_info_vram_used").write_text(str(2**30))
        cards = app.amd_gpus(self.root / "drm")  # the small one is built into the processor
        self.assertEqual([read() for _, read in cards], [(2**30, 24 * 2**30)] * 2)
        answer = Mock(stdout="NVIDIA GeForce RTX 4090, 1024, 24564\nOdd, One, [N/A], [N/A]\n")
        with patch.object(app.shutil, "which", lambda _: None):
            cards = app.NvidiaGpus()
        with patch.object(app.subprocess, "run", return_value=answer):
            self.assertEqual(cards.ask(), [("NVIDIA GeForce RTX 4090", (1024 * 2**20, 24564 * 2**20)), ("Odd, One", None)])
        with patch.object(app.subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 1)):
            self.assertEqual(cards.ask(), [])


if __name__ == "__main__":
    unittest.main()
