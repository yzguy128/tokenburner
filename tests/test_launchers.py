import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_detect import detect_engine  # noqa: E402
from engine_gpu import launcher_layout  # noqa: E402
from engine_model import FREED, READ, describe_model, freed_model, launcher_slots, program_folder, split_name  # noqa: E402


class LauncherTests(unittest.TestCase):
    def detect(self, text, **extra):
        terms = {n: [n.lower()] for n in ("Valinor", "Pyroclast", "Strata", "Carnelian")}
        terms.update(extra)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "models").mkdir()
            (root / "models/profile.json").write_text('{"exe": "/x/Carnelian/build/strata"}')
            (root / "inner.sh").write_text('cd "${REPO:-$HOME/LLM/Valinor}"\n./build/bin/llama-server\n')
            (root / "a b.sh").write_text(text)
            return detect_engine(root / "a b.sh", terms, {"some-route": "Valinor"}, root / "models")

    def test_detects_engine_from_commands(self):
        for text, engine in (
                ("exec /opt/Pyroclast_TP/target/release/pyroclast --tp 2", "Pyroclast"),
                ('REPO="$HOME/LLM/Valinor"\ncd "$REPO"\n./build/bin/llama-server -m x.gguf', "Valinor"),
                ('exec bash "$(dirname -- "$0")/inner.sh"', "Valinor"),
                ('D="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\nbash "$D/inner.sh"', "Valinor"),
                ("bash ~/LLM/run-engine.sh some-route", "Valinor"),
                ("cd /x/Strata\npython -m serve.server --engine strata --config profile.json", "Carnelian"),
                ("strata --serve", "Strata")):
            self.assertEqual(self.detect(text), engine, text)

    def test_unknown_or_unclear_engines_are_not_guessed(self):
        for text in ("/opt/llama.cpp/build/bin/llama-server -m x.gguf",
                     "vllm serve org/model --served-model-name strata",
                     "vllm serve ~/models/Strata-7B/ # like pyroclast",
                     'echo "pyroclast is better"\nvllm serve x',
                     "llama-server -m strata.gguf --log-file valinor",
                     "/x/Valinor/server & /x/Strata/server"):
            self.assertIsNone(self.detect(text), text)

    def test_added_engines_are_detected(self):
        self.assertEqual(self.detect("uv run vllm serve x", vLLM=["vllm"]), "vLLM")
        self.assertEqual(self.detect("python3 -m vllm.entrypoints.openai.api_server", vLLM=["vllm"]), "vLLM")
        self.assertEqual(self.detect("docker run --rm ghcr.io/ggml-org/llama.cpp:server",
                                     Llama=["llama.cpp"]), "Llama")
        self.assertEqual(self.detect("/x/Valinor/build/bin/llama-server", Llama=["llama-server"]), "Valinor")

    def test_model_names_become_titles(self):
        for name, title, details in (
                ("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf", "NemoChonk 95B", "MXFP4 MoE"),
                ("NemoChonk-Nano-95B-A7B-Preview-Spellbreak-MXFP4.basalt", "NemoChonk 95B", "Spellbreak MXFP4"),
                ("Qwen3.8-Flash-Next-AD-4.27bpw-Q4_K_M-M64-00001-of-00003.gguf", "Flash-Next", "AtomicChat Q4_K_M"),
                ("Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf", "Qwen4 35B", "Avalon IQ4K"),
                ("qwen4-35b-a3b-ud-q4km-trunk40.gguf", "Qwen4 35B", "UD Q4_K_M"),
                ("bartowski/Llama-3.3-70B-Instruct-GGUF:IQ4_XS", "Llama 3.3 70B", "IQ4_XS"),
                ("org/Mixtral-8x7B-Instruct-AWQ", "Mixtral 8X7B", "AWQ"),
                ("gemma3:27b-it-q4_K_M", "Gemma3 27B", "Q4_K_M")):
            self.assertEqual(split_name(name)[:2], (title, details), name)

    def test_imported_model_drafter_and_vision(self):
        dot = "  ·  "
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "my scripts"
            models = root / "models"
            for name in ("Foo-7B-Q4_K_M/Foo-7B-Q4_K_M.gguf", "Foo-7B-Q4_K_M/mtp-Foo.gguf", "Foo-7B-Q8_0.gguf",
                         "Foo-DFlash2.gguf", "mmproj.gguf"):
                (models / name).parent.mkdir(parents=True, exist_ok=True)
                (models / name).write_text("")
            (root / "inner.sh").write_text(
                'M="${MY_MODEL:-/x/Bar-9B-Q2_K.gguf}"\nD="${MY_DRAFT:-off}"\nserver -m "$M" -md "$D"\n')
            (root / "p.json").write_text(
                f'{{"exe": "/x/strata", "args": ["--native", "{models}/Foo-7B-Q8_0.gguf", "--draft", "dflash2"]}}')
            script = root / "go.sh"
            here = 'D=$(cd -- "$(dirname -- "$0")" && pwd)\nM="$D/models"\n'
            for text, expected, own in (
                    ('srv -m "$M/Foo-7B-Q8_0.gguf"', "Q8_0", False),
                    ('E="$M/mmproj.gguf"\nif [[ ! -f "$E" ]]; then E=off; fi\n'
                     'args=(-m "$M/Foo-7B-Q8_0.gguf" -md "$M/Foo-DFlash2.gguf")\nargs+=(--mmproj "$E")',
                     dot.join(("Q8_0", "DFlash2", "Vision")), False),
                    ('srv -m "$M/Foo-7B-Q8_0.gguf" --mmproj "$M/gone.gguf" -md "$M/gone-mtp.gguf"', "Q8_0", False),
                    ('srv -m "$M/Foo-7B-Q8_0.gguf" --mmproj "$UNSET" --draft off', "Q8_0", False),
                    ('id=b\ncase "$id" in\n a) F=Foo-7B-Q2_K.gguf ;;\n b)\n F=Foo-7B-Q8_0.gguf ;;\n'
                     ' *) F=Foo-7B-Q3_K.gguf ;;\nesac\nsrv -m "$M/$F"', "Q8_0", False),
                    ('export MY_MODEL="$M/Foo-7B-Q8_0.gguf"\nMY_DRAFT="$M/Foo-DFlash2.gguf" exec bash "$D/inner.sh"',
                     "Q8_0" + dot + "DFlash2", False),
                    ("python -m serve.server --config p.json", "Q8_0" + dot + "DFlash2", False),
                    ('srv --model "$M/Foo-7B-Q4_K_M"', "Q4_K_M", False),
                    ('srv --model "$M/Foo-7B-Q4_K_M"', "Q4_K_M" + dot + "MTP", True),
                    ('srv --model "$M/Foo-7B-Q4_K_M" --draft off', "Q4_K_M", True)):
                script.write_text(here + text + "\n")
                self.assertEqual(describe_model(script, models, (), own), ("Foo 7B", expected), text)
            for text in ("python -m http.server", 'case "$1" in\n a) F=A-7B-Q2_K.gguf ;;\n b) F=B-7B-Q8_0.gguf ;;\n'
                         'esac\nsrv -m "$F"'):
                script.write_text(text + "\n")
                self.assertIsNone(describe_model(script, models), text)

    def test_scripts_that_hand_over(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for engine, program in (("Foo", "build/bin/llama-server"), ("Foo-new", "build/bin/llama-server"), ("Bar", "target/release/bar")):
                file = root / engine / program
                file.parent.mkdir(parents=True)
                file.write_text("")
                file.chmod(0o755)
            for name in ("A-7B-Q8_0.gguf", "B-9B-Q4_K_M.gguf"):
                (root / name).write_text("")
            (root / "p.json").write_text(f'{{"exe": "{root}/Bar/target/release/bar", "gpu": [0, 1], '
                                         f'"args": ["-m", "{root}/B-9B-Q4_K_M.gguf", "--tensor-parallel", "2"]}}')
            here = 'D=$(cd -- "$(dirname -- "$0")" && pwd)\n'
            (root / "engine.sh").write_text(here + 'cd "${REPO:-$D/Foo}"\nMODEL="${1:-$D/A-7B-Q8_0.gguf}"\n'
                                            './build/bin/llama-server -m "$MODEL" --device "${GPUS:-ROCm0}" -sm "${SPLIT:-none}"\n')
            (root / "all.sh").write_text(here + '"$D/Foo/build/bin/llama-server" "$@"\n')
            (root / "profile.sh").write_text(here + 'config="$D/$2"\npython3 -m serve --config "$config"\n')
            script = root / "go.sh"
            for text, model, layout, folder in (
                    ('exec bash "$D/engine.sh"', "A 7B", (1, ""), "Foo"),
                    ('export REPO="$D/Foo-new"\nexec bash "$D/engine.sh" "$D/B-9B-Q4_K_M.gguf"', "B 9B", (1, ""), "Foo-new"),
                    ('GPUS=ROCm0,ROCm1 SPLIT=layer bash "$D/engine.sh"', "A 7B", (2, "Layer Split"), "Foo"),
                    ('exec "$D/all.sh" -m "$D/B-9B-Q4_K_M.gguf" -sm tensor -ts 1,1', "B 9B", (2, "Tensor Parallel"), "Foo"),
                    ('exec bash "$D/profile.sh" x p.json', "B 9B", (2, "Tensor Parallel"), "Bar")):
                script.write_text(here + text + "\n")
                self.assertEqual((describe_model(script, root / "none")[0], launcher_layout(script, root / "none"),
                                  program_folder(script, root / "none")), (model, layout, root / folder), text)
            (root / "engine.sh").write_text("server --gpu 0,1 --gpu-mode tp\n")  # a change further down is noticed at once
            script.write_text(here + 'bash "$D/engine.sh"\n')
            self.assertEqual(launcher_layout(script, root)[0], 2)
            (root / "engine.sh").write_text("server --gpu 0\n")
            self.assertEqual(launcher_layout(script, root)[0], 1)
            script.write_text('bash "$0"\nbash ./go.sh\n')  # calls itself
            self.assertIsNone(program_folder(script, root))

    def test_slots(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "go.sh"
            for text, expected in (("llama-server -m x.gguf --parallel 4", 4), ("llama-server \\\n  -np 2", 2), ("vllm serve a/b --max-num-seqs=32", 32),
                                   ('SLOTS="${PYROCLAST_SLOTS:-1}"\npyroclast serve --slots "$SLOTS"', 1),
                                   ('llama-server --parallel "${TOKENBURNER_SLOTS:-6}"', 6), ("OLLAMA_NUM_PARALLEL=3 ollama serve", 3),
                                   ("cmake --build build --parallel 18\nllama-server -np 5", 5), ("mpirun -np 2 server", 0),
                                   ("# --parallel 4\nserver", 0), ("server --parallel -1", 0), ("server --parallel $UNKNOWN", 0)):
                script.write_text(text + "\n")
                self.assertEqual(launcher_slots(script, Path(d)), expected, text)

    def test_uncensored_and_abliterated(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            script = root / "go.sh"
            for text, expected in (("vllm serve someone/Foo-7B-abliterated --port 1", "abliterated"), ("vllm serve someone/Foo-7B", ""),
                                   ("ollama run dolphin-uncensored", "uncensored"), ("vllm serve someone/Foo-7B # uncensored", ""),
                                   ("vllm serve x/Foo-Uncensored-Heretic", "abliterated"),
                                   ("srv --model /home/unbound/models/a/Foo-7B.gguf", ""), ("echo uncensored", "")):
                script.write_text(text + "\n")
                self.assertEqual(freed_model(script, (), root), expected, text)
            for name, content, expected in (("Foo-Uncensored.gguf", b"", "uncensored"), ("Foo.gguf", b"GGUF general.name Foo", ""),
                                            ("Bar.gguf", b"GGUF general.tags abliterated tokenizer.x", "abliterated"),
                                            ("Baz-Uncensored.gguf", b"GGUF general.name Baz Abliterated", "abliterated"),
                                            ("Qux.gguf", b"GGUF general.name Qux tokenizer.ggml.tokens uncensored", "")):
                (root / name).write_bytes(content)
                self.assertEqual(freed_model(script, [root / name], root), expected, name)
            for kind in FREED:
                self.assertTrue((Path(__file__).resolve().parents[1] / f"icons/{kind}.svg").is_file())

    def test_many_cards(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.sh"
            for text, layout in (("llama-server -m a.gguf --device " + ",".join(f"CUDA{n}" for n in range(8)), (8, "Layer Split")),
                                 ("llama-server -m a.gguf -dev ROCm0,ROCm1 -sm none", (1, "")),
                                 ("llama-server -m a.gguf -dev ROCm0,ROCm1 -sm row", (2, "Row Split")),
                                 ("llama-server -m a.gguf --device CUDA0", (1, "")),
                                 ("server --gpu 0,1", (0, "Unknown")),
                                 ("vllm serve a --tensor-parallel-size 8", (8, "Tensor Parallel"))):
                path.write_text(text + "\n")
                READ.clear()
                self.assertEqual(launcher_layout(path, Path(folder)), layout, text)


if __name__ == "__main__":
    unittest.main()
