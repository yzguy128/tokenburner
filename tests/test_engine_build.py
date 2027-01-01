import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_build as eb  # noqa: E402
import engine_model  # noqa: E402
from test_engine_update import sh  # noqa: E402

URL = "https://github.com/a/fast"
GGML = "option(GGML_CUDA \"x\" OFF)\noption(GGML_HIP \"x\" OFF)\noption(GGML_VULKAN  \"x\" OFF)\n"


def plan(files, branch=""):
    return eb.plan(URL, branch, {name.split("/")[0] for name in files}, lambda name: files.get(name, ""))


class PlanTests(unittest.TestCase):
    def test_ways_of_building(self):
        llama = plan({"CMakeLists.txt": "cmake_minimum_required(VERSION 3.14...3.28)\n", "ggml/CMakeLists.txt": GGML, ".gitmodules": "", "pyproject.toml": ""})
        self.assertEqual((llama.name, llama.kind, llama.backends, llama.cmake, llama.glslc, llama.modules),
                         ("fast", "cmake", ("hip", "cuda", "vulkan", "cpu"), (3, 14), False, True))
        self.assertEqual(plan({"CMakeLists.txt": "project(x)"}).backends, ())
        self.assertTrue(plan({"CMakeLists.txt": GGML, "ggml/src/ggml-vulkan/CMakeLists.txt": "find_package(Vulkan COMPONENTS glslc)"}).glslc)
        self.assertIn("hip", plan({"CMakeLists.txt": "", ".gitmodules": '[submodule "x"]\n\tpath = third_party/llama.cpp\n'}).backends)
        self.assertEqual(plan({"Cargo.toml": ""}).kind, "cargo")
        self.assertEqual(plan({"CMakeLists.txt": "", "setup.py": "", "pyproject.toml": ""}).kind, "")
        other = plan({"setup.sh": "", "README.md": ""})
        self.assertEqual((other.kind, other.setup, eb.command(other)), ("", ("setup.sh",), ""))

    def test_commands(self):
        ggml = plan({"CMakeLists.txt": GGML, ".gitmodules": ""})
        with patch.object(eb, "rocm", return_value=Path("/opt/my rocm")), patch.object(eb, "amd_targets", return_value=["gfx1100", "gfx1200"]), \
                patch.object(eb, "nvcc", return_value=None), patch.object(eb.engine_update, "jobs", return_value=6):
            self.assertEqual(eb.command(ggml, "hip"), "git submodule update --init --recursive && HIPCXX=\"$('/opt/my rocm'/bin/hipconfig -l)/clang\" "
                             "HIP_PATH=\"$('/opt/my rocm'/bin/hipconfig -R)\" cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON "
                             "-DGPU_TARGETS='gfx1100;gfx1200' && cmake --build build --config Release --parallel 6")
            self.assertIn("-DGGML_CUDA=ON &&", eb.command(ggml, "cuda"))
            self.assertNotIn("GGML", eb.command(ggml, "cpu"))
            self.assertEqual(eb.command(plan({"Cargo.toml": ""})), "cargo build --release")
            self.assertEqual([eb.best_backend(ggml, makers) for makers in (["amd"], ["nvidia"], ["nvidia", "amd"], [])], ["hip", "vulkan", "hip", "cpu"])
        with patch.object(eb, "rocm", return_value=None), patch.object(eb, "nvcc", return_value=None):
            self.assertEqual(eb.best_backend(ggml, ["amd"]), "vulkan")
            self.assertEqual(eb.best_backend(plan({"Cargo.toml": ""}), ["amd"]), "")

    def test_simple_way_for_a_first_engine(self):
        ggml = plan({"CMakeLists.txt": GGML})
        for complete, tried, wanted in ((True, (), "hip"), (False, (), "vulkan"), (True, ["hip"], "vulkan"), (True, ["hip", "vulkan"], "cpu"),
                                        (True, ["hip", "vulkan", "cpu"], "hip")):
            kit = lambda plan, key, folder, complete=complete: [eb.Tool("x", complete, "hipblas")] if key == "hip" else []  # noqa: E731
            with patch.object(eb, "rocm", return_value=Path("/opt/rocm")), patch.object(eb, "nvcc", return_value=None), patch.object(eb, "tools", kit):
                self.assertEqual(eb.simple_backend(ggml, ["amd"], "/", tried), wanted)
                self.assertEqual(eb.simple_backend(ggml, [], "/"), "cpu")
                self.assertEqual(eb.simple_backend(plan({"Cargo.toml": ""}), ["amd"], "/"), "")

    def test_causes_of_a_failure(self):
        for text, kind, word in (("cc: fatal: No space left on device", "space", "disk is full"), ("c++: fatal error: Killed signal terminated program cc1plus", "memory", "memory"),
                                 ("fatal: unable to access 'https://x': Could not resolve host: github.com", "network", "internet"),
                                 ("bash: line 1: cmake: command not found", "tool", "cmake"), ("CMake 3.28 or higher is required.  You are running 3.22", "tool", "too old"),
                                 ("CMake Error at /usr/share/x.cmake:230 (message):\n  Could NOT find Vulkan (missing: Vulkan_LIBRARY)", "tool", "Vulkan"),
                                 ("-- Could NOT find OpenSSL\n\x1b[31ma.c:3: error: bad thing\x1b[0m", "", "a.c:3: error: bad thing"), ("", "", "does not know"),
                                 ("CMake Error at /x/CMakeCUDAFindToolkit.cmake:104 (message):\n  Failed to find nvcc.\n", "tool", "CUDA"),
                                 ("CMake Error at a.cmake:15 (message):\n  MODELS is not set: pass\n  -DMODELS=all\nCall Stack", "", "MODELS is not set: pass -DMODELS=all")):
            with self.subTest(text):
                found = eb.cause(text)
                self.assertEqual(found[0], kind)
                self.assertIn(word, found[1])

    def test_engine_with_a_switch_for_the_makers_kit(self):
        cmake = ('set(FAST_BACKEND "CUDA" CACHE STRING "x")\nset_property(CACHE FAST_BACKEND PROPERTY STRINGS CUDA HIP)\n'
                 'if(FAST_BACKEND STREQUAL "HIP")\n  project(fast LANGUAGES CXX HIP)\nelse()\n  project(fast LANGUAGES CXX CUDA)\nendif()\n')
        guide = ('## Build\n```sh\ncmake -S . -B build -G Ninja -DFAST_BACKEND=CUDA -DFAST_MODELS=few\ncmake -S . -B build -DFAST_BACKEND=HIP \\\n'
                 '  -DFAST_MODELS=all -DBAD=$(rm) -DFAST_HIP_ARCHES="gfx1201;gfx1100"\ncmake --build build\n```\n')
        fast = plan({"CMakeLists.txt": cmake, "README.md": guide})
        self.assertEqual((fast.backends, fast.switch), (("hip", "cuda"), ("FAST_BACKEND", {"cuda": "CUDA", "hip": "HIP"})))
        with patch.object(eb, "rocm", return_value=Path("/opt/rocm")), patch.object(eb, "amd_targets", return_value=["gfx1100"]), patch.object(eb, "nvcc", return_value=None):
            self.assertIn("-DFAST_BACKEND=HIP -DFAST_MODELS=all -DFAST_HIP_ARCHES=gfx1100 -DCMAKE_PREFIX_PATH=/opt/rocm && ", eb.command(fast, "hip"))
            self.assertIn("-DFAST_BACKEND=CUDA -DFAST_MODELS=few && ", eb.command(fast, "cuda"))
            bare = plan({"CMakeLists.txt": cmake})
            self.assertIn("-DFAST_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx1100", eb.command(bare, "hip"))
            self.assertNotIn("GGML", eb.command(fast, "hip") + eb.command(fast, "cuda"))

    def test_engine_that_does_not_fit_the_computer(self):
        nvidia = plan({"CMakeLists.txt": "project(fast LANGUAGES CXX CUDA)"})
        both = plan({"CMakeLists.txt": 'set(B_BACKEND "HIP" CACHE STRING "")\nset_property(CACHE B_BACKEND PROPERTY STRINGS HIP CUDA)'})
        self.assertEqual(nvidia.backends, ("cuda",))
        for kit, made, makers, word in ((False, nvidia, ["amd"], "only works with NVIDIA"), (False, nvidia, ["nvidia"], "needs CUDA"), (False, both, ["amd"], "needs ROCm"),
                                        (False, both, [], "NVIDIA or AMD"), (True, both, ["amd"], ""), (False, plan({"setup.py": ""}), [], "cannot build"),
                                        (False, plan({"CMakeLists.txt": GGML}), ["amd"], ""), (False, plan({"Cargo.toml": ""}), [], "")):
            tools = lambda plan, key, folder, kit=kit: [eb.Tool("x", kit, key)] if key in eb.FAMILIES else []  # noqa: E731
            with patch.object(eb, "rocm", return_value=Path("/opt/rocm") if kit else None), patch.object(eb, "nvcc", return_value=None), patch.object(eb, "tools", tools):
                found = eb.obstacle(made, makers, "/")
                self.assertTrue(word in found if word else not found, found)

    def test_missing_tools(self):
        ggml = plan({"CMakeLists.txt": "cmake_minimum_required(VERSION 3.30)\n" + GGML})
        with patch.object(eb.shutil, "which", lambda name: name in ("git", "g++", "make", "python3", "apt")), patch.object(eb, "header", return_value=False), \
                patch.object(eb, "cmake_version", return_value=(3, 28)), patch.object(eb, "rocm", return_value=None):
            missing = [tool for tool in eb.tools(ggml, "vulkan", "/") if not tool.found and tool.package]
            self.assertEqual([tool.package for tool in missing], ["cmake", "vulkan"])
            self.assertIn("you have 3.28", missing[0].note)
            self.assertEqual(eb.how_to_install(missing), ("sudo apt install cmake libvulkan-dev", {}))
            install, pages = eb.how_to_install([tool for tool in eb.tools(ggml, "hip", "/") if not tool.found and tool.package != "cmake"])
            self.assertEqual((install, list(pages)), ("", ["ROCm developer kit"]))
            self.assertEqual(eb.install_command(["rustup"]), "sudo apt install rustup && rustup default stable")
        with patch.object(eb.shutil, "which", return_value=None):
            self.assertEqual([t.package for t in eb.tools(plan({"Cargo.toml": ""}), "", "/") if not t.found and t.package], ["git", "cargo", "compiler"])

    def test_model_gets_the_guide_and_its_command_is_only_proposed(self):
        fast = plan({"README.md": "# Fast\nnews\n## Chat\nhello\n## Building\nrun ./make.sh --rocm\n", "docs/build.md": "cmake it"})
        self.assertIn("./make.sh --rocm", fast.guide)
        self.assertNotIn("hello", fast.guide)
        text = eb.for_model(fast, "", [eb.Tool("Git", False, "git")], "", ["amd"], 8000)
        self.assertIn("Git: MISSING", text)
        self.assertLess(text.index("=== DATA"), text.index("./make.sh"))
        self.assertLess(len(eb.for_model(fast, "", [], "", [], 10)), len(text))
        self.assertEqual(eb.advised("Fine.\nCOMMAND: `./make.sh --rocm`"), ("Fine.", "./make.sh --rocm"))
        for answer in ("No idea", "No.\nCOMMAND: none", "x\nCOMMAND: sudo make install"):
            self.assertEqual(eb.advised(answer)[1], "")

    def test_model_chooses_from_real_packages(self):
        listed = "libhipblas-dev - x\nhipcc - y\nrocm-dkms - z\nlibrocblas-doc - d\nchipmunk - no\n"
        with patch.object(eb.shutil, "which", lambda name: name == "apt"), \
                patch.object(eb.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, listed)):
            names = eb.packages([eb.Tool("ROCm", False, "hip")])
            self.assertEqual(eb.packages([eb.Tool("Git", False, "git")]), [])
        self.assertEqual(names, ["hipcc", "libhipblas-dev"])
        self.assertEqual(eb.chosen("Sure.\nPACKAGES: `hipcc, libhipblas-dev`", names), names)
        for answer in ("hipcc", "PACKAGES: none", "PACKAGES: hipcc evil", "PACKAGES: hipcc; rm -rf x", "PACKAGES:"):
            self.assertEqual(eb.chosen(answer, names), [])

    def test_fetch_tells_how_it_ends(self):
        for command, state in (("true", "done"), ("false", "failed")):
            file, script = eb.fetch(command)
            self.assertEqual(eb.fetch_state(file, eb.time.time()), "run")
            self.assertEqual(eb.fetch_state(file, 0), "failed")
            script[2] = script[2].replace("sleep 4", "")
            subprocess.run(script, stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
            self.assertEqual(eb.fetch_state(file, 0), state)
            file.write_text("run 999999999")
            self.assertEqual(eb.fetch_state(file, 0), "failed")
            file.unlink()

    def test_cards(self):
        with tempfile.TemporaryDirectory() as temp:
            nodes, drm = Path(temp, "nodes"), Path(temp, "drm")
            for number, (version, size) in enumerate(((0, 0), (110000, 24), (90010, 32), (100306, 2))):
                (nodes / str(number)).mkdir(parents=True)
                (nodes / str(number) / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {version}\ndrm_render_minor {number}\n")
                (drm / f"renderD{number}/device").mkdir(parents=True)
                (drm / f"renderD{number}/device/mem_info_vram_total").write_text(str(size * 2**30))
            self.assertEqual(eb.amd_targets(nodes, drm), ["gfx1100", "gfx90a"])
            for number in "12":
                (nodes / number / "properties").unlink()
            self.assertEqual(eb.amd_targets(nodes, drm), ["gfx1036"])


class BuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dev, self.folder = self.root / "dev", self.root / "my engines/fast"
        self.dev.mkdir()
        sh(self.dev, "init", "-q", "-b", "main")
        (self.dev / "code").write_text("x")
        sh(self.dev, "add", ".")
        sh(self.dev, "commit", "-q", "-m", "one")
        sh(self.dev, "branch", "try")
        jobs = patch.object(eb, "JOBS", self.root / "jobs")
        jobs.start()
        self.addCleanup(jobs.stop)

    def build(self, command, branch="", address=None):
        job, script = eb.begin("Fast", URL, branch, self.folder, command, False)
        self.assertEqual(eb.load(job)["state"], "wait")
        script[script.index(URL)] = address or str(self.dev)
        done = subprocess.run(script, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        return eb.load(job)["state"], done.stdout + done.stderr

    def test_builds_in_the_chosen_folder(self):
        state, _ = self.build('cp code "made; it"', "try")
        self.assertEqual((state, (self.folder / "made; it").read_text(), sh(self.folder, "branch", "--show-current")), ("done", "x", "try"))
        self.assertEqual(len(eb.jobs()), 1)

    def test_download_only_and_failures(self):
        self.assertEqual(self.build("")[0], "done")
        state, text = self.build("true")  # the folder is taken now
        self.assertEqual(state, "download-failed")
        self.assertIn("The download FAILED", text)
        self.folder = self.root / "other"
        state, text = self.build("echo error: bad; false")
        self.assertEqual(state, "build-failed")
        self.assertIn(str(self.folder), text)
        self.assertTrue((self.folder / "code").exists())

    def test_first_engine_keeps_its_output_and_builds_again(self):
        def run(command, first, again=""):
            job, script = eb.begin("Fast", URL, "", self.folder, command, False, False, first, again)
            script[script.index(URL)] = str(self.dev)
            subprocess.run(script, capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
            item = eb.load(job)
            return item, eb.forget(job)
        bad = "mkdir -p build && touch build/CMakeCache.txt build/old; echo 'x.c:1: fatal error: curl/curl.h: No such file or directory' >&2; false"
        item, output = run(bad, ["hip"])
        self.assertEqual((item["state"], item["first"], item["tried"]), ("build-failed", True, ["hip"]))
        self.assertEqual(eb.cause(output), ("tool", "Something that the build needs is missing on this computer: curl/curl.h."))
        self.assertEqual(list(eb.JOBS.iterdir()), [])
        (self.folder / "mine").write_text("x")
        self.assertEqual(run("test -f build/old", ["hip", "hip"], "same")[0]["state"], "done")
        self.assertEqual(run("test ! -e build", ["hip", "vulkan"], "new")[0]["state"], "done")
        self.assertTrue((self.folder / "mine").exists())
        self.assertEqual(eb.free_folder(self.folder), self.folder.with_name("fast-2"))
        self.assertEqual(eb.free_folder(self.root / "none"), self.root / "none")

    def test_closed_terminal(self):
        job, script = eb.begin("Fast", URL, "", self.folder, "sleep 30", False)
        script[script.index(URL)] = str(self.dev)
        with subprocess.Popen(script, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True) as run:
            for _ in range(100):
                if (state := eb.load(job)["state"]) == "build":
                    break
                eb.time.sleep(.1)
            self.assertEqual(state, "build")
            os.killpg(run.pid, 9)
        self.assertEqual(eb.load(job)["state"], "stopped")
        job.write_text("{")
        self.assertEqual(eb.jobs(), {})

    def test_folders(self):
        self.assertEqual(eb.check_folder(f" {self.root}/new/x "), self.root / "new/x")
        (self.root / "empty").mkdir()
        self.assertEqual(eb.check_folder(str(self.root / "empty")), self.root / "empty")
        for folder, why in (("", "Choose where"), (str(self.dev), "already there"), (str(self.dev / "sub/x"), "git folder of its own"),
                            ("/proc/x", "may not write"), (f"{self.root}/a,b", "comma")):
            with self.assertRaisesRegex(ValueError, why):
                eb.check_folder(folder)

    def test_model_suggests_a_command_for_an_installed_engine(self):
        (self.dev / "README.md").write_text("## Building\nrun ./setup.sh --rocm\n")
        sh(self.dev, "add", ".")
        sh(self.dev, "commit", "-q", "-m", "guide")
        asked = []

        def ask(prompts):
            asked.extend(prompts)
            return "Yes.\nCOMMAND: ./setup.sh --rocm"
        self.assertEqual(eb.suggest(eb.Source("Fast", self.dev, URL), "HEAD", [], [], ask), ("./setup.sh --rocm", ""))
        self.assertIn("run ./setup.sh --rocm", asked[0])

    def test_command_gets_the_users_build_folder(self):
        launcher = self.root / "run.sh"

        def local(text):
            launcher.write_text(text)
            engine_model.READ.clear()
            return eb.local_build(self.dev, engine_model.built_programs(launcher, self.root))
        (self.root / "profile.json").write_text(f'{{"exe": "{self.dev}/build-mine/server"}}')
        for text, name in ((f"exec {self.dev}/build-mine/bin/server", "build-mine"), (f'ROOT={self.dev}\nexec "$ROOT/engine/build-mine/server"', "engine/build-mine"),
                           (f"cd {self.dev}\nexec ./build-mine/server", "build-mine"), ("exec serve --config profile.json", "build-mine"),
                           (f'echo "Missing: {self.dev}/build-mine/x"\ncd {self.dev}\n./build-mine/x', "build-mine"),
                           ("exec /opt/other/build/server", ""), (f"# {self.dev}/build-old/x\nexec server", ""),
                           (f"{self.dev}/build-1/x\n{self.dev}/build-2/x", "")):
            self.assertEqual(local(text), name, text)
        (self.dev / "build-mine").mkdir()
        cache = self.dev / "build-mine/CMakeCache.txt"
        cache.write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/moved/away\n")
        self.assertEqual(local(f"{self.dev}/build-mine/x"), "")
        cache.write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={self.dev.resolve()}/engine\n")
        self.assertEqual(local(f"{self.dev}/build-mine/x"), "build-mine")

        for text, fitted in (
                ("cmake -S engine -B build-q4 -DX=build-q4 && cmake --build build-q4 --target strata -j$(nproc)",
                 "cmake -S engine -B mine -DX=build-q4 && cmake --build mine --target strata -j$(nproc)"),
                ('cmake -B"./build" && cmake --build ./build && cmake --install build', 'cmake -B"mine" && cmake --build mine && cmake --install mine'),
                ("mkdir -p build && cmake -B build && cd build && make", "mkdir -p mine && cmake -B mine && cd mine && make"),
                ("cmake -B a && cmake --build b", "cmake -B a && cmake --build b"), ("./setup.sh --rocm", "./setup.sh --rocm"), ("", "")):
            self.assertEqual(eb.with_folder(text, "mine"), fitted)
        self.assertEqual(eb.with_folder("cmake -B build", ""), "cmake -B build")

    def test_address_is_checked_first(self):
        for address in ("", "https://gitlab.com/a/b", "--upload-pack=x"):
            with self.assertRaises(ValueError):
                eb.look(address)


if __name__ == "__main__":
    unittest.main()
