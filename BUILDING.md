# New to building from source?

Engines like llama.cpp are published as source code: text that people write. Building, or compiling, turns it into a program
made for your computer and graphics card. It is a few commands in a terminal, and most of the time is spent waiting.

Tokenburner can do most of this for you: choose **Add engine…**, then **From GitHub**. This page explains what happens there,
and helps when a build fails or you would rather do it by hand.

- [The words you will meet](#the-words-you-will-meet)
- [Example: build llama.cpp](#example-build-llamacpp)
- [Let an AI help you](#let-an-ai-help-you)
- [Good places to learn more](#good-places-to-learn-more)

## The words you will meet

| Word | Meaning |
|---|---|
| Repository | A project's folder of code, with its whole history, often on GitHub |
| Clone | Your own copy of a repository, made with `git clone`. It can fetch updates later |
| Commit | One saved change to the code |
| Pull | Fetch the new commits into your clone |
| Compiler | The program that turns code into a program, such as `g++` |
| CMake, Cargo | Tools that run the compiler for you in the right order. CMake is common for C++, Cargo is for Rust |
| Backend | The part of an engine that talks to your graphics card: ROCm (HIP) for AMD, CUDA for NVIDIA, Vulkan for both |

## Example: build llama.cpp

These steps are for Ubuntu and Debian. They follow [llama.cpp's own build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md),
which also covers other systems. If the two ever differ, trust that guide.

**1. Install the tools**

```bash
sudo apt install git build-essential cmake
```

**2. Get the code**

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
```

**3. Prepare the build.** Choose **one** of these for your card:

*Vulkan, for AMD and NVIDIA.* The easiest start, as it needs no large developer kit:

```bash
sudo apt install libvulkan-dev python3
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
```

*CUDA, for NVIDIA.* Install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) first:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
```

*ROCm, for AMD.* Install [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) first, and check that it supports your card:

```bash
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
```

**4. Build it.** This can take from a few minutes to much longer. Lines scrolling by are normal:

```bash
cmake --build build --config Release -j 8
```

`-j 8` does eight jobs at once. Use a smaller number if the computer runs out of memory.

**5. Check it**

```bash
./build/bin/llama-server --version
./build/bin/llama-server --list-devices
```

The second command should name your graphics card.

**6. Add it to Tokenburner.** Choose **Add engine…**, **On this computer**, with the folder `~/llama.cpp` and the address
`https://github.com/ggml-org/llama.cpp`. The app remembers nothing about step 3 and does not need to: the choice is stored in the
`build` folder, so **Pull and rebuild** uses it again.

### If it fails

Look for the **first** line that says `error`; the ones after it are often only a result of it. Common causes:

| Message | Usually means |
|---|---|
| `command not found` | A tool from step 1 is missing |
| `Could NOT find …` | A developer kit or package from step 3 is missing |
| `Killed`, or the computer freezes | Out of memory. Build with a smaller `-j` |
| It worked before an update, and now it does not | Move the `build` folder aside and repeat steps 3 and 4 |

## Let an AI help you

Copy this into an assistant, and put in your own details:

```text
Help me build an LLM engine from source on Linux. I have not done this before.

Engine: https://github.com/ggml-org/llama.cpp
My system: Ubuntu 24.04
My graphics card: (for example AMD RX 7900 XTX or NVIDIA RTX 4090)

First read https://github.com/yzguy128/tokenburner/blob/main/BUILDING.md and the engine's own build guide.
If you cannot open links, tell me, and I will paste them.
```

### Instructions for the assistant

- Read the engine's current build guide before you suggest commands. If it differs from this page, it is right. Do not guess options.
- Find out first: the Linux version, the graphics card, what is already installed, and free disk space and memory.
- Give one step at a time, say in a sentence what it does, and check its result before the next.
- Ask before anything with `sudo`, and before installing or changing graphics drivers, ROCm or CUDA. A wrong driver can leave the
  user without a working screen.
- Build in the user's home folder, without `sudo`. Never suggest `git clean`, `git reset --hard` or deleting a folder without
  saying what is lost. Move an old `build` folder aside instead.
- On an error, read the first one and explain it. Do not repeat the same command and hope.
- At the end, show that the program starts and sees the graphics card. To set it up in Tokenburner, follow [AGENTS.md](AGENTS.md).

## Good places to learn more

- [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
- [vLLM installation](https://docs.vllm.ai/en/latest/getting_started/installation/). Most people install vLLM with `pip` and never build it
- [GitHub's introduction to Git](https://docs.github.com/en/get-started/git-basics)
- [Getting started with Rust and Cargo](https://doc.rust-lang.org/cargo/getting-started/)
- [CMake tutorial](https://cmake.org/cmake/help/latest/guide/tutorial/index.html). Written for people who make programs; you do not need it to build one
