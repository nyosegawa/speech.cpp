# Releases run on macOS arm64 with Metal, Windows x64 with Vulkan, Linux x64 on glibc 2.34 with Vulkan or the CPU, and browsers in WebAssembly

## Context

A release is one archive per platform, which CI builds and checks, and callers such as ASIST pin an archive by its
SHA-256. Vulkan runs the GPUs of NVIDIA, AMD and Intel, and on Windows every GPU driver of the three installs the Vulkan
loader. A Linux binary runs only where glibc is at least as new as the one it was linked against, and the GPU stack
differs from machine to machine: servers and containers often have no GPU and no Vulkan loader at all. The Linux Vulkan
SDK's `glslc` and loader need glibc 2.34 and GCC 11's libstdc++, and `ubuntu-22.04` is the oldest image GitHub hosts.

## Decision

- **One build each for macOS arm64 with Metal and Windows x64 with Vulkan; two for Linux x64, with Vulkan and for the
  CPU alone**, the x86-64 builds made for AVX2, FMA and F16C.
- **The Linux jobs run on `ubuntu-22.04`**, so that the binaries run on glibc 2.34 or later.
- **ggml's OpenMP is off on every release build.**
- **No CUDA build is released.**
- **Browsers have one archive** of the C API in WebAssembly with SIMD128, on one thread and with threads, which runs on
  the CPU and holds the families checked in a browser.

The alternatives were turned down:

- Keeping ggml's OpenMP on Windows and shipping `vcomp140.dll` beside `speech.exe`. OpenMP made a model on the CPU 3 to
  16% faster on an i9-9900K (reazonspeech-nemo-v2, parakeet-tdt-0.6b-v3 and Qwen3-TTS 0.6B, 2026-10-14) and changed nothing beyond noise on the GPU, where the Windows build is meant to
  run; it would put a file of Microsoft's in every archive and thread the CPU backend on Windows unlike on every other
  platform.
- Building Linux in a container with an older glibc, such as manylinux_2_28. The Vulkan SDK's `glslc` does not run
  there, so ggml's shaders would need a shader compiler built from source and a pinned toolchain of the container's
  own, for the one supported system it adds, RHEL 8, which can build from source.
- Building on `ubuntu-latest`. The glibc floor would follow the image and leave out Ubuntu 22.04 and Debian 12.
- Linking glibc statically. A static executable cannot load the Vulkan loader and the drivers it loads, and
  `libspeech.so` cannot be static.
- One Vulkan build alone on Linux. The dynamic linker refuses it before `main` where `libvulkan.so.1` is missing,
  `--device cpu` included.
- Loading ggml's backends at run time (`GGML_BACKEND_DL`), so that one build finds Vulkan when it is there. A release
  would hold a library per backend, and every platform would link differently.
- A CUDA build. It would carry cuBLAS, several hundred megabytes, or require the user's CUDA toolkit to match, would tie
  the binary to a range of NVIDIA drivers, and would put the CUDA toolkit and its kernel compilation into CI. It stays a
  build from source (`-DGGML_CUDA=ON`).
- Leaving the WebAssembly build to be built from source. Every page would build a module of its own, and none would be
  the module CI checks and a caller pins by its SHA-256.

## Consequences

A CPU without AVX2, a Mac with an Intel CPU, another architecture, a Linux system with musl and a CUDA build need a
build from source. When GitHub retires `ubuntu-22.04`, the Linux jobs move to the next image, and CI's glibc check shows
at once whether the floor moves; the installer, the documentation and AGENTS.md then change with it.
