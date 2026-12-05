# Hardware & Toolchain Snapshot (2026-12-04)

| Subsystem | Specification |
|---|---|
| **OS / Kernel** | Fedora 44, Linux `7.3.6-200.fc44.x86_64` |
| **CPU** | AMD Ryzen 7 9700X (8c/16t Zen 5 @ 5.58 GHz, native 512-bit AVX-512, 32 MiB L3) |
| **System RAM** | 60 GiB DDR5 |
| **Discrete GPU (`card1`, `0000:03:00.0`)** | AMD Radeon RX 7900 XT (`gfx1100`, Navi 31) — 84 CUs, Wave32, 2,129 MHz, 800 GB/s GDDR6, 80 MB Infinity Cache, `20,464 MiB` VRAM, full 20 GiB ReBAR (`vis_vram = 20,464 MiB`), PCIe Gen4 x16 (`16.0 GT/s x16`) |
| **Integrated GPU (`card0`, `0000:51:00.0`)** | AMD Radeon 610M (`gfx1036`, Granite Ridge) — 2 CUs, `2,048 MiB` VRAM, 4 unconnected display outputs (`DP-4/5/6`, `HDMI-A-2`) |
| **Active Display Output** | `/sys/class/drm/card1-DP-3` (GNOME Wayland on RX 7900 XT; idle baseline `~820–835 MiB` VRAM, `~41 MiB` GTT) |
| **ROCm / HIP Toolchain** | HIP `7.1.52802`, `clang 20.0.0.rocm` (`/usr/lib64/rocm/llvm/bin`), `rocm-smi`, `amd-smi` |
| **Vulkan / Mesa Stack** | `mesa-vulkan-drivers-26.2.7-1.fc44.x86_64` (RADV `radeon_icd.x86_64.json`), `vulkan-loader-1.4.341.0`, `/bin/glslc` |
| **`llama.cpp` Source** | `../llama.cpp` @ `master` commit `e339c7d3` (`version: 1.1.1-dev`) |
| **Target Model** | `../Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (`19.11 GiB` Shard 1 + `10.73 GiB` Shard 2 lazy engram + `0.84 GiB` `mmproj-BF16.gguf`) |
