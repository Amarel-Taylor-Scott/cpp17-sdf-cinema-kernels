# cpp17-sdf-cinema-kernels

Zero-dependency C++17 signed-distance-field (SDF) raymarching and procedural stereo WAV synthesis kernels with declarative JSON style recipes. Every kernel compiles from a single `.cpp` translation unit using only the C++17 standard library (with optional OpenMP threading) and streams deterministic RGB24 video frames and 48 kHz stereo PCM audio on CPU alone, with no GPU, no game engine, and no third-party graphics libraries.

## Why This Exists

Procedural video pipelines often pull in gigabytes of GPU drivers, headless browser stacks, or proprietary runtime dependencies just to produce deterministic synthetic motion shots and synced audio tracks. These five clean-room C++17 kernels demonstrate self-contained CPU rendering: analytical signed distance fields, soft shadows, multi-tap ambient occlusion, volumetric mist and sky shaders, smooth multi-shot crossfades, and phase-locked 16-bit stereo WAV generation in small native binaries (58 KB to 96 KB).

## Included C++17 Kernels

All five kernels live under `kernels/` and rely exclusively on the C++17 standard library (`algorithm`, `cmath`, `cstdint`, `cstdio`, `cstdlib`, `fstream`, `iostream`, `sstream`, `string`, `vector`) plus an optional `#ifdef _OPENMP` guarded `omp.h` include for multi-core CPU scaling.

| Kernel | Lines | Scope | Core Techniques | CLI Modes |
| :--- | ---: | :--- | :--- | :--- |
| `kernels/teleion_prism_cinema.cpp` | 666 | 8 selectable styles (`--style-mode 0..7`) | SDF geometry primitives, soft raymarched shadows, Fresnel specular reflections, water ripple normal perturbation, stereo WAV per style | `proof`, `stream`, `wav` |
| `kernels/teleion_epic_cinema.cpp` | 1,089 | 12-shot, 4-act widescreen feature sequence | 5-tap analytical ambient occlusion, 3-octave FBM terrain/ocean/clouds, starfield and aurora sky, cross-dissolves, 4-act symphonic WAV | `storyboard`, `stream`, `wav` |
| `kernels/teleion_odyssey_cinema.cpp` | 1,314 | 16-shot architectural and cosmic odyssey (`--shots`) | Selective shot-list parsing, recursive 3D Menger vault, nebula and planetary ring shaders, volumetric glow, multi-act stereo WAV | `storyboard`, `stream`, `wav` |
| `kernels/teleion_hybrid_cinema.cpp` | 1,155 | 12-shot PBR SDF and optional PPM plate hybrid | PBR raymarching with procedural fallback when no `--plate` PPM files are passed, plus 2.5D depth-parallax and photo-IBL compositing | `storyboard`, `stream`, `wav` |
| `kernels/teleion_vertical_editorial.cpp` | 887 | 16-shot 9:16 vertical editorial sequence | Portrait-framed PBR SDF scenes with optional `--hook-plate` and `--scene-plate` PPM banks, frame-0 hook proofing, stereo WAV | `storyboard`, `stream`, `wav` |

## Declarative Style Recipes (`T001` to `T008`)

Eight JSON recipes under `recipes/` map directly onto `--style-mode 0..7` in `kernels/teleion_prism_cinema.cpp`, documenting keywords, visual look parameters, entry points, and optional multi-shot cut fractions.

| Style ID | Mode | Slug | Title |
| :--- | ---: | :--- | :--- |
| `T001` | `0` | `orbital_prism_ripple` | Orbital Glass Prism Over Rippled Basalt Dawn |
| `T002` | `1` | `monolith_fog_beacon` | Brutalist Monolith Ring in Copper Volumetric Mist |
| `T003` | `2` | `kinetic_lattice_drift` | Kinetic Orbital Lattice in Electric Indigo Void |
| `T004` | `3` | `caustic_arch_corridor` | Caustic Arch Corridor |
| `T005` | `4` | `solar_pendulum_field` | Solar Pendulum Field |
| `T006` | `5` | `helix_crystal_spire` | Helix Crystal Spire |
| `T007` | `6` | `aurora_wave_bridge` | Aurora Wave Bridge |
| `T008` | `7` | `orbital_clockwork_orrery` | Orbital Clockwork Orrery |

## Zero-GPU Build and Render Commands

### Build all five kernels

```bash
# Multi-threaded OpenMP build (default: g++ -O2 -std=c++17 -Wall -fopenmp)
make -j5

# Pure single-threaded C++17 build without OpenMP (g++ -O2 -std=c++17 -Wall)
make clean && make OPENMP="" -j5
```

### Render proof keyframes and synchronized stereo WAV (no FFmpeg required)

```bash
./build/teleion_prism_cinema \
  --mode proof \
  --style-mode 0 \
  --width 640 --height 360 \
  --duration 4.0 --proof-frames 4 \
  --threads 4 \
  --wav out_t001.wav \
  --ppm-prefix out_t001_beat
```

### Stream raw RGB24 frames into FFmpeg to encode MP4

```bash
# 1. Synthesize the 48 kHz stereo score WAV
./build/teleion_prism_cinema \
  --mode wav --style-mode 7 \
  --duration 6.0 --wav out_t008.wav

# 2. Stream deterministic RGB24 frames directly to ffmpeg
./build/teleion_prism_cinema \
  --mode stream --style-mode 7 \
  --width 1280 --height 720 --fps 24 --duration 6.0 --threads 8 \
  | ffmpeg -y \
      -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - \
      -i out_t008.wav \
      -c:v libx264 -pix_fmt yuv420p -crf 19 \
      -c:a aac -b:a 192k -shortest \
      out_t008.mp4
```

### Render selective storyboard beats from multi-shot kernels

```bash
./build/teleion_odyssey_cinema \
  --mode storyboard --shots 0,7,14 \
  --width 320 --height 180 --duration 6.0 --threads 4 \
  --wav out_odyssey.wav --ppm-prefix out_odyssey
```

## Measured Compile and Smoke-Render Benchmarks

Measured locally on an 11th Gen Intel Core i7-11700 @ 2.50 GHz (16 logical cores, CPU only, no GPU) using `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`. All five kernels compiled with 0 warnings and 0 errors under both `g++ -O2 -std=c++17 -Wall` and `g++ -O2 -std=c++17 -Wall -fopenmp`.

| Kernel | Compile (`-O2 -std=c++17 -Wall`) | Compile (`+ -fopenmp`) | Smoke Render + WAV (4 OpenMP threads) | Output Verified |
| :--- | ---: | ---: | ---: | :--- |
| `teleion_prism_cinema` | 3,133 ms | 2,716 ms | 521 ms | 4 PPM frames (320x180) + 2.0 s 48 kHz WAV (384,044 B) |
| `teleion_epic_cinema` | 4,631 ms | 3,956 ms | 2,031 ms | 24 storyboard PPMs across 12 shots (160x90) + 4.0 s WAV (768,044 B) |
| `teleion_odyssey_cinema` | 5,082 ms | 3,583 ms | 425 ms | 4 storyboard PPMs on shots 0,1 (160x90) + 4.0 s WAV (768,044 B) |
| `teleion_hybrid_cinema` | 4,988 ms | 3,511 ms | 4,213 ms | 24 storyboard PPMs across 12 shots (160x90) + 4.0 s WAV (768,044 B) |
| `teleion_vertical_editorial` | 4,135 ms | 4,282 ms | 3,567 ms | 32 storyboard PPMs across 16 shots (90x160) + 4.0 s WAV (768,044 B) |

- Parallel `make -j5` build time across all 5 OpenMP kernels: 7,014 ms wall clock (binary sizes 58 KB to 96 KB); pure single-threaded `make OPENMP="" -j5` wall clock: 10,815 ms.
- Determinism check across independent runs and across different OpenMP thread counts (`--threads 4` vs `--threads 8`): bit-identical SHA-256 checksums on rendered PPM frames and 48 kHz stereo WAV outputs across all five kernels.

## Running Tests

```bash
pytest -v
# or
make test
```

The test suite in `tests/test_kernels.py` verifies:
- Pure C++17 standard library header discipline across all five kernels.
- Valid JSON parsing, required fields, contiguous `palette_mode` coverage (`0..7`), and source-file resolution across `recipes/T001.json` through `recipes/T008.json`.
- Zero-warning compilation of all five kernels both with `-fopenmp` and without OpenMP (`-O2 -std=c++17 -Wall -Werror`).
- Live smoke rendering of PPM proof frames, exact raw RGB24 stream byte counts, non-silent 48 kHz stereo PCM WAV headers, temporal frame motion, and bit-for-bit determinism.
- Repository-wide hygiene: zero local filesystem paths, zero secrets, zero emails or phone numbers, zero em/en-dashes, and valid `llms.txt` + `graph/*.jsonl` index files.

## Repository Layout

- `kernels/`: Five standalone C++17 SDF raymarching and stereo WAV synthesis kernels.
- `recipes/`: Eight declarative JSON style recipes (`T001.json` through `T008.json`).
- `tests/test_kernels.py`: Automated `pytest` build, render, schema, determinism, and hygiene suite.
- `Makefile`: Zero-dependency GNU Make build for OpenMP and pure single-threaded C++17 targets.
- `llms.txt` and `graph/`: Plain-text index and JSONL graph metadata for machine discovery.
- `NOTICE.md` and `LICENSE`: Clean-room boundary notice and MIT License.

## Credits and License

Licensed under the [MIT License](LICENSE). Architectural workflow inspiration (catalog-driven style recipes, motion-beat contact-sheet proofing before full encode, and multi-shot cut assembly) references [`petergpt/cpp-3d-styles`](https://github.com/petergpt/cpp-3d-styles) under the MIT License; see [NOTICE.md](NOTICE.md) for the complete clean-room boundary notice.
