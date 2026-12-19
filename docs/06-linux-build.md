# Linux build (for the AMD photogrammetry node)

The production node pattern (haus-infrastructure `photogrammetry-node.md`) is Linux Mint 22
(= Ubuntu 24.04) with Meshroom's `meshroom_batch` and the `reconstruct`/`newjob` scripts.
`house-pc` itself has a GTX 1080 Ti and no AMD card, so the Linux HIP build is produced and
packaged here and deployed to whatever AMD box replaces or joins it.

## Build environment: WSL2 Ubuntu 24.04 + ROCm 7.2 (this PC)

```bash
# Windows side (once): wsl --install -d Ubuntu-24.04 --no-launch
# inside the distro (root):
apt-get update && apt-get install -y build-essential cmake ninja-build git wget curl python3 python3-venv
apt-get install -y patchelf    # the bundle's RUNPATHs (build-alicevision.sh bundle; Fedora: dnf install patchelf)
wget https://repo.radeon.com/amdgpu-install/7.2/ubuntu/noble/amdgpu-install_7.2.70200-1_all.deb
apt-get install -y ./amdgpu-install_7.2.70200-1_all.deb
amdgpu-install -y --usecase=wsl,rocm --no-dkms      # ~10 min, installs /opt/rocm-7.2.0
/opt/rocm/bin/rocminfo | grep -E "gfx|Marketing"     # RX 9070 shows up as gfx1201
# Kitware CMake (AliceVision wants >= 3.30; noble ships 3.28) + superbuild prerequisites:
#   see scripts/linux/build-deps.sh header and docker/Dockerfile_ubuntu_deps upstream
```

Same-version base as the node (Ubuntu 24.04 / glibc 2.39), so the bundle transfers.

## Release bundles: the jammy container (0.4.5 and later)

A bundle built on noble needs glibc 2.38 and libstdc++'s `GLIBCXX_3.4.32` (GCC 13's, not bundled), so it loads only on
Ubuntu 24.04-class systems. From 0.4.5 the release bundles are built in an Ubuntu 22.04 container on this box's Docker
instead: glibc 2.35 and GCC 12, so they load on Ubuntu 22.04, Debian 12, Mint 21 and anything newer. The package set
follows upstream's own `docker/Dockerfile_ubuntu_deps` (jammy, GCC 12, Kitware's CMake 3.31), with ROCm 7.2 and
CUDA 12.9 from the vendors' jammy repositories.

```bash
scripts/linux/jammy/container.sh up      # once: create cheshire-jammy and provision it (provision.sh)
scripts/linux/jammy/container.sh sync    # its source tree = this box's /root/cheshire main
scripts/linux/jammy/container.sh run 'bash scripts/linux/jammy/build-bundles.sh <tag> both'
                                         # deps (once), PopSIFT and the bundle for HIP, then for CUDA, into
                                         # build/jammy/<tag>; fails if any file needs more than GLIBC_2.35 /
                                         # GLIBCXX_3.4.30
scripts/linux/jammy/loadtest.sh <bundle.tar.gz> [image]
                                         # in a bare ubuntu:22.04: ldd on every ELF file, every program started
```

The container uses the host's network (`--network host`): the WSL distro has IPv4 forwarding off, so a bridged
container cannot reach the mirrors. Its dependency superbuild is configured as the noble one was: `build-deps.sh`
pins SuiteSparse, LAPACK, Xerces-C and OpenMP off, and Ceres's CUDA off. Same versions (Eigen 3.4.0, Ceres 2.2,
OpenImageIO 3.0.17, Boost 1.86), only GCC 12 instead of 13.

### What WSL can and cannot do (measured with `hip/tests`)

| | WSL2 + ROCm 7.2 | native Windows ROCm 7.2.1 |
|---|---|---|
| plain kernels, `hipMalloc`, copies | OK (launch 1.9 us) | OK |
| `hipMallocPitch`, `hipMalloc3D` | **invalid argument** | OK |
| arrays, textures, surfaces, mipmaps | **operation not supported** (`maxTexture2D = 0`) | OK (except surf stores to half arrays) |
| `rocprofv3` | present, but the depth-map kernels cannot run | n/a |

So WSL is a **build box**: it compiles the HIP backend for every RDNA target, but
`aliceVision_depthMapEstimation` cannot execute there and neither can it be profiled there.
Correctness of the kernels is established on Windows from the same sources (docs/04); the
Linux binaries need a native-Linux AMD machine for a run-through.

## Steps

1. `scripts/linux/build-deps.sh` - AliceVision's own dependency superbuild
   (`ALICEVISION_BUILD_DEPENDENCIES=ON`), CUDA-free: no PopSift, CCTag, AprilTag, OpenCV,
   ONNX Runtime, PCL, E57, FFmpeg, Python bindings. Everything the node's default
   `meshroom_batch` graph needs (features, matching, SfM, PrepareDenseScene, DepthMap,
   DepthMapFilter, Meshing, MeshFiltering, Texturing) is in. Install: `/opt/AliceVision_deps`.
   USD is built too, after 0.4.7, for Meshroom 2026.1 (`CHESHIRE_USD=OFF` leaves it out); see "USD" below.
2. `scripts/linux/build-alicevision.sh [configure|build|install|bundle] [gfx list]` -
   applies `scripts/apply_hip_patch.py`, configures with `ALICEVISION_USE_HIP=ON`,
   `CMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++`, default targets
   `gfx1201;gfx1200;gfx1100;gfx1101;gfx1102`, installs to `/opt/AliceVision_hip` and makes
   AliceVision's relocatable `bundle` (binaries + libraries + share/) like the Meshroom
   tarball the node uses today.
3. `scripts/linux/run-depthmap.sh` - the node-side equivalent of the Windows validation
   runner (same DepthMap command line as Meshroom 2023.3's `standard` preset).
4. `scripts/linux/gpu-precheck.sh` - drop-in for the `nvidia-smi` precondition in the
   node's `reconstruct`: reports the GPU via `amd-smi` / `rocm-smi` / `nvidia-smi`, whichever
   exists.

## Notes

* Background processes started from a `wsl -e bash -c` session die with the session, and so did a build started
  from a hidden Windows-side task (a `wsl.exe` that ended with "Hangup" eight minutes in, 2026-12-16). Start long builds
  as a systemd unit inside WSL, which no `wsl.exe` session owns:
  `systemd-run --unit=<name> --collect --setenv=HOME=/root /bin/bash <script>`.
* `-fgpu-rdc` (relocatable device code) is expected to work on Linux; the unity device TU is
  still the default (`ALICEVISION_HIP_RDC=ON` switches).
* The Boost.WinAPI define block in the patch is `if (WIN32)`-guarded and does nothing here.

## USD (Meshroom 2026.1, 2026-12-16)

Meshroom 2026.1's node descriptions pass the SfM between nodes as `.usda` files, so a build without USD stops at the
first SfM node there ("AliceVision is built without USD support"). Builds through 0.4.7 had none on Linux; on Windows
the vcpkg dependencies always had it, but the zips lacked USD's plugin folder and every node that touched a `.usda`
exited with -1.

* `build-deps.sh` builds USD 25.08 against the superbuild's own TBB and OpenSubdiv. The superbuild's `usd.cmake` and
  `opensubdiv.cmake` do not pass the TBB location the other recipes get, and CMake searches `/usr` first, so with a
  system TBB installed (Ubuntu's `libtbb-dev`, 2021.11) they took its headers while part of USD got the superbuild's
  2022.1; `libusd_usdImaging` then referenced a `ComputeBoundMaterial` overload `libusd_usdShade` did not export, and the
  link of `aliceVision_exportMeshUSD` failed. `build-deps.sh` adds the TBB location to both recipes.
* `build-alicevision.sh` turns USD on when the deps have it (`pxrConfig.cmake` in the prefix), checks that `pxr_DIR` is
  that prefix, and copies USD's plugin folder into the bundle as `lib/usd`: USD finds its `plugInfo.json` files in a
  `usd` folder beside its libraries, and AliceVision's bundling copies it on Windows only.
* The bundle runs without `LD_LIBRARY_PATH` (after 0.4.7). Through 0.4.7 nothing in it did, which the pairing wrappers
  hid by setting it: AliceVision wrote `$ORIGIN` with a literal backslash (alicevision/AliceVision#2300;
  `apply_hip_patch.py` 3d fixes the line), the bundle target's `fixup_bundle()` removes every copied library's RUNPATH,
  and many dependency libraries never had one. After the bundle step, `build-alicevision.sh` and
  `build-alicevision-cuda.sh` run `bundle-runpath.sh`, which sets one RUNPATH on every ELF file with `patchelf`
  (`$ORIGIN/../lib` in `bin`, `$ORIGIN` in `lib`) and fails if a binary still misses a library;
  `wsl-pack-bundle.sh` checks the same before packing. The 2025.1 run on mini6 gave the 0.4.7 gate's depth maps again.
* Windows: `package_windows.py` and `windows/package-cuda.ps1` copy vcpkg's `bin/usd` into the package's `bin/usd`
  (its `plugInfo.json` files name their DLLs as `../../usd_<name>.dll`), as Meshroom's own bundle has it.

Checked with the 0.4.7 sources on mini6: Meshroom 2026.1's new SfM chain (`photogrammetry`) ran end to end on an
RX 6750 XT (Linux) and an RX 9070 (Windows), and the same Linux bundle on Meshroom 2025.1 gave the 0.4.7 gate's depth
maps (digest `4b7c87750141edc6`), landmarks and mesh. Four 2026.1 SfM nodes (RelativePoseEstimating,
SfMBootStrapping, SfMExpanding, SfMTransform) pass `--randomSeed` (alicevision/AliceVision#2226), which these sources
predate, so the pairing leaves them on Meshroom's binaries. The legacy chain (`photogrammetryLegacy`) fails on 2026.1
with or without Cheshire: Meshroom never runs PrepareDenseScene there, and DepthMap finds no images.
Both changed with the move to AliceVision 3.4.0, below.

## AliceVision 3.4.0 (Meshroom 2026.1, 2026-12-18)

After 0.4.7 the AliceVision submodule moved from f2447d4 (2026-10-06) to v3.4.0 (5aa615b, 2026-12-18), the version
Meshroom 2026.1 ships. Its SfM nodes take `--randomSeed` (alicevision/AliceVision#2226), so all seventeen paired nodes
run on Cheshire in 2026.1 too. The same tag carries the fix for 2026.1's legacy chain (alicevision/Meshroom#3336,
fixed by alicevision/AliceVision#2304 in PrepareDenseScene's node description). The first 2026.1.0 pre-release
(2026-12-14, 5934348) predates it; Meshroom re-published 2026.1.0 on 2026-12-18 (1aabbbb), built on AliceVision 3.4.0 at
5aa615b, the same commit as this submodule. What changed for the build:

* `build-deps.sh`: 3.4.0's superbuild takes Ceres 2.3, whose options are `WITH_*`; the old CUDA pin now applies only to
  an older recipe. Embree and WebP are new there and on by default; both are pinned off (no AliceVision program here
  uses Embree, and OpenImageIO was always built here without WebP). Every build script also passes
  `-DALICEVISION_USE_EMBREE=OFF`, so the `bundle` target cannot ship it.
* The existing dependency builds were kept: Linux `/opt/AliceVision_deps_usd` (Ceres 2.2, Eigen 3.4.0,
  OpenImageIO 3.0.17, USD 25.08) and Windows vcpkg (Eigen 3.4.1, OpenImageIO 3.0.9.1, USD 26.5); 3.4.0's minimums are
  unchanged. A fresh superbuild now fetches what upstream's CI moved to (Eigen 5.0.1, OpenImageIO 3.1, Boost 1.92,
  USD 26.08, libjpeg-turbo 3.2), which Cheshire has not been built or tested with.
* Windows: 3.4.0's CMake looks for LLVM's own `libomp.lib` and prints a WARNING when it finds none. That is expected:
  the build links the toolset's import library and ships LLVM's runtime under its name, as before.
* `cameraSensors.db` left AliceVision's tree for its own repository, alicevision/sensordb (alicevision/AliceVision#2269,
  b4f4d28). 3.4.0 installs it only with `ALICEVISION_INSTALL_SENSORDB=ON`, which downloads it at build time from the
  head of sensordb's `develop`. Every build script now loads `scripts/sensordb.cmake` (`cmake -C`), which turns the
  option on and pins sensordb 6251bc2, the same bytes Meshroom 2026.1.0 ships; the four package scripts refuse a
  package whose copy is missing or has another SHA-256. The install folders built before 3.4.0 still held an older copy
  (an install never deletes files), so a package made from them would have carried one by chance, and one built into a
  clean folder would have carried none. Inside Meshroom, CameraInit gets Meshroom's own database through
  `ALICEVISION_SENSOR_DB` and is not a paired node, so pairing was never affected; the package's copy is what the
  programs read when they run on their own. Upstream's `sensordb` target fetches the file on every build; offline, it
  warns and keeps the copy it fetched before, and a first build with no network fails.
* `apply_hip_patch.py`: 3c is gone (upstream quotes the bundle's search paths since a60c4a8), and 3e is new. 3.4.0's
  include cleanup (2472357) left `system/cpu.cpp` without the header that defines `__WINDOWS__`, so on Windows
  `get_total_cpus()` fell through to the fallback that returns 1, and every program that sizes OpenMP from it
  (`omp_set_num_threads(hwc.getMaxThreads())`: sfmExpanding, incrementalSfM, relativePoseEstimating, tracksBuilding,
  texturing and more) ran on one thread. The log says `Detected core count: 1` above `OpenMP will use 12 cores`, which
  prints first. Stock Meshroom 2026.1.0 for Windows does the same. Linux is not affected. Found by the gate: SfMExpanding's
  threaded filters (10d) and NACRANSAC batches (9b) saw one core and stood down, so their markers were missing.

## Fedora (issue #9, 2026-12-12)

On Fedora 45, a fresh clone at f908057 or later builds with `ROCM_PATH=/usr` and, on top of the usual build packages
(patchelf among them, for the bundle step):

```bash
dnf install rocm-clang rocthrust-devel rocprim-devel
```

No symlink tree, `-I` flags or local changes are needed (third round, below).

A user built from source on Fedora 45 (GCC 16.2, CMake 4.3, Fedora's ROCm 7.2 in `/usr`) for a Radeon AI PRO R9700
and needed five fixes, all in the scripts since:

* zlib: zlib.net no longer serves 1.3.2 at the superbuild's URL (404). `build-deps.sh` points it at zlib's GitHub
  release, the same tarball, as upstream's alicevision/AliceVision#2262 does. This hit every fresh Linux build.
* GCC 16: the yaml-cpp that OpenColorIO builds for itself needs `<cstdint>`; `build-deps.sh` passes
  `-Dyaml-cpp_CXX_FLAGS=-include cstdint` to OpenColorIO, which starts yaml-cpp's flags from that variable.
* GCC 15 and later default to C23, where geogram's `triangle.c` does not compile (`trifree`); `-std=gnu17` for geogram.
* PopSIFT includes rocThrust's and rocPRIM's headers. Fedora packages them apart from `rocm-hip-devel`: install
  `rocthrust-devel rocprim-devel`. `build-popsift.sh` checks for them first; `CHESHIRE_POPSIFT_HIP_FLAGS` takes `-I`
  for headers elsewhere.
* `build-alicevision.sh` pins `CMAKE_INSTALL_LIBDIR=lib` (GNUInstallDirs gives `lib64` on Fedora), reads the HSA
  runtime's size through its symlink (`stat -L`: Fedora's runtime names `/dev/dxg` too, so the 26-byte symlink made it
  look like WSL's), and finds `libamd_comgr.so.3` in `$ROCM/lib64`.

Checked in a `fedora:45` container (no GPU): the committed `build-deps.sh` fails on the yaml-cpp and `triangle.c`
errors with GCC 16.2.1, the fixed one builds geogram and OpenColorIO (yaml-cpp with `-include cstdint`); the runtime,
comgr and header checks run as the scripts' own lines against Fedora's `rocm-runtime`, `rocm-comgr`,
`rocthrust-devel` and `rocprim-devel`.

Second round (2026-12-15), after the user described the symlink tree they had used to give Fedora's ROCm the
`/opt/rocm` layout. With `ROCM_PATH=/usr` and no such tree:

* The HIP compiler was the only gap for CMake. Fedora's `rocm-clang` is `/usr/lib64/rocm/llvm/bin/clang++`;
  `scripts/linux/rocm-clang.sh`, which both build scripts source, looks in `$ROCM/lib/llvm/bin` and then
  `$ROCM/lib64/rocm/llvm/bin`. Given that compiler, CMake's HIP language takes `/usr` as the ROCm root and
  `find_package(hip)` finds `/usr/lib64/cmake/hip`. On the Ubuntu build box the lookup gives the same paths as before.
* The GPU SIFT step (apply_hip_patch.py 4v) linked `$ROCM_PATH/lib/libamdhip64.so`, which is in `lib64` on Fedora;
  it now finds the library in either.
* PopSIFT installed to `lib64/` on Fedora (GNUInstallDirs), where `build-alicevision.sh` looks for `lib/cmake/PopSift`:
  AliceVision then built without GPU SIFT, saying so only in a warning. `build-popsift.sh` pins
  `CMAKE_INSTALL_LIBDIR=lib`, as `build-alicevision.sh` does.
* rocThrust needs no `-I`: the device compile searches `/usr/include`, where `rocthrust-devel` puts it.
* Ceres: the superbuild's `ceres.cmake` asks Ceres for SuiteSparse and LAPACK, and Ceres takes the system's where their
  devel packages are installed. On Fedora that put FlexiBLAS in the bundle, which cannot find its backends from
  there, and every node aborted at startup. `build-deps.sh` turns both off, as every shipped Linux Ceres was built
  (`CERES_NO_SUITESPARSE`, `CERES_NO_LAPACK`, sparse solves through Eigen). This applies to any distribution with
  those packages, not only Fedora.
* `meshroom-pair.sh` wrote the Meshroom and bundle directories into each wrapper as given, so a relative path stopped
  working once Meshroom ran the node from its cache folder. It now makes both absolute, as `meshroom-pair.cmd` always
  has. This one is not Fedora's either.

Checked in the same container, `ROCM_PATH=/usr`, no symlink tree, each against fc8d85d's scripts: fc8d85d's
`build-popsift.sh` stops at CMake's HIP compiler check, the new one builds PopSIFT (`gfx12-generic`) into `lib/`,
linked to Fedora's `libamdhip64` and HSA runtime, and `build-alicevision.sh`'s own check finds it. Step 4v's CMake
lines link `/usr/lib64/libamdhip64.so`, where fc8d85d's stop at `'/usr/lib/libamdhip64.so' ... missing`. With
`suitesparse-devel` and `flexiblas-devel` installed, fc8d85d's `build-deps.sh` gives a Ceres linked to `libcholmod` and
`libflexiblas`; the new one gives `CERES_NO_SUITESPARSE` and `CERES_NO_LAPACK` and links neither. AliceVision itself
was not built there: the container has neither the full dependency build nor a GPU. The pairing fix was checked on
the WSL box with stand-in binaries: paired by relative paths, fc8d85d's wrapper run from another folder fails with
"No such file or directory", and the new one runs the bundle's binary.

The user's own runs on that machine (R9700, PCIe 4.0 x4, ROCm 7.2.2 from Fedora), rebased onto fc8d85d with their
symlink tree and local patches: the ten-minute check passes (every view at least 96.2 % within 1 %), and full
Photogrammetry runs with GPU SIFT on south-building, gerrard-hall and monstree succeed at every node, with every view
posed. monstree gives 91,335 landmarks, RMSE 1.32 and 2,355,231 faces, against docs/14's 91,475-91,503, 1.312-1.315
and about 2.35 M (their template is their own, GPU SIFT with Fast Ransac). Their per-node table is in docs/04
("Three standard sets on a Radeon AI PRO R9700").

Third round (2026-12-17), on the user's machine: a fresh full build at f908057 with `ROCM_PATH=/usr`, no symlink tree
and no local changes. The dependency superbuild, PopSIFT (`gfx1201`) and AliceVision built cleanly. `verify` passed:
gfx1201 code objects in the depth-map and PopSIFT libraries, a Ceres with neither SuiteSparse nor LAPACK, and the five
node binaries run with only the bundle's own libraries. The ten-minute check against that bundle gave the same numbers
as their symlink-tree build (masks agree 1.000, lowest view 96.2 % within 1 %). With the dnf `rocthrust-devel` and
`rocprim-devel`, PopSIFT compiled with no `-I`, as in the container; the `-I` had been for the unpacked debs.

## Result (2026-09-03)

* Dependency superbuild: OK after three generic fixes (CMake 4 policy floor for lz4/OpenMesh,
  `-include cstdint` for assimp's Draco on GCC 13, pybind11 needed by OpenImageIO). About
  40 minutes on 12 threads. 157 libraries in `/opt/AliceVision_deps`.
* AliceVision + HIP backend: **671/671 targets, 0 failures** on the first full pass
  (after `ALICEVISION_BUILD_LIDAR=OFF`; E57 was excluded from the deps). HIP 7.2.26015,
  targets `gfx1201;gfx1200;gfx1100;gfx1101;gfx1102` in one fat binary. The Linux build
  was noticeably less trouble than Windows: no STL shim, no OpenMP shim, no arch flag issue.
* Bundle: `cmake --build . --target bundle` -> `/opt/AliceVision_hip/bundle` (167 MB;
  bin/ with 208 tool entries, lib/ including `libamdhip64.so.7`, `libhsa-runtime64.so.1`,
  `libamd_comgr`, share/). Run it like the Meshroom tarball: `LD_LIBRARY_PATH=<bundle>/lib`
  and `ALICEVISION_ROOT=<bundle>`.
* Tarball: `build/cheshire-alicevision-hip-linux-x64-rocm7.2-<commit>.tar.gz` (60 MB),
  also staged on `house-pc:~/apps/cheshire/`. It loads and runs its CPU tools on Mint 22.
* Under WSL the bundle finds the GPU (`hardwareResources` reports the RX 9070 through the
  HIP runtime) and `depthMapEstimation` fails exactly where expected, at the first array /
  texture creation: `CUDA Error: operation not supported`. A native-Linux AMD box is
  needed for the first real Linux depth-map run; the kernels are the Windows-validated ones.

## Deploying to an AMD node

1. Unpack the tarball to `~/apps/cheshire/bundle`; the ROCm user-space runtime is inside the
   bundle, but the **amdgpu kernel driver** must be present (Ubuntu 24.04 stock kernel 6.8+
   is fine for RDNA3; RDNA4 wants the ROCm 7.2 `amdgpu-dkms` or a 6.12+ kernel) and the
   service user must be in the `render` and `video` groups.
2. Meshroom must match the AliceVision generation: this tree is AliceVision 3.4-dev, and the
   node's Meshroom 2023.3.0 graph passes options these binaries no longer accept
   (`--sgmFilteringAxes`). Use a Meshroom release built for AliceVision >= 3.3 (2025.x) and
   point it at the bundle's `bin`.
3. Replace the `nvidia-smi` precondition in `reconstruct` with `scripts/linux/gpu-precheck.sh`
   (amd-smi / rocm-smi / nvidia-smi, whichever exists) and the UI's GPU tiles accordingly.
4. Validate with `scripts/linux/run-depthmap.sh <bundle> <cache> <out> <reference DepthMap dir>`
   on a copied Meshroom cache (`data/ref/monstree-*` here), same procedure as docs/04.

## Pairing a Meshroom bundle with the HIP DepthMap (2026-09-04)

Meshroom runs every node as an `aliceVision_*` executable from `<Meshroom>/aliceVision/bin`,
and only `DepthMap` needs the GPU. So a production node keeps its Meshroom 2023.3 tarball
and swaps one file: `scripts/linux/meshroom-pair.sh ~/apps/Meshroom-2023.3.0` renames the
bundle's `aliceVision_depthMapEstimation` to `.cuda` and writes a wrapper in its place that
execs `~/apps/cheshire/bundle/bin/aliceVision_depthMapEstimation` with the Cheshire bundle's
`lib/` in front of `LD_LIBRARY_PATH` (so the HIP build resolves its own OpenImageIO / Boost /
ROCm sonames, not the 2023 ones) and sources `~/apps/cheshire/env.sh` for per-node knobs
(`HSA_OVERRIDE_GFX_VERSION`, `CHESHIRE_BRIDGE_*`). `--unpair` restores the CUDA binary.
`node-amd-setup.sh pair` does the same from the node script.

Meshroom 2023.3's DepthMap command line is accepted unchanged by the newer AliceVision the
HIP build is based on (that is exactly the command line docs/04 validates with). Feature
extraction must stay on the CPU (`FeatureExtraction:forceCpuExtraction=True`): PopSift is
CUDA-only. Done on house-pc for the haus-infrastructure photogrammetry service, whose
`reconstruct` wrapper now detects the vendor (`nvidia-smi` vs `/dev/kfd` + `amdgpu`) and
whose dashboard reads load / VRAM / temperature from the `amdgpu` sysfs tree.

## RDNA2 / house-pc with an RX 6700 XT (prepared 2026-09-03)

* Bundle rebuilt with `gfx1030` added (targets now gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201),
  `build/cheshire-alicevision-hip-linux-x64-rocm7.2-39f0251-rdna2.tar.gz`, staged as the only
  tarball in `house-pc:~/apps/cheshire/` together with `scripts/` (node-amd-setup.sh,
  run-depthmap.sh, gpu-precheck.sh, compare_depthmaps.py) and a Python venv for the compare tool.
* ROCm 7.2 user-space still ships gfx1030 code objects and the HSA runtime knows gfx1031; the
  6700 XT runs the gfx1030 code with `HSA_OVERRIDE_GFX_VERSION=10.3.0` (set in `env.sh` by the
  setup script). Mint 22.3's kernel has `amdgpu` for RDNA2; nothing from AMD's apt repo needed.
* Known caveat: community reports of a SIGSEGV regression on gfx1031/1032 with ROCm >= 6.4.3,
  unconfirmed on 7.2. Fallback if it shows up: rebuild the bundle against ROCm 6.4.
* Procedure on the node after the card swap (1080 Ti out): `sudo bash scripts/node-amd-setup.sh setup`,
  re-login, `scripts/node-amd-setup.sh check`, then `scripts/node-amd-setup.sh run monstree-mini6`
  (compares against the CUDA DepthMap produced on the same machine). Meshroom 2023.3 cannot drive
  these binaries; the test runs `aliceVision_depthMapEstimation` directly.

## First real Linux GPU: house-pc with a Radeon RX 5500 XT (RDNA1, gfx1012, 8 GB) — 2026-09-03

What it took to get from "bundle on disk" to "HIP sees the card", each a real deployment lesson:

1. **The WSL build box ships the WSL flavour of the HSA runtime.** `libhsa-runtime64.so.1`
   from `amdgpu-install --usecase=wsl` probes `/dev/dxg` and `/dev/accel*` and never opens
   `/dev/kfd`; on a real Linux box `hsa_init` fails with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`
   and the tools say "No CUDA-Enabled GPU". The bundle step now swaps in `hsa-rocr` from
   AMD's apt repo automatically (`build-alicevision.sh`).
2. **`libamd_comgr` must be in the bundle.** HIP `dlopen`s the code-object manager at runtime,
   so `fixup_bundle` never sees it; without it every device fails with
   "Failed to load COMGR library" / "Code object manager initialization failed". 160 MB, now
   included (bundle tarball 116 MB compressed).
3. **RDNA1 is fine with ROCm 7.2's runtime** once the two above are fixed: HIP enumerates the
   RX 5500 XT natively as gfx1012 (compute capability 10.1); no `HSA_OVERRIDE_GFX_VERSION`
   needed when the fat binary carries gfx1012 (targets are now
   gfx1010;gfx1012;gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201). Presenting the card as
   gfx1030 and running the RDNA2 code object crashes with
   `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`; do not do that.
4. **Mipmapped arrays are not supported on this Linux stack**
   (`hipMallocMipmappedArray`: "Mipmap not supported on one of the devices"). Everything
   else the depth map needs works on the card (plain float4/half4/uchar4 textures, pitch2D
   textures, the memory bridge, 2.8 us launches). The compat layer now emulates mipmaps:
   one plain array + texture per level and a device-side level table behind the 64-bit
   handle; `tex2DLod` becomes a table lookup + `tex2D`. AliceVision only samples at integer
   levels, and on the RX 9070 the emulated output is **bit-identical** to native mipmaps -
   but it costs ~35 % on that card (23.5 s vs 17.4 s on mini6), so the Windows build keeps
   native mipmaps (`-DCHESHIRE_NATIVE_MIPMAP`) and the Linux bundle emulates. On the RX 6750 XT
   the same experiment under Windows / HIP 6.2 (41 views: 232.3 s emulated vs 190.3 s native,
   bit-identical) lands within 3 % of this Linux bundle's 226.1 s, so emulation accounted for the
   entire Linux-vs-Windows difference on that card. Most of it was the level table, not the
   extra textures: the packed-slot sampler (2026-09-15, `mipmap_emu.h`) brings emulation to
   208.1 s on that card (9 % over native) and 17.2 s vs 16.5 s on the RX 9070, bit-identical.
   The remainder is one scalar descriptor load per sample that the compiler cannot hoist past
   the uniformity check; a hand-built hardware mip chain would remove it, at the price of
   per-generation image-descriptor layouts.
5. The half-array `surf2Dwrite` defect reproduces on Linux/RDNA1 too: it is a HIP runtime
   bug, not a Windows one. The buffer-copy mip builder covers both.
6. Small ones: `getent`-based home under `sudo` in `node-amd-setup.sh`; git must carry the
   executable bits (a `reset --hard` from the Windows checkout dropped them: exit 126).

Node-side layout: `~/apps/cheshire/{bundle,scripts,venv,env.sh}`; `env.sh` sets
`ALICEVISION_ROOT`, `LD_LIBRARY_PATH` and `PATH`. The node's static-IP profile is bound to
the old NIC name (`enp3s0`); with the new card the NIC is `enp5s0` and the box is on DHCP
(`house-pc.local`). Left untouched on purpose: the network is the user's infra.

### Running WSL-built test binaries on a node

`hip/tests` can be built in WSL for a node's card (`cmake -DCMAKE_HIP_ARCHITECTURES=gfx1031 ...`)
and copied over; they link against the bundle's `libamdhip64` through `env.sh`. One trap: a
binary that carries only the card's exact code object segfaults at the first kernel launch if
`HSA_OVERRIDE_GFX_VERSION` is set (the override makes the runtime look for gfx1030 code). Run
them with the variable unset, or build them for the override's target as well.

## Not supported: GCN 4 (Polaris), tested with an RX 570 4 GB (2026-09-11)

A PowerColor RX 570 (Ellesmere, `0x67df` rev `ef`, gfx803) went into house-pc. The kernel side
is fine: `amdgpu` brings it up, KFD registers it (`gfx_target_version 80003`, 128 SIMDs). The
ROCm 7.2 HSA runtime does not: `rocminfo` prints `Failed to map remapped mmio page on gpu_mem 0`
and fails with `HSA_STATUS_ERROR`, with or without `ROC_ENABLE_PRE_VEGA=1`,
`HSA_ENABLE_SDMA=0` or `HSA_OVERRIDE_GFX_VERSION=8.0.3`. HIP therefore sees no device, and no
code object in the bundle can change that. GCN needs a ROCm 5.x stack end to end; the bundle
is built against 7.2 and is not going to carry two runtimes. Practical floor for Cheshire:
RDNA1 (RX 5000).

The node handles it gracefully: the dashboard still shows the card (sysfs does not care
about ROCm), and `reconstruct` now asks the HIP build whether it can see a GPU before
starting a job, so an unsupported card is refused at launch instead of failing an hour later
at the DepthMap node.

## APU and Vega code objects (v0.2.1, 2026-09-11)

The bundle's default target list now includes the integrated RDNA parts (gfx1035/1036 Rembrandt,
gfx1103 Phoenix, gfx1150 Strix Point, gfx1151 Strix Halo, gfx1152/1153 Krackan) and Vega
(gfx900/906). The ROCm 7.2 compiler accepts all of them (`build/archcheck.sh` style probe);
whether the 7.2 *runtime* initialises a given APU or a Vega is untested here. APUs share system
memory, so they are the case where the bridge's VRAM budget is a software knob rather than a
board limit: expect `hipMemGetInfo` to report the carve-out, and `CHESHIRE_BRIDGE_VRAM_MB` to be
the thing to tune. The Windows RDNA3+RDNA4 package carries the RDNA3 APUs too.

### Card swaps and `HSA_OVERRIDE_GFX_VERSION` (2026-09-15)

`node-amd-setup.sh` used to write `HSA_OVERRIDE_GFX_VERSION=10.3.0` into `env.sh` for the
RX 6700 XT era, and the Meshroom pairing wrapper sources `env.sh`. With the RX 5500 XT swapped
back in, the first Meshroom DepthMap chunk died with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`
("Failed to move Gaussian filter to symbol"): the override made the runtime pick the gfx1030
code object for an RDNA1 card, the day-one RDNA1 crash. The bundle has native code objects for
every RDNA part, so the override is gone from the setup script; set it by hand only for a chip
whose gfx id the bundle lacks, and unset it when the card changes.

## Headless card and runtime PM (house-pc, 2026-09-16)

Twice the node hung with nothing running: the journal shows the display-less card going through an
`amdgpu` BACO runtime suspend/resume cycle every 8 s for hours (something polls it; the node service
is guarded, the remaining suspect is `thermald` reading hwmon) and then stopping mid-resume. Boots
where the card never suspends never hang. The fix is to keep a compute-only card out of runtime
suspend, which a display-less card gains nothing from:

```
# /etc/udev/rules.d/80-amdgpu-no-runpm.rules
ACTION=="add|change", SUBSYSTEM=="pci", DRIVER=="amdgpu", ATTR{power/control}="on"
```

(`udevadm control --reload-rules && udevadm trigger --subsystem-match=pci --action=change` applies
it without a reboot; `amdgpu.runpm=0` on the kernel command line is the equivalent.) A few watts
idle; `power/runtime_status` stays `active`.

## Rebuilding the bundle on the WSL box, and the tree that had been used for both backends (2026-09-20)

v0.3.0's Linux HIP bundle shipped without the bridge's clamp for a VRAM cap set above the card's
total memory (docs/04), so the bundle had to be rebuilt. The first attempt produced a bundle whose
`aliceVision_feature` was linked against the **CUDA** PopSift - `libpopsift.so.0.10.0` from
`/opt/popsift-cuda` - and it said nothing at link time. It surfaced seven minutes later as the
bundle step's `cannot resolve item 'libpopsift.so.0.10.0'`, which does not read as "wrong library".

Two causes, and each alone would have been enough:

* **The build directory had been configured for the CUDA backend in between.** `/root/av-hip-build`
  carried 164 CUDA-named cache entries and `PopSift_DIR:PATH=/opt/popsift-cuda/...`. The configure
  step never clears a cache, so the next HIP configure inherited it.
* **`CHESHIRE_POPSIFT_INSTALL` was not set.** The HIP PopSift is built on the Windows side (all
  code objects verified there, docs/14) and reached from WSL through `/mnt/d`; the script's default
  points at a directory that does not exist on this box, `-DPopSift_DIR` pointed nowhere, and
  `find_package` kept the cached CUDA one rather than failing.

The recipe that avoided both had lived in `build/wsl_av_build.sh` - gitignored, so the only record
of how to build the Linux artifact correctly was outside the repository. It is now
`scripts/linux/wsl-bundle.sh`, with a fresh build directory and install prefix per run (a
directory used for one backend is not reused for the other), the PopSift path set explicitly, and
a verification tail that prints what the bundle actually carries: `amdhsa` code-object markers and
the clamp string in the depthMap library, and what `featureExtraction` links. The pack step is
`scripts/linux/wsl-pack-bundle.sh`, promoted from `build/wsl_pack_release_*.sh` for the same
reason; it refuses to pack a bundle whose HSA runtime is the WSL flavour, whose PopSift is absent
or CUDA, or which lacks `libamd_comgr`.

`build-alicevision.sh` gained two hard stops so this cannot recur quietly: with `CHESHIRE_POPSIFT=ON`
and no `PopSiftConfig.cmake` under `$POPSIFT_INSTALL` it exits before configuring, and after every
configure it reads `PopSift_DIR` back out of the cache and requires it to sit under
`$POPSIFT_INSTALL`. The cache type is deliberately not matched - a value taken from `-D` is
recorded as `:UNINITIALIZED=`, one `find_package` searched for as `:PATH=` - because the first
version of that check matched only `:PATH=` and would have failed every correct fresh configure
while passing the stale one.

The rebuilt bundle then passed every packaging check and could not see the card. Its tarball was
67 MB against v0.3.0's 123 MB, `hardwareResources` on house-pc said "No CUDA-Enabled GPU", and
HIP's own log (`AMD_LOG_LEVEL=4`) said why: "Failed to load COMGR library". `libamd_comgr.so.3.0.0`
was in the bundle as a 21-byte symlink **to itself**. HIP `dlopen`s comgr to load code objects, so
the bundler never sees it as a dependency and `build-alicevision.sh` places it by hand - and that
block's alias line expanded `${C##*.so.}` to the full version, so after copying the 160 MB file it
ran `ln -sfn libamd_comgr.so.3.0.0 libamd_comgr.so.3.0.0` and replaced the copy with the self-link.
Its guard was `if ! ls libamd_comgr.so.*`, which a dangling symlink satisfies; the pack script's
comgr check was an `ls` on the name as well. Both now demand a real file of library size, and the
placement uses `readlink -f` and `cp -L` unconditionally. The end-to-end gate reported the failure
as `ports=0/6` with DepthMap exiting 1 - it has no CPU path - which is the right verdict from the
wrong end: forty seconds of pipeline to learn what one `ls -la` on the library would have shown.
The bundle regenerated from the fixed script - comgr placed by the script as a real 152 MB file,
tarball back to 123 MB - passed the end-to-end gate on house-pc's RX 6750 XT 5/5, 6/6 ports each.

Run it detached, as everything long-running in WSL: a process started from the session that
launched it dies with that session.

```
setsid nohup bash scripts/linux/wsl-bundle.sh 031 >/dev/null 2>&1 < /dev/null &
tail -f ~/hip-rebuild-031.log
scripts/linux/wsl-pack-bundle.sh /opt/AliceVision_hip_031 /mnt/d/.../release/0.3.1/cheshire-alicevision-hip-linux-x64-rocm7.2.tar.gz
```

One measurement trap, specific to driving WSL from the Windows side and worth its own line: a
shell variable inside `wsl -d Ubuntu-24.04 -- bash -lc "..."` arrives **empty** - the outer shell
and wsl.exe's argument re-parsing consume it, single or double quoted. `grep -ac x $f` with an
empty `$f` reads stdin and prints `0`, which read as "the rebuilt depthMap library has no code
objects" and was reasoned about for two turns before the calibration against a known-good bundle
(21 markers) exposed the check, not the library. Anything with a variable goes through a script
file; fixed literal paths are fine inline - but only *inside* the `-c '...'` string, because a bare
POSIX path given to `wsl.exe` as its own argument is rewritten to a Windows path by Git Bash's
MSYS layer first. The delivery that survives everything: pipe the script in on stdin
(`wsl -- bash -c 'cat > /tmp/x.sh' <<'EOF'`), then `wsl -- bash -c 'bash /tmp/x.sh'`.
