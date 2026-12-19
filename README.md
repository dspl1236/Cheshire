<p align="center">
  <img src="docs/brand/banner.png" alt="Cheshire" width="640">
</p>

<p align="center"><b>Meshroom / AliceVision photogrammetry on AMD Radeon GPUs, via HIP.</b></p>

<p align="center">
  <a href="https://github.com/dspl1236/Cheshire/releases/latest"><img alt="release" src="https://img.shields.io/github/v/release/dspl1236/Cheshire?color=d946ef"></a>
  <img alt="GPUs" src="https://img.shields.io/badge/GPUs-AMD%20HIP%20%7C%20NVIDIA%20CUDA-a855f7">
  <img alt="OS" src="https://img.shields.io/badge/OS-Windows%20%7C%20Linux-8b5cf6">
  <img alt="Meshroom" src="https://img.shields.io/badge/Meshroom-2023.3%20%7C%202025.1%20%7C%202026.1-c084fc">
  <img alt="license" src="https://img.shields.io/badge/license-MPL--2.0-7c8aa0">
</p>

---

AliceVision's dense reconstruction (`DepthMap`, the stage Meshroom needs a GPU for) is
written in CUDA. An official SYCL backend was merged upstream in May 2026
([AliceVision#2077](https://github.com/alicevision/AliceVision/pull/2077), closing the
eight-year [#439](https://github.com/alicevision/AliceVision/issues/439)) but has not appeared
in any release, resolves to off when AdaptiveCpp is absent, and has no published results on
AMD hardware. Cheshire is a HIP port you can download and run today, on Windows and Linux:
the same CUDA kernels compiled through a small compatibility layer, plus a **memory bridge**
that lets the stage spill from VRAM into system RAM instead of failing, validated
per architecture against a CUDA node's output on RDNA1, RDNA2 and RDNA4 cards.

The cat that grins on any hardware.

Two things here are not off-the-shelf. The port itself is close to mechanical (a compat
header does what `hipify` would), but it is *validated*: every architecture is compared
against a CUDA reference with a stated metric, and the porting bugs found on the way are the
kind that produce wrong output rather than errors (HIP dropping `surf2Dwrite` into 16-bit
float arrays; GPU atomics into mapped host memory silently wrong on Linux unless the memory
is non-coherent). The memory bridge is the novel part: it decides *what* spills to system RAM
by buffer class, and the policy is set by measurement, not by intuition. With the default
fine-grained host mapping, 186 MB of texture-sampled camera images behind PCIe cost 22x while
6 GB of streamed volumes cost 4.7x; coarse-grained mapping turns the images to 1.0x. That
number is why the design is what it is.

## Get it

**[USING.md](USING.md) is the guide**: install, check it is really on the GPU, what the error codes mean,
and the dozen settings worth knowing.

The packages are on the [latest release](https://github.com/dspl1236/Cheshire/releases/latest):

| package | for | needs |
|---|---|---|
| `cheshire-alicevision-windows-x64.zip` | AMD on Windows, every card from the RX 5000 series on | the driver; RDNA3 and RDNA4 need Adrenalin 26.2.2 or newer. Eleven GPU payloads inside, and the one for your card is picked for you |
| `cheshire-alicevision-cuda-windows-x64-cuda12.9.zip` | NVIDIA on Windows | the driver, no CUDA toolkit |
| `cheshire-alicevision-hip-linux-x64-rocm7.2.tar.gz` | AMD on Linux | `amdgpu` and `/dev/kfd`; glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Mint 21 and later) |
| `cheshire-alicevision-cuda-linux-x64-cuda12.9.tar.gz` | NVIDIA on Linux | the driver; glibc 2.35 or newer |

Each one pairs into an existing Meshroom 2023.3, 2025.1 or 2026.1 install: one script swaps in Cheshire's
binaries for the nodes below, keeps Meshroom's own beside them, and picks per run by the card present.
Every package in detail, the pairing, and which GPU targets have run: [docs/packages.md](docs/packages.md).
What changed in each release: [docs/releases](docs/releases/README.md).

## What it does

| Meshroom node | upstream | Cheshire |
|---|---|---|
| DepthMap | CUDA only | HIP port, plus a memory bridge that spills from VRAM into system RAM instead of failing |
| FeatureExtraction | CUDA (PopSift) or CPU | PopSift on HIP |
| FeatureMatching | CPU on every vendor | exact GPU brute-force 2-NN; AC-RANSAC faster on the CPU, exactly |
| DepthMapFilter | CPU | the vote pass on the GPU |
| Meshing | CPU | the graph votes, the min-cut and the visibility passes on the GPU |
| Texturing | CPU | the Laplacian pyramid, rasterisation, edge padding and downscale on the GPU |
| PrepareDenseScene | CPU | every core; on four-thread hosts the undistortion on the GPU |
| StructureFromMotion | CPU (Ceres) | **Grin**, Cheshire's own bundle-adjustment solver, with the large solves on the GPU |
| ImageMatching | CPU | opt-in pairing by GPS radius, for drone surveys |
| the new SfM pipeline's eight nodes (Meshroom 2025.1's Photogrammetry Experimental, 2026.1's Photogrammetry) | CPU (Ceres) | the SfM work above, ported to them |
| MeshFiltering | CPU | stays on the CPU |

The GPU code is CUDA source compiled for HIP through a compat header, so the same stages build as CUDA
too. For an NVIDIA card the gain is everything but DepthMap, which on CUDA is upstream's own kernels.
Where a computation moved to the GPU or was rewritten, the test is the bytes upstream gives; GPU SIFT,
a different descriptor implementation, is judged on the reconstruction instead. On the RX 9070 box the
884-photo False Door, through Photogrammetry Experimental Fast Ransac, took 10,930 s with v0.4.0 and
5,269 s with v0.4.1. Every node with its numbers, release by release: [docs/nodes.md](docs/nodes.md).

## Does it give the same answer?

DepthMap is compared with Meshroom's own CUDA run on the same photos. Built as CUDA, this tree gives
that reference's 41 depth maps byte for byte, so the patches themselves change nothing. On AMD cards
the validity masks are identical and 97.5-98.9 % of pixels agree within 1 %: the same spread two AMD
generations show running identical code, and two CUDA builds show on one NVIDIA card, from float
rounding in the SGM rather than from the port. The tables, the memory bridge's measurements and the
porting bugs found on the way: [docs/results.md](docs/results.md).

## Hardware

Run here: an RX 9070 (RDNA4) on Windows, an RX 6750 XT (RDNA2) and an RX 5500 XT (RDNA1) on Windows
and Linux, and for the CUDA packages a GTX 1080 Ti and a GTX 1050 Ti. Run by users: an RX 5700 XT on
Windows ([#7](https://github.com/dspl1236/Cheshire/issues/7)), and an RX 7900 XTX and a HawkPoint iGPU
on Linux ([#8](https://github.com/dspl1236/Cheshire/issues/8)). GCN 4 (RX 400/500) is out: the ROCm 7.2
runtime refuses to initialise on an RX 570.

Not run yet: RDNA3 on Windows, the APUs on Windows, an APU beside a graphics card since v0.4.7, and
Vega. If you have one of those, [the ten-minute check](docs/packages.md#the-ten-minute-hardware-check)
says what to run, and an issue with the result closes the gap.

## Docs

| doc | what |
|---|---|
| [USING.md](USING.md) | install, check it runs on the GPU, error codes, settings |
| [docs/nodes.md](docs/nodes.md) | every node: what changed and what it gained, release by release |
| [docs/results.md](docs/results.md) | depth maps against CUDA, what "identical" means, the memory bridge, the porting bugs |
| [docs/packages.md](docs/packages.md) | the packages, pairing into Meshroom, which GPU targets have run, the ten-minute check |
| [docs/releases](docs/releases/README.md) | a paragraph per release, and each release's notes |
| [docs/roadmap.md](docs/roadmap.md) | the current plan |
| [docs/history.md](docs/history.md) | how the project got here: the first roadmap and the first release gates |
| `docs/01-` to `docs/21-` | one note per topic: the toolchain, the bridge, validation, each GPU stage, bundling, the CUDA build |

## Layout

| Path | What |
|---|---|
| `hip/compat/include/cheshire/` | the CUDA -> HIP compatibility header, the memory bridge, the mipmap emulation |
| `hip/port/` | fused SGM aggregation and the other upstreamable source changes, applied by `scripts/apply_hip_patch.py` |
| `hip/tests/` | standalone HIP probes: textures, surfaces, mipmaps, bandwidth, allocation, launch overhead, the bridge |
| `scripts/` | Windows build (`build-alicevision.cmd`), Linux superbuild and bundle (`scripts/linux/`), validation runner, comparison tool |
| `docs/` | findings, toolchain notes, bridge design, port log, validation, performance, Linux build |
| `third_party/aliceVision` | upstream AliceVision, pinned as a submodule and left untouched; the HIP backend is a patch set |
| `third_party/popsift` | upstream PopSift, cloned rather than vendored and patched by `scripts/apply_popsift_patch.py`; built as HIP by `scripts/build-popsift.cmd` (`scripts/linux/build-popsift.sh`) |

## Building

* Windows, one GPU target: [docs/01-toolchain-windows.md](docs/01-toolchain-windows.md), then
  `scripts\build-alicevision.cmd gfx1201 install`. The one Windows package is composed from
  per-target payloads (`scripts/build_targets.py <family> <targets>`), the two families' base
  packages (`scripts/package_windows.py`) and `scripts/bundle_windows.py`
  ([docs/16](docs/16-bundling.md)).
* CUDA, Windows and Linux: [docs/18-cuda-build.md](docs/18-cuda-build.md).
* Linux (RDNA1-RDNA4): [docs/06-linux-build.md](docs/06-linux-build.md), then
  `scripts/linux/build-deps.sh` and `scripts/linux/build-alicevision.sh bundle`.
* Validate the numbers: `scripts\run-depthmap.cmd <dataset>` or `scripts/linux/run-depthmap.sh`
  against a Meshroom cache; `scripts/compare_depthmaps.py` produces the numbers and panels.
* Validate the package, which is a different question and is checked separately, because a package
  can be numerically perfect in six stages and broken in the seventh:
  * `scripts/verify_bundle_stages.py <bundle> <cache>` (HIP) and
    `scripts\windows\verify-cuda-stages.ps1` (CUDA) run every GPU-bearing stage from the package
    and require each one to print its own port's line, not merely to produce files.
  * `scripts/verify_end_to_end.py <meshroom> <package> <photos> <out>` pairs the package into
    Meshroom and runs whole pipelines under several parameter sets, including one with every
    `CHESHIRE_GPU_*` switch off, which has to fall back to the CPU and still finish.

Primary repository: [git.hausofdub.com/dspl1236/Cheshire](https://git.hausofdub.com/dspl1236/Cheshire);
mirror: [github.com/dspl1236/Cheshire](https://github.com/dspl1236/Cheshire). Licensed MPL-2.0.
