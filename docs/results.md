# Results

Moved here from the README on 2026-11-30, as it stood at v0.4.7.

Same photos, same SfM, same DepthMap parameters as the CUDA reference (Meshroom 2023.3 on a
GTX 1080 Ti); only the GPU stage differs. Metrics are per view over pixels valid in both maps.
Times are the DepthMap stage only. The CUDA reference ran as Meshroom runs it, in chunks of
12 views (four chunks for 41 views: 105.4 + 111.1 + 106.3 + 56.2 s); the HIP times are one
invocation over all views. The apples-to-apples numbers are the two cards run inside real
Meshroom jobs on the same node, also four chunks: RX 6750 XT 352 s, RX 5500 XT 594 s
(both jobs reconstructed the full 41-photo mesh, within 2 % of the CUDA job's vertex count).

| GPU | OS | 6 views | 41 views | per view (41) | valid masks | median rel. depth error | within 1 % (median view, 6 / 41) |
|---|---|---|---|---|---|---|---|
| GTX 1080 Ti (CUDA reference, 4 Meshroom chunks) | Linux | 31.8 s | 379.0 s | 9.2 s | | | |
| GTX 1080 Ti, CUDA 11.6 (Meshroom 2023.3 Windows build), same host as the RX 6750 XT Windows rows | Windows | 40.0 s | 287.1 s | 7.0 s | 37 / 41 identical to the reference | 0.0000 | 100 % / 100 % (worst view 92.9 %) |
| Radeon RX 9070, RDNA4 | Windows | 17.4 s | 124.4 s | 3.0 s | identical | 0.0000 | 98.9 % / 98.7 % |
| Radeon RX 6750 XT, RDNA2 | Linux | 31.0 s | 226.1 s (352 s in 4 Meshroom chunks) | 5.5 s | identical | 0.0000 | 97.5 % / 98.1 % |
| Radeon RX 6750 XT, RDNA2, HIP SDK 6.2 build | Windows | 28.1 s | 190.3 s | 4.6 s | identical | 0.0000 | 98.7 % / 98.7 % |
| Radeon RX 6750 XT, RDNA2, v0.2.3 bundle | Linux | 28.0 s | 205.7 s | 5.0 s | identical | 0.0000 | 97.5 % / 98.1 % |
| Radeon RX 5500 XT, RDNA1 | Linux | 60.7 s | 447.7 s (594 s in 4 Meshroom chunks) | 10.9 s | identical | 0.0000 | 97.5 % / 98.1 % |
| Radeon RX 5500 XT, RDNA1, v0.2.3 bundle | Linux | 52.4 s | 396.9 s | 9.7 s | identical | 0.0000 | 97.5 % / 98.1 % |
| Radeon RX 5500 XT, RDNA1, v0.2.5 bundle | Linux | | 396.4 s | 9.7 s | identical | 0.0000 | 97.5 % / 98.1 % |

Per-view cost on every HIP card is flat between 6 and 41 views (the port scales linearly);
the CUDA reference's per-view cost rises from 5.3 s to 9.2 s across the chunked run. Until
2026-09-15 this table listed the CUDA 41-view time as 105.5 s, which was the first chunk
alone; the corrected figure is the sum of all four (`data/ref/monstree-full/DepthMap/*/[0-3].log`).

## What "identical" means here, per comparison

Three different comparisons appear in this repo, and they have three different answers.
All metrics are per view over pixels valid in both maps (`scripts/compare_depthmaps.py`;
tables in [docs/validation](validation/)).

| comparison | validity masks | median rel. depth error | pixels within 1 % | verdict |
|---|---|---|---|---|
| same card, any bridge configuration vs the uncapped run | identical | 0 | 100 % (every pixel equal) | bit-identical |
| RX 5500 XT vs RX 6750 XT (RDNA1 vs RDNA2), same HIP build | identical | 0 | 100 % (every pixel equal) | bit-identical |
| RX 9070 vs RX 6750 XT (RDNA4 vs RDNA2), same HIP build | identical | 0 | 97.0-98.5 % | not bit-identical: p95 error 0.07-0.24 % |
| RX 6750 XT under Windows / HIP 6.2 vs the same card under Linux / HIP 7.2 | identical | 0 | 97.1-98.7 % | not bit-identical: same silicon, different compiler and runtime |
| **GTX 1080 Ti, CUDA 11.6 on Windows vs GTX 1080 Ti, CUDA 11.3 on Linux** (the reference itself) | 41 / 41 | 0 | 100 % median view, 92.9 % worst | 37 / 41 depth maps bit-identical; the other four differ by up to 7.2 % of pixels. CUDA is not bit-identical to CUDA across builds either |
| **this tree built as CUDA 12.9 vs the CUDA 11.3 reference**, same GTX 1080 Ti | 41 / 41 | 0 | 100 % (every pixel equal) | **byte-identical, 41 / 41 depth maps and 41 / 41 sim maps** - and 1.80x faster (211 s vs 379 s). AliceVision 3.1 vs 3.4-dev and CUDA 11.3 vs 12.9 both contribute exactly nothing |
| any HIP card vs the CUDA GTX 1080 Ti | identical | 0 | 97.5-98.9 % | same noise floor as RDNA4 vs RDNA2 |

So the port is deterministic (same inputs, same build, same architecture family, same bits),
and the 1-3 % of pixels that differ by more than 1 % between RDNA4 and RDNA2, between two
toolchains on the same card, or between any AMD card and CUDA, is the algorithm's noise floor:
texture-filter and FMA rounding propagating through SGM's argmin, not a port defect. The same
1-3 % appears between two AMD generations running identical code, between two compilers on
identical silicon, and between two CUDA builds on the same NVIDIA card (the reference disagrees
with a Windows CUDA 11.6 run of itself on 4 of 41 views, one of them by 7.2 % of pixels), which
is what rules out the port as the cause.

Since 2026-09-20 that argument no longer rests on circumstantial evidence. This same tree,
same patches, built as CUDA instead of HIP, is **byte-identical** to the CUDA 11.3 reference on
all 41 views. Every patch this project carries is therefore provably neutral, and the 1-3 % is
AMD hardware and compiler float behaviour with nothing else mixed in
([docs/18](18-cuda-build.md)).

## Memory bridge

Measured on the RX 9070 (`hip/tests/membridge_probe.hip`), the tiers the bridge chooses between:

| memory | kernel streaming read |
|---|---|
| VRAM (`hipMalloc`) | 585-619 GB/s |
| mapped system RAM (`hipHostMalloc`, PCIe 4.0 x16) | 24.6-26.6 GB/s |
| `hipMallocManaged` | 26.6 GB/s (no page migration on Windows) |
| pinned host copies | 28 GB/s each way |

On Windows the driver already lets `hipMalloc` run past VRAM into system RAM; on Linux it fails
hard. (Mapped host memory is real system memory on both: `hip/tests/host_backing.hip` reads it at
28 GB/s against 615 GB/s for VRAM and it leaves free VRAM untouched; Task Manager's "dedicated GPU
memory" for such a process is a commitment figure, not residency.) The bridge (`hip/compat/include/cheshire/bridge.h`) makes both behave the same, and v2
decides *what* spills by buffer class instead of by arrival order. Measured, one class at a
time behind PCIe, every run bit-identical:

| spilled to system RAM (6 views) | fine-grained host memory | coarse-grained (shipped) |
|---|---|---|
| nothing | 20.6 s | 20.2 s |
| depth/sim maps (879 MB) | 35.9 s (1.7x) | 25.5 s (1.3x) |
| similarity volumes (6.0 GB) | 96.4 s (4.7x) | 76.6 s (3.8x) |
| camera images (186 MB) | 460 s (22x) | 20.4 s (1.0x) |

The host tier is coarse-grained (`hipHostMallocNonCoherent`): the GPU caches it, atomics work,
and the texture-sampled camera images stop costing anything. Images stay resident regardless
(the planner reserves VRAM for them), volumes and maps spill, and the DepthMap planner sizes
its tile parallelism from the bridge's budget instead of `hipMemGetInfo`:

| VRAM available | v1 (arrival order, planner unaware) | v2 |
|---|---|---|
| 1.5 GB | 47.7 s, 188 spills | 20.0 s, 0 spills |
| 1 GB | | 20.3 s, 0 spills |
| 500 MB (below one tile) | fails upstream | 47.2 s, runs |

Tile parallelism costs nothing to give up on this GPU, so a card with 1 GB to spare runs the
stage at full speed. Design, knobs and every table:
[docs/02-memory-bridge.md](02-memory-bridge.md).

## GPU descriptor matcher (2026-09-16)

FeatureMatching is the second GPU-shaped stage, and upstream has no GPU path for it on any vendor.
`hip/port/gpu_matcher/` is an exact brute-force 2-NN on the GPU behind AliceVision's
`RegionsMatcher` (taken for `ANN_L2` / `BRUTE_FORCE_L2` whenever a device is present; the same
source builds as HIP or CUDA), byte-identical to the CPU brute force. Engine bay set, 107 phone
photos, RX 9070: the FeatureMatching node from 592 s to 75 s, the matching stage from 543 s to
40.7 s, and the reconstruction unchanged (107 / 107 cameras, residual RMSE 1.694 px vs 1.712,
mesh within 0.3 %). The pairing scripts swap this binary in next to DepthMap. Details and the
Meshroom 2023.3 chunking compatibility in [docs/07-gpu-matcher.md](07-gpu-matcher.md).

## Full-resolution depth maps under a cap (downscale 1, 41 views, 2026-09-16)

| card | uncapped | 2 GB cap | 1 GB cap |
|---|---|---|---|
| RX 9070, Windows | 499.6 s (30 tiles) | 558.7 s (1 tile, no spills) | 2871.6 s (volumes behind PCIe) |
| RX 6750 XT, Linux | 744.1 s (20 tiles) | 749.9 s (1 tile, no spills, after two bridge fixes) | 4035 s |

Capped runs are bit-identical to uncapped on Windows (41 / 41, twice); on Linux 40 / 41, the odd
view differing by 110 pixels at 1e-6. The series produced two bridge fixes (a 4 MB floor under which
nothing spills, and an image reserve net of the images already resident: the Linux 2 GB cap went
from 863 s with 6047 spills to 749.9 s with none) and a hard floor: at 1 GB the SGM volumes
themselves live behind the link and the job runs 4-5x slower, which is the price of running where
upstream refuses. Details in `docs/02-memory-bridge.md`.

## What was found on the way (reproducers in `hip/tests/`)

* **HIP drops `surf2Dwrite` stores into 16-bit float arrays**, on Windows and Linux alike;
  reads are fine. AliceVision's mip chain is built through a buffer copy instead.
* **Linux ROCm 7.2 has no `hipMallocMipmappedArray`** on RDNA1 or RDNA2, the two architectures
  run on Linux here (and WSL2 has no textures at all). Mipmaps are emulated in the compat layer as one texture per level, in array or pitched
  linear memory: bit-identical to native mipmaps on the RX 9070 and on the RX 6750 XT (41 / 41
  views), so the Windows build keeps native and the Linux bundle emulates on every
  architecture. Emulation used to cost 21 % (RX 9070, 6 views: 19.9 s vs 16.5 s) and 22 %
  (RX 6750 XT, 41 views: 232.3 s vs 190.3 s), which was the whole Linux-vs-Windows gap on
  that card. The disassembly showed why: the per-level texture handles lived in a device-side
  table, and the compiler could not prove the table index wave-uniform, so every sample
  fetched its descriptor with vector loads and ten `v_readfirstlane`s. The level descriptors
  are now packed into fixed-stride constant-memory slots addressed by arithmetic, with a
  run-time uniformity check that takes one scalar descriptor load on the common path (the
  per-pixel levels of `useConsistentScale` fall back to an out-of-line waterfall). Emulation
  now costs 4 % on the RX 9070 (17.2 s) and 9 % on the RX 6750 XT (208.1 s), still
  bit-identical; the v0.2.3 Linux bundle takes the RX 5500 XT from 447.7 s to 396.9 s and the
  RX 6750 XT from 226.1 s to 205.7 s on the 41-view set, byte-identical output. The
  bit-identity is expected rather than remarkable: AliceVision samples its mip chain only at
  integer levels (`level = log2(scale / minDownscale)`), where trilinear filtering reduces to
  bilinear on one level. Linear levels are what lets the bridge account for camera images.
* **GPU atomics into mapped host memory are silently wrong on Linux** unless the memory is
  allocated non-coherent: on an RX 6750 XT, `atomicMin` into default (fine-grained) host memory
  fails on every element while `atomicAdd` works, and both are right on
  `hipHostMallocNonCoherent` memory (`hip/tests/host_atomics.hip`; Windows passes all cases).
  Anything that spills a buffer kernels do atomics on, LLM runtimes included, needs to know:
  standalone write-up in [docs/notes/gpu-host-memory-on-rocm.md](notes/gpu-host-memory-on-rocm.md).
* **Fine-grained host memory is the wrong tier for texture-sampled data**: with the default
  mapping, 186 MB of camera images behind PCIe cost 22x while 6 GB of streamed volumes cost
  4.7x; allocated coarse-grained, the device caches them and the images cost nothing.
* **ROCm for Windows installs as pip wheels**, no admin installer. CMake refuses to mix
  `cl.exe` with clang for HIP: use `clang-cl` for both. `-fgpu-rdc` is broken on Windows, so
  the device code is compiled as one unity translation unit.
* **A relocatable bundle needs things the dependency walkers never see**: HIP loads the
  code-object manager (`libamd_comgr` / `amd_comgr0702.dll`) at runtime on both OSes, and
  without it the GPU simply "does not exist". On Linux a WSL build box also ships the
  `/dev/dxg` flavour of `libhsa-runtime64`, which must be swapped for the KFD one. With those
  in place RDNA1 works natively on ROCm 7.2.

## Reproducing a row

Reproduce a row: unpack a cache under `data/ref/<dataset>/`, then `scripts\run-depthmap.cmd <dataset>`
(Windows, set `CHESHIRE_INSTALL` to the unzipped folder) or `scripts/linux/run-depthmap.sh` (Linux).
Both run the exact Meshroom 2023.3 DepthMap command line and finish with `scripts/compare_depthmaps.py`,
which prints the per-view table and writes the side-by-side panels. Photos are
[alicevision/dataset_monstree](https://github.com/alicevision/dataset_monstree).
