# The packages

Moved here from the README on 2026-11-30, as it stood at v0.4.7. For installing and using them, [USING.md](../USING.md) is the guide.

Binaries are on the [v0.4.7 release](https://github.com/dspl1236/Cheshire/releases/tag/v0.4.7);
the data sets and references are on
[v0.1.0](https://github.com/dspl1236/Cheshire/releases/tag/v0.1.0) and unchanged, the depth
maps being bit-identical between the two:

| asset | size | contents |
|---|---|---|
| `cheshire-alicevision-windows-x64.zip` (v0.4.7) | 192 MB | **one Windows package for every AMD card.** Eleven GPU payloads across both HIP runtimes - gfx1010/1012 (RX 5500-5700), gfx1030/1031/1032/1034 (RX 6000), gfx1033/1035/1036 (RDNA2 APUs), and `gfx11-generic` + `gfx12-generic` for RDNA3/RDNA4 and future chips in those families (GPU SIFT included: from v0.4.4 PopSIFT runs from the generic code objects too, [docs/16](16-bundling.md)). `cheshire-detect.exe` asks the card which it needs, so there is nothing to choose; `cheshire-run.cmd` runs a node straight from it, `meshroom-pair.cmd` + launcher pair it into Meshroom |
| `cheshire-alicevision-cuda-windows-x64-cuda12.9.zip` (v0.4.7) | 109 MB | **the same stages for NVIDIA, Windows.** GPU SIFT, matcher, depth map filter, meshing votes and texturing, plus the memory bridge; `cudart` is bundled, so no CUDA toolkit is needed - only the driver. Paired, it runs on the NVIDIA card by itself (from v0.3.8; with v0.3.0 to v0.3.7 set `CHESHIRE_BACKEND=cheshire`) |
| `cheshire-alicevision-hip-linux-x64-rocm7.2.tar.gz` (v0.4.7) | 120 MB | relocatable Linux bundle with the GPU matcher, depth map filter, meshing votes, texturing and the packed-slot mipmap sampler, code objects for RDNA1 by name (gfx1010/1011/1012), one generic code object each for RDNA2, RDNA3 and RDNA4 (`gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`: the APUs and chips not out yet included) and Vega (gfx900/906, untested); GPU SIFT for the same RDNA targets (and gfx1013), not Vega, which takes CPU SIFT (v0.4.4 checks the loaded PopSIFT for the card's code first); needs only `amdgpu` + `/dev/kfd` and glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Mint 21 and later, from v0.4.5; earlier releases needed 24.04); validated on the RX 6750 XT, from v0.4.6 also on a board without PCIe atomics (and the RX 5500 XT in earlier releases) |
| `cheshire-alicevision-cuda-linux-x64-cuda12.9.tar.gz` (v0.4.7) | 48 MB | **the same stages for NVIDIA, Linux.** `libcudart` bundled and no `libcuda` (the driver's, not ours); glibc 2.35 or newer, as the AMD bundle; the 41-view depth and similarity maps from a clean extraction of the tarball (82 files) were byte-identical to the Meshroom CUDA 11.3 reference in v0.3.3 (GTX 1080 Ti) and v0.3.4 (GTX 1050 Ti) |
| `monstree-mini6-meshroom-cache.tar.gz` (v0.1.0) | 383 MB | 6-view Meshroom 2023.3 cache: CameraInit, SfM, PrepareDenseScene and the CUDA DepthMap reference |
| `monstree-full-cuda-reference.tar.gz` (v0.1.0) | 680 MB | 41-view SfM + CUDA DepthMap reference (GTX 1080 Ti) |
| `cheshire-hip-depthmap-outputs.tar.gz` (v0.1.0) | 966 MB | the HIP depth maps behind [the results table](results.md) (RX 9070 6 + 41 views, RX 5500 XT, RX 6750 XT) |

**There is nothing to pick any more.** Until v0.2.17 there were six Windows downloads and choosing
the wrong one did not fail: a package built for one chip enumerates another, runs every kernel and
returns wrong data with no error at all. The bundle carries every payload and
`cheshire-detect.exe` asks the card which one it needs - the arch name the runtime reports, never a
table of PCI IDs, because a table needs an entry for hardware that does not exist yet. Run
`cheshire-run.cmd --which` to see what it chose ([docs/16](16-bundling.md)).

**Four of the eleven targets have been run on a real card** - gfx1012, gfx1031 and
`gfx12-generic` here, and gfx1010 by a user (an RX 5700 XT,
[#7](https://github.com/dspl1236/Cheshire/issues/7)). Three more are the same architecture as a tested
sibling (gfx1030, gfx1032, gfx1034) and four are hardware nobody here owns (the three APUs and
`gfx11-generic`). The APUs are the row to watch: they are unified-memory parts, and the memory bridge
was designed and measured against a discrete card behind PCIe. If you run one, please say how it
went. The seven are listed in
`gpu/<family>/UNTESTED`, and both `cheshire-run.cmd` and the Meshroom launcher announce it on every
run that selects one. The zips from v0.3.2 to v0.3.7 shipped without the list, and until v0.3.8 the
Meshroom launcher never read it.

The package carries every DLL it needs, the MSVC and OpenMP runtimes included (until 2026-09-15 it
did not, and a machine without Visual Studio died with exit code 0xC0000135 and no message). The
RDNA1/RDNA2 half is built `/arch:AVX` and runs on anything from Sandy Bridge and Bulldozer onwards;
the RDNA3/RDNA4 half is AVX2, so a pre-2013 CPU with a new card dies with 0xC000001D (illegal
instruction). The RDNA3/RDNA4 half also needs **Adrenalin 26.2.2 or newer**, since it carries the
HIP 7.2 runtime and a 2025 driver answers `hipErrorNoDevice`, shown by the tools as "No
CUDA-Enabled GPU" even though the card is fine. The RDNA1/RDNA2 half uses the runtime the driver
ships and has no such floor - and the probe tries them in that order, so a card the HIP 7 runtime
refuses simply falls through to the one that works.

## Pairing into Meshroom

Meshroom runs its DepthMap node as `aliceVision_depthMapEstimation` from its own `aliceVision\bin`.
`meshroom-pair.cmd` (in every Windows zip from v0.3.1 - the v0.3.0 CUDA zip shipped without it, take
it from this repository - and in
[`cheshire-meshroom-pair-windows.zip`](https://github.com/dspl1236/Cheshire/releases/tag/v0.2.4) for
the older zips) replaces that one binary with a launcher and keeps the CUDA one beside it as
`.cuda.exe`:

```
meshroom-pair.cmd C:\Meshroom-2023.3.0 C:\cheshire-alicevision-windows-x64
meshroom-pair.cmd C:\Meshroom-2023.3.0 --unpair
```

**Meshroom 2025.1** pairs the same way, from v0.3.6, on Windows and Linux (the 0.3.6 to 0.3.8
gates ran through it on every card and package). What to know:
- **The DepthMap override:** 2025.1 keeps its node descriptions as source in
  `aliceVision\share\meshroom\aliceVision`. Pairing installs the 48-view DepthMap override there,
  keeping Meshroom's own file as `DepthMap.py.meshroom`. `--unpair` puts it back.
- **`meshroom_batch --cache` is ignored** in 2025.1: the graph computes in the temp folder's
  `MeshroomCache` whatever you pass. Use `--save <folder>\project.mg`, and the cache is
  `<folder>\MeshroomCache`.
- **On Windows `meshroom_batch.exe` re-launches itself and exits at once** while its copy computes.
  A script that waits for it should set `ALICEVISION_LIBPATH` to the Meshroom folder's
  `aliceVision\bin;aliceVision\lib;lib;<folder>` first. See docs/04, "0.3.6: Meshroom 2025.1".
- **2025.1 raised two RANSAC limits to 50000**, `FeatureMatching:maxIteration` (was 2048) and
  `StructureFromMotion:localizerEstimatorMaxIterations` (was 4096). On the engine bay and the
  884-photo False Door that cost minutes of CPU matching for no more views placed. The paired nodes
  keep those defaults; from v0.3.9 pairing adds the **Photogrammetry Fast Ransac** and
  **Photogrammetry Draft Fast Ransac** templates (*File > New Pipeline*), Meshroom's own with the
  2023.3 values set in the graph, and from v0.4.0 **Photogrammetry Experimental Fast Ransac**. On the
  RX 9070 box they took the 41-view graph from 378 s to 307 s, and FeatureMatching from 374 s to 117 s
  on the engine bay and from 30 minutes to 7.4 on the False Door, with the same views placed (docs/04,
  0.3.9). `--unpair` removes them.
- **The new SfM pipeline** (from v0.4.0). 2025.1's **Photogrammetry Experimental** runs upstream's next
  pipeline: TracksBuilding, RelativePoseEstimating, SfMBootStrapping and SfMExpanding where
  StructureFromMotion was, IntrinsicsTransforming and ExportImages where PrepareDenseScene was. Pairing
  covers those eight nodes too, seventeen in all; Meshroom 2023.3, which has no such template, pairs nine
  as before. On 41 photos the Experimental graph's nodes took 357 s, against 743 s with those eight on
  Meshroom's own binaries (docs/04).

**Meshroom 2026.1** pairs the same way after v0.4.7, once Cheshire moved to AliceVision 3.4.0 (the version
2026.1 ships; docs/06, "AliceVision 3.4.0"). What is different:
- **Its Photogrammetry is the new SfM pipeline** (2025.1's Experimental), and the old graph is **Photogrammetry
  Legacy**. All seventeen nodes pair. The Fast Ransac templates are **Photogrammetry Fast Ransac**, **Photogrammetry
  Draft Fast Ransac** and **Photogrammetry Legacy Fast Ransac**, written as `.mgt` like 2026.1's own.
- **The SfM between nodes is a `.usda` file**, so the packages carry USD: on Linux the libraries and `lib/usd`, on
  Windows `bin/usd` with its `plugInfo.json` files (docs/06, "USD").
- **On Linux its AliceVision libraries are in `aliceVision/lib64`**, which the pairing's compatibility check reads.
- **Photogrammetry Legacy skips PrepareDenseScene** in the first 2026.1.0 pre-release (2026-12-14, `5934348`), stock or
  paired (alicevision/Meshroom#3336). The fix is in AliceVision 3.4.0's node description, and Meshroom re-published
  2026.1.0 with it on 2026-12-18 (`1aabbbb`): download that one.

The launcher decides per run. When the package matches the card - a CUDA package and an NVIDIA card
that answers `nvidia-smi`, or an AMD package and no such card - it runs the build from the package,
with the package's DLLs and `share/` in front so nothing of Meshroom's older AliceVision leaks in;
otherwise it runs Meshroom's own binary. `CHESHIRE_BACKEND=auto|cheshire|meshroom` forces one, and
`CHESHIRE_DEPTHMAP=cuda|hip` is the older spelling of the same switch, still honoured. The choice is
printed as the first line of the node's log. The nodes Cheshire does not carry - CameraInit,
MeshFiltering, Publish - keep running from Meshroom.

Until v0.3.7 `auto` meant Meshroom's own binary whenever an NVIDIA card answered, so a Cheshire
**CUDA** package from those releases never ran unless `CHESHIRE_BACKEND=cheshire` was set.

Given a bundle it also picks the payload for the card and prints that too
(`bundle payload hip6.2/gfx1031`), composing the layered `PATH` per run. A flat single-chip package
from an older release still works exactly as before - the shape is detected, not configured.

> **v0.2.17 and v0.2.18:** the copy of `meshroom-pair.cmd` inside those zips cannot pair the bundle.
> It looks for `<package>\bin\aliceVision_depthMapEstimation.exe`, which only a flat package has,
> and stops with "no HIP aliceVision_depthMapEstimation.exe". The launcher beside it has always
> understood both shapes; only the pairing script had not. v0.3.0 carries the fix; on an older zip,
> drop [`scripts/windows/meshroom-pair.cmd`](../scripts/windows/meshroom-pair.cmd) from this repository
> in beside the launcher.

From v0.2.13 the pairing also covers **FeatureExtraction**, so GPU SIFT reaches the graph: leave
**forceCpuExtraction** unticked ([docs/14](14-gpu-sift.md)). With an older package, or one
for a card the HIP runtime cannot see, the node falls back to CPU SIFT without saying so — a
paired node that still logs `[cpu]` means the runtime cannot see the card, not that pairing
failed. If you are on a pre-v0.2.13 package, keep the option ticked. The same pairing on Linux is
`scripts/linux/meshroom-pair.sh`.

## The ten-minute hardware check

Both AMD packages carry RDNA3 code objects (Windows: `gfx11-generic`, which covers gfx1100-1103 and
gfx1150-1153; Linux: gfx1100/1101/1102 and the APUs gfx1103/1150/1151/1152/1153). The Linux bundle has
run on an RX 7900 XTX, and on a HawkPoint iGPU (gfx1103) on its own, both by a user
([#8](https://github.com/dspl1236/Cheshire/issues/8)); the Windows payload has not, and there is no
such chip here. Ten minutes on an RX 7600/7700/7800/7900,
or a Ryzen 7040/8040/AI 300 laptop, closes the gap (Windows: if it
exits without a message, the exit code says why: 0xC0000135 means a DLL is missing, 0xC000001D
means the CPU lacks AVX2; "No CUDA-Enabled GPU" with the card present means the Adrenalin
driver predates 26.2.2):

1. Clone this repository, and download the Windows zip (or the Linux AMD bundle) and
   `monstree-mini6-meshroom-cache.tar.gz` from the release pages above.
2. Unpack the cache under `data/ref/monstree-mini6/`, unzip the package anywhere, then
   `set CHESHIRE_INSTALL=<unzipped folder>` and `scripts\run-depthmap.cmd monstree-mini6`
   (Linux: `scripts/linux/run-depthmap.sh <bundle> <cache> <out> <cache>/DepthMap/<id>`). The
   comparison at the end needs Python 3 with `numpy` and `OpenEXR` (`pip install numpy OpenEXR`).
3. It prints the card name, `Task done in (s)`, and a per-view table against the CUDA
   reference; `compare_stats.md` lands next to the depth maps. Open an issue with those two
   things and the card model. A `[cheshire] bridge summary` line appears with
   `CHESHIRE_BRIDGE_LOG=1` if anything spilled.

Expected: mask agreement 1.000, median relative depth error 0.0000, 97-99 % of pixels within
1 % on every view, and a time somewhere between the RX 6750 XT and the RX 9070 rows. The Linux
package runs about a point lower than Windows on the same card (different compiler and runtime): the
RX 6750 XT's median view 97.5 % against 98.7 %, and an R9700's lowest view 96.2 % (issue #9).
