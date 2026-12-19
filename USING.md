# Using Cheshire

Meshroom photogrammetry on an AMD Radeon card. This is the practical guide; the reasoning behind
any of it is in [`docs/`](docs/).

**On an NVIDIA card** there is a CUDA package from v0.3.0 -
`cheshire-alicevision-cuda-windows-x64-cuda12.9.zip` or
`cheshire-alicevision-cuda-linux-x64-cuda12.9.tar.gz`. It is worth having because Meshroom puts
only DepthMap on the GPU; the matcher, depth map filter, meshing votes, texturing and SIFT are on
the CPU upstream for everyone. Follow this guide with one change: there is only one package, with
no payload to select. From v0.3.8 the launcher knows a paired CUDA package and runs it on the NVIDIA
card; v0.3.0 to v0.3.7 need `CHESHIRE_BACKEND=cheshire` set, or the launcher sees the NVIDIA card and
hands every node back to Meshroom.

## 1. Will it work on my card?

| card | supported |
|---|---|
| RX 9070 / 9070 XT (RDNA4) | yes |
| RX 7000 series, RDNA3/3.5 APUs | yes - an RX 7900 XTX, and a HawkPoint iGPU (gfx1103) on its own, run by a user on Linux ([#8](https://github.com/dspl1236/Cheshire/issues/8)); the Windows payload and the other APUs not run |
| RX 6000 series | yes - gfx1031 (6700/6750) run on hardware here |
| RX 6500 XT / 6400, RDNA2 APUs | yes, not run on hardware here |
| RX 5500 / 5500 XT | yes, run on hardware here |
| RX 5600 / 5700 | yes - an RX 5700 XT (gfx1010) run by a user on Windows ([#7](https://github.com/dspl1236/Cheshire/issues/7)) |
| Vega, Polaris (RX 500), older | Linux bundle only, Vega untested; Polaris not supported by ROCm |

"Not run on hardware here" means it compiled and is selected correctly, but nobody has put that
chip through a reconstruction. Those targets are listed in `gpu/<family>/UNTESTED` inside the
package and say so on every run. If you use one, a note about how it went is genuinely useful.

**You do not choose a package.** One Windows download carries every target and works out which one
your card needs.

**A machine with more than one GPU.** DepthMap runs on every GPU the runtime lists, one share of the
views each (Meshroom's GPU count `0` means all of them). From 0.4.7 it leaves out an integrated GPU,
an APU's, when there is a graphics card beside it, and its log names each device:

```
cheshire: DepthMap uses GPU device 0 (AMD Radeon RX 7900 XTX, gfx1100)
cheshire: DepthMap leaves out GPU device 1 (AMD Radeon Graphics, gfx1103, integrated): an integrated GPU beside a discrete one; CHESHIRE_DEPTHMAP_IGPU=1 uses it too
```

`CHESHIRE_DEPTHMAP_IGPU=1` gives the integrated GPU work again. No APU has been through a
reconstruction here. On the one machine that tried both together, an RX 7900 XTX beside a HawkPoint
iGPU, the iGPU hung; the same iGPU on its own ran a full reconstruction
([#8](https://github.com/dspl1236/Cheshire/issues/8)). A machine whose only GPU is an APU's uses it. The other GPU stages run on the first device the runtime lists. To keep every stage on one
card, set `HIP_VISIBLE_DEVICES` to its index (the number in those log lines) before starting Meshroom.

## 2. Install

Download `cheshire-alicevision-windows-x64.zip` from the
[latest release](https://github.com/dspl1236/Cheshire/releases/latest) and unzip it anywhere -
`C:\cheshire-alicevision-windows-x64` is used below. Inside you will find:

```
cheshire-alicevision-windows-x64\
    cheshire-run.cmd              run a node, or ask which payload your card gets
    cheshire-detect.exe           the card probe, on its own
    meshroom-pair.cmd             pair it with Meshroom
    meshroom-pair-check.ps1       used by the pairing: can this package stand in for your Meshroom's nodes?
    meshroom-templates.ps1        used by the pairing: the Fast Ransac templates on Meshroom 2025.1 and 2026.1 (below)
    meshroom-pair-launcher.exe    installed by the pairing; not run directly
    common\  fam\  gpu\           the payloads - nothing to do in here
```

**Open a terminal in that folder.** In Explorer, shift-right-click an empty part of the window and
choose *Open in Terminal* (or *Open PowerShell window here*); or open Command Prompt and `cd` to it:

```
cd C:\cheshire-alicevision-windows-x64
```

Do not double-click the `.cmd` files - they print their answer and close before you can read it.

Check it sees your card:

```
cheshire-run.cmd --which
```

You should get something like `hip6.2 gfx1031` or `rocm7.2 gfx12-generic`. If not, see §4.

> In **PowerShell**, a script in the current folder needs the `.\` prefix:
> `.\cheshire-run.cmd --which`. Command Prompt does not care. Either way, calling it by its full
> path works from anywhere: `C:\cheshire-alicevision-windows-x64\cheshire-run.cmd --which`.

Then pair it with an existing Meshroom 2023.3 install - still from that folder, with your Meshroom
path and the package path:

```
meshroom-pair.cmd C:\Meshroom-2023.3.0 C:\cheshire-alicevision-windows-x64
```

That swaps the node binaries Cheshire accelerates and keeps Meshroom's originals beside them, so
`meshroom-pair.cmd C:\Meshroom-2023.3.0 --unpair` puts everything back. Meshroom itself is
unchanged; run it as you always do.

Before it swaps a node, the pairing checks that the package's binary takes every option Meshroom's
own binary takes (from both `--help` texts; no GPU needed), and, from v0.4.0, that it requires no option
Meshroom's binary does not know. A Meshroom whose nodes pass options this package does not know gets a line
like `aliceVision_meshing: Meshroom's binary takes options this package's does not: --newOption`, and that
node stays Meshroom's own instead of failing halfway through a job.

**Meshroom 2025.1: the new SfM pipeline (from v0.4.0).** 2025.1's **Photogrammetry Experimental**
template runs upstream's next structure-from-motion pipeline: TracksBuilding, RelativePoseEstimating,
SfMBootStrapping and SfMExpanding instead of StructureFromMotion, IntrinsicsTransforming and ExportImages
instead of PrepareDenseScene; upstream's development version already makes it the default. Pairing covers
those eight nodes too, seventeen in all, so the template runs on Cheshire: on the RX 9070 box a 41-photo
job's nodes took 357 s instead of 743 s with those eight on Meshroom's own binaries. *Photogrammetry* itself is still the legacy pipeline, and paired as before. Meshroom
2023.3 has no such template, and its pairing is unchanged.

**Meshroom 2025.1: the Fast Ransac templates (from v0.3.9).** 2025.1 raised two RANSAC limits to
50,000: FeatureMatching's *Max Iterations* (2048 in 2023.3) and StructureFromMotion's *Localizer Max
Ransac Iterations* (4096; SfMExpanding's in the new pipeline). The paired nodes keep those defaults, so
Meshroom's own templates give what a stock Meshroom gives. Pairing adds templates beside them, in
*File > New Pipeline* and on the home page: **Photogrammetry Fast Ransac**, **Photogrammetry Draft
Fast Ransac** and, from v0.4.0, **Photogrammetry Experimental Fast Ransac**, Meshroom's own with
2023.3's two values set in the graph, where they show and can be changed like any other. On the RX
9070 box the first took a 41-photo job from 378 s to 307 s, and FeatureMatching from 374 s to 117 s
on 107 photos and from 30 minutes to 7.4 on 884, with the same views placed. `--unpair` removes them.
On Meshroom 2023.3 there is nothing to add: its defaults are those counts.

**Meshroom 2026.1 (after v0.4.7).** 2026.1 makes the new SfM pipeline the default: its **Photogrammetry**
template is 2025.1's Photogrammetry Experimental, and the old StructureFromMotion graph is **Photogrammetry
Legacy**. Cheshire is built on AliceVision 3.4.0, the version 2026.1 ships, so all seventeen nodes pair as on
2025.1. The Fast Ransac templates follow the new names: **Photogrammetry Fast Ransac** (the new pipeline),
**Photogrammetry Draft Fast Ransac** and **Photogrammetry Legacy Fast Ransac**. 2026.1 saves its templates as
`.mgt` files, and the copies keep that. Photogrammetry Legacy in the first 2026.1.0 pre-release (2026-12-14) never
runs PrepareDenseScene, with or without Cheshire (alicevision/Meshroom#3336). Meshroom re-published 2026.1.0 on
2026-12-18 with AliceVision 3.4.0, which fixes it: if your download's name has `2026.12.14-5934348` in it, download
2026.1.0 again (the new one has `2026.12.18-1aabbbb`).

**Driver:** an RX 7000/9000 card needs **Adrenalin 26.2.2 or newer**, because that half of the
package carries the HIP 7.2 runtime and older drivers refuse it. RX 5000/6000 cards use the runtime
your driver already ships and have no such floor.

### Linux

Take `cheshire-alicevision-hip-linux-x64-rocm7.2.tar.gz`, unpack it, and point
`ALICEVISION_ROOT` at it with its `bin` on `PATH`. It needs only the `amdgpu` kernel driver and
`/dev/kfd` - no ROCm install. Your user must be in the `render` group:

```bash
sudo usermod -aG render $USER     # log out and back in
ls -l /dev/kfd                    # should exist
```

`scripts/linux/meshroom-pair.sh` does the same pairing as the Windows script, with the same
compatibility check and, on Meshroom 2025.1 and 2026.1, the same Fast Ransac templates (it needs `python3` for
those). `meshroom-pair.sh <Meshroom dir> <bundle dir> --check` only reports which nodes would pair,
and changes nothing.

## 3. Check it is actually using the GPU

Open a node's log in Meshroom. You are looking for lines starting `[cheshire]` or `cheshire:`:

```
[cheshire] aliceVision_meshing: bundle payload rocm7.2/gfx12-generic
[cheshire] matcher: GPU brute-force L2 2-NN on AMD Radeon RX 9070 (exact)
cheshire: 18907488 rays, 11676791 cells to the GPU (votes + weakly supported surfaces)
```

No `[cheshire]` lines at all means the pairing did not take, and Meshroom is running its own
binaries. Re-run `meshroom-pair.cmd`.

A line saying `Meshroom's own binary` means the launcher chose Meshroom's own build on purpose: the
package you paired is an AMD one and an NVIDIA card answered `nvidia-smi`. `CHESHIRE_BACKEND=cheshire`
forces the Cheshire package instead. A paired **Cheshire CUDA** package runs on an NVIDIA card by
itself from v0.3.8; with v0.3.0 to v0.3.7 it needs `CHESHIRE_BACKEND=cheshire`, or the automatic
choice hands every node back to Meshroom and the package never runs.

From v0.4.5 the same line can also read `this CPU cannot run the package's payload`: the AMD package's
payload for your card needs a newer CPU (RDNA3/4 cards: AVX2 and FMA, so Intel Haswell or AMD Excavator/Zen
and newer), and the node runs Meshroom's own binary instead of crashing. The `[detect]` line before it names
the missing feature.

## 4. When it goes wrong

| symptom | cause | fix |
|---|---|---|
| `no AMD GPU with a matching payload` | no Radeon, or no payload for this chip | run `cheshire-detect.exe -v .` - it names what each runtime answered |
| "No CUDA-Enabled GPU" / `hipErrorNoDevice` | driver too old for the HIP 7.2 runtime | update to Adrenalin 26.2.2+ (RX 7000/9000 only) |
| exits `0xC0000135`, no message | missing MSVC runtime on a machine without Visual Studio | current packages bundle it; if you are on an old one, take the latest release |
| exits `0xC000001D` (illegal instruction) | AVX2 build on a pre-2013 CPU | RX 5000/6000 half is `/arch:AVX` and works; an RX 7000/9000 card on such a CPU is not supported |
| exits `0xC0000005` when detecting | a HIP runtime crashing on load | expected and handled - each runtime is probed in its own process, so this is reported, not fatal |
| `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (Linux) | `HSA_OVERRIDE_GFX_VERSION` is forcing your card to run another chip's code | unset it. Older setup scripts set it because the bundle only had gfx1030; it now carries native code for every RDNA1-RDNA4 chip and the override does harm |
| DepthMap ends in `GPU Hang` or the screen resets, on a machine with an APU and a graphics card | up to 0.4.6, DepthMap also gave the APU's integrated GPU its share of the views ([#8](https://github.com/dspl1236/Cheshire/issues/8)) | set `HIP_VISIBLE_DEVICES` to the card's index before starting Meshroom; from 0.4.7 DepthMap leaves the integrated GPU out by itself (§1) |
| runs out of VRAM | the memory bridge did not spill enough | `CHESHIRE_BRIDGE_VRAM_FRACTION=0.7`, or see §5 |
| results look wrong | narrow it down with the stage toggles in §5 | each falls back to the CPU path |

## 5. Knobs worth knowing

Three kinds, and the difference is the whole point. **Switches** are on by default - every GPU
path runs unless you set it to `0`. **Options** are off by default and take `1`. **Tuning values**
are numbers with a default you can see here. An earlier version of this section said everything
was off by default, which was true of the options and the opposite of the truth for the switches.

**How a value is read (since 0.3.5, the same for every `CHESHIRE_*` variable).** For a switch or
an option, `0`, `false`, `off`, `no` (any case) or an empty value means off, and anything else
means on - so `CHESHIRE_MAXFLOW_CHECK=0` really turns the check off. Up to 0.3.4 many options
only tested whether the variable existed, so `=0` turned them *on*, and a few took only a value
starting with `1`. A tuning value that is empty or not a number falls back to its default; to
remove the VRAM cap, write `CHESHIRE_BRIDGE_VRAM_MB=0`, not an empty value. The rules live in one
header, `hip/compat/include/cheshire/env.h`.

**If something looks wrong,** turn stages back to the CPU one at a time to find which. All of
these are *on* unless set to `0`:

| switch (default: on) | `=0` gives you |
|---|---|
| `CHESHIRE_GPU_MATCHER=0` | feature matching on the CPU |
| `CHESHIRE_GPU_FILTER=0` | depth map filtering on the CPU |
| `CHESHIRE_GPU_VOTE=0` | meshing votes on the CPU |
| `CHESHIRE_GPU_MAXFLOW=0` | graph cut on the CPU |
| `CHESHIRE_GPU_BLUR=0` | the similarity-map blur through OpenImageIO |
| `CHESHIRE_GPU_TEX=0` | texturing on the CPU |
| `CHESHIRE_BACKEND=auto\|cheshire\|meshroom` | force the launcher's choice (`CHESHIRE_DEPTHMAP=cuda\|hip` is the older spelling and still works) |
| `CHESHIRE_CPU_TEST=avx\|v2\|v1` | (0.4.5, Windows AMD) pretend the CPU stops at that level, to see what an older machine gets: the rocm7.2 payloads (RDNA3/4) need x86-64-v3 (AVX2, FMA; Haswell, Excavator/Zen and newer), the hip6.2 ones AVX. Below that, `cheshire-detect.exe` exits 3 naming the missing feature, and under `auto` the launcher runs Meshroom's own binary for the node instead of crashing |
| `CHESHIRE_GPU_VIS=0` | the visibility passes' nearest-neighbour search through upstream's nanoflann on the CPU ([docs/13](docs/13-gpu-visibilities.md)) |
| `CHESHIRE_GPU_VIS_BUCKETS=0` | the visibility votes through the ordered loop (one vertex range per thread) instead of vertex buckets spread over all threads; same result, slower at scale |
| `CHESHIRE_SFM_PENDING_BA=0` | upstream's incremental SfM loop exit: a resection pass that ends because no candidate view reaches the score threshold leaves the views resected since the last bundle adjustment without one, and without a node in the local-BA graph; a later edge to one of them is the `[fatal] invalid map<K, T> key` of Meshroom #2344 (three of three runs on an 884-photo set, v0.3.3 finishes the pass with that bundle adjustment and the graph never throws) |
| `CHESHIRE_BA_JACOBIANS=stride` / `=autodiff` | bundle adjustment's Jacobians through upstream's autodiff functor in one 32-wide pass (bit-identical to upstream, 1.9x on that phase) or upstream's own 4-wide passes; the default since 2026-09-23 is `analytic` (below) |
| `CHESHIRE_SFM_TASK_SEED=0` | incremental SfM draws its RANSAC samples from upstream's one generator shared across threads again, so the result follows thread scheduling; the default gives every view's resection and every track's triangulation its own generator from (seed, view or track, pass), which is what makes `CHESHIRE_SFM_DETERMINISTIC=1` possible (docs/04, 0.3.4). From 0.4.0 the same in SfMExpanding's triangulation (the new pipeline), which with it repeats itself byte for byte at any thread count. On AliceVision 3.4.0 upstream seeds every track's triangulation itself (in both engines), so the switch now covers only the legacy engine's resection |
| `CHESHIRE_DEPTHMAP_ORDER=0` | DepthMap: process the cameras in index order; the default orders them as a nearest-neighbour tour over their centres so a chunk's views share their neighbours and the once-per-batch loader has something to reuse (docs/04, 0.3.4 "the depth-map node was decoding") |
| `CHESHIRE_DEPTHMAP_BLOCK=12` | Meshroom 2023.3 only, read by the paired DepthMap node override: views per chunk (default 48; 0 or 12 for Meshroom's own). Each chunk is a process with a cold cache and its own SfM load (docs/04, 0.3.4 item 7) |
| `CHESHIRE_PDS_EXR_COMPRESSION=zips` | PrepareDenseScene's EXR compression as `method[:level]`; the default is now `zip:1` (16 scanlines per block at zlib level 1: same pixels, 1.4 % larger than level 4, 30 % less write CPU, and cheaper to read in every later node) where upstream writes `zips` at level 4; `none`, `rle`, `piz` and the lossy `dwaa`/`dwab`/`b44`/`pxr24` are accepted for experiments |
| `CHESHIRE_READ_DIRECT=0` | read 8-bit RGB JPEG and PNG files as float RGB/RGBA through OpenImageIO's whole-image passes (float read, colour conversion, alpha channel, copy); the default fills the same per-row scratch lines from the 8-bit pixels and applies the same colour processor, byte-identical and about 3x faster, which takes PrepareDenseScene's read from 139 to 67 thread-seconds on the engine bay (docs/04 6n). From 0.3.8 it also covers an 8-bit RGB file read as 8-bit RGB where no colour is converted (the SfM's colours, one read per view): the decoder's bytes without the round trip through float, used only when OpenImageIO's uint8 to float to uint8 gives every value back, which it checks once (docs/04, 0.3.8) |
| `CHESHIRE_READ_DIRECT_CHECK=1` | with the direct read: read every such image both ways, keep upstream's result and print "direct 8-bit read check: N of N images identical" at exit |
| `CHESHIRE_FEAT_READ=0` | (0.3.8) read `.feat` files through upstream's `istream_iterator` again; the default reads each file in one go and parses it with `std::from_chars`, the same floats to the bit (compared over the False Door's 20 million features under MSVC and GCC). On Windows the stream serialises on its locale, so it is the bigger gain there: 42.5 s to 0.8 s for the False Door's features on 12 threads (docs/04, 0.3.8) |
| `CHESHIRE_ACR_BOUND=0` | (0.3.8) AC-RANSAC bounds the NFA a model could reach with AliceVision 3.4.0's own bound (`bestNFALowerBound`) instead of Cheshire's; both skip the sort and the NFA scan of a model that cannot beat the best so far, so the same matches to the byte. Cheshire's (a quarter-binade histogram of the unsorted residuals, scored at each bucket's ends) takes one pass of bit shifts per model; before 3.4.0, when upstream sorted every model, it took geometric filtering from 36.8 s to 18.8 s on 41 views at Meshroom 2025.1's 50,000 iterations ([docs/15](docs/15-acransac-cpu.md)). With `CHESHIRE_ACR_PAIRSORT=1` as well, AC-RANSAC is upstream's own. From 0.4.0 also NACRANSAC, the new SfM pipeline's variant, in RelativePoseEstimating and SfMExpanding's resection |
| `CHESHIRE_ACR_BOUND_CHECK=1` | with it: sort and scan every skipped model as well, and print "AC-RANSAC bound check: N of M models skipped the sort and the NFA scan, 0 of them below minNFA in bestNFA" after geometric filtering |
| `CHESHIRE_ACR_BATCH=0` | (0.4.0) SfMExpanding's resection runs NACRANSAC's iterations one after another; the default, when its caller runs on one thread (most rounds resect one view), draws the samples in order and fits and scores them in batches on every core, taking the results in order, so the answer is the loop's: SfMExpanding 55.6 s to 28.3 s on 41 views (docs/04, 9b) |
| `CHESHIRE_ACR_BATCH_CHECK=1` | with it: run the loop as well for every batched call, and print "NACRANSAC batch check: N of N calls returned the loop's model, inliers, error and NFA, and left the generator where the loop leaves it" |
| `CHESHIRE_TRACKS_PARSE_INTO=0` | (0.4.0) the new pipeline's tracks file through Boost.JSON's DOM, as upstream; the default parses it straight into structs with the same parser's numbers (a file the structs cannot hold takes the DOM's way): each load 1.44 s to 0.89 s on the engine bay (docs/04, 9h) |
| `CHESHIRE_TRACKS_PARSE_INTO_CHECK=1` | with it: parse the file the DOM's way as well, compare every field bit for bit, and print "tracks file check: 0 of N tracks (M observations) differ between parse_into and the DOM" |
| `CHESHIRE_EXPORT_THREADS=n` | (0.4.0) ExportImages, the new pipeline's PrepareDenseScene: images exported at once, one per thread (default: every core; upstream exports one at a time). The same files (docs/04, 9d) |
| `CHESHIRE_EXPORT_EXR_COMPRESSION=default` | ExportImages' EXR compression as `method[:level]`; the default is `zip:1`, as PrepareDenseScene's, the same pixels; `default` writes upstream's files |
| `CHESHIRE_EXPORT_MAP_CACHE_MB=0` | ExportImages builds the warp's map for every image, as upstream; the default builds each camera's once when two views or more share it, up to 2048 MB of maps. The same files (docs/04, 9g) |
| `CHESHIRE_EXPORT_DEVICE=1` / `=0` | (0.4.0) ExportImages' warp on the GPU (CheshireRemap) or the CPU; the default, as for PrepareDenseScene's undistortion, is the GPU on a host of four hardware threads or fewer. The same pixels to the bit (docs/04, 9i) |
| `CHESHIRE_EXPORT_DEVICE_REMAPPERS=N` | with it: at most N images on the GPU at once (default as `CHESHIRE_UNDISTORT_DEVICE_REMAPPERS`); an image beyond them takes the CPU |
| `CHESHIRE_EXPORT_DEVICE_CHECK=1` | with it: run the CPU warp as well, keep its pixels, and print "export warp device check: N of M images identical to remapInter" at exit |
| `CHESHIRE_EXPORT_PROFILE=1` | not a check: ExportImages' read, warp and write in thread-seconds |
| `CHESHIRE_MATCHER_KERNEL=u8` | (0.4.1) the GPU matcher's search kernel; the default is `wmma` on RDNA4, `dot4q` on RDNA2 and NVIDIA and `u8` elsewhere, and `u8`, `sliced`, `dot4q` or `wmma` (RDNA4 only) picks one. The same matches with every kernel ([docs/07](docs/07-gpu-matcher.md)) |
| `CHESHIRE_FM_OVERLAP=0` | (0.4.1) FeatureMatching's GPU search and geometric filter one after the other, as upstream; the default searches the next pairs while the CPU filters these. The same matches (docs/04, 10a) |
| `CHESHIRE_REGIONS_THREADS=3` / `CHESHIRE_DESC_READ=0` | (0.4.1) the features loaded on three threads, as upstream (default: every core) / each descriptor file read value by value, as upstream (default: in one read). The same regions (10b) |
| `CHESHIRE_TRACKS_SIDECAR=0` | (0.4.1) the new pipeline's nodes after TracksBuilding parse its JSON tracks file; the default reads the binary copy TracksBuilding writes beside it from the same tracks (`tracksFile.json.cheshire`). `CHESHIRE_TRACKS_SIDECAR_CHECK=1` reads both and compares (10c) |
| `CHESHIRE_SFM_FILTER_THREADS=1` | (0.4.1) SfM's residual statistics and outlier filters on one thread, as upstream; the default uses every core, with the same result. `CHESHIRE_SFM_FILTER_CHECK=1` compares (10d) |
| `CHESHIRE_DEPTHMAP_TCAMS_LISTS=0` / `CHESHIRE_DEPTHMAP_DEPTHLIST_LISTS=0` | (0.4.1) DepthMap's T cameras / its tiles' depth lists by walking every landmark, as upstream; the defaults walk each camera's own landmarks, listed once: the same cameras and depths. `CHESHIRE_DEPTHMAP_TCAMS_CHECK=1` and `CHESHIRE_DEPTHMAP_DEPTHLIST_CHECK=1` compare (10e, 10h) |
| `CHESHIRE_IMAGES_FOLDER_INDEX=0` | (0.4.1) each view's image found by listing the images folder again, as upstream; the default lists it once (10f) |
| `CHESHIRE_IMAGES_CACHE_CLOCK=1` | (0.4.1) the image cache evicts the slot with the oldest `clock()` stamp, as upstream, whose millisecond ties made texturing read many images twice; the default evicts by load order (10g) |
| `CHESHIRE_SFM_VIEW_TIEBREAK=0` | (0.4.1 to the AliceVision 3.4.0 rebase) SfMExpanding ranked its next views by score alone; AliceVision 3.4.0 breaks the ties by view id itself, as step 10i did, so the switch is gone |
| `CHESHIRE_DEPTHMAP_TILE_OVERLAP=0` | (0.4.1) the host waits for the device after every depth map tile, as upstream did on HIP (10j) |
| `CHESHIRE_DEPTHMAP_BATCH_OVERLAP=0` | (0.4.1) a depth map batch's maps written, and the next batch's images decoded, with the device idle, as upstream; the default does both while the device works (10k) |
| `CHESHIRE_IMAGES_METADATA_PARALLEL=0` / `CHESHIRE_DEPTHMAP_TILES_PARALLEL=0` | (0.4.1) the images' headers / the depth map tiles' T cameras one at a time, as upstream; the defaults use every core, with the same values (10k) |
| `CHESHIRE_DEPTHMAP_LEN3=0` | (0.4.2, AMD) DepthMap's colour distances by HIP's `norm3df`, as upstream, which takes an exponent through double precision; the default reads it from the float's bits, the same function otherwise. The same maps (11a) |
| `CHESHIRE_DEPTHMAP_RCP=0` | (0.4.2, AMD) the patch samples' projections divide, as upstream; the default corrects the hardware reciprocal with two FMAs, the division's result exactly. The same maps (11b) |
| `CHESHIRE_DEPTHMAP_ACOS=0` | (0.4.2, AMD) the colour optimisation's angles in double precision, as upstream; the default computes them in float-float and uses the double path only where a float is not certain. The same maps (11c) |
| `CHESHIRE_DEPTHMAP_UPLOAD_STREAM=0` | (0.4.3, AMD) DepthMap's image uploads as upstream: each cache slot's array freed and reallocated, a texture made and destroyed per mipmap level, and the whole device waited for. The default refills a slot in place on a stream of its own, with the same kernels. Also turns off the next one. The same maps (12a) |
| `CHESHIRE_DEPTHMAP_PREFETCH=0` | (0.4.3, AMD) a depth map batch's images uploaded at its load; the default uploads them during the previous batch's tiles, into cache slots neither batch uses. The same maps (12b) |
| `CHESHIRE_DEPTHMAP_LOAD_PIPELINE=0` | (0.4.3, AMD) a depth map batch's load uploads a group of images after the whole group is decoded; the default uploads each as soon as it is decoded. The same maps (12c) |
| `CHESHIRE_ACR_SVD_LANES=0` | (0.4.4) the geometric filter's 7-point fits one at a time through Eigen, as upstream; the default fits four at a time in AVX2 lanes with Eigen's arithmetic (checked at startup; a CPU without AVX2 and FMA takes upstream's path). The same matches (13a) |
| `CHESHIRE_GPU_MATCHER_RESIDENT=0` | (0.4.4) FeatureMatching uploads a view's descriptors for every search, as before; the default keeps each view's on the GPU for the node's run, within a memory budget. The same matches (14a) |
| `CHESHIRE_GPU_MATCHER_AHEAD=0` | (0.4.4) FeatureMatching searches one pair at a time; the default queues the next pair's search on the GPU while this pair's matches are filtered. The same matches (14b) |
| `CHESHIRE_POPSIFT_HOST_FILTER=0` | (0.4.4, AMD) GPU SIFT's grid filter through rocThrust, as upstream; under a generic code object on a card rocPRIM names (an RX 9070, say) that path divides by zero. The default runs the filter on the CPU, the same features (15b) |
| `CHESHIRE_ACR_RESIDUALS=0` | (0.3.8) compute the epipolar residuals (the F and E geometric filters, SfM's initial pair) one correspondence at a time through Eigen again; the default runs them in one vectorised loop with Eigen's arithmetic, the same bits, after a self-test that falls back to the per-point loop on any build where they would differ ([docs/15](docs/15-acransac-cpu.md)) |
| `CHESHIRE_ACR_RESIDUALS_CHECK=1` | with it: compute every residual both ways, keep Eigen's, and print "epipolar residual check: N of N residuals identical" after geometric filtering |
| `CHESHIRE_GPS_PAIRING_RADIUS=80` | (0.3.5, off unless set) ImageMatching: pair every two photos that carry GPS within this many metres, instead of the vocabulary tree's choice between them; photos without GPS keep the method's pairs. For surveys of repetitive ground, where the tree pairs photos hundreds of metres apart (docs/04, the 444-photo drone survey: 80 m found every real pair with 9 % of the exhaustive matching) |
| `CHESHIRE_GPS_PAIRING_UNION=1` | with it: keep the method's pairs between GPS photos as well |
| `CHESHIRE_GPU_JPEG=1` | (0.3.5, off by default) in the direct read, decode JPEG photos on the GPU with CheshireJPG, pixels identical to libjpeg-turbo; a file it does not take is read as before ([docs/04](docs/04-validation.md), 6r) |
| `CHESHIRE_GPU_JPEG_CHECK=1` | with it: decode each photo through OpenImageIO too, keep OpenImageIO's pixels on a difference, print "GPU JPEG check: N of N images identical to libjpeg-turbo" at exit |
| `CHESHIRE_GPU_VIS_BACKPROJECT=0` | Meshing's visibility passes: the host backprojects every depth-map pixel; the default stages the depth map and the device builds the queries with the host's arithmetic (bit-identical, checked under `CHESHIRE_GPU_VIS_CHECK=1`), which frees a four-thread host's largest per-camera cost (docs/04 6k) |
| `CHESHIRE_GPU_VIS_BP_FMA=0` / `=1` | with the device backprojection: the plain or the fused arithmetic forms instead of the ones this build's host compiler uses (a negative control for the check) |
| `CHESHIRE_GPU_VIS_VOTES=0` | Meshing's visibility votes on the host (bucketed over all threads). Since 0.3.5 the default is the device: the decisions, the contributions folded in pixel order, and the voted vertices returned as a bitmap, so the host only appends cameras to the lists; identical to the host votes (checked under `CHESHIRE_GPU_VIS_CHECK=1`, docs/04 6t and step 10) |
| `CHESHIRE_DENSE_SFM=0` | Meshing: build the dense point cloud's SfMData with upstream's single-threaded function; the default builds the same landmarks on every core (13.8 s to 3.3 s at 884 views, docs/04 6u) |
| `CHESHIRE_DENSE_SFM_CHECK=1` | with it: also build upstream's and print "dense point cloud check: identical to upstream on all N landmarks" |
| `CHESHIRE_EXR_DEFLATE=0` / `=1` | the direct EXR reader's ZIP/ZIPS chunks inflated by OpenEXR or by libdeflate; the default is libdeflate with OpenEXR before 3.2 (the Linux bundle's 3.1: about 5 % off an 884-view Meshing on house-pc) and OpenEXR's own after (docs/04 6v) |
| `CHESHIRE_EXR_DEFLATE_CHECK=1` | with libdeflate: also read every such file through OpenEXR's readPixels, keep OpenEXR's pixels on a difference, and print "EXR deflate check: N of M files identical" at exit |
| `CHESHIRE_EXR_DEFLATE_WRITE=0` / `=1` | (0.3.8) PrepareDenseScene's EXR files: their ZIP chunks deflated by OpenEXR or by libdeflate; the default is libdeflate with OpenEXR before 3.2 (the Linux bundles' 3.1, whose zlib compresses at less than half libdeflate's speed: PrepareDenseScene 28 % faster on house-pc's four-thread i3) and OpenEXR's own after, which is libdeflate already. The same pixels; on Windows the files came out byte for byte OpenEXR 3.4's (docs/04 8f) |
| `CHESHIRE_UNDISTORT_DEVICE=1` / `=0` | (0.3.8) PrepareDenseScene's undistortion on the GPU (CheshireRemap) or the CPU loop; the default is the GPU on a host of four hardware threads or fewer (house-pc's i3: the stage 15 % faster), the CPU otherwise (on a twelve-thread Ryzen the GPU's copies cost more than the loop). The same pixels to the bit (docs/04 8g) |
| `CHESHIRE_UNDISTORT_DEVICE_REMAPPERS=N` | with it: at most N images on the GPU at once (default: the hardware threads, up to 4, and no more than 60 % of the GPU memory free allows); an image beyond them takes the CPU loop |
| `CHESHIRE_UNDISTORT_DEVICE_CHECK=1` | with it: run the CPU loop as well, keep its pixels, and print "undistort device check: N of M images identical to the CPU loop" at exit |
| `CHESHIRE_EXR_DEFLATE_WRITE_CHECK=1` | with it: read every file back through OpenEXR, keep it only when its pixels are the ones written (OpenImageIO writes it otherwise), and print "EXR deflate write check: N of M files read back identical" at exit |
| `CHESHIRE_GPU_VIS_VOTES_FAIL_AT=c` | test knob: fail the device votes at camera c to exercise the recovery (the pass reruns with host votes) |
| `CHESHIRE_GPU_VIS_READERS=n` | the visibility passes read depth maps ahead on n threads (1-16, default 3); same result for any n. On a four-thread host with a fast disk 6 saved about 5 s per pass at 884 views; on a 3 Gbps disk it was slightly slower (docs/04, step 9) |
| `CHESHIRE_GPU_KNN_LAYOUT=1` | (off by default) the visibility knn kernel with the points in leaf order and the stack sized to the tree; same answers, about 1 % faster on the RX 9070 and about 50 % slower on the RX 6750 XT (docs/04 6s) |
| `CHESHIRE_MESHCLEAN_SETUP=0` | Meshing: mesh cleaning's setup with upstream's qsorts; the default builds the same lists and edge index by counting (docs/04 6l) |
| `CHESHIRE_MESHCLEAN_PRESCREEN=0` | Meshing: mesh cleaning runs upstream's pass over every point, one after another; the default screens the points in parallel, runs upstream's pass in index order only on the points that split or that an earlier split touched, and after the first pass considers only the points a split touched (the same mesh, docs/04 6i) |
| `CHESHIRE_MESHCLEAN_CHECK=1` | with the pre-screen: runs upstream's passes from the same state afterwards and compares every structure (points, triangles, colours, neighbour lists, boundary flags, edge index), printing the verdict |
| `CHESHIRE_FACET_PAIRS=0` | Meshing: binarize's facet weights computed entry by entry as upstream (each interior facet twice, 16 circumsphere centres per cell); the default computes each interior facet once from its lower-numbered cell, with the same values |
| `CHESHIRE_RESIZE_EXACT=0` | image downscales with the default filter through OpenImageIO's own resize; the default computes the same lanczos3 downscale directly with identical values, 18x less CPU (docs/04, 0.3.4 "the depth-map node was loading images") |
| `CHESHIRE_LOAD_PROFILE=1` | one line per image load (mvsUtils::loadImage) with the read, the metadata open, the exposure multiply, the colour conversion and the process downscale; what found texturing's read contention (docs/04, 0.3.4 "texturing was loading images too") |
| `CHESHIRE_TEX_READAHEAD=n` | texturing: cameras read ahead of the one on the GPU (default: hardware threads minus one, within the image cache's slots) |
| `CHESHIRE_DEPTHMAP_DEVICE_DOWNSCALE=0` | DepthMap (HIP builds): the process downscale on the host after each read; the default uploads full-resolution images and downscales on the device with the host's arithmetic (byte-identical maps) |
| `CHESHIRE_DEPTHMAP_DEVICE_DOWNSCALE_CHECK=1` | with the device downscale: compare every image with the host path (floats and texels) and print the counts |
| `CHESHIRE_EXR_PROFILE=1` | one line per EXR read through the direct reader: open time, read time, the thread's CPU time, threads used (what located the depth-map node's host downscale as its real cost, docs/04) |
| `CHESHIRE_EXR_DIRECT=0` | read EXR files through OpenImageIO; the default reads RGB/RGBA half or float EXRs straight through OpenEXR (identical pixels, about 6x faster on the 6000x3376 undistorted images) |
| `CHESHIRE_SFM_LOCAL_PASSES=1` | after every bundle adjustment under the local strategy, restrict upstream's outlier and unstable-pose passes to what the solve can have changed (exact: same digests). Off by default: at 884 views the full passes are about 40 s of the run and the restricted ones no cheaper; the case is thousands of views (docs/04, 0.3.4) |
| `CHESHIRE_BA_FUSED_PROJECTION=0` | bundle adjustment's inner projection through upstream's four-call chain instead of the fused one-walk version (pinhole with none / radial K1 / K3 / Brown distortion; other models use upstream's anyway); 1.7x on the Jacobian phase at 41 views (docs/04, 0.3.4) |
| `CHESHIRE_BA_SOLVER=ceres` | bundle adjustment through Ceres, as up to 0.3.6. The default since 0.3.7 is **Grin**, Cheshire's own solver for the Schur solves. The name is the grin without the cat: Ceres' algorithm, step for step, without Ceres, with the Jacobians and the reduced camera system built straight from the scene. It announces itself once per run (`cheshire: BA solver: Grin, Cheshire's own, for the Schur solves`) ([docs/notes/ba-own-solver.md](docs/notes/ba-own-solver.md)) |
| `CHESHIRE_BA_DEVICE=0` | the own solver on the CPU alone. The default gives the solves of 200,000 residual rows or more to the GPU: evaluation, the passes over the Jacobian, the landmark elimination and the minimiser's vectors, with every sum in the CPU's order, so the output is the same bytes either way. On the False Door this halves bundle adjustment |
| `CHESHIRE_BA_DEVICE_MIN_ROWS=<n>` (tuning, default 200000) | the smallest solve the GPU takes. A slow CPU gains from far smaller ones: a four-core Haswell with a GTX 1080 Ti or an RX 6750 XT runs the engine bay's SfM in 35-38 s from 1000 rows against 45-48 s on the CPU |
| `CHESHIRE_BA_DIRECT=0` | the own solver reads each problem from the Ceres Problem that AliceVision builds, as 0.3.7's first steps did. The default builds it from the scene directly |
| `CHESHIRE_OMP_BLOCKTIME=<ms>` (tuning, default 0; Windows) | how long incrementalSfM's OpenMP threads keep spinning after a parallel region before they sleep. LLVM's runtime defaults to 200 ms, and beside the single-threaded passes that cost about 5 % of the False Door's SfM. A `KMP_BLOCKTIME` of your own is left alone |
| `CHESHIRE_BA_PERSIST=0` | bundle adjustment builds its Ceres problem from scratch every solve, as upstream does; the default keeps one Problem across solves while every landmark is active (up to 100 poses) and rebuilds under the local strategy, where the moving frontier made persistence a wash (0.3.4; sets with rigs, survey points, constraints, rotation priors, temporal smoothness or depth observations use the rebuild anyway) |
| `CHESHIRE_SIFT_SORT=0` | keep GPU SIFT keypoints in the order the card finished them (v0.3.2 sorts them by position, scale and orientation, so `.feat` files and the matches are a function of the images alone; SfM itself still varies run to run within upstream's own band - same poses and landmark count, parameters differing in the fourth digit). From v0.4.6 it also gave CPU SIFT back upstream's threaded order; AliceVision 3.4.0 appends each keypoint's descriptors in loop order itself, as step 16a did, so on the CPU it no longer applies |
| `CHESHIRE_FLANN_SEED=0` | Windows: the CPU matcher (`ANN_L2`, used when the GPU matcher is off) builds vcpkg FLANN's own kd-tree index, which ignores AliceVision's `random_seed` and gives different matches every run. The default (from v0.4.6) builds a seeded copy of the index, as AliceVision's FLANN does on Linux, where the setting changes nothing |

The memory bridge has more knobs than the two above, and one of them has mattered on a real box
([docs/02](docs/02-memory-bridge.md) defines all of them):

| setting | effect |
|---|---|
| `CHESHIRE_BRIDGE_HOST_MB` | the host-RAM budget for spilled buffers; default 25 % of RAM, which stopped a 14 GB node until `=7000` lifted it |
| `CHESHIRE_BRIDGE_MIN_SPILL_MB` | allocations under this always stay in VRAM (default 4) |
| `CHESHIRE_BRIDGE_PLANNER=0\|1\|2` | how the tile planner fits the job under the cap; `1` (default) plans to fit and lets volumes and maps spill rather than refusing |
| `CHESHIRE_BRIDGE_IMAGE_SPILL=1` | allow camera images out to host memory; off by default because it costs about 13x behind PCIe |
| `CHESHIRE_BRIDGE_HOST_CLASSES=a,b` / `CHESHIRE_BRIDGE_VRAM_ONLY_CLASSES=a,b` | force buffer classes (`image`, `map`, `volume`, `other`) to host, or pin them to VRAM; experiment knobs |
| `CHESHIRE_FILTER_CACHE_MB` | DepthMapFilter's decoded-map cache, default 4096; `0` disables ([docs/08](docs/08-gpu-depth-map-filter.md)) |
| `CHESHIRE_PDS_THREADS`, `CHESHIRE_FUSION_THREADS` | thread counts for PrepareDenseScene's image loop and Meshing's point-cloud fusion; default one per core |
| `CHESHIRE_TEX_PARTS=1` | texturing's camera scoring done sequentially instead of in parallel parts; for comparing against the parallel order, not for speed |

**Verify rather than trust** - each of these runs the CPU reference alongside the GPU port, in
the same process, and prints its verdict. All off by default; `=1` enables. They cost time (the
CPU reference runs too) and change nothing in the output. The release gate runs all of them
together as its `verify` configuration, and the new pipeline's under `verifyexp`
([docs/04](docs/04-validation.md)):

| option (default: off) | what `=1` prints in the Meshing log |
|---|---|
| `CHESHIRE_FILTER_CHECK=1` | `filterByPixSize check: identical to single-threaded upstream on all N slots` |
| `CHESHIRE_MAXFLOW_CHECK=1` | `max-flow check: ... cut values on the adjacency-list graph (double): CSR labelling X, adjacency-list labelling Y (equal, ...)` - equal cut values are the verdict: a minimum cut need not be unique, so the two labellings may differ in cells Boykov-Kolmogorov leaves undetermined (the line also counts them); the two float flow totals it prints are never equal and are not the test |
| `CHESHIRE_GPU_FILTER_CHECK=1` | DepthMapFilter: run upstream's CPU vote pass again for every camera and compare its modal counts with the GPU's pixel by pixel; prints "depth map filter check: N of M cameras identical to the CPU vote pass" at exit (not `CHESHIRE_FILTER_CHECK`, which is Meshing's filterByPixSize check) |
| `CHESHIRE_GPU_MATCHER_CHECK=1` | FeatureMatching: answer a sample of every GPU search again with upstream's CPU brute force (`CHESHIRE_GPU_MATCHER_CHECK_SAMPLE` queries per search, default 64) and print "GPU matcher check: N of M sampled queries identical to upstream's brute force" at exit: both distances, and the nearest row unless the two nearest are tied |
| `CHESHIRE_ACR_SVD_LANES_CHECK=1` | FeatureMatching: fit every sample of the four-lane SVD again with Eigen and compare; prints "7-point four-lane SVD check: N of N fits identical to Eigen's" at the end (13a) |
| `CHESHIRE_GPU_VIS_CHECK=1` | `GPU knn check: identical to nanoflann on all N queries`, and per pass `visibility votes check (pass N, ...): identical to the ordered host reference on all N vertices` (the votes redone from the host's own answers) |
| `CHESHIRE_SEGMENT_CHECK=1` | `segmentFullOrFree check: identical to upstream on all N cells` |
| `CHESHIRE_GPU_TEDGE_CHECK=1` | `tedge check: cells with on != 0: cpu N, gpu N` - the counts must match; the sums differ by an ulp of summation order |
| `CHESHIRE_GPU_VOTE_LOG=1` | includes `facet weight check: N facets, differing from the sequential computation: 0` |
| `CHESHIRE_GPU_BLUR_CHECK=1` | how many pixels differ from OpenImageIO, and the worst |
| `CHESHIRE_GPU_PAD_CHECK=1` | `GPU padding check: texels differing from the sequential sweeps: 0 of N` - texturing's edge padding on the device against upstream's two host sweeps (v0.3.2) |
| `CHESHIRE_SFM_DETERMINISTIC=1` | not a check but the condition for one: bundle adjustment on one Ceres thread (SfM's own loops keep every core), which with the per-task generators makes two runs of StructureFromMotion on the same input byte-identical (`--output x.sfm`; the Alembic file carries the date). `CHESHIRE_BA_THREADS=n` sets the Ceres thread count directly. Cost on 41 views in docs/04 |
| `CHESHIRE_BA_LOG_COST=1` | upstream's two `landmarksBlocks cost` log lines per bundle adjustment, each a full single-threaded residual evaluation; skipped by default since 0.3.4 (docs/04, "what a bundle adjustment costs around Ceres' Solve") |
| `CHESHIRE_BA_PERSIST_CHECK=1` | in the StructureFromMotion log, after every bundle adjustment: `BA persistent check: N residual blocks in the problem, N recorded, N expected from the scene; missing 0, extra 0, stale 0, landmarks whose Ceres residual ids differ from the record 0 - consistent` (and a `pre-sync check` line before each sync) |
| `CHESHIRE_BA_CHECK=1` | in the StructureFromMotion log, after every bundle adjustment: `BA check (stride against autodiff): ... residuals 0 of N values differ; Jacobians 0 of M values differ - identical`; with `CHESHIRE_BA_JACOBIANS=analytic` the Jacobians differ by rounding (max rel 4.4e-10 on 41 views) and the line says by how much |
| `CHESHIRE_BA_DEVICE=check` | every solve the GPU would take is solved on the CPU from a snapshot, then on the GPU, and compared: `BA device check: same, N rows, iterations a / a, final cost c / c, digests in x / x out y / y`. With `CHESHIRE_BA_DEVICE_MIN_ROWS=1000` it covers the small sets too |
| `CHESHIRE_BA_DIRECT=check` | every solve built both ways, from the scene and from the Ceres Problem, and compared: `BA direct check: same, ...` |
| `CHESHIRE_SFM_PROFILE=1` | not a check: where incremental SfM's time goes. One `cheshire: SfM profile:` line per phase set when the reconstruction ends (resection, triangulation, the solve, the passes after it, the local-BA graph, ...) and one for the program (reading features and matches, colours, saves) |
| `CHESHIRE_BA_PROFILE=1` | not a check: one `BA own profile` line per solve, with its phases (setup, evaluations, elimination, factorisation, back-substitution, the vector passes) |
| `CHESHIRE_OBJ_CHECK=1` | Meshing and Texturing also write Assimp's file beside the direct writer's (`mesh.assimp.obj`, `texturedMesh.assimp.obj`); `scripts/check_textured_obj.py` compares the textured pair by content |

**Memory.** Defaults fit the card you have; the bridge settings exist to give it *less* than it
has, never more. The bridge reads the card at every run - cap = total minus about 1.1 GB of
headroom, budget = 80 % of that - and plans full cameras, tiles and host spill from there: a 12 GB
RX 6750 XT and a 4 GB GTX 1050 Ti both ran 107 full-resolution photographs with nothing set and no
spill (docs/04). Reach for these to share the card with a display or another job, to bound the
host pool on a RAM-tight box, or to reproduce a smaller card. The bridge is a switch (on by
default); the rest are tuning values:

| setting | default | effect |
|---|---|---|
| `CHESHIRE_BRIDGE=0` | on | turn the VRAM-to-RAM bridge off entirely |
| `CHESHIRE_BRIDGE_VRAM_FRACTION=0.7` | `0.9` of free VRAM at start | use at most this fraction before spilling |
| `CHESHIRE_BRIDGE_VRAM_MB=4096` | unset | a hard cap instead of a fraction; a cap above the card's total memory is clamped (v0.3.1) |
| `CHESHIRE_BRIDGE_LOG=1` | off | show the cap, the plan, and what spilled and why |

**Speed, at a measured cost** - the only setting here that changes what is produced:

| | |
|---|---|
| `CHESHIRE_QR_NULLSPACE=1` | 1.86x on geometric filtering, for 0.12 % fewer landmarks and 0.14 % more reprojection error ([docs/17](docs/17-svd-nullspace.md)) |
| `CHESHIRE_QR_NULLSPACE5=1` | (0.4.0) the same for the 5-point solver, which the new pipeline's RelativePoseEstimating runs: about 5 % of that node, for poses that agree to rounding and RANSAC's spread, not to the bit (docs/04, 9j) |
| `CHESHIRE_BA_JACOBIANS=analytic` (the default) | bundle adjustment's Jacobians by the chain rule instead of autodiff: 3.0x on that phase (13.0 s to 4.3 s on 41 views, the SfM node 67 s to 57 s), for rounding-level differences from upstream (max 4.4e-10 relative) that move the final landmark count within its run-to-run spread ([docs/04](docs/04-validation.md), 0.3.4); `=stride` keeps upstream's numbers bit for bit |

Everything else produces the same output as the unmodified CPU build; that is checked per release
against reference values ([docs/04](docs/04-validation.md)). The exception is incremental SfM,
whose default output is not upstream's to the bit: the analytic Jacobians above, the fused
projection, the persistent Problem's summation order and, since 0.3.7, the own solver (Ceres' algorithm
without fused multiply-adds, its sums in an order of its own) differ by rounding, and a random generator
per task draws different samples than upstream's shared one. `CHESHIRE_SFM_DETERMINISTIC=1` makes
it reproducible run to run. The new pipeline's SfMExpanding has the same per-track generators from 0.4.0,
and repeats itself without any setting. There are about fifty more
`CHESHIRE_*` variables in the code for profiling and debugging - they are in the docs for each
stage, and none of them are needed to use this.

### Where a setting lives, and how to find one that is not listed here

Three layers, set in three different places:

| layer | examples | where you set it |
|---|---|---|
| **Meshroom node parameters** | `downscale`, `tileBufferWidth`, `sgmDepthListPerTile`, `maxPoints`, `textureSide` | the node's attribute panel in Meshroom (some sit behind the *advanced* toggle), or `meshroom_batch --paramOverrides Node:attr=value`. The attribute path is not the command-line flag: `--sgmDepthListPerTile` is `DepthMap:sgm.sgmDepthListPerTile` and `--tileBufferWidth` is `DepthMap:tiling.tileBufferWidth`, but `Meshing:maxPoints` is top level. The authority is `<Meshroom>/lib/meshroom/nodes/aliceVision/<Node>.py` |
| **`CHESHIRE_*` environment variables** | every switch, option and tuning value in this section | the environment the node starts in. **Windows:** start Meshroom or `meshroom_batch` from a shell where the variable is set - the paired launcher inherits it and passes it through. **Linux:** the same, and the wrapper also sources `<bundle>/../env.sh`, so a file beside the bundle is the persistent place. Standalone: set them before `cheshire-run.cmd <node> …` |
| **Tested combinations** | `base`, `tiles`, `coarse`, `verify`, `bridgecap`, `ds1`, `blast` | `CONFIGS` in [`scripts/verify_end_to_end.py`](scripts/verify_end_to_end.py): each is a parameter set plus an environment that is known to run end to end, and a copyable example of the two layers above together. `verify_end_to_end.py … <name>` runs one |

To find any knob that is not on this page: every one is a `cheshire::env::` read in the source
(`flag`, `integer`, `real`, `text` or `isSet`), with its default beside it -

```
grep -rnE 'env::(flag|integer|real|text|isSet)\("CHESHIRE_' third_party/aliceVision/src hip/
```

- and the doc for the stage that owns it ([docs/07](docs/07-gpu-matcher.md) through
[docs/17](docs/17-svd-nullspace.md)) explains what it does and what was measured when it was added.

## 6. Getting help

Open an issue with the node's log (the `[cheshire]` lines especially), the output of
`cheshire-run.cmd --which`, your card, and your driver version. If the target you landed on is in
`gpu/<family>/UNTESTED`, say so - that is the most useful report this project can get.
