# Releases

One paragraph per release, newest first; each links its full notes. Moved here from the README on 2026-11-30, as it stood at v0.4.7.

Three of the four packages in v0.4.7 passed on their own hardware, each as the file you download, and every run gave
v0.4.6's depth maps byte for byte (docs/04):
- the Windows AMD zip on the RX 9070: the full gate through Meshroom 2025.1 (the 19-configuration mini6 matrix and the
  41-view set) and a mini6 check through Meshroom 2023.3;
- the Linux AMD package on the RX 6750 XT in a machine without PCIe atomics, and the Linux NVIDIA package on a
  GTX 1080 Ti, through mini6 and 41 views.

The Windows NVIDIA zip ships on its build checks and a CPU-only run of its new-pipeline programs, as in v0.4.0 to
v0.4.6: its test box is still down, as is the Windows run of the hip6.2 payloads on this box (RDNA1 and RDNA2 under
Windows; a user ran the RX 5700 XT's, [#7](https://github.com/dspl1236/Cheshire/issues/7))
([notes](0.4.7.md)).

v0.4.7: on a machine with an APU and a graphics card, DepthMap leaves the APU's integrated GPU out (it was given a
share of the views, and on an RX 7900 XTX beside a HawkPoint iGPU the iGPU hung,
[#8](https://github.com/dspl1236/Cheshire/issues/8)); `CHESHIRE_DEPTHMAP_IGPU=1` puts it back to work, and the log
names each device. The RX 5600/5700 payload is no longer announced as untested. The depth maps are unchanged. In full:
[docs/releases/0.4.7.md](0.4.7.md).

v0.4.6 fixes the Linux AMD package's crash on boards without PCIe atomics (FeatureExtraction, exit 139, on the first
photograph): no GPU kernel in the bundle may call the host any more, which the build now checks. GPU SIFT moves to
PopSIFT's develop branch on upstream's own HIP port, so the features differ slightly from v0.4.5's (the reconstruction
the same within a few hundredths of a percent), and the CPU path repeats from run to run: CPU SIFT in a stable order, a
third faster, and the Windows CPU matcher's kd-trees from AliceVision's seed. In full:
[docs/releases/0.4.6.md](0.4.6.md).

v0.4.5 builds the Linux packages on Ubuntu 22.04 (glibc 2.35, GCC 12), so they run on Ubuntu 22.04, Debian 12, Mint 21
and newer instead of only 24.04-class systems, with the same depth maps as v0.4.4. The Windows AMD package checks the
CPU before choosing a payload: on one older than the payload needs it names the missing feature and, paired into
Meshroom, runs Meshroom's own binary instead of crashing. CPU-specific (AVX2) builds were measured and dropped: the
exact one was no faster. In full: [docs/releases/0.4.5.md](0.4.5.md).

v0.4.4 halves FeatureMatching on large sets, exactly: the geometric filter's 7-point fits run four at a time in AVX2
lanes with Eigen's arithmetic, each view's descriptors stay on the GPU for all its searches, and the GPU searches the
next pair while the CPU filters this one. The 884-photo False Door's FeatureMatching takes about 43 s instead of 77-85 s,
the match file the same bytes. The AMD packages carry one generic code object per RDNA family, GPU SIFT included,
after the cause of PopSIFT's crash under a generic target was found (rocThrust's kernels are empty there; the grid
filter now runs on the CPU, with the same features). In full: [docs/releases/0.4.4.md](0.4.4.md).

v0.4.3 takes DepthMap's image uploads off the device-wide waits that HIP put in them: each cache slot is refilled in
place on a stream of its own, the next batch's images go up during this batch's tiles, and a batch's load uploads each
image as soon as it is decoded. The 884-photo False Door's DepthMap chunks take 1,142 s instead of 1,263 s, all 1,652
maps the same bytes. In full: [docs/releases/0.4.3.md](0.4.3.md).

v0.4.2 takes DepthMap's GPU stages off double precision on AMD cards, exactly: the colour distances, the patch
samples' projections and the colour optimisation's angles compute the same bits as before without FP64 instructions
and an eleven-instruction division. The 884-photo False Door's DepthMap chunks take 1,297 s instead of 1,878 s, all
1,652 maps the same bytes. In full: [docs/releases/0.4.2.md](0.4.2.md).

v0.4.1 gives the same output in half the time: the 884-photo False Door 10,930 s to 5,269 s, DepthMap 5,587 s to
1,733 s, with every change of ours byte-identical to the code it replaces. FeatureMatching uses the cards' integer
dot-product units, SfMExpanding repeats itself on large sets, and AliceVision's two fixes from this project are in.
The one output on the test sets that changes is Texturing's UV layout, by one of those fixes. In full:
[docs/releases/0.4.1.md](0.4.1.md).

v0.4.0 pairs **upstream's new SfM pipeline** on Meshroom 2025.1 ([pairing](../packages.md#pairing-into-meshroom)). Meshroom ships it as Photogrammetry
Experimental, and an AliceVision maintainer has said it replaces StructureFromMotion and PrepareDenseScene in
the next release. Cheshire's SfM work is ported to its nodes: on 41 photos the Experimental graph's nodes take
357 s instead of 743 s with those nodes on Meshroom's own binaries, and SfMExpanding 29 s instead of 334 s. In full:
[docs/releases/0.4.0.md](0.4.0.md). v0.3.9 added the **Photogrammetry Fast Ransac** templates
([notes](0.3.9.md)).

v0.3.8 gave the same output sooner. At Meshroom 2025.1's RANSAC defaults, FeatureMatching's
geometric filtering on 41 views takes 16.4 s instead of 36.8 s. StructureFromMotion reads features and
colours faster, 307.8 s to 240.9 s on the 884-photo False Door. On a four-thread host,
PrepareDenseScene compresses its EXRs with libdeflate and undistorts on the GPU, 38 % faster on an i3.
Every one of these gives the output it gave before, to the bit. A race in PopSIFT's CUDA descriptor
kernel is fixed, so NVIDIA runs now repeat exactly, as AMD runs already did. What changed, in full:
[docs/releases/0.3.8.md](0.3.8.md). v0.3.7 replaced Ceres in incremental SfM's bundle
adjustment with **Grin**, Cheshire's own solver ([notes](0.3.7.md)).
