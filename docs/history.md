# How the project got here

Moved here from the README on 2026-11-30, as it stood at v0.4.7.

## The roadmap as the README listed it

**The current plan is [docs/roadmap.md](roadmap.md)**, rebuilt on 2026-09-22 from every open item
in the docs, the validation log and the code, each checked against the tree. The numbered list
below is how the project got here; parts of it are out of date, and docs/roadmap.md lists which.

The aim is a small PC with a big GPU that runs a Meshroom job as fast as a workstation and just
as precisely. In order, each timed on the 41-view and engine bay sets and checked against the CPU
output - bit-identity where the same computation moved to another device, and equivalence at the
reconstruction where it could not (SIFT is a different descriptor implementation, not the same
kernels elsewhere):

1. ~~**DepthMapFilter on the GPU.**~~ Done in v0.2.6 ([docs/08](08-gpu-depth-map-filter.md)):
   123.5 s to 26.5 s on the engine bay job, what remains is EXR reading; the shared decoded-map
   cache followed in v0.2.9.
2. ~~**Meshing's voting pass.**~~ Done in v0.2.7 ([docs/09](09-gpu-meshing-votes.md)): both
   ray-marching passes on the GPU, 37 s to 18 s on the engine bay job. It was not the majority of
   Meshing: the profile said the Boykov-Kolmogorov max-flow (144 s) and building its graph (63 s)
   were, followed by the dense point cloud (74 s), the neighbour tables (47 s) and the
   tetrahedralisation (41 s). The graph build, the tables and the kd-tree were then fixed on the
   CPU, exactly ([docs/11](11-meshing-cpu.md)), in v0.2.10 the max-flow itself moved to
   the GPU ([docs/12](12-gpu-maxflow.md)): 109 s to 5.3 s, the same labelling, and the two
   visibility passes followed ([docs/13](13-gpu-visibilities.md)): 56 s to 13 s, nanoflann's
   own tree walked on the device. The fusion went last, in v0.2.16, and again the name was
   misleading: "Load depth maps and add points" spent 60 % of its time in a gaussian blur, not
   loading anything - 108.7 of 180.8 thread-seconds against 65.5 for all three EXR reads. On the
   device it is 17.69 s to 3.06 s, reproducing OpenImageIO rather than approximating it, which
   needed the edge policy, the accumulation order and FMA contraction all matched (HIP defines
   `__fmul_rn` and `__fadd_rn` as the plain operators, so the compiler contracts them right back
   unless told not to). Meshing is 101 s; the visibility votes have since moved to the device as
   well (v0.3.5), and the tetrahedralisation stays on the CPU.
3. ~~**Texturing.**~~ Done in v0.2.8 ([docs/10](10-gpu-texturing.md)): the per-camera
   Laplacian pyramid and rasterisation on the GPU, the camera selection parallel, images read
   ahead; 165.8 s to 79.3 s on the engine bay job. The UV unwrap followed in v0.2.16, on the CPU
   and byte-identical: `ChartRect::insert` walked the whole tree for each of 69,565 charts
   because occupied leaves return `nullptr` but are still visited (6.28 s to 0.66 s, each node
   now carrying the largest free extent beneath it), and `packCharts` built 7,029,609
   single-element `std::vector`s where one contiguous array of 12-byte PODs does (3.31 s to
   1.90 s). Together 14.41 s to 8.56 s, and 51.9 s to 16.8 s on a 2011 Bulldozer - seven million
   allocations and an O(n^2) pointer chase punish a slow memory subsystem hardest. Padding and
   the save followed in v0.3.2, and the Lanczos downscale in v0.3.3, which this list once called
   not reproducible bit for bit on a GPU: with the tap weights computed on the host as
   OpenImageIO computes them and the sums in its order, 0 of 50,331,648 channels differ.
4. ~~**FeatureExtraction (SIFT) on the GPU.**~~ Done in v0.2.13 ([docs/14](14-gpu-sift.md)):
   PopSift built as HIP, 2021 s to 26 s on the 41-view set. This one is not bit-identical to the
   CPU and cannot be - it is a different descriptor implementation, not the same kernels on
   another device - so the test is the reconstruction: 88,463 landmarks against the CPU path's
   78,372 at a lower reprojection error, and within 0.11 % of each other across RDNA1, RDNA2 and
   RDNA4 on two runtimes. Found an upstream bug on the way
   ([popsift#193](https://github.com/alicevision/popsift/issues/193)).
5. ~~**Geometric verification on the GPU.**~~ Done in v0.2.15, on the CPU, and the profile is
   the whole story ([docs/15](15-acransac-cpu.md)). AC-RANSAC was 566 s of
   FeatureMatching's 644 s, so it looked like the next port. Measuring first put 48 % of it in
   one `std::sort` - of `(residual, index)` pairs whose indices are read on 0.026 % of sorts -
   and only 8 % in the per-element virtual dispatch a code read had blamed. Sorting 8-byte keys
   with a radix on the double's bit pattern, and going straight to the error functor, gives
   566 s -> 351 s with a byte-identical match file and identical iteration, sort and
   improved-model counts. The port is not planned: iterations are not independent (the sampling
   pool becomes the current inliers once a meaningful model appears), so the only parallelism is
   across pairs, and 111.7 M sequential iterations against a per-workgroup budget of about a
   microsecond make 2-3x a lot of device code for less than two functions bought.
6. **The SVD in `Nullspace2`**, about 137 s of FeatureMatching and the largest single item left
   anywhere. Eigen's `JacobiSVD` is solving a 9x9 for the fundamental matrix's null space when
   only the last two singular vectors are wanted. There is no free lunch in it: the two changes
   that would be byte-identical are already upstream, since `Nullspace`/`Nullspace2` ask for
   `ComputeFullV` alone and the minimal solver already hands them a fixed-size `Mat9`. Every
   cheaper route left (a fixed-iteration Jacobi, `LDLT` on the normal equations, inverse
   iteration) gives a *different* vector within rounding, so unlike everything above this one
   cannot be byte-identical and has to be argued on reconstruction quality instead. It shipped
   opt-in in v0.2.18 (`CHESHIRE_QR_NULLSPACE=1`: 1.86x on geometric filtering for 0.12 % fewer
   landmarks and 0.14 % more reprojection error, [docs/17](17-svd-nullspace.md)); the
   quality measurement has existed since v0.3.5, and QR stays opt-in.
7. ~~**One Windows package**~~ Done in v0.2.17 ([docs/16](16-bundling.md)): eleven payloads
   across both HIP runtimes in 181 MB, against 3,520 MB as one package per target, because only
   five DLLs carry GPU code - 4.7 MB per chip - and the vcpkg runtime and `share/` tree are
   bit-identical across toolchains. It closed the gfx1010, gfx1034 and APU gaps, and RDNA3/RDNA4
   collapsed to `gfx11-generic` + `gfx12-generic`, which cover future chips in those families;
   RDNA1/RDNA2 cannot follow, because HIP SDK 6.2 emits generics only under a code-object version
   clang calls not production-ready. The probe runs each runtime family in its own process: loading
   a HIP runtime the installed driver does not support can exit 0xC0000005 rather than report no
   device, and only in a non-interactive session, which is how Meshroom runs a node. Still to do:
   x86-64 tiers (v1 / AVX / v3) for the Linux bundle, which is SSE2-only today, and the same
   generic collapse there - 19 hand-listed code objects become six, though Vega must stay explicit
   since it is wave64 where all of RDNA is wave32.
8. ~~**A CUDA build of the same tree**~~ Done in v0.3.0 ([docs/18](18-cuda-build.md)) and
   packaged for both systems, PopSIFT and the memory bridge included; both NVIDIA packages have been
   gated on hardware in every release since v0.3.3. What remains is a Linux bundle built against an older glibc for Ubuntu
   22.04 / Debian 12 nodes.
9. **Hardware still unrun:** RDNA3 discrete, the RDNA3.5 APUs, Vega, and a card without the 4-byte
   dot instruction (RX 5700, original Vega) for the matcher's fallback path.

Not planned: the tetrahedralisation, which would mean replacing geogram - that is also what stands
between this and a byte-reproducible mesh, since geogram renumbers its cells from byte-identical
input on every run. SfM was on this line until v0.3.7, on the grounds that Ceres' GPU solvers are
CUDA-only and the outer loop dominates. Measured, bundle adjustment was most of it (63 % on the
engine bay, 59 % on the 884-photo False Door), so Cheshire wrote its own solver, Grin, and rewrote
the host code around it exactly; SfM now repeats itself byte for byte.

## The release gates, as of v0.4.1

A whole Meshroom graph, 2023.3 or 2025.1, runs on each gated package with all nine Cheshire nodes
paired, and on 2025.1, where seventeen are paired, Photogrammetry Experimental too.
`scripts/verify_end_to_end.py` checks it: every node it scores has to prove which binary ran and print
its own port's line, rather than merely produce a mesh, since a pipeline that fell back to Meshroom's
own binaries would produce a perfectly good one (ImageMatching's change is opt-in, so the gate does
not score it). The 0.4.1 release gate (2026-10-07, docs/04) ran the Windows AMD package as downloaded on
the RX 9070 through the 19-configuration mini6 matrix and the 41-view set on Meshroom 2025.1 and a mini6
check on 2023.3, 28 whole pipelines with v0.4.0's depth maps; the Linux packages are byte for byte the
builds the RX 6750 XT and a GTX 1080 Ti gated, the GTX also with every change since v0.4.0 switched off
against on, node by node. The Windows NVIDIA zip shipped on its build checks again, its box being down. A
legacy run scores eight nodes and a run of the new pipeline fourteen. Its `verify` and `verifyexp` runs
switch on every in-process self-check, the new pipeline's included, and each came out identical on every
card. The 0.4.0 gate before it ran 109 whole pipelines on four cards.

The gate's first runs, on 2026-09-20 (docs/04):

* the v0.3.0 Windows AMD bundle passed the stage gate 6/6 and five whole pipelines 5/5 on an
  RX 9070, 6/6 ports each - including one with every `CHESHIRE_GPU_*` switch off, which fell back
  to the CPU and still produced a textured mesh;
* the Windows CUDA package passed the same two gates on a GTX 1050 Ti, 6/6 and 5/5;
* the Linux CUDA package, extracted from the release tarball rather than run from a build tree,
  produced a depth map byte-identical to the Meshroom CUDA 11.3 reference on a GTX 1080 Ti.

The same gate runs on Linux, and on 2026-09-20 the shipped v0.3.0 Linux HIP bundle passed all five
parameter sets on an RX 6750 XT (house-pc), 6/6 ports each - the first time the Linux AMD artifact
has been checked as a whole pipeline rather than stage by stage. Building that gate immediately
found that the Linux **CUDA** bundle never pairs GPU SIFT: it ships `libpopsift.so.0.10.0` where the
pairing script looked for `libpopsift.so`, and the gate's own first pass missed it because
Meshroom's own featureExtraction is also a CUDA PopSIFT and prints the identical line. The gate now
requires each node to prove which binary ran before it looks at any port. What comes next is [the roadmap](roadmap.md).
