# Cheshire roadmap

Written 2026-09-22, the day v0.3.3 shipped. Sizes are S, M, L or XL. Updated 2026-09-26 with upstream's pipeline change (below, "Upstream's next
pipeline").
Every item was checked against the tree and git history (159 candidate items from the README,
docs, validation log, memory notes and code; 32 turned out to be done already and are not listed).
Line references are to the tree at the commit that added this file. Upstream paths without a
prefix are under `third_party/aliceVision/src/aliceVision/`.

## 0.3.4

This release covers the CPU work left in the ported nodes and run-to-run determinism. It was
0.3.5 in the earlier proposal and moved up at the user's request.

**2026-09-25: 0.3.4 ships as main stands.** The 2026-09-24 plan held the release for more fold-ins;
instead main ships as it is, with one full hardware round: RX 9070 (Windows), RX 6750 XT (house-pc,
Linux), RX 5500 XT (bench-pc, Windows) and the GTX 1080 Ti for both CUDA packages, each on mini6
and the 41-view set. In 0.3.4: CheshireEXR and DepthMap's device decode (PR #2, off by default,
`CHESHIRE_DEPTHMAP_GPU_EXR=1`), the direct JPEG read (6n), the texturing read-ahead fix (6o) and
the max-flow check by cut value (6p); CheshireJPG is in the tree as a library no node calls. Moved
to 0.3.5: CheshireJPG in PrepareDenseScene's read (and FeatureExtraction's), fusion device votes,
bundle-adjustment Jacobians on the device, and the decision on CheshireEXR.

The group is not thin. Several parts of the earlier plan have already shipped and are not
repeated here:
- dense point-cloud fusion, in part: the exact multi-threaded load and filter (4p, v0.2.12) and
  the gaussian on the GPU (4y, v0.2.16); what is left of fusion is the first Meshing item below
- the Meshing CPU fixes 4g-4i (v0.2.9) and 4n, 4o, 4q, 4s, 4t (v0.2.12), all exact, plus 4u
  (v0.2.12), which changes the mesh on purpose
- GPU edge padding and the direct textured-OBJ writer, 5d/5e (v0.3.2)
- the GPU texture downscale, 5j (v0.3.3)
- the PrepareDenseScene undistortion map, 5h (v0.3.3)
- the GPU SIFT keypoint sort, 5c (v0.3.2)
- the SfM pending-BA fix, 5k (v0.3.3)

What remains is 19 items plus one ride-along fix, four of them L. That is more than one release.
The fusion visibility passes, the S items and the SfM determinism work are the natural core; the
L items can slide.

### Determinism

- **Seed SfM per task, not per process** (L). A fixed `randomSeed` does not make incremental SfM
  reproducible, because resection and LORANSAC triangulation share one `std::mt19937` across OpenMP
  threads, so draw order follows thread scheduling (`sfm/pipeline/ReconstructionEngine.hpp:66,74`,
  `sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp:627-667, :1796`). Start with a
  one-thread rerun (S). Then derive the generator from (seed, viewId) and (seed, trackId), decide
  what to do about Ceres' threaded Schur order, and gate later SfM changes on a byte-identical
  `sfm.abc`. Evidence of the cost (2026-09-23, docs/04 "0.3.4: bundle adjustment's Jacobians"):
  three replays of the False Door SfM cache did 0.57 to 1.54 billion residual-block-iterations of
  bundle adjustment and took 1302 s to 2368 s, so no BA change can be judged by wall clock at that
  size until this lands; per-work costs from `CHESHIRE_BA_PROFILE` are the workaround.
  **Done 2026-09-23 (step 5n, `hip/port/sfm_ba/deterministic.hpp`; docs/04 "0.3.4: incremental
  SfM, reproducible").** The one-thread rerun still differed: Ceres orders parameter blocks within
  a group by address. Now: a generator per (view or track, pass), landmark blocks in one array and
  an ordering group per block by key, a total order in the next-best-views sort - always on - and
  `CHESHIRE_SFM_DETERMINISTIC=1` for one Ceres thread, the only source left. Two deterministic runs
  are byte-identical to each other and to the single-threaded result on 6 and 41 views. The gate
  is `scripts/sfmbench.py run ... --json CHESHIRE_SFM_DETERMINISTIC=1` twice with equal digests.
- **GPU SIFT: one descriptor file differs at 884 views** (M). Across two False Door runs, 1,767 of
  1,768 feature files matched (`docs/04-validation.md:953-955`). Rerun view 216823232 on one package
  to separate run-to-run noise from a build difference. The float atomics in the orientation
  histogram are the first suspect (`third_party/popsift/src/popsift/s_orientation.cu:154`).
- **knn distance rounding on HIP is a missing pragma, not card noise** (S). `knnGPU.cu` has no
  `#pragma clang fp contract(off)`, and on HIP `__dadd_rn`/`__dmul_rn` are plain operators, so the
  "unfused" path is fused anyway (`hip/port/gpu_knn/knnGPU.cu:50-52`). That explains about 1.6 M
  last-ulp distance differences on every HIP build without `__FMA__`
  (`docs/04-validation.md:676` on Linux, `:1151` on the Windows hip6.2 payload). Add the pragma,
  rebuild the Linux bundle and the hip6.2 Windows family, rerun the check on the RX 6750 XT (Linux)
  and the RX 5500 XT (Windows), then tighten `scripts/verify_end_to_end.py:93-96`. **Refuted
  2026-09-22:** the rebuilt Linux bundle reports exactly the same counts on the RX 6750 XT (17,383,299
  and 18,404,248 of 87,354,192; docs/04, "The Linux knn distances are not a contraction"). The pragma
  stays (it is correct), the cause is unknown; next, dump differing pairs and recompute on the host.
  **Likely found 2026-09-24 (step 6k, docs/04):** the pragma reaches only code after it, and HIP's
  `__dadd_rn`/`__dmul_rn` are defined in a header included before the file, so they fused anyway.
  The knn kernel now uses helpers defined under the pragma. **Confirmed the same day** on the RX 6750
  XT with the s9 bundle: 0 distance differences in both passes of the 41-view set (was 17.4 M and
  18.4 M), and `verify_end_to_end.py` now requires identical distances. The Windows hip6.2 (RDNA2)
  payload shares the cause and gets the fix at its next rebuild.
- **ImagesCache eviction under the parallel prefetch** (S). Cheshire's own `refreshData` keeps
  upstream's `// TODO: oldCamId should be protected if already used`
  (`hip/port/sgm_fused/imagescache_refresh.cpp.txt:15`), and the prefetch refreshes a whole batch
  in parallel (`hip/port/sgm_fused/prefetch.cpp.txt:17`). Compare the batch camera count (R plus
  the SGM and refine T cameras) with the cache capacity; if a batch can exceed it, cap or chunk the
  prefetch in step 1h. File upstream only if upstream's own path can reach it.
  **Closed 2026-09-24 by analysis.** The depth-map loader (5t) decodes in groups no larger than
  the host cache and uploads a group before the next one decodes, so no refresh can evict an image
  that is still waiting for its upload. Texturing reads 4 cameras ahead through a 5-slot cache;
  since a slot's clock is set only when it is loaded, the slot evicted by the read of camera c+4 is
  camera c-1's, which is finished. Upstream's own path loads one image at a time.

### SfM and FeatureMatching CPU

- **RelativePoseKernel_K: compute F once per model** (S). It rebuilds F from E for every
  correspondence
  (`third_party/aliceVision/src/aliceVision/multiview/RelativePoseKernel.hpp:163-168`), and this is
  on SfM's relative-pose path. The change should be bit-identical. Profile the initial-pair phase
  first, since BA is 63 % of SfM.
- **Per-iteration allocations in the AC-RANSAC 7-point path** (M). `vec_sample`, `vec_models` and
  the dynamic subset matrices are allocated on every iteration
  (`robustEstimation/ACRansac.hpp:281,287`, `robustEstimation/PointFittingKernel.hpp:141-142`).
  Re-profile at Meshroom's `--maxIteration 2048` first. At real settings geometric filtering is
  about 8 s of a 24 s chunk (`docs/07-gpu-matcher.md:116-118`), so the payoff is small except on
  2-4-core hosts. The byte-identical match-file gate applies.
  **Declined 2026-09-24 on arithmetic.** The fit is 14.2 us per call (docs/15: 1589 thread-s over
  111.7 M calls) and the per-iteration allocations are a handful of small vectors and 2x7
  matrices, well under a microsecond: a percent or two of the stage, while the fit itself is the
  9x9 JacobiSVD that docs/17's QR replaces. That lever is the 0.3.5 "QR nullspace default" item.
- **Analytic Jacobians for bundle adjustment** (M). Jacobians are 49 % of BA on the engine bay and
  421 s of 733 s of BA on the False Door (`docs/04-validation.md:1052`). Upstream already has
  analytic intrinsic and point derivatives. The autodiff cost comes from the pose and subpose Jet
  passes (`sfm/bundle/costfunctions/projection.hpp:156`). Analytic and automatic derivatives round
  differently, so this cannot be byte-identical: ship it off by default with a check mode against
  autodiff, and turn it on in 0.3.5 once the quality gate exists. The Lanczos downscale it was
  queued behind shipped in 0.3.3. It is also the prerequisite for bundle adjustment on the device
  (0.3.5): the derivatives written by hand here are what goes on the GPU.
  **Done 2026-09-23 (step 5m, `hip/port/sfm_ba/projectionCheshire.hpp`; docs/04 "0.3.4: bundle
  adjustment's Jacobians").** Upstream's inner cost was already analytic; the waste was Ceres'
  4-wide autodiff passes re-running it 3 to 5 times per block. `CHESHIRE_BA_JACOBIANS=stride` (one
  pass, bit-identical: 0 of 67,949,760 values differed) was the default for a day, 1.9x on the
  Jacobian phase; `analytic` (the chain rule by hand) is the default since 2026-09-23 at 3.0x with
  rounding-level differences (max 4.4e-10 relative), residuals identical - the user's call, on
  seven 41-view runs whose landmark counts and RMSE sit inside upstream's run-to-run spread. 41 views: SfM 67 s to 61 s and 57 s; engine bay: 69 s
  to 60 s and 59 s (Jacobians 18.7 s to 9.9 s and 6.8 s).
- **Bundle adjustment: the problem build** (M). **Done 2026-09-23 (steps 5o-5q; docs/04 "what a
  bundle adjustment costs around Ceres' Solve").** Measured first: at 41 views the build was
  2.1 us per residual block (9.2 s of a 27 s BA), Ceres' preprocessor 1.25 us, the destroy 0.5 us,
  and two log-only full residual evaluations per solve. The evaluations are skipped
  (`CHESHIRE_BA_LOG_COST=1` restores them); the build is 1.5 us (default) and 1.2 us (analytic)
  after per-view lookup caching, once-per-landmark ordering, Ceres' array overload and
  `disable_all_safety_checks`; the once-per-block ordering alone changed nothing.
- **Bundle adjustment: a Problem that lives across solves** (L). What is left of the build and
  destroy is Ceres' own per-residual-block bookkeeping; only keeping the Problem across solves
  removes it, and Ceres' preprocessor stays per `Solve`. Ceiling measured at 41 views: build +
  destroy is 1.9 of the 7.5 us every residual block costs per solve, a quarter of BA and a tenth
  of the node. It needs residual blocks added and removed as landmarks and observations change
  between solves and ignored blocks toggled constant, so it is an engine change, not a BA one.
  Judge it with the deterministic gate, not wall clock.
  **Done 2026-09-23 (step 5r, `hip/port/sfm_ba/persistent.inc`; docs/04 "a bundle-adjustment
  Problem that lives across solves").** Build 6.5 s to 2.4 s and destroy 1.8 s to 0.1 s at 41
  views, but Ceres' preprocessor 5.9 s to 7.8 s (its per-solve scans miss cache on residual blocks
  allocated over time), so net 6 % of the node, not a quarter of BA. Invariant-checked on every
  solve of 6, 41 and 884 views; deterministic gate byte-identical. Two upstream traps fixed on
  the way (the intrinsic block vector move-assigned under Ceres' pointer; kept observations of a
  view that lost its pose). Still open: the False Door rebuild-against-persistent pair without
  the check, and whether the preprocessor cost can be brought back down (it is Ceres' allocation
  order, not ours). **884-view pair measured (docs/04):** a wash under the local strategy (the
  frontier moves: 23.6 M residual blocks added, 18.4 M removed, against 70.8 M active; Ceres
  scans every block per Solve), so persistence is now an engine policy: on while every landmark
  is active, off under the local strategy.
- **DepthMap loading, done 2026-09-23** (docs/04 "the depth-map node was decoding"): the node
  was 70-85 % CPU-side image loading around 4.5 s/view of kernels. Tour order for a chunk's
  cameras (5u), load once per batch and only what the device lacks (5t), EXR straight through
  OpenEXR (5v), the host downscale after each read no longer twelve-times-twelve threads wide
  (5w), and that downscale - lanczos3, most of the node's CPU - computed directly with identical
  values at 18x less CPU (5x), PrepareDenseScene writing ZIP instead of ZIPS (5y), and chunks of
  48 views instead of 12 (5z, a node override for Meshroom 2023.3). Left: the downscaled level stored in the EXR at
  PrepareDenseScene time so the depth-map node never resizes (the exact resize, once per image
  instead of 3.5 times), the downscale as a 2x2 average on the device (changes values, so a new
  reference), the sRGB-to-linear conversion in PrepareDenseScene's read phase done directly, and
  the same reader for the texturing node's sRGB reads (a conversion after a direct read).
- **The per-solve walk over every landmark** (M). Both the rebuild and the sync visit all 1.35 M
  landmarks per solve at 884 views although the local strategy leaves most ignored (the rebuild's
  build is 2.2 us per active block there against 1.2 us at 41 views). An active-landmark list
  maintained by the local-BA graph, or a state change list, would make the build proportional to
  the active set. Judge with the deterministic gate. (A detour, 2026-09-23: the outlier and
  unstable-pose passes after each solve were restricted the same way, exactly - step 5s, opt-in
  `CHESHIRE_SFM_LOCAL_PASSES=1` - on a mis-measurement that put them at 605 s; they are about
  40 s at 884 views either way, docs/04 "the passes after every bundle adjustment". The
  BA-build walk, 177 s over the run there, is the real one and is still open.)
  **Closed 2026-09-24 by measurement: the walk is not the cost.** Regressing the 64 group solves
  of the 884-view deterministic run on their active residual blocks and the scene's landmark count
  gives 2.53 us per active block and 263 ns per landmark: the scene-wide walk is 8 s of the 153 s
  build over the run. The build is proportional to the active set already; the higher per-block
  cost than at 41 views (1.2 us) is memory locality in a larger scene, not the walk.
- **Eigen temporaries in the inner projection derivatives** (M). **Done 2026-09-23 (docs/04
  "the inner projection fused"):** one walk of the chain for pinhole + none / K1 / K3 / Brown,
  contraction off; Jacobians 5.5 s to 3.2-3.5 s at 41 views, the node 59 s to 50 s.
- **CPU share on weak hosts** (S; M if FeatureMatching has to be rerun for the split). On the
  Rubble box (i3-4330, 2 cores) SfM took 4291 s and FeatureMatching 2265 s
  (`docs/04-validation.md:1034`), but the matcher vs AC-RANSAC split there is a guess. Measure it,
  and run `CHESHIRE_BA_PROFILE` on the 1591-pose SfM before choosing between the two items above;
  that replay doubles as the CHOLMOD item under Packaging if it is run against both Ceres builds.
  **Measured 2026-09-24 on house-pc (i3-4330, 4 threads), 884 views, s7 bundle, from the 44
  chunk logs: feature loading 183 s, GPU matching 428 s, geometric filtering 638 s** of a 21-minute
  node. On a four-thread host the CPU filter is half the stage; on the 12-thread RX 9070 box it is
  a third. SfM there is 32 min after 5m-5r (78 before).
- **A current end-to-end engine-bay run** (S). One 107-photo run on the RX 9070 box with the 0.3.3
  package, all eight nodes paired, per-node times recorded in docs/04. The README's 39 to 30 minute
  figure (`README.md:44-47`) was measured at v0.2.5 (`docs/07-gpu-matcher.md:77`), and every
  per-node ranking since has come from other sets.

### Meshing CPU

- **Fusion: the visibility passes on the GPU** (L, the release's headline). Measured at 833 views
  (`docs/04-validation.md:1177-1199`): fusion is about 290 s of a 480 s Meshing, and its two
  visibility passes are 140-200 s of that, bound by HOST work - collecting votes (38-59 s) and
  backprojecting pixels (23-63 s), camera by camera - while the knn kernels overlap and the GPU
  waits (device wait 1.7 s of 72 s in pass 1). The work is to move backprojection and vote
  collection onto the device with each point's camera list in upstream's order, checked in-process.
  Designed 2026-09-22 (three designs judged; the plan is in the session record and docs/04). Done the
  same day: step 1, the knn contraction pragma (5d6045b); step 2, the per-pass digest, diagnostics
  and the votes check against a host-fed reference (7213bfa); step 3, bucketed host votes (ebc33f0):
  exact on 6, 41 and 833 views, visibility passes 110.5 -> 94.5 s and Meshing 357-439 -> 340 s at 833
  views, pass 1 now at the device's 62 ms per camera. Next: measure the kernel time on an idle box
  (it rose once the host stopped holding it up), the Linux rerun for step 1, then steps 4-7, the
  device votes behind CHESHIRE_GPU_VIS_VOTES with guards and recovery. The 133 s pass 2 was load.
  **2026-09-24, step 6k (docs/04):** the backprojection on the device ahead of the knn, with host
  votes: exact at 6, 41 and 884 views, passes 105.5 -> 89.2 s here; the target is house-pc, where the
  passes are 296 of 716 s and host-bound. The plan is now docs/notes/fusion-visibility-plan.md. Found
  on the way: HIP's __dadd_rn/__dmul_rn fuse despite the file's pragma (they live in a header included
  before it), the likely cause of the Linux knn distance differences; check on the next Linux bundle.
- **Fusion: the rest** (M). filterByPixSize's CPU kd-tree is about 16 s at 833 views (the GPU
  radius filter that was briefed was never built), removeInvalidPoints plus margin setup about 9 s,
  and the depth-map load 43 s warm or 111 s cold, which is disk and EXR decode, not a GPU job.
  **2026-09-24, steps 6g and 6j (docs/04 "Meshing's host phases after the s7 run"):** the max-angle
  loop over unordered camera pairs with each direction normalised once (48 s on house-pc), and
  removeInvalidPoints moving the camera lists instead of copying them; tetrahedralization input
  unchanged at 6 and 884 views.
- **MeshClean** (M). 12.9 s on the engine bay: 6.6 s of setup, then four single-threaded iterations
  (`docs/11-meshing-cpu.md:84-89`). At 833 views, post-cut processing plus cleaning is about 95 s
  (`docs/04-validation.md:1197`). Plan: a parallel read-only pre-screen, then a serial index-order
  pass checked byte for byte, with the setup built as a counting table like 4g.
  **Done 2026-09-24, step 6i (docs/04):** the pre-screen and index-order pass as planned, later passes
  restricted to the points a split touched, and geometric growth of the split arrays (the first pass
  copied the edge array every few hundred splits); `CHESHIRE_MESHCLEAN_CHECK=1` compares every
  structure with upstream's passes. **Setup done the same day, step 6l:** counting instead of the two
  qsorts, 10 s to 0.9 s at 884 views, checked against upstream's setup.
- **Graph-cut post-processing flood fills** (M). Three serial flood fills still take about 4.2 s
  (`docs/11-meshing-cpu.md:191-196`). A parallel connected-components pass checked against
  `_cellIsFull` under `CHESHIRE_SEGMENT_CHECK` keeps the result exact. The solid-angle pass
  (2714 ms) is already OpenMP and must keep its summation order.
- **s-t graph build: measure the split first** (M). The 24.6-26.1 s bucket holds the GPU vote
  kernels (about 11-15 s), serial host packing (about 2.3 s), facet weights and edge recording. The
  serial CSR layout, about 3-4 s (`hip/port/meshing_csr/MaxFlow_CSR.hpp:192-233`), is billed to the
  cut. Add per-phase timestamps, then parallelise under `CHESHIRE_MAXFLOW_CHECK=1`.
  **2026-09-24, step 6h (docs/04):** the facet weights, 33 s on house-pc, computed once per interior
  facet with each circumsphere centre once per cell, checked entry by entry against getFaceWeight.

### Texturing CPU

- **Re-profile the node, then pick** (L). What remains:
  - image loads, about 26 s of I/O
  - the rest of the UV unwrap: 8.56 s on the RX 9070 box, 17.3 s on the i3
  - the EXR write
  - Assimp's mesh load, about 9 s. It is kept on purpose for non-OBJ input, but an OBJ fast path
    is possible.

  Source: `docs/04-validation.md:783-784`. The "UV generation ~53 s" label at `:515` looks wrong,
  so the order of work is unknown until the profile.
  **Profiled 2026-09-24 (False Door, 884 views, RX 9070 box, `CHESHIRE_GPU_TEX_LOG=1`): the node
  is image loads.** Every pass re-reads the cameras that contribute to its atlases, and the loads
  were 443 s of the first 486 s pass and 600-640 s of each later 11-12 minute pass, against 30-90 s
  for upload, pyramids and rasterisation together. `CHESHIRE_LOAD_PROFILE=1` splits a load into the
  read, the second open for the exposure metadata, the exposure multiply and the conversion to
  sRGB, which is where the fix will come from.
  **Done 2026-09-24 (6a, 6c, 6e; docs/04 "texturing was loading images too"):** the read was
  1.79 s of a 2.01 s load because four read-ahead threads shared OpenEXR's pool; decoding on the
  read-ahead thread halved the first pass (486 to 243 s). What is left is the disk: 60 GB per pass
  at 283 MB/s on this box's SATA SSD, so the lever is now the number of passes (atlas slots per
  pass are VRAM-bound) or bytes per image.
- **computeTrisCamsFromPtsCams** (M). createCharts spends 2.44 s here serially, plus about 2.96 s
  in the projection loop (`docs/10-gpu-texturing.md:147-150`, `mesh/Mesh.cpp:2076-2097`). Filling
  the list by index keeps it exact. The gain is at most about 5 s on the engine bay.
- **Large sets: cost is atlas count times camera count** (L). False Door texturing took 5022 s: 13
  passes over 839 cameras for 51 atlases, where upstream's rule of 9 atlases per pass would have
  made 6 (`docs/04-validation.md:915-919`, `scripts/apply_hip_patch.py:884-904`). Profile with
  `CHESHIRE_GPU_TEX_LOG`, then choose between fewer passes and reusing decoded images.

### PrepareDenseScene and DepthMap host work

- **PrepareDenseScene I/O** (L). The node is bound by JPEG decode plus OCIO and by the EXR write.
  On house-pc the split is read 50.6, undistort 36.5 and write 94.7 thread-seconds
  (`docs/04-validation.md:853-855`), and Rubble spent 3363 s in this node. First decide whether
  this is Cheshire's work at all. If it is, output must stay at 107/107 byte-identical EXRs.
  **2026-09-24, step 6f:** the EXR write at ZIP level 1 (30 % less write CPU than level 4, 1.4 %
  larger, same pixels; `CHESHIRE_PDS_EXR_COMPRESSION=method[:level]`).
  **2026-09-24, step 6n:** the JPEG read measured first: decode 11 %, the colour conversion 48 % and
  the alpha-channel pass 27 %, both OpenImageIO copying full float images. The direct read fills
  colorconvert's own per-row scratch lines from the 8-bit pixels and applies the same processor:
  107/107 EXRs byte-identical, read 139 to 67 thread-seconds, the node 28.1 to 19.1 s on the RX 9070
  box (`CHESHIRE_READ_DIRECT=0` restores upstream). House-pc numbers with the next Linux bundle.
- **CheshireEXR for the reads** (L). A GPU decoder for PrepareDenseScene's EXRs, output identical to
  OpenEXR's (docs/20): ZIP/ZIPS/RLE/NONE scanline files, one thread per chunk inflating with zlib's
  checks, bit-identical floats on 261 generated files (every half bit pattern, 6000x3376 RGBA) and
  no mutated file decoded differently, checked on the host. Not yet run on a card. First decide
  whether it is the lever: profile a house-pc Texturing pass and DepthMap chunk
  (`CHESHIRE_LOAD_PROFILE=1`, `CHESHIRE_EXR_PROFILE=1`); on the RX 9070 box Texturing is disk-bound
  and a decoder cannot help there. Then `cheshireexr_gpu_check`, and a switch in front of
  `cheshireReadExr`. **Step 6m (2026-09-24):** DepthMap's loads decoded into device memory,
  `CHESHIRE_DEPTHMAP_GPU_EXR=1`, off by default: CheshireEXR's output feeds 6d's downscale kernel on
  the decoder's stream and the mipmap is filled from there, so the CPU inflate, the host copy and the
  324 MB upload per image go. Files outside the direct reader's scope and a VRAM budget too small
  for a decoder fall back to the host path. **RX 9070:** exact everywhere (101 of 101 files in
  `cheshireexr_gpu_check`; depth maps byte-identical, 12 of 12 on mini6 and 96 of 96 on a 48-view
  False Door chunk). Speed follows the chunk count: on ZIPS (3376 chunks) that chunk's loads dropped
  from 30.5 to 9.4 s, but on ZIP level 1, what PrepareDenseScene writes now, it is about 5x slower
  than the host, so the loader now leaves files with fewer than 1024 chunks to the host
  (`CHESHIRE_DEPTHMAP_GPU_EXR_MIN_CHUNKS`) and the switch can never slow a load. Per megapixel the
  GPU on ZIPS is twice a CPU thread on the RX 9070 box (118 against 55 MP/s) and level with the CPU
  on bench-pc's RX 5500 XT. **Deciding test on the RX 9070 box (2026-09-25,
  `scripts/exr_layout_test.py`, a 48-view False Door chunk): a wash.** Everything was exact: 96 of 96
  maps byte-identical four ways, 104 of 104 images identical under the check. Writing ZIPS cost the
  same time and 6.3 % more disk. The GPU path saved 4 s of loads and 24 s of CPU per chunk (329
  against 334 s, about 1.5 %), because loads are only about 3 % of that node on 12 threads. Merged
  into main off by default on 2026-09-25 (the fold-in before the full hardware round), so the s10
  Linux bundle carries it. **Across three boxes** (DepthMap, device path against host): 1.5 %
  faster on the RX 9070 box, 1.9 % slower on bench-pc (FX-8120 + RX 5500 XT; 20 % before the decoder fix below), 8.5 % faster on house-pc
  (i3-4330 + RX 6750 XT, an engine bay A/B), all exact. It stays an off-by-default experiment with no ZIPS output
  option. Open on bench-pc: the in-node decode is 4-6x slower than standalone with no spills, and
  with the check on a good file came back `Corrupt` near the VRAM cap. With per-image timings and a
  log line per `Corrupt`: after the check's first spill every device decode in the process failed,
  fresh buffers and new decoders included (device- or runtime-wide, HIP 6.2 Windows gfx1012), and the
  in-node cost is the file reads and the wait for two decoders, not decoder setup. The loader now
  logs a device diagnosis (copy-engine vs kernel view of the uploaded file) and switches the device
  decode off for the rest of a process that hits it; the check no longer uses device memory. Run 2
  (host-side check): 132 of 132 identical, no spills, no `Corrupt`; the decode runs at standalone
  speed for the first batches and 10x slower once the device cache fills the card (likely WDDM
  placing reallocated buffers in system memory), so the decoders are now kept for the process,
  allocated at the first batch, with per-batch free-VRAM logging. Run 3 (2026-09-26) confirms it:
  decode 0.21-0.46 s per image through all 24 batches, 54.6 s summed against 216-228 s, the node
  837 s against 821 s on the host path (was 982 s), 96 of 96 maps identical. The check mode's
  heap corruption on Windows is fixed, and so is the GPU check's throughput mode, which counted
  failed decodes (an out-of-memory at 8 threads on the RX 5500 XT printed 25.5 images/s and PASS).
- **CheshireJPG for the reads** (L). **In, off by default, 2026-09-25** (step 6r, `CHESHIRE_GPU_JPEG=1`): exact on four cards and both backends, but no wall-clock gain on any box (docs/04), so it stays opt-in; FeatureExtraction's read only if a measurement puts the decode on that node's critical path. The GPU JPEG codec exists (docs/19): a baseline decoder and
  encoder in HIP compute kernels, not VCN, so Windows and RDNA1 are covered, identical to
  libjpeg-turbo on 88 of 89 camera files (the 89th is damaged and handed back) and on 833
  synthetic encode/decode cases, checked on the host backend. **RX 9070, Windows (2026-09-24):**
  `cheshirejpg_gpu_check` 201/201 identical (41 photographs at 4032x3024), decode 31.5 ms against
  libjpeg-turbo's 57.8, encode 9.0 against 36.5. But throughput stops at 48 images/s from two
  threads, because every Codec shares the default stream; libjpeg-turbo reaches 109 at 12 threads.
  A stream per Codec with pinned async copies (docs/19), checked on the host through a deferred
  runtime with negative controls, fixed that: measured on the RX 9070 it scales to about 150
  images/s from eight threads, ahead of libjpeg-turbo at every count (124 against 58 at four
  threads, 148 against 116 at twelve), still 201/201 identical. Order: identity on the RX 6750 XT
  and RX 5500 XT; profile the ceiling; then PrepareDenseScene's read behind a switch, held to
  107/107 byte-identical EXRs; then FeatureExtraction's loads. After 6n the decode is about 60 of
  the read's ~180 ms per 12 MP photo, so this is the second lever there, not the first.
- **DepthMap host image loads** (M). About 30 % of the 41-view run is host time, and twelve
  parallel loads finish at roughly one per 0.5 s (`docs/05-performance.md:27-31`). Add a per-phase
  split in the style of `CHESHIRE_PDS_PROFILE` to tell a serial section from 6-core saturation.
  **2026-09-24, 6d:** the process downscale on the device, byte-identical after two fusion barriers
  (docs/04). **Done 2026-09-23 (steps 5t-5z, docs/04 "the depth-map node was loading images").** The
  per-file profile found the host downscale after every read; tour order, once-per-batch loads,
  the direct EXR reader, the exact downscale and chunks of 48 took the 884-view node on house-pc
  from 395 to 143 min. `CHESHIRE_EXR_PROFILE=1` and `CHESHIRE_LOAD_PROFILE=1` are the split.

### Rides the same rebuild

- **Bridge counts camera mipmaps at half size** (S). Step 5f divides by 2, but `CudaRGBA` is
  already the 8-byte half4 (`scripts/apply_hip_patch.py:3011-3016`). So CUDA and Windows-native
  runs read 372 MB where Linux emulation reads 744 MB. Drop the `/ 2` and fix the docs lines listed
  under Stale text.

Parked items from this group are listed under Parked and exploratory.

## 0.3.5

**Released 2026-09-27** (tag v0.3.5 at c7bd354; docs/releases/0.3.5.md). Carried to the next release:
bundle adjustment on the device, the QR default (the user's call; QR passes the SfM gate), GPS
pairing's validation on the drone set, and the cross-pipeline median difference the mesh gate found.

GPS image pairing, reconstruction quality, and the first SfM work on the GPU. This was 0.3.4 in
the earlier proposal.

- **Reconstruction-quality gate** (L). **SfM part done 2026-09-25** (`scripts/quality_gate.py`; docs/04: today's defaults pass against upstream-equivalent SfM on 41 views and the engine bay, resolution about 0.01-0.1 %). Mesh part done 2026-09-26 (`scripts/mesh_distance.py`, `quality_gate.py mesh`; docs/04), and run against upstream Meshroom 2023.3 on the engine bay the same day (GTX 1080 Ti): PASS, Cheshire's median p95 1.117 % against upstream's own spread of 1.2225 %. Open: the cross-pipeline medians sit about 30 % above upstream's own (a systematic 0.05 % of the diagonal; AliceVision 3.2 against 3.4, or Cheshire's non-bit-identical SfM defaults). No gate measures quality today: `verify_end_to_end.py`
  checks outputs, provenance, port markers and self-check verdicts
  (`scripts/verify_end_to_end.py:300-330`). Build a script for landmark count, mean reprojection
  error, poses and mesh-to-reference distance on mini6 and the engine bay. Take the thresholds from
  measured run-to-run spread. docs/17 needed n=10 per leg because SfM varies
  (`docs/17-svd-nullspace.md:131-136`), so if 0.3.4 makes SfM reproducible, the repeats get cheaper.
  The same gate would serve an optional DepthMapFilter STRICT threshold study (M,
  `docs/08-gpu-depth-map-filter.md:54-56`).
- **QR nullspace default** (S). QR has shipped opt-in package-wide since v0.2.18 (f5bde79; first in
  the RDNA3/RDNA4 half of v0.2.17.1), after a ten-run study found -165 landmarks (p 0.0008) and
  +0.0024 RMSE (p 0.032) (`docs/17-svd-nullspace.md:126-127`). Flipping the default is the user's
  decision and waits for the quality gate. **The gate exists now and QR passes it** (engine bay,
  n=10 per leg: landmarks -0.035 %, p 0.41; RMSE +0.009 %, p 0.80; poses and geometry within the
  baseline's own spread; `build/quality/eb-cheshire-vs-qr.md`, docs/04). What is left is the user's
  call. Needed either way:
  - ~~fix `CHESHIRE_QR_NULLSPACE=0` turning QR on~~ (done by 6q: `::cheshire::env::flag`)
  - give the base e2e config a QR check if the default flips
  - decide the 5-point solver's QR with it (step 9j, `CHESHIRE_QR_NULLSPACE5`). So far it has two
    runs per leg against controls (docs/04); the ten-run gate has not run on it
  - ~~record the drone-set A/B~~ (in docs/04, "A 444-photo drone survey": 29 of 1051 pairs either
    way)
- **"Nullspace SVD" is the same item, not separate work.** README roadmap item 6 holds the SVD
  "until the quality measurement exists" (`README.md:403-412`). That measurement was done, and the
  QR path it concerns is the one above. The over-determined branch and the spherical solver stay on
  the SVD (see Not planned).
- **Bundle adjustment on the device** (L; the first SfM work on the GPU). The scouting step of
  "Upstream's next pipeline" below found that SfMExpanding, StructureFromMotion's replacement, runs
  the same `BundleAdjustmentCeres` with the same cost functions, so this carries over to the new
  pipeline and is no longer waiting on it. StructureFromMotion is
  the one heavy node that has never touched the GPU, and bundle adjustment is where its time goes:
  63 % of SfM on the engine bay (50.9 s of 92 s: Jacobians 25.1 s, linear solver 13.1 s, per-solve
  bookkeeping 11.0 s; `docs/04-validation.md:750-756`) and 733 s of the 1498 s False Door replay
  (Jacobians 421 s, linear solver 304 s; `docs/04-validation.md:1052-1053`). Ceres' own GPU
  solvers are CUDA-only, so this is our loop, not a Ceres option, and it serves AMD and NVIDIA
  alike. In order:
  1. Jacobians on the device, after the 0.3.4 analytic-Jacobian item, whose hand-written
     derivatives are exactly what runs there: residuals and derivative blocks per observation on
     the GPU, handed to the solver in Ceres' block structure, with a check mode against autodiff
     on the host as for the CPU item. This is the 49 %, and it is embarrassingly parallel.
  2. The Schur solve on the device, only if the profile after step 1 says it is the wall: a
     preconditioned CG on the reduced camera system. At 884 views that system is a few hundred
     poses, where Eigen's factorisation keeps up with CHOLMOD (`docs/04-validation.md:1055-1057`),
     so this may never be needed below thousands of poses.

  Not global SfM (it changes the geometry; every published pose comparison is against
  incremental). It cannot be byte-identical to autodiff, so it ships off by default behind the
  quality gate, like the CPU item. Incremental SfM stays sequential (resect, triangulate, BA); only
  the inner loops move, so the ceiling is the BA share of the node, not the node.
- **Env switches that `=0` turns on** (M). **Done 2026-09-25 (step 6q, `cheshire/env.h`; docs/04).** About 13 behaviour switches and about 15 check, log and
  profile flags test only whether the variable is set, and four parsing styles coexist (e.g.
  `scripts/apply_hip_patch.py:1017, :2799`). Route them all through one helper, then do a full
  rebuild and re-gate. Do this before flipping any default.
- **GPS-radius image pairing** (M). **Steps 2 done 2026-09-26** (6w, `CHESHIRE_GPS_PAIRING_RADIUS`, paired as the ninth binary; mechanics checked on the 41-view monstree set, docs/04). Step 3 needs the drone photos again: they are no longer on house-pc. On a 444-photo DJI survey, the vocabulary tree proposed
  partners a median 214 m apart and SfM placed 49 of 444. Upstream has no GPS mode
  (`imageMatching/ImageMatching.cpp:31-43`), but it has `ImageInfo::getGpsPositionFromMetadata`.
  Measured on the exhaustive rerun (docs/04, "A 444-photo drone survey"): the real pairs sit a median
  29 m apart, 99 % within 56 m; an 80 m radius (5.4x the shot spacing) proposes 9,071 pairs, 9.2 % of
  exhaustive, and catches 2,376 of 2,377 verified pairs (the last is 302 m away, a false match).
  Steps:
  1. The exhaustive house-pc rerun is the baseline: 444/444 views, 2,377 verified pairs.
  2. Add an opt-in mode in `aliceVision_imageMatching` with a fallback for views without GPS, paired
     as the ninth binary.
  3. Validate on views placed and on pair count (about 5-8k against 98,346).
- **GPU matcher self-check** (S, or M with the filter check). **Matcher part done 2026-09-26** (`CHESHIRE_GPU_MATCHER_CHECK`, in the gate's verify configuration; mini6: 975 of 975 sampled queries identical to upstream's brute force). DepthMapFilter part done the same day (`CHESHIRE_GPU_FILTER_CHECK`: 6 of 6 cameras identical in both buffer modes). The matcher is the only port with no
  `*_CHECK` (`hip/port/gpu_matcher/gpuMatcher.cu:265-370`). Add a sampled CPU comparison, which can
  be exact because uint8 distances are integers. The DepthMapFilter vote pass has no check either
  (`scripts/apply_hip_patch.py:637-655`).
- **Exact mode for compare_depthmaps.py** (S). **Done 2026-09-26** (c472070: per-view decoded-pixel difference counts, `--mode exact`, bridge_matrix uses it). It prints 0.0000 for anything under 5e-5 and still
  applies the strict 98 % bar (`scripts/compare_depthmaps.py:67,71`). As a result
  `scripts/bridge_matrix.py:50-59` can report a sub-5e-5 difference as bit-identical. Add
  decoded-pixel counts and make PASS/FAIL selectable.

## 0.3.6

**Released 2026-09-28 as v0.3.6** ([notes](releases/0.3.6.md)): Meshroom 2025.1 support, the GPS
AltitudeRef fix, the tooling debts. All four packages passed the full gate through Meshroom 2025.1 and a
mini6 check through 2023.3 on the RX 9070, RX 5500 XT, RX 6750 XT and GTX 1080 Ti: 105 runs, none failed
(docs/04). Still open from this list: the mesh gap's cause (low priority), upstream's new pipeline timed,
and the AC-RANSAC device loop (a candidate for 0.3.7 beside the bundle-adjustment loop).

Started 2026-09-27. **Headline, decided the same day after the BA findings below: Meshroom 2025.1
support.** Meshroom 2025.1.0 (2025-08-18, AliceVision 3.3.0, plugin architecture, Python bindings) has
been the current release for a year while Cheshire pairs only into 2023.3; the "Meshroom 2025.x" item
in "Packaging and platforms" moves here. Bundle adjustment: the exact host win considered, cost functions kept across rebuilds, was
measured at about 2 % and dropped (docs/notes/ba-device-plan.md); a bundle-adjustment loop of Cheshire's own is 0.3.7's headline
(docs/notes/ba-device-plan.md). Decisions that day: **the QR nullspace stays opt-in** (the user's call, with QR
passing the SfM gate); GPS pairing is validated on a public survey, OpenDroneMap's "zoo" (CC0 1.0,
524 photos from a fixed-wing mapping flight, GPS in every EXIF), since the DJI set is gone.

- **Meshroom 2025.1** (M, the headline; in progress). **Windows, 2026-09-27** (docs/04): the 0.3.5
  package pairs into Meshroom 2025.1.0 as it is. All nine paired nodes pass the option check, the
  photogrammetry template runs the same twelve nodes, and mini6 ran end to end with 7/7 ports. Three
  things differed, none of them in the package:
  - **Two `meshroom_batch` bugs broke the gate harness.** `--cache` is dropped on both platforms:
    `executeGraph` saves an unsaved graph to a temp project and the cache follows it, the Meshroom
    #2174 symptom. The Windows start-up script re-launches the executable with `os.execv`, so the
    process the harness waits on ends in half a second. The harness now uses `--save` and presets
    `ALICEVISION_LIBPATH`.
  - **The 2023.3 DepthMap override finds no compiled node,** since 2025.1's node descriptions are
    source in `aliceVision/share/meshroom/aliceVision`. A 2025 override (`DepthMap.2025.py`) wraps
    Meshroom's file, kept as `DepthMap.py.meshroom`, and gives chunks of 48 views.
  - **Unpairing said "restored" over a binary a running node still held.**

  **The full Windows gate passes on 2025.1:** mini6 15 of 15, 41 views base and verify.
  - **Meshroom 2025.1 raised two RANSAC defaults.** FeatureMatching `maxIteration` went from 2048
    to 50000 and SfM `localizerEstimatorMaxIterations` from 4096 to 50000. The 41-view base went
    from 348 s to 483 s. The host AC-RANSAC now costs 35 s of geometric filtering against 10 s of
    GPU matching, and triples resection.

  - **The Linux gate passes on 2025.1 too:** house-pc, mini6 15 of 15, 41 views base and verify.
    `--cache` is dropped there as well; Linux has no re-launch.
  - **The house-pc app moves to 2025.1 for new jobs** (the user's call). Existing jobs stay on 2023.3
    via each job's recorded Meshroom. There is a "RANSAC iterations" option for the old counts.

  - **The Windows CUDA gate passes on 2025.1:** bench-pc's GTX 1080 Ti, mini6 15 of 15, 41 views
    base and verify.

  - **All four v0.3.6 packages gated on 2025.1**, the Linux CUDA bundle included, after a card swap put
    the GTX 1080 Ti in house-pc. The README covers pairing 2025.1, `--save` and the RANSAC limits.
- **AC-RANSAC under Meshroom 2025.1's iteration counts** (M-L, found 2026-09-27, docs/04). Every
  hypothesis is a 7-point (or P3P) solve plus a residual pass and a sort over all matches, which is
  independent per hypothesis and suits the device. **Engine bay measured 2026-09-27** (docs/04):
  - Geometric filtering: 21 s at 2048 iterations, 488 s at 50000 (22.8x for 24.4x the iterations,
    so AC-RANSAC runs nearly its whole budget). FeatureMatching: 69 s to 531 s.
  - SfM: 40 s to 75 s.
  - The reconstruction is the same: 107 poses either way, landmarks within the unseeded spread,
    13 % more weak pairs verified.

  **False Door measured the same day:**
  - Geometric filtering: 105 s to 2234 s. FeatureMatching: 8 to 44 minutes.
  - 72 % more pairs verified, then 830 of 884 views placed (twelve 2048-iteration runs: 815-833)
    with 5 % fewer landmarks.

  2025.1's budget buys nothing on either set. The house-pc app has a "RANSAC iterations" option
  for the old counts.
- **Bundle adjustment on the device** (L; moved to 0.3.7's headline; the entry in 0.3.5 above). Step 0 first:
  profile SfM again on today's defaults. The shares that entry quotes (Jacobians 25.1 s of 92 s on
  the engine bay, 421 s of the False Door replay) predate 5m-5r, which cut the Jacobian phase about
  3x (41 views: 13.0 s to 4.3 s). Whatever dominates now, Jacobians, the Schur solve or the
  per-solve bookkeeping, decides what moves to the device. **Step 0 done 2026-09-27** (sfmbench, today's defaults,
  `build/sfmbench/bench.jsonl` p036-*). False Door, 884 views, 1498 s: bundle adjustment is 82 % of the
  node by the log's clock. Inside it: Jacobians 313 s (21 % of the node), linear solver 207 s (14 %),
  problem build + Ceres preprocessor + teardown 183 + 120 + 30 s (22 %), residuals 55 s. Outside it:
  resection 128 s, loading 60 s, triangulation 44 s. Engine bay, 107 views, 46 s: Jacobians 4.4 s,
  linear 8.1 s. So the work is two parts, each about a fifth of a large set's SfM: (a) residuals and
  Jacobians on the device, as planned; (b) the per-solve bookkeeping on the host, rebuilding and
  preprocessing the Problem at every solve. 5r keeps a Problem alive only while every landmark is
  active and there are at most 100 poses, which a local-BA run of 884 views rarely is. Small sets
  gain little either way.
- **The mesh gate's median gap** (M, in progress). Cheshire's meshes sit a systematic 0.05 % of the
  diagonal from upstream Meshroom 2023.3's, beyond upstream's own run-to-run spread. The first test
  is Cheshire with its non-bit-identical SfM defaults at upstream's (`CHESHIRE_BA_JACOBIANS=autodiff`,
  `CHESHIRE_BA_PERSIST=0`, `CHESHIRE_SFM_TASK_SEED=0`) against the same two upstream meshes. If the
  gap stays, it is AliceVision 3.2 against 3.4, or something else not yet named. **Run 2026-09-27: the gap stays** (medians 0.0022-0.0025 either way, both about 1 degree from
  upstream's frame; docs/04). **Placed the same day:** Cheshire's dense stages on upstream's own SfM
  land as close to upstream as upstream's two runs are to each other (medians 0.0015 on the same SfM),
  so the gap is the SfM of the AliceVision base (3.4 `develop` against Meshroom 2023.3's 3.2), not
  Cheshire's switches or its dense stages. Open, low priority: which 3.2-to-3.4 SfM change, with the
  automatic end-of-SfM transform the first suspect.
- **GPS-radius pairing on a real survey** (M). The zoo set: vocabulary tree (Meshroom's default
  above 200 photos), exhaustive, and GPS radius, compared on views placed, pairs proposed, verified
  pairs caught, and time. **Done 2026-09-27** (docs/04): it found a bug first (a missing
  GPSAltitudeRef hid every photo's GPS; fixed in 9e1562c). Then 200 m placed 521 of 524 views like
  exhaustive, with 98.9 % of its verified pairs from 11 % of the pairs, while the vocabulary tree
  placed 90. The house-pc app has a "GPS pairing radius" option.
- **Tooling debts** (S each, from "Packaging and platforms" below): `CHESHIRE_POPSIFT` defaulting
  OFF in the HIP build scripts; the end-to-end gate gaps; `CHESHIRE_BACKEND=auto` on NVIDIA boxes;
  the patch export's missing files; `verify_packages.py` revived or retired. **Scripts done
  2026-09-27** (docs/04, "0.3.6: tooling debts"): the PopSIFT default, the gate gaps, the Linux
  launcher's `env.sh` order, `verify_packages.py` retired. Open: the patch export, and recording the
  package's backend at pair time.
- **Upstream's new pipeline, timed** (M, optional). Step 2 of the section below: a build with USD and
  a Meshroom from `develop`, and the new SfM chain against the legacy one on 41 views and the engine
  bay. **Done 2026-10-01**, stock and with our build (the section below, step 2).

## 0.3.7

**Released 2026-09-30 as v0.3.7** (built at 3104a30; all five card gates passed, docs/04).

Started 2026-09-28. **Headline: Grin, a bundle-adjustment solver of Cheshire's own** (XL), decided in 0.3.6
after the step-0/A1/B1 measurements (docs/notes/ba-device-plan.md). Bundle adjustment is 82 % of a
large set's SfM, and nearly all of it sits in Ceres' generic machinery rather than in the arithmetic.
That machinery is the per-block evaluation around our analytic Jacobians and the per-solve problem
build, preprocessing and teardown. Neither a device `Evaluate` inside Ceres nor more persistence
reaches it. The design is in docs/notes/ba-own-solver.md; the steps, each a go/no-go:

- **Step 0: where the time is, per solve** (S). **Done 2026-09-28** (design note):
  - On the False Door, bundle adjustment is 675 of SfM's 1140 s.
  - 89 % of it is 29 sparse-Schur solves of over a million residual blocks. Within those, 47 % is
    problem build, preprocessor and teardown, and the elimination runs on Ceres' dynamic-size path.
  - The 860 pose refinements are 2.5 %.

  First target: the large sparse solves.
- **Step 1: shadow mode** (M). **Done 2026-09-28** (09f87f9). The solver walks the
  `ceres::Problem` AliceVision builds and calls each block's own cost function, so it evaluates
  Ceres' numbers.
  - `CHESHIRE_BA_SHADOW=1` runs it beside Ceres on a copy of the parameters, in every solve of a real
    run, and logs both iteration traces.
  - Ceres still drives the reconstruction.
- **Step 2: the solver on the host, Ceres-faithful** (L). **Done 2026-09-28**, in shadow mode:
  - Ceres' iterates to rounding on 41 views (68 of 68 solves), the engine bay (140 of 140) and the
    False Door (916 of 920). The rest are line searches decided at the rounding floor, and an
    ill-conditioned solve.
  - 172 s against Ceres' 487 s on the False Door's solves.
  - Bit-identical for any thread count.

  Levenberg-Marquardt with Ceres' own
  strategy: trust-region radius updates, Jacobi scaling, step acceptance and termination tests, and
  the Huber corrector as Ceres applies it. Landmarks are eliminated by Schur complement, with the
  reduced camera system solved by dense Cholesky or sparse Cholesky as AliceVision chooses.
  - Checked iteration by iteration against Ceres on the dumps.
  - The goal is the same iterates to rounding, so that validation is a comparison and not a
    statistical argument.
- **Step 3: in SfM** (M). **Done 2026-09-28: the default** (`CHESHIRE_BA_SOLVER=ceres` for Ceres).
  - The quality gate passes on 41 views, the engine bay and the False Door.
  - Bundle adjustment: 6.1 s against 21.4 s, and 8.5 s against 24.3 s.
  - SfM is reproducible on every set with no deterministic mode.
  - Found on the way:
    - Ceres' `DENSE_QR` for the pose-only refinements, now matched.
    - Two data races in upstream's parallel resection, fixed as step 7c. 7c missed one case, two
      views of one rig frame in a group; fixed as step 17b (2026-12-10, docs/04-validation.md).
      7c's report sections came out in thread order; in group order since step 17c (2026-12-12).
  - The False Door (five cameras) is reproducible too, since 2026-09-29. The last difference was the
    solver's `DENSE_QR` column order, taken from Ceres' address-ordered block list; step 7d's stage
    digests (`CHESHIRE_SFM_DIGEST=1`) found it (docs/notes/ba-own-solver.md).

  The original plan: `CHESHIRE_BA_SOLVER=cheshire` for the problems the solver covers:
  projection residuals, the pose and intrinsics manifolds, constant blocks. Ceres takes the rest
  (rigs, mesh points, depth, constraints, priors). Gated by the SfM quality gate on 41 views, the
  engine bay and the False Door, then time.
- **Step 3b: the solve built from the SfM data directly** (M). **Done 2026-09-29** (step 7e,
  `CHESHIRE_BA_DIRECT=0` to turn off):
  - No `ceres::Problem` per solve. The camera blocks go through upstream's own functions into a small
    Problem, and the landmarks and observations become the solver's rows.
  - The same bytes as the Problem path: every solve on 41 views and the engine bay
    (`CHESHIRE_BA_DIRECT=check`), and whole runs on all three sets.
  - False Door: 1340 s → 787 s, on the same trajectory. Build 218 s → 11 s, teardown 40 s → 0, and
    bundle adjustment 529 s → 356 s.
- **Step 4: the device** (L). Residuals, Jacobians and the per-landmark Schur blocks on the GPU; the
  reduced system on the host first. Byte for byte the host's result, like 3b (plan in the design note).
  - **4a, the profile** (2026-09-29). `CHESHIRE_BA_PROFILE` logs one line per solve with the phases.
    - On the False Door, 315 of 352 s are the 33 solves of over a million rows. The per-row and
      per-landmark work is 263 s of that: evaluations 122, elimination 57, passes over the
      Jacobian 42, vector passes 42.
    - The sparse factorisation (40 s) stays on the host.
    - The Windows host rounds the rotation and the 3x3 inverse with FMA (Ceres' and Eigen's
      headers, parsed before the pragma), which 4b removes.
  - **4b, the host without FMA** (2026-09-29). `baArith.hpp`: the rotation (its part per pose once
    per pose), the fused projection, the loss, the corrector and the 3x3 inverse, shared with the
    device.
    - Bit for bit Ceres' and Eigen's formulas without contraction, over 2 M test cases.
    - New digests: 41 `801d1fb7…`, engine bay `814ae0d5…`, False Door `a5cc8437…`.
    - Quality gate as in step 3: 41 WARN (landmarks, zero spread), engine bay PASS.
    - A Jacobian evaluation of the large solves takes 55 ms against 84 ms. The False Door took 511 s,
      mostly because its trajectory changed (268 large iterations against 562).
  - **4c, the device** (2026-09-29, step 7f, `baDevice.cu`). The default for the solves of at least
    a million rows; `CHESHIRE_BA_DEVICE=0` for the host alone, `=check` to compare every solve.
    - Evaluation, the passes over the Jacobian, the landmark elimination, the assembly of the reduced
      system in the host's order, and the back-substitution run on the device. The factorisation
      stays on the host.
    - The host's bytes: every checked solve the same (41 views 29/29, engine bay 35/35), and the
      False Door's whole run gives the host's digests.
    - False Door, same build back to back: SfM 594.7 s → 543.6 s, bundle adjustment 141.3 s → 93.0 s.
    - **The setup**, the same day: the device's per-solve setup about halved (parallel tables, no
      zero-fills, records in 256 units, rows uploaded alongside, device memory kept across solves),
      and the solver's own setup from 0.63 to 0.35 s on the largest solves. The default threshold is
      now 200,000 rows. False Door, back to back on an idle box: bundle adjustment 121.8 s (host) →
      68.0 s, SfM 541 s → 483 s, the same output.
    - Next: the vectors on the device; the factorisation; the CUDA build.
  - **4d, the vectors on the device** (2026-09-29). With the device, the minimiser's vectors stay
    there. A state keeps only its camera part on the host as well. An iteration moves the camera
    parts, the reduced camera system and single numbers.
    - The sums keep the host's blocks and order.
    - The device hands S over in the sparse factorisation's order. The host's pass there had left
      OpenMP's threads spinning beside the single-threaded factorisation (15.7 s against 10.7 s).
    - The same bytes on all three sets and in every check.
    - False Door, back to back on an idle box: bundle adjustment 67.5 s → 52.6 s, SfM 467 s → 451 s.
    - Next: the factorisation, the elimination, the per-solve setup; the CUDA build.
- **SfM around the solver** (2026-09-29, docs/04 "OpenMP's threads after a parallel region").
  - **7g:** incrementalSfM's OpenMP threads sleep at once after a parallel region, on Windows (the
    runtime's default spins them 200 ms). False Door 523 s → 498 s, the same output.
  - **7h:** `CHESHIRE_SFM_PROFILE=1` prints the phase profile. On the False Door the solver is now
    17 % of the reconstruction. Around it:

    | phase | time |
    |---|---|
    | resection | 88 s |
    | the passes after each solve | 62 s |
    | the colours | 55 s |
    | triangulation | 47 s |
    | the features' read | 42 s |
    | the next-views scoring | 37 s |
    | the local-BA graph | 37 s |

  - **7i-7m**, each exact (docs/04):
    - the colours' view assignment in one pass;
    - a track-id mask in place of million-node sets in the next views, the resection and the graph;
    - triangulation without critical sections;
    - the full passes after each solve on every core;
    - the graph's states on every core.

    False Door 436-448 s → 284 s, the same output.
  - Next: the features' read (46 s), resection's and triangulation's arithmetic, the colours' reads.

Beside it, both moved to 0.3.8: AC-RANSAC's hypothesis loop on the device, and PrepareDenseScene on
four-thread hosts.

## 0.3.8

**Released 2026-10-01 as v0.3.8** (built at e8cd509; all five card gates passed, docs/04).

Started 2026-09-30, in the user's order: the fixes 0.3.7's round turned up and SfM's remaining CPU time
first, then AC-RANSAC's hypothesis loop and PrepareDenseScene on four-thread hosts.

**The fixes:**

- **The UNTESTED lists, where no release can skip them** (S). **Done 2026-09-30.** `bundle_windows.py`
  writes `gpu/<family>/UNTESTED` from its own `VALIDATED` table (moved from `assemble_bundle.py`, which
  no longer writes or re-zips), and the Meshroom launcher announces a listed target the way
  `cheshire-run.cmd` does. Checked by bundling 0.3.7's own inputs into a scratch folder: the two lists
  name the eight untested targets, and on the RX 9070 the launcher picks `rocm7.2/gfx12-generic` with
  no note, and prints the note once that target is listed.
- **`CHESHIRE_BACKEND=auto` follows the package** (S). **Done 2026-09-30.** auto runs the package when
  it matches the card: a CUDA package when an NVIDIA card answers `nvidia-smi`, an AMD package when
  none does. The Windows launcher knows a CUDA package by the `cudart64_*.dll` it bundles, and
  `meshroom-pair.sh` records the bundle's backend in each wrapper (`lib/libcudart.so*`). Checked:
  - the launcher, 9 of 9 cases with fake packages and a fake `nvidia-smi` (0.3.7's launcher fails
    the three CUDA ones);
  - house-pc's GTX 1080 Ti with the 0.3.7 CUDA and HIP bundles, paired into the gates' scratch
    Meshroom 2025.1: 6 of 6.

  At release, README and USING change with it: a CUDA package no longer needs
  `CHESHIRE_BACKEND=cheshire`, and paired runs name an untested target. Until then they describe
  the released packages.
- **PopSIFT's CUDA descriptor race** (M). In the 0.3.7 gate on the GTX 1080 Ti, two runs of the same
  photos gave the same keypoints, but one descriptor of about 970,000 differed on Windows, and one
  in each of four views on Linux. The one examined has the same bins at different magnitudes. The
  evidence is kept: bench-pc `C:/cheshire/e2e-037c-25-41/{base,verify}/MeshroomCache/FeatureExtraction`
  and house-pc `/data/tests/gate-037/lc25-41/{base,verify}/MeshroomCache/FeatureExtraction`. The fix
  must leave the HIP build's bytes as they are. **Done 2026-09-30** (docs/04, "0.3.8: PopSIFT's CUDA
  descriptor race"): `normalize_histogram` let the last block's spare warps normalise the last
  descriptor a second time; step 3e of `apply_popsift_patch.py`, which the CUDA builds now apply
  with `--fixes-only`. Four runs with the fixed library identical on the GTX 1080 Ti (the shipped
  one differed within three), and the HIP bytes unchanged on the RX 9070. At release: rebuild
  PopSIFT CUDA on both systems before AliceVision.

**SfM around Grin, continued** (each exact, so the digests stay; the False Door's SfM is 284 s at
0.3.7):

- the features' read (46 s). **Done 2026-09-30** (step 8a, a4ab8d1): `from_chars` on the whole file, the same
  bits; 42.5 s to 0.8 s for the False Door's features on 12 threads on Windows, measured on its own.
- the colours' image reads (about 37 s). **Done 2026-09-30** (step 8b, a4ab8d1): an 8-bit read where upstream
  round-trips through float, the same bytes; 2.3-2.5x on the colours of 41 views and the engine bay.
  False Door, back to back: SfM 307.8 s (0.3.7 bundle) to 240.9 s, features 44.1 to 0.84 s, colours 38.0 to
  14.4 s (the rest is the disk), the same digests. Next by the new profile: adjust 60.7 s, resection 42.1 s,
  triangulation 40.3 s, post-adjust 16.7 s, initial pairs 12.8 s, tracks 12.5 s (docs/04).
- the tracks (12.5 s). **Done 2026-09-30** (step 8c, e21ef52): TracksBuilder marks the features per (view,
  describer) instead of filling a `std::set`, and the pyramid runs its views on every core; the same
  digests, the engine bay's tracks 0.85 to 0.35 s. The False Door run waits for the next benchmark window.
- resection's and triangulation's arithmetic;
- inside Grin: the sparse factorisation (8.6 s) and the elimination (9.6 s) of the False Door's large
  solves, and the per-solve setup (about 13 s).

**Then:**

- **AC-RANSAC's hypothesis loop** (M-L). Meshroom 2025.1's defaults spend 21 s to 488 s
  of geometric filtering on the engine bay and 105 s to 2234 s on the False Door, for the same
  reconstruction (docs/04, 0.3.6). The user's order (2026-09-30): the exact CPU work first, then decide
  on the iteration default and the device port.
  - **Step 8d, done 2026-09-30:** a model whose NFA bound cannot beat the best so far skips the residual
    sort and the NFA scan (99.7 % of the models). Geometric filtering 36.8 to 18.8 s on 41 views at
    50,000 iterations, the same bytes (docs/15, docs/04).
  - **Step 8e, done 2026-09-30:** the epipolar residuals in one vectorised loop with Eigen's
    arithmetic, the same bits (7.86 G residuals checked); self-tested on first use. Geometric filtering
    18.9 to 16.35 s (docs/15, docs/04).
  - Left: `kernel.fit` 74.8 % of AC-RANSAC's CPU time, the bound 11.9 %, `kernel.errors` 6.1 %,
    sampling 4.4 %. What exact work can still reach is about a quarter. The solver's nullspace is
    several times faster through QR (`CHESHIRE_QR_NULLSPACE=1`, docs/17), but not bit-identical.
  - **Decided 2026-09-30:** the exact path stays the default and QR stays opt-in. The paired nodes keep
    Meshroom's RANSAC defaults: changing a default would make a paired 2025.1 run differ from a stock
    one for a reason that is not Cheshire's code. The faster 2023.3 counts (2048 / 4096; the house-pc
    app's default) should be a visible choice instead - a pipeline template with the two values in the
    graph, and the README's numbers. Not started. The device port is not pursued.
- **PrepareDenseScene on four-thread hosts** (M, measure first). **Measured 2026-09-30** on house-pc
  (docs/04, 0.3.8): all CPU, 930 s of the zoo job on the 0.3.7 CUDA bundle, and half of it the EXR
  compression. OpenEXR 3.1's zlib runs at 73 MB/s on that i3, libdeflate at 180.
  - **Step 8f, done 2026-09-30:** PrepareDenseScene's ZIP chunks deflated with libdeflate where OpenEXR
    is before 3.2 (the Linux bundles). The same pixels, checked against zlib and against the zoo job's
    0.3.7 files. On Windows the files are byte for byte OpenEXR 3.4's. The stage is 28 % faster on
    house-pc: about 930 to 670 s on the zoo.
  - **Step 8g, done 2026-09-30:** the undistortion on the device (CheshireRemap), the CPU loop's bits;
    on by default with four hardware threads or fewer. On house-pc it takes 15 % more off the stage,
    and the zoo chunk goes from 71.2 s (0.3.7) to 43.8 s with 8f. On the twelve-thread RX 9070 box the
    copies cost more than that CPU's loop, so it is off there. The Windows CUDA build met it at the
    0.3.8 gate: 4 of 4 images identical on the GTX 1080 Ti.
- **CheshireJPG: keep or revert** (decided 2026-09-30, the user: keep it). The GPU decode stays opt-in
  (`CHESHIRE_GPU_JPEG=1`, step 6r). It has never been faster: decoding is about 11 % of PrepareDenseScene's
  read, and neither the RX 9070 box nor house-pc's i3 gained from it. But off it costs nothing, the
  per-target `aliceVision_image.dll` it brought now also carries 8g, and the gate proves it exact on every
  card. Where it could matter later: PrepareDenseScene's chain on the device (decode, colour, undistort),
  so that 8g pays on many-thread CPUs too. That needs OpenColorIO's sRGB-to-linear conversion bit for bit
  on the device, and the upside is modest.

**Next (0.3.9):** Meshroom 2023.3's RANSAC counts as a visible choice - a pipeline template with the two
values in the graph, and the README's numbers for both.

## 0.3.9

**Released 2026-10-01 as v0.3.9**: 0.3.8's binaries, repacked with the Fast Ransac pairing (docs/04,
"The 0.3.9 release gate").

Started 2026-10-01.

- **The Fast Ransac templates** (S). **Done 2026-10-01** (95e5863, docs/04 "0.3.9: the Fast Ransac pipeline
  templates"). On Meshroom 2025.1 the pairing writes "Photogrammetry Fast Ransac" and "Photogrammetry Draft
  Fast Ransac": the installed stock templates plus two lines each, 2023.3's FeatureMatching `maxIteration`
  2048 and StructureFromMotion `localizerEstimatorMaxIterations` 4096 in the graph. `--unpair` removes them.
  The user's choices: Photogrammetry and Draft only (Object Two-Sides and the camera-tracking pipelines have
  several FeatureMatching nodes; "Experimental" has no StructureFromMotion node), names Meshroom can label
  cleanly. The gate runs the template by name (`fastransac`) and checks both values reach the nodes; `base`
  checks 50000 on 2025.1. Checked on the RX 9070 (Windows) and the RX 6750 XT (Linux): on both the template's
  depth maps are byte for byte the same card's Meshroom 2023.3 run. Measured with 0.3.8's binaries: 41
  views 378 s to 307 s, FeatureMatching 374 s to 117 s on the engine bay and 1779 s to 443 s on the False
  Door, the same views placed.
  - Released in v0.3.9: README and USING describe it, and the Windows zips were repacked with
    `meshroom-templates.ps1` beside `meshroom-pair.cmd`.

## 0.4.0

**Released 2026-10-02 as v0.4.0**: upstream's new SfM pipeline paired on Meshroom 2025.1 (docs/04, "The 0.4.0
release gate"; notes docs/releases/0.4.0.md).

- **The port** ("Upstream's next pipeline", step 3, below): 9a-9k in the packages, 9j opt-in.
- **The pairing** (step 4's first part, below): the eight nodes paired wherever Meshroom has its own
  `aliceVision_sfmExpanding` (2025.1: seventeen nodes), 9l for 2025.1's SfMBootStrapping, the option check's
  required-option refusal, and a node left to Meshroom getting Meshroom's binary back.
- **Photogrammetry Experimental Fast Ransac**, the third template.
- **The gate:** `experimental`, `fastransacexp` and `verifyexp` (the new pipeline under its own self-checks).

**Found by the gate: house-pc's RX 5500 XT was reset by the driver mid-gate, and DepthMap stopped repeating
itself after it** (docs/04, "The 0.4.0 release gate"). At 09:54 the kernel logged an sdma0 ring timeout, then a
full GPU reset ("VRAM is lost due to GPU reset!"), and the card carried on. The four mini6 runs before it gave
0.3.9's depth maps byte for byte; after it, five runs gave maps about 1 % of the pixels apart (a relative 3e-6 at
the median), and 0.3.8's bundle varied the same way on the same inputs. The kernels are the same instructions in
both builds, and no other card or system varied. **Confirmed after a reboot (12:41):** DepthMap six times on the
same inputs, four with 0.4.0's bundle and two with 0.3.8's, gave one digest, the gate's `base` and 0.3.9's
(`26fc558e`). If the reset recurs, the card or its PCIe slot is the suspect (kernel log kept in house-pc
/data/tests/gate-040/gpu-reset-20261002).

Left for the pivot proper: the submodule moved to the Meshroom release that makes the new pipeline its
Photogrammetry, USD, 5r/5s and the ranking ties on SfmBundle and ExpansionPolicyLegacy, and a harness whose
`base` runs the new chain.

## 0.4.1

**Released 2026-10-07 as v0.4.1**: the same output in half the time, the 884-photo False Door 10,930 s to 5,269 s
(notes docs/releases/0.4.1.md; docs/04, "The 0.4.1 release round"). Tag v0.4.1 at b6f1484; the Windows packages and
the Linux CUDA package built at e7bee63, the Linux HIP package at 4d7a6ca, the same sources with the Linux scripts'
architecture setting restored (`TARGET_ARCHITECTURE=none -DUSE_SSE2=ON`: AliceVision f2447d4 began applying the
`core` flags the Linux builds had always lost). GitHub release 405731505 (v0.4.0 marked superseded), Forgejo 129.
What it carries:

- **The matcher kernels** (`docs/07-gpu-matcher.md`, last section): `knn2_wmma` on RDNA4, `knn2_dot4q` on NVIDIA
  (308252d, a4d0a79) and, measured 2026-10-05 on the RX 6750 XT (1.9x on the kernels), on RDNA2. RDNA1 and RDNA3
  keep `knn2_u8` until measured.
- **Steps 10a-10g, done 2026-10-04** (`docs/04-validation.md`, "After 0.4.0: what the False Door's logs showed"):
  exact host-side fixes found in a False Door job run from the NVMe drive. FeatureMatching's GPU search and
  geometric filter at the same time (10a); the regions loaded on every core, the descriptors in one read (10b); a
  binary copy of the tracks file for its readers (10c); SfM's residual statistics and outlier filters on every core
  (10d); DepthMap's T cameras from per-camera landmark lists (10e); the images folder listed once (10f); the image
  cache's oldest slot by load order, which ends texturing's double reads (10g). The False Door job, run end to end
  with them on 2026-10-04: 10,913 s to 7,969 s (-27 %).
- **The texturing disk test** (same doc): per pass of the False Door, 90 s from the NVMe drive and 154 s from the
  SATA SSD once each image is read once; the double reads made a pass about 250 s on either drive.
- **Step 10h, done 2026-10-05** (same doc, "After 0.4.0: a tile's depth list from its camera's own landmarks"):
  DepthMap's SGM depth lists walk the R camera's own landmarks (10e's lists) instead of all 1.31 million for the
  camera and again for each T camera; the same depths. False Door DepthMap: chunk 0 237.6 s in the run (288.4 s
  replayed) to 108-114 s, the same maps; the whole node replayed, 4,257 s of chunk time in the run to 2,247 s. The
  chunks are now bound by the GPU's work.
- **Step 10j, done 2026-10-05** (same doc, "After 0.4.0: depth map tiles without a wait for the device"): the host
  waited for the device twice a tile (a per-pass buffer's free in SGM, the colour optimisation's texture teardown on
  HIP); with the stream's own buffer, kept textures and an event on the depth list's upload buffer, the host prepares
  the next tile while the device runs this one. False Door chunk 0: 101.5-102.0 s to 97.6-98.7 s, the same maps.
- **Step 10i, done 2026-10-05** (same doc, "After 0.4.0: SfMExpanding's next views in a total order"): why the False
  Door's SfMExpanding did not repeat itself (found 2026-10-04). Each round's views were ranked by score alone with
  `std::sort` after a parallel loop, so tied scores at the round's cutoff went in the threads' order; ties now go by
  view id, as 5n made the legacy engine's. Three False Door runs the same bytes; 41 views and the engine bay
  unchanged.
- **Step 10k, done 2026-10-06** (same doc, "After 0.4.0: a depth map batch's loads and writes while the device
  works"): a batch's maps written on their own thread (from a second set of the tiles' page-locked results) and the
  next batch's images decoded while the device runs the batch's tiles; the images' headers (MultiViewParams, so every
  program that reads them) and the tiles' T cameras on every core. False Door chunk 0: 98.4-102.0 s to 83.7-85.2 s,
  the same maps; house-pc's 41 views (RX 6750 XT, Linux): DepthMap 134.9 s to 115.5 s, the same maps.
- **The False Door end to end with all of it, 2026-10-06** (same doc, "the False Door end to end with everything
  since"): 10,913 s (0.4.0 with `knn2_wmma`) and 7,969 s (10a-10g) to 5,253 s, DepthMap 5,587 s to 1,733 s; the job
  repeats itself through SfMExpanding (10i's bytes inside a whole job).
- **Linux CUDA, 2026-10-06** (the 10k section): house-pc's GTX 1080 Ti ran 10j, 10k and the AliceVision move for the
  first time, every depth map the 10a-10i CUDA gate's, everything since 0.4.0 off against on identical node by node.

## 0.4.2

**Released 2026-10-07** (tag v0.4.2 at c36602a; GitHub release 406219990, Forgejo 137): 11a-11c, DepthMap's GPU stages
without double precision, exactly. The False Door's DepthMap chunks 1,878 s to 1,297 s, all 1,652 maps the same
bytes; gates on the RX 9070, RX 6750 XT and GTX 1080 Ti, the Windows CUDA zip on its smoke test (docs/04, "The 0.4.2
release round").

## After 0.4.1

**Release plan (decided 2026-10-07):** finish the engine and the packaging over the next few releases, then the hardware
coverage on the finished packages, then the long stock-against-Cheshire benchmarks (NVIDIA, the same card, small and
large sets).
- **0.4.2:** 11a-11c, DepthMap's GPU stages (below).
- **0.4.3, the engine's last items** (released 2026-10-09 with 12a-12c, docs/releases/0.4.3.md; the geometric
  filter's four-lane fit, 13a, merged on main after it): DepthMap's device-idle gaps (each later batch's upload during the previous
  batch's tiles, the first batch's load and the startup), Meshing's "Create visibilities" (64 s on the False Door),
  the matcher's transfers (batched per search). Measured 2026-10-08:
  - **DepthMap's idle time per False Door chunk** (56.6 s, warm): startup 2.8 s (SfM 1.2, headers 0.6, lists 0.5,
    device buffers 0.5), the first batch's load 2.6 s (decode about 2 s), the later batches' uploads 3.0 s, the last
    batch's writes 0.6 s. An upload is about 45 ms an image: the 324 MB float image copied from pageable memory
    (25 ms; 11.5 ms from pinned, `hip/tests/xfer`), then the mipmap build. The upload path waits for the whole device
    (two `cudaDeviceSynchronize`, the per-image buffer free, the per-level texture teardown), so it cannot overlap the
    tiles as written: the overlap needs a stream of its own, those waits gone, and spare device-cache slots.
  - **Done 2026-10-08, 12a and 12b.** 12a: the uploads on a stream of their own, each device-cache slot refilled in
    place (its array, texture and level textures kept; a slot's first image allocated without a wait; the full-resolution
    image, the downscale and the level buffers kept per device), `CHESHIRE_DEPTHMAP_UPLOAD_STREAM=0` for upstream's. 12b:
    after each tile is queued, once the images decoded ahead (10k) are in the host cache, one of the next batch's images
    uploaded into the slot the cache's next insertion would take, when that slot holds no camera of this batch or the
    next (`CHESHIRE_DEPTHMAP_PREFETCH=0`). HIP only (CUDA's uploads do not wait on frees). A False Door chunk: 54.85 s
    with both off, 53.5 s with 12a, 52.05 and 52.36 s with both (58 of the chunk's images uploaded during the tiles; the
    later batches' loads from 1.2 s to 0.1 s), the 96 maps identical in every run. On house-pc's RX 6750 XT (Linux,
    the mipmap emulation) every depth map of mini6 and the 41 views the 0.4.2 gate's, with both on and both off.
  - **Done 2026-10-08, 12c.** A batch's load uploads each image of a group as soon as it is decoded, each file decoded
    on its worker's thread (OpenEXR's shared pool finished a group's files all together) and the decoded images
    uploaded in the order they finish (`CHESHIRE_DEPTHMAP_LOAD_PIPELINE=0`). The first batch's load 2.30 s to 1.93 s
    (decode 1.55 s); a False Door chunk 52.3 to 52.8 s off, 51.6 to 52.1 s on, the 96 maps identical. A window across
    groups would hide the rest, but the image cache reuses an evicted image's buffer in place, so an upload could read
    a buffer a later decode is writing: not done. On house-pc's RX 6750 XT every depth map of mini6 and the 41 views
    the 0.4.2 gate's with 12a-12c on and all three off; the Windows and Linux CUDA builds compile.
  - **12c's race, found in the release round and fixed 2026-10-08 (0d9ddad).** The same in-place reuse: a group's
    images already in the image cache (decoded ahead) were uploaded while the group's other decodes took the cache's
    oldest slots, so one could be overwritten mid-copy. The False Door's whole DepthMap node had one view in about 800
    wrong per run (a band of another camera's rows); chunk-0 replays never showed it. The group now uploads its cached
    images before any decode starts. Lesson: a whole-node byte comparison on a large set belongs in every DepthMap round
    (docs/04, "After 0.4.2").
  - **Open: 12a-12c on Linux.** On house-pc's RX 6750 XT the 41 views took 566 s with and without them (the mipmaps
    are emulated there). Measure a False Door chunk on that card to see whether the refill path costs what it saves.
  - **The matcher's transfers would save nothing** (measured, dropped). FeatureMatching overlaps the GPU search with
    the CPU geometric filter (`CHESHIRE_FM_OVERLAP`), and on the False Door every one of its 45 chunks waits on the
    filter: 86 s of searches inside 99 s of filtering (128 s of chunk time). The query upload and result downloads
    (about 0.5 ms a search) are hidden already. **Reopened by 13a (below):** with the filter faster, the search is the
    critical path again on the RX 9070.
- **After 0.4.3, done 2026-10-09: 13a, the 7-point fits four at a time** (docs/04, "After 0.4.3"). The geometric
  filter's fit, `JacobiSVD<Mat9>` for each sample's nullspace (three quarters of the filter), runs four samples at once
  in AVX2 lanes, each lane Eigen 3.4.1's IEEE operations (fma exactly where the compiler contracts Eigen's statements,
  probed at startup). AC-RANSAC draws its samples four ahead and rewinds the generator when the sampling changes.
  `CHESHIRE_ACR_SVD_LANES=0`. The whole False Door FeatureMatching (25,292 pairs) 90.5 and 79.7 s off against 70.8 and
  71.1 s on, the match file the same; 43.6 M fits checked against Eigen, all identical. On house-pc (GCC, Haswell) the
  41 views 566 s to 506 s, the depth maps the 0.4.3 gate's. FeatureMatching is now search-bound on the RX 9070: the
  search thread is next (the transfers, and its share of the CPU against the filter's threads).
- **After 0.4.3, done 2026-10-09: 14a, the matcher's descriptors kept on the device** (docs/04, "After 0.4.3"): each
  view's descriptors uploaded once for all its searches, inside FeatureMatching's search loop. The False Door's
  FeatureMatching 70-72 s to 62.5 s on top of 13a, the matches the same. Next on the search side: the result downloads
  (10.5 s of the profile, two copies a search) and the search thread's share of the CPU. Planned for 0.4.4 beside the
  packaging items.
- **After 0.4.3, done 2026-10-09: 14b, each pair's search queued one pair ahead** (docs/04): the GPU searches the next
  pair while the host filters this one. The False Door's FeatureMatching 61.8 s to 46.7 s on top of 14a, 85 s to 47 s
  since 0.4.3, the matches the same. Checked on Windows CUDA and Linux CUDA/HIP (compile) and on house-pc (the depth
  maps the 0.4.3 gate's, 54,275 sampled queries and 13.2 M fits identical).
- **M3, the search thread's share of the CPU: measured 2026-10-09 and dropped.** With 14b the two halves are balanced:
  12 OpenMP threads 46.0 and 43.5 s, 11 threads 43.7 and 43.4 s, 10 threads 44.4 s (the search then ends at 34.7 s, its
  kernels' floor, and the filter at 39.5 s). FeatureMatching on the False Door sits at the floor of its GPU search (about
  35 s of kernels) and its CPU filter (about 34-38 s); scheduling cannot move it. Next: 0.4.4's packaging items.
  - **Meshing's visibility passes are not FP64-bound** (dead end). Their time is the GPU kd-tree walk, 3.07 G queries a
    pass (35 + 27 s). A float-filtered walk (`hip/tests/knnfilter`: float distances with a proven bound, the double
    metric only where the float cannot decide) gives the double walk's answers on all 32 M queries of a dump and needs
    the double metric for only 18 % of the leaf points, yet is no faster: the walk is latency-bound (about 40 nodes and
    18 points per query, scattered), as 6s's layout already suggested. The host backprojection
    (`CHESHIRE_GPU_VIS_BACKPROJECT=0`) is slower on this box too (42 + 36 s against 38 + 27 s).
- **0.4.4, packaging I, done 2026-10-09** (docs/04, "0.4.4 packaging I"): the Linux bundle's 19 hand-listed targets
  to gfx900/906, RDNA1 by name and the gfx10-3/11/12 generics (house-pc's gate: every depth map the 0.4.3 gate's);
  15a, CPU SIFT where the loaded PopSIFT has no code object for the card; 15b, PopSIFT from generic code objects. The
  0xC0000094 since v0.2.17 was rocThrust in PopSIFT's grid filter, whose kernels are empty under a generic target; the
  filter runs on the host now, its features byte for byte upstream's on the 41 views and the False Door. Future RDNA2-4
  chips get GPU SIFT along with the rest. **Released as v0.4.4 on 2026-10-10** (docs/04, "The 0.4.4 release round";
  the False Door's FeatureMatching through the release zips 77-85 s to 43 s). Next: packaging II (released as 0.4.5).
- **0.4.5, packaging II** (planned as 0.5.0; relabelled 0.4.5 on 2026-10-10 once the ISA tiers were dropped, since what remained is a packaging and crash fix, and 0.5.0 is kept for the next capability jump, hardware coverage)**:** x86-64 ISA tiers chosen by CPUID (FMA contraction controlled, so every tier gives the same
  bytes) and older-glibc Linux bundles from a jammy or bookworm container. **ISA tiers measured and dropped
  2026-10-10** (an exact v3 build is no faster; Eigen at AVX width changes the bytes), replaced by a CPU check that
  refuses a Windows payload the CPU cannot run. Older glibc: the jammy container (scripts/linux/jammy). **Released as v0.4.5 on 2026-10-11** (docs/04, "The 0.4.5 release round").
- **0.4.6, the Linux crash fix and the PopSIFT pin:** 0.4.5's Linux HIP bundle crashed on boards without PCIe atomics
  (no kernel may need hostcall now, `check_hostcall.py`; 3h); PopSIFT pinned at develop 54f42f3 on upstream's HIP
  port; 16a, 16b; the BA fused projection steps aside for an undistortion model. **Released as v0.4.6 on 2026-11-01**
  (docs/04, "The 0.4.6 release round"; the Linux CUDA package on the GTX 1080 Ti finds the AMD packages' features).
- **0.4.7, DepthMap's GPUs:** step 17a leaves an integrated GPU out beside a discrete one (#8); gfx1010 off the
  Windows UNTESTED list (#7); Windows builds pinned to MSVC 14.50. **Released as v0.4.7 on 2026-11-30** (docs/04,
  "The 0.4.7 release round"; every package gives 0.4.6's depth maps).
- **Then:** "Hardware coverage" below.

Next:
- **DepthMap's GPU stages**, now that a chunk waits on them (10h); exact or not at all, as the rest. **Done
  2026-10-07:** 11a, the colour distances without double precision (`norm3df`'s frexp read from the bits; 23 % off a
  False Door chunk), and 11b, the patch samples' projections with Markstein's exact reciprocal (2.5 % more), docs/04.
  Then 11c, the colour optimisation's angles in float-float with upstream's double path where a float is not certain
  (12 % more; that stage 13.7 s to 5.0 s). The chunk's GPU stages are now the refinement (about 32 s), SGM's similarity
  (about 9 s) and its aggregation (about 5 s), with the colour optimisation at 5 s. Next:
  - the refinement's patch loop, about 125 VALU instructions per sample, is near its exact floor for the arithmetic it
    does (each colour distance about 23); what is left is its structure;
  - the proximity weight's square root is already one pseudo-scalar `v_s_sqrt_f32` on gfx12: nothing to gain there;
  - **wave64, scoped 2026-10-07 and dropped for RDNA4.** No DepthMap device code depends on the wave's width (the one
    wave-level helper, the mipmap emulation's uniformity check, works at either), and the TU compiles with
    `-mwavefrontsize64` (the patch kernels at 12 waves of 64 per SIMD against 16 of 32). On the RX 9070 a False Door
    chunk ran the same with either build (wave32 56.8, 58.5, 58.6 s; wave64 57.3, 57.4, 58.6 s), the 96 maps identical.
    A runtime switch would need two whole builds of the device code: clang refuses a per-kernel
    `target("wavefrontsize64")` because every inlined device function, HIP's own `threadIdx` accessors included,
    would need it too. Worth measuring once on RDNA3 (gfx11), whose dual-issue rules differ; nothing to do on RDNA4.
- **What a DepthMap chunk still does with the device idle** (10k): its first batch's load (1.9 s, 12c), 2.8 s of
  startup. The later batches' uploads overlap the tiles since 12a and 12b.
- **The Windows CUDA zip and the Windows hip6.2 payloads on hardware**, when bench-pc is back: neither has run on a
  card since 0.3.9 and 0.4.0 respectively.
- **Smaller host costs in the same logs:** Meshing's "Create visibilities" (64 s). **Measured 2026-10-11 and dropped**
  (docs/04, "After 0.4.5: Meshing's visibility passes, measured"): of the False Door's 211 s Meshing node the two
  passes take about 68 s, and 57 s of that is the device's backprojection and kd-tree walk (latency-bound, above); the
  host's part (index 4.6 s, staging 3 s, votes 4.5 s, map waits 8 s) is spread thin, and 6 or 8 map readers instead of
  3 change nothing (209-214 s, the same pass digests).
- **The reference patch is not cacheable exactly.** `volume_computeSimilarity_kernel` samples the R camera on a
  3D patch built per depth (epipolar-aligned axes); its pixel positions agree across depths only in exact
  arithmetic, and bilinear sampling sees the rounding. It stays with "Texture-window caching" under DepthMap below.

## Upstream's next pipeline: detect, then pivot

Added 2026-09-26. On discussion #2116 an AliceVision maintainer pointed out that StructureFromMotion,
PrepareDenseScene "and a lot of others" will be replaced in the next release and may disappear in
the one after. They pointed to the experimental pipelines. On AliceVision's `develop` the pipeline
templates now live in the AliceVision repository (`meshroom/*.mg`), and `photogrammetry.mg` has a
new chain beside `photogrammetryLegacy.mg`:

| legacy (`photogrammetryLegacy.mg`; what Meshroom 2023.3 runs) | `develop`'s `photogrammetry.mg` |
|---|---|
| StructureFromMotion 3.3 | TracksBuilding 1.0, RelativePoseEstimating 3.0, SfMBootStrapping 4.1, SfMExpanding 2.1 (then SfMTransform, SfMColorizing) |
| PrepareDenseScene 3.1 | IntrinsicsTransforming 1.0 and ExportImages 1.0 |
| FeatureExtraction, FeatureMatching, ImageMatching, DepthMap, DepthMapFilter, Meshing, MeshFiltering, Texturing | the same nodes (Depthmap 5.1, DepthMapFilter 4.0, Meshing 7.0, Texturing 6.0 in both templates) |

What carries over:

- Almost all of the GPU work lives in nodes that stay: the matcher, depth maps, the depth-map
  filter, Meshing (votes, max-flow, visibility, fusion) and Texturing.
- The SfM work (the #2344 fix, reproducible SfM, BA construction) and the PrepareDenseScene work
  (the direct 8-bit read's call site, CheshireJPG in the read) target nodes that go.
- Much of it carries over anyway, because the new nodes share the code underneath (checked in step
  2 below): SfMExpanding runs the same `BundleAdjustmentCeres`, so the analytic Jacobians and the
  BA construction work there, and ExportImages reads through the same `image::readImage`, so the
  direct 8-bit read and CheshireJPG do too.

Plan, loosely, since the release date is not known:

1. **Detect** (S-M). **Done 2026-09-26** at the level that fails loudly: before a node is paired,
   both pairing scripts compare the options Meshroom's own binary takes with the package's (both
   `--help` texts, no GPU), minus the one option the launcher drops (DepthMap's
   `--sgmFilteringAxes`). A node whose Meshroom binary takes an option the package lacks stays
   Meshroom's, and the script names the option (`scripts/windows/meshroom-pair-check.ps1`,
   `compatible()` in `scripts/linux/meshroom-pair.sh`, `--check` there to only report). Checked
   against Meshroom 2023.3 on Windows (bench package, all 8 nodes pair) and Linux (house-pc, all 8);
   removing the dropped-option allowance refuses DepthMap on both. Not covered: an option that keeps
   its name and changes meaning. A node-version table read from Meshroom's node descriptions
   would cover that, if the next release turns out to need it.
2. **Scout** (M). **Reading done 2026-09-26; timed 2026-10-01.** The first finding changes the
   plan: Cheshire's AliceVision is not 2023.3. The submodule is `develop` at 2cb1a39 (2026-08-28,
   version 3.4.0, a shallow clone); only the Meshroom it pairs into is 2023.3. `origin/develop` was
   12 commits ahead on 2026-09-26, all vcpkg, CI and CMake. So the new nodes' sources are already
   in the tree and already build (`aliceVision_sfmExpanding`, `aliceVision_exportImages` are in
   `build/av-cuda`), and of the 66 files the generator patches only the two top-level
   `CMakeLists.txt` changed upstream since, with every anchor still present. What the new nodes do,
   read from the code, not run:
   - TracksBuilding: tracks to one JSON file, single-threaded; every later node parses it again.
   - RelativePoseEstimating: per pair (OpenMP, chunks of 25), NACRANSAC with the **5-point
     essential** solver, whose nullspace is a 9x9 JacobiSVD on a zero-padded 5x9 matrix
     (`Essential5PSolver.cpp:77-82`): the same lever as docs/17's QR, for a new solver. The
     7-point solver and `CHESHIRE_QR_NULLSPACE` stay in FeatureMatching.
   - SfMBootStrapping: pair scoring and a DLT triangulation of the best pair; cheap.
   - SfMExpanding: the time. Rounds of up to 30 views, resection one view per thread (NACRANSAC,
     then a small BA per view), multiview triangulation, then `SfmBundle::process`: bundle
     adjustment and cleanup. **It runs the same `BundleAdjustmentCeres`, with cost functions
     unchanged since our base**, so 5m (analytic Jacobians), 5o-5q and the BA half of 5n carry
     over as they are, and so would the device Jacobians below. Not carried: 5r's persistent
     Problem (SfmBundle builds a new adjuster per call), 5s (SfmBundle calls the passes itself),
     the ranking-tie part of 5n (`ExpansionPolicyLegacy.cpp:107-123` sorts by score only), and 5k,
     whose crash is in the legacy engine.
   - IntrinsicsTransforming: intrinsics and observations only, no pixels.
   - ExportImages: reads with the same `readImage(..., RGBAfColor, LINEAR)` as PrepareDenseScene,
     so 6n and 6r reach it unchanged; it resamples every image even without distortion, uses its
     own remap (5h's undistortion-map cache does not apply) and loops over views serially (4k
     would need redoing).
   Two blockers for the new templates: they write the scene as `.usda`, which needs AliceVision
   built with USD (the Linux builds pass `ALICEVISION_USE_USD=OFF`), and several node files import
   `pyalicevision`, which Meshroom 2023.3 does not have.

   **Timed 2026-10-01** on the RX 9070 box, idle (`build/nightly-cmp`). Upstream's nightlies
   (Meshroom 2026.1.0+develop 67deb3b, AliceVision c7fe537f) ran both templates to just before
   DepthMap on the same inputs. Their `pyalicevision` is built for Python 3.12 and the Meshroom for
   3.11, so a stand-in gave the node files their view counts. Then our build (the 0.3.8 code, built
   with USD) replayed every stock node's command line on the same inputs:

   | seconds | 41 views, stock | ours | engine bay, stock | ours |
   |---|---|---|---|---|
   | legacy SfM: StructureFromMotion | 272.9 | 67.9 | 179.5 | 37.8 |
   | new SfM: TracksBuilding to SfMColorizing | 362.3 | 257.8 | 221.0 | 146.5 |
   | of which SfMExpanding | 335.4 | 235.1 | 169.4 | 103.9 |
   | legacy export: PrepareDenseScene | 18.8 | 9.6 | 36.0 | 17.6 |
   | new export: IntrinsicsTransforming, ExportImages | 35.6 | 27.2 | 70.2 | 55.2 |

   Stock, the new chain costs 1.35x the legacy one. With our build it costs 3.6-3.7x (285.0 s
   against 77.5 s on 41 views, 201.7 s against 55.4 s on the engine bay), because most of the SfM
   work reaches only the legacy nodes. The reconstructions agree throughout. Camera centres after a
   similarity fit, in % of the scene's radius:
   - new chain, ours against stock: 0.0054 % and 0.15 % (80,675 against 80,680 landmarks; 134,310
     against 134,482)
   - legacy, ours against stock: 0.0039 % and 0.40 %
   - stock's new chain against stock's legacy: 0.013 % and 0.58 %

   Every view is placed in every run.
   - **Carried over by itself:** SfMExpanding's bundle adjustment, 47.4 s to 5.0 s and 45.7 s to
     5.6 s (Grin and the BA work, as the reading predicted), and SfMColorizing's 8-bit read (1.6 s
     to 0.8 s). The rest of each node is 5-60 % faster with no Cheshire switch announced:
     TracksBuilding 3.5 s to 1.4 s, ExportImages 35.0 s to 26.8 s.
   - **Not carried, resection:** SfMExpanding is now resection: 214.9 of 234.8 s and 80.8 of
     103.5 s, against 7.7 s and 7.9 s of triangulation. 28 of its 30 (34) rounds resect a single
     view, so the per-view parallel loop runs on one thread. The resection is `NACRANSAC`
     (`robustEstimation/NACRansac.hpp`), upstream's AC-RANSAC variant, also used by
     RelativePoseEstimating. It pair-sorts every model's residuals and scans the NFA, untouched by
     8d's bound and the key sort, at Meshroom 2025.1's 50,000 iterations.
   - **Not carried, export:** ExportImages warps every image with its own "full complex transform"
     (`main_exportImages.cpp`), one view at a time.
3. **Port** (M-L). The nodes already build in our tree and the replay harness exists
   (`build/nightly-cmp/run_ours.py`, `cmp_poses.py`, `replay.py`), so this need not wait for the
   release. **State on 2026-10-01, after steps 9a-9j:** the new chain (TracksBuilding to
   ExportImages) takes about 48 s on 41 views, where it took 285.0 s with our build before and our
   legacy chain takes 77.5 s. On the engine bay it takes about 70 s against 201.7 s and 55.4 s. What
   is left there is SfMExpanding's four comparable parts. RelativePoseEstimating's 5-point solver
   has an opt-in QR (9j), and ExportImages' warp runs on the device on hosts of four threads or fewer
   (9i). In order of what it buys:
   - **NACRANSAC: the key sort and 8d's bound** (M). The bound ports with one change: NACRANSAC
     takes the residuals as they are where ACRANSAC takes square roots, so the bucket table drops
     the root. The port is exact (same models, same draws), with `CHESHIRE_ACR_BOUND_CHECK`
     extended to it. It reaches SfMExpanding's resection and RelativePoseEstimating. **Done
     2026-10-01** (step 9a, docs/04 and docs/15). SfMExpanding goes from 236.5 s to 60.0 s on 41
     views and from 108.0 s to 43.3 s on the engine bay. RelativePoseEstimating goes from 17.8 s to
     10.4 s and from 37.5 s to 31.2 s. Single-threaded, the output is byte for byte upstream's path's.
   - **One resection on every core** (M). Most rounds resect one view, so one thread runs
     NACRANSAC's 50,000 iterations. Run them in speculative batches:
     - Draw the samples in order, saving the generator after each draw.
     - Fit and score a batch's models on every core, then take the results in order.
     - The pool changes only when a model with a negative NFA beats the best, which is rare. When it
       does, drop the batch's later iterations and restore the generator from that iteration.
     - A skip decided against an older `minNFA` stays right, since `minNFA` only falls.
     - A single-view round must stop opening a parallel region (`ExpansionChunk.cpp`).
     - `CHESHIRE_ACR_BATCH_CHECK=1` runs the loop as well and compares everything.
     - Later, `ResectionSphericalKernel::errors` builds a `Pose3` and makes a virtual `residual()`
       call per point; hoist and devirtualise, 8e-style, checked bit for bit. **Tried 2026-10-01
       and dropped** (docs/04, 9g): the hoist is exact but changes nothing measurable, and the
       projection it calls is out of line in the camera library, which no devirtualising inlines.

     **Batches done 2026-10-01** (step 9b, docs/04 and docs/15). SfMExpanding goes from 55.6 s to
     28.3-29.5 s on 41 views and from 41.1 s to 31.9-33.0 s on the engine bay. The batch check finds
     28 of 28 calls the loop's on each set. The `errors()` hoist was dropped (below).
   - **5n's task seeds for the new triangulation** (S-M). `SfmTriangulation::process` triangulates
     the tracks on every core, drawing every track's LO-RANSAC samples from one shared
     `std::mt19937`. So SfMExpanding differs from run to run, upstream too. The legacy engine got a
     generator per task in 5n. The same for SfmTriangulation would make SfMExpanding reproducible:
     different draws from upstream's, as in the legacy engine. Then threaded runs could be compared
     byte for byte. **Done 2026-10-01** (step 9c, docs/04). Two 12-thread runs, 4 threads, 1 thread
     and 9b's batches off now all give the same bytes on both sets. Camera centres stay within
     0.0060 % and 0.12 % of the stock nightly's, at the same speed.
   - **ExportImages as PrepareDenseScene** (M): 4k's one image per thread, 5y/6f's ZIP level 1, 8f's
     libdeflate on Linux, and 8g's device remap widened to the full transform (its map is
     `source.project(target.backProjectUnit(p))`). **The first three done 2026-10-01** (step 9d,
     docs/04). ExportImages goes from 28.3 s to 12.6 s on 41 views and from 57.0 s to 23.6 s on the
     engine bay, with the same pixels; our PrepareDenseScene takes 9.6 s and 17.6 s. **The warp map
     once per camera done the same day** (step 9g, docs/04): 9.6 s and 18.1 s, the same files.
     **The device warp too** (step 9i, docs/04): `remapInter` on the device, to the bit. As for 8g,
     it is on by default only on hosts of four threads or fewer. There it gains 5-21 %; on the RX
     9070 box's twelve threads its copies cancel the gain.
   - **The tracks file without the DOM copies** (S, exact). **Done 2026-10-01** (step 9e, docs/04).
     `dataio/json.hpp`'s map conversions copied the parsed arrays. RelativePoseEstimating goes from
     31.2 s to 23.0 s on the engine bay, and SfMBootStrapping from 4.0 s to 2.5 s, with the same
     outputs.
   - **The tracks file parsed straight into structs** (S, exact). **Done 2026-10-01** (step 9h,
     docs/04). Boost.JSON's `parse_into`, the same parser's numbers, and no DOM. Each tracks load
     goes from 1.44 s to 0.89 s on the engine bay; RelativePoseEstimating goes to 18.8 s, every
     field checked the same.
   - **The 5-point solver's nullspace by QR** (S-M): docs/17's lever, for RelativePoseEstimating.
     **Done 2026-10-01, opt-in** (step 9j, docs/04 and docs/17): `CHESHIRE_QR_NULLSPACE5=1`.
     RelativePoseEstimating runs the solver's spherical branch for every camera, and the legacy
     StructureFromMotion's initial pair runs the planar one; both take it. It saves about 5 % of
     RelativePoseEstimating (0.45 s and 1.15 s). The results move less than other RANSAC draws move
     them, but not to the bit, so it stays opt-in like the 7-point solver's QR.
   - **Fast Ransac for the new templates** (S): SfMExpanding has StructureFromMotion's
     `localizerEstimatorMaxIterations`, also 50,000 by default. The generator would add it there
     when a graph has SfMExpanding instead. Today it skips such a graph with a message, so pairing a
     release with the new templates does not fail. **Done 2026-10-01** (docs/04). Both generators
     take the graph's one StructureFromMotion or SfMExpanding. On 2025.1 they write 0.3.9's bytes; on
     the nightly, Photogrammetry Fast Ransac is now written, and Meshroom loads it with 2048 and
     4096. On the new chain, the template takes our FeatureMatching-to-SfMExpanding from 68.4 s to
     39.9 s on 41 views and from 411.5 s to 85.6 s on the engine bay. Every view is placed, and
     the cameras move less than other RANSAC draws move them. **2025.1's Photogrammetry Experimental,
     the same pipeline, gets a Fast Ransac copy too** (the user's OK, same day). Gated on 2025.1 on
     the RX 9070 (`verify_end_to_end.py` configs `experimental` and `fastransacexp`): Meshroom's own
     SfMExpanding goes from 334.1 s to 90.5 s on 41 views, and the whole run from 744 s to 463 s,
     with all views placed and the cameras within 0.016 %. The README and USING still name two
     templates; they change at the release.
4. **Pivot** (M-L, smaller than first thought) when a Meshroom release ships the new pipeline:
   update the submodule to that release's AliceVision (anchors hold today), ship and pair the new
   binaries, build with USD, and port 5r, 5s and the ranking ties to SfmBundle and
   ExpansionPolicyLegacy. Keep a 2023.3 package line for as long as people use that release.
   Versioning then follows the Meshroom release: one package per supported release, chosen by the
   detection in step 1. `verify_end_to_end.py` needs the new chain too: its markers and its
   `fastransac` check name StructureFromMotion and PrepareDenseScene, which a new Photogrammetry
   does not run. **Pairing done ahead of it, 2026-10-01** (docs/04): Meshroom 2025.1 already ships the
   pipeline as Photogrammetry Experimental, so both pairing scripts pair its eight nodes wherever
   Meshroom has its own sfmExpanding, behind an option check that now also refuses options our
   build requires and Meshroom's does not know. Step 9l takes 2025.1's SfMBootStrapping command line,
   and the harness checks the new chain on 2025.1 (`experimental`, `fastransacexp`,
   `NEWCHAIN_MARKERS`). Meshroom's own SfMExpanding took 334 s on 41 views, ours 27 s; the whole
   Experimental run went from 743 s to 336 s. Released in v0.4.0. What is left for the pivot itself: the
   submodule, USD, 5r/5s/the ranking ties, and a harness whose default `photogrammetry` is the new chain.
   USD includes the Windows packages' plugin resources: both 0.4.0 zips ship USD's libraries without them, so a
   node told to write `.usda` (the nightly's SfMBootStrapping) exits 0x80000003 (found by the 0.4.0 gate, docs/04).
   **Done 2026-12-18, after v0.4.7:** the submodule is at AliceVision v3.4.0 (5aa615b), the version Meshroom 2026.1
   ships; both packages carry USD (2503046). 5r and 5s were carried onto 3.4.0 in the legacy engine only, and neither
   was ported to SfmBundle, which needs neither: SfmBundle's solves take 7e's direct build, which has no Problem to
   keep (5r is used only with `CHESHIRE_BA_DIRECT=0`), and 5s is an opt-in that measured no gain. The ranking ties
   (10i), the triangulation and next-view seeding (part of 5n) and the CPU SIFT order (16a) went, because upstream's
   #2226 and its NFA sort skip now do the same; the harness runs 2026.1's Photogrammetry as the new chain and its Legacy as the
   old one. One package still pairs into all three Meshrooms (2023.3, 2025.1 and 2026.1, gated on both machines),
   so no separate 2023.3 line is needed yet (docs/06, "AliceVision 3.4.0").

Effect on the open items: in the new chain too, Grin leaves bundle adjustment at about 5 s of
SfMExpanding on these sets, so the new pipeline adds nothing to the case for BA on the device
(0.3.5). GPS pairing, the QR default, the matcher self-check and everything in Meshing, DepthMap
and Texturing are unaffected.

**Functional tests upstream** (M). The maintainer would welcome our tests and evaluations cleaned up
as functional tests. First candidate: the reconstruction-quality comparison
(`scripts/quality_gate.py`: repeated runs, Welch t-test on landmarks and reprojection error, pose
agreement after a similarity alignment). Asked on #2116 (2026-09-26) where they want such tests to
live: AliceVision's CTest suite or a data-driven suite on the Meshroom side.

## Cheshire Node (own milestone)

- **Cheshire Node** (XL). A static GitHub Pages UI that drives a localhost daemon with a CORS
  allowlist and a per-install token. The house-pc app becomes a Cheshire component, and
  `reconstruct` and `jobstatus` get ported so they run on Windows. Its "after 0.3.3" condition is
  now met, but nothing is built or scheduled.
- **Node glue left from NVIDIA** (M). The segmentation venv is still torch 2.5.1+cu121, and
  `genmasks` refuses to run without CUDA (`services/photogrammetry/bin/genmasks:100-103` in
  haus-infrastructure), so a masked job fails on house-pc. Also:
  - make `gpu-precheck.sh` work without amd-smi, or reword docs/06
  - commit the deployed app and scripts back into haus-infrastructure, whose copy is about
    440 lines behind
- **Cache size column shows 0 MB** (S). `du_mb` returns 0 on any exception
  (`services/photogrammetry/bin/jobstatus:84-89` in haus-infrastructure). A symlinked cache or the
  60 s timeout is the likely cause; which one is unverified.
- **Bridge budget split in job-settings.json** (S). The host cap is logged only under planner 2 or
  `CHESHIRE_BRIDGE_LOG=1` (`hip/port/bridge_v2/planner.cpp.txt:39,53`), and the web app writes the
  file before the run. Either parse the planner line in the stats endpoint or drop
  `docs/02-memory-bridge.md:70`.

## Hardware coverage

- **Eight Windows AMD targets never run** (L). Only gfx1012, gfx1031 and gfx12-generic are
  validated (`VALIDATED` in `scripts/bundle_windows.py`). Since 0.3.8 the Meshroom launcher announces
  a target listed in `gpu/<family>/UNTESTED`, as `cheshire-run.cmd` always did.
- **Ship the UNTESTED lists again** (S, 0.3.8). Found 2026-09-30: no Windows zip since v0.3.2 has
  the list (v0.2.17 to v0.3.1 did; every published zip checked). Only `scripts/assemble_bundle.py` writes it,
  and every release chain since has called `scripts/bundle_windows.py` directly. Have
  `bundle_windows.py` write it from the validated-target table, so no chain can skip it, and make
  the launcher read it (the item above). The README, docs/16 and `assemble_bundle.py` say so.
  **Done 2026-09-30** (0.3.8, above).
- **RDNA2 Windows payloads for 0.3.3** (S). gfx1031 has not run on Windows since v0.2.17
  (`docs/16-bundling.md:215`). Put the RX 6750 XT back in bench-pc and run the 12-config matrix.
  **Done 2026-10-01** on 0.3.9: 22 of 22 runs (16 configs on 2025.1 mini6, the 41-view pair, four on
  2023.3). Every config but `cpufallback` gives the RX 5500 XT's depth maps byte for byte on the same
  host (docs/04). RDNA1 under Linux too, the same day: the RX 5500 XT in house-pc ran 2025.1
  mini6, 16 of 16. Every config but `cpufallback` gave the RX 6750 XT's Linux depth maps byte for
  byte.
- **RDNA3 discrete** (S, blocked on a tester). No run on any RX 7600-7900 (`README.md:328-329`).
  2026-10-22, [#8](https://github.com/dspl1236/Cheshire/issues/8) (patmansk): an RX 7900 XTX on Linux, v0.4.0,
  Photogrammetry and, with `HIP_VISIBLE_DEVICES=0`, Experimental's DepthMap passed. The first RDNA3 run, by a user.
- **APUs and the bridge on unified memory** (M). No APU has run, and what the bridge does when host
  RAM is the VRAM is unknown (`docs/16-bundling.md:153-155`). #8 was the first APU to get work, by accident:
  DepthMap's `--nbGPUs 0` gave the HawkPoint iGPU (gfx1103) beside the 7900 XTX its share of the views, and its
  MES hung (kernel log: `MES failed to respond to msg=REMOVE_QUEUE`, MODE2 reset). Step 17a (after 0.4.6) leaves an
  integrated GPU out of DepthMap beside a discrete one (`CHESHIRE_DEPTHMAP_IGPU=1` keeps it); the choice is tested
  on its own by `hip/tests/device_choice`, as no machine here has an APU beside a card. The iGPU alone runs:
  patmansk (#8, 2026-11-30) had a full Photogrammetry Experimental run complete on the HawkPoint iGPU on 2026-11-12,
  when the 7900 XTX dropped off the bus (OCuLink) - the first APU run of Cheshire's code, on `gfx11-generic`; the hang
  needs both devices at work. They offered to test 0.4.7 on the dGPU+iGPU machine. Still open: the stages that take "the first device", which on a board that lists the iGPU
  first would run on it. The Windows probe (`scripts/windows/cheshire-gpu-select.h`) also reads only device 0's
  arch to pick the payload. 17a's Linux check (2026-11-29, lgpu-pc, the 11-01 gate's mini6 DepthMap replayed): on
  the RX 6750 XT alone, v0.4.6 and 17a (also with `CHESHIRE_DEPTHMAP_IGPU=1`) give the gate's 12 maps byte for
  byte; on both cards (6750 XT + RX 5500 XT) 17a gives v0.4.6's maps byte for byte, and `HIP_VISIBLE_DEVICES=1,0`
  maps the threads to the reordered devices. Windows (2026-11-29, RX 9070, MSVC 14.50 pinned in env.cmd): the
  v0.1.0 mini6 replay, default and `CHESHIRE_DEPTHMAP_IGPU=1`, both bit-identical to the pre-17a install's maps
  (`compare_depthmaps.py --mode exact`), strict PASS against CUDA.
- **Two-GPU DepthMap does not repeat the one-GPU maps** (S, found in that check, not caused by 17a). With both of
  lgpu-pc's cards, all 6 mini6 views' maps differ from the 6750 XT's alone, and swapping the device order changes 3
  of the 6 (271616293, 84712994, 989931723; the other 3 are the same bytes). v0.4.6 does exactly the same. The
  September note that RDNA1 and RDNA2 agree bit for bit was for one card at a time; what a split changes (each
  estimator's batches, caches, T cameras) is not looked at yet.
- **Vega** (S). gfx900/906 are untested, and ROCm 7.2 may refuse them
  (`scripts/linux/build-alicevision.sh:6-7`). The ports have only ever run wave32.
- **Matcher fallback without dot4** (S). Never run on gfx1010 or gfx900, and the forced build was
  partly recompiled back into `v_dot4` (`docs/07-gpu-matcher.md:100-103`). 2026-10-11,
  [#7](https://github.com/dspl1236/Cheshire/issues/7) (fr4nck): an RX 5700 XT (gfx1010, Windows, v0.4.5)
  ran two full pipelines with `CHESHIRE_MATCHER_KERNEL=u8` set, byte-identical features and the same poses
  both times. gfx1010 left the Windows UNTESTED list after 0.4.6 (`scripts/bundle_windows.py` VALIDATED).
  gfx900 is still never run.
- **NVIDIA beyond Pascal** (M). Every CUDA build defaults to `CHESHIRE_CUDA_ARCHS=61`
  (`scripts/windows/build-alicevision-cuda.cmd:85`), so Turing and newer depend on untested PTX
  JIT. No card of compute 7.5 or higher is available here.
- **Low-VRAM strain runs** (S). The full-resolution engine-bay `blast` on the 4 GB GTX 1050 Ti
  died before the DIMM swap and was never rerun (`docs/04-validation.md:492-496`). The 8 GB
  RX 5500 XT full-resolution texturing run (`:527-528`) was never recorded.
- **Skull turntable on the 0.3.3 package** (S). docs/04 says its failure "was not ours" because
  incrementalSfM was not paired (`docs/04-validation.md:376, :385-388`); 0.3.3 pairs it, and the
  sorted keypoints now fix the initial pair. Run skull `base` once and record the pair it draws and
  whether the paired SfM passes.
- **Rubble re-score** (M). The run was scored on the b033 bundle at 6/6 with upstream's SfM and a
  one-camera texture caveat (`docs/04-validation.md:1032, :1040-1041`). Either rerun Texturing
  (about 2.8 h) or everything from SfM down (about 15 h).
- **Intel GPUs** (L, idea 2026-10-10). Upstream already has a SYCL DepthMap (`src/aliceVision/depthMap_sycl`,
  `ALICEVISION_USE_SYCL`); Cheshire's own GPU ports (matcher, depth map filter, meshing votes, texturing, PopSIFT,
  the bundle adjustment) would need SYCL too. Routes: a HIP-to-SYCL translation of our own, Intel's SYCLomatic (the
  ports are CUDA dialect), or chipStar (HIP/CUDA compiled for Intel GPUs unchanged). The exactness rule is the hard
  part: Intel's compiler defaults differ on FMA contraction and denormals. Worth doing on Arc / Xe hardware; garage-pc's
  UHD 630 (Gen 9.5) predates Xe.
- **The 0.4.5 CPU check on real pre-AVX2 hardware** (S). bench-pc's FX-8120 has AVX and no AVX2: the Windows zip
  there would confirm the check does not refuse the hip6.2 payload on a genuinely older CPU (only simulated so far,
  `CHESHIRE_CPU_TEST`). bench-pc is out until it gets a new SSD (2026-10-10).
- **Offered machines** (M). Linux on bench-pc's FX-8120 (the ISA tiers it was for were dropped in 0.4.5) and the
  DL380 Gen10 (AVX-512, dual-socket NUMA) for SfM variation across thread counts. Neither has run.
- **house-pc upkeep** (S). The documented udev rule lacks the `bind` action
  (`docs/06-linux-build.md:235`), and `node-amd-setup.sh` does not install it. The SATA timeout
  stays a watch item.

## Packaging and platforms

- **Linux generic code objects** (M). **Done 2026-10-09 (docs/04, "0.4.4 packaging I")**: gfx900/906,
  gfx1010-1012 by name (`gfx10-1-generic` lacks the matcher's dot product) and the gfx10-3/11/12 generics.
- **GPU SIFT for Linux APUs, and a real fallback for Vega** (S). **Done 2026-10-09**: the RDNA2 APUs through
  `gfx10-3-generic`, and step 15a takes CPU SIFT on any card the loaded PopSIFT has no code object for, Vega
  included.
- **PopSIFT from generic code objects** (M). **Done 2026-10-09 (step 15b, docs/16)**: rocThrust's kernels are
  empty under a generic target, so the grid filter divided by zero; it runs on the host now, byte for byte.
- **CPU SIFT in a stable order** (S). **Done 2026-10-11 (step 16a, docs/04)**: each keypoint's features in a slot of
  its own, appended in loop order: upstream's single-threaded output every run, and a third faster.
- **The CPU matcher's kd-trees from a fixed seed** (S-M). **Done 2026-10-14 (step 16b, docs/04)**: only Windows was
  affected. The Linux superbuild's FLANN fork already reads `random_seed`; vcpkg's FLANN 1.9.2 shuffles each tree from
  a `std::random_device` (Meshroom 2025.1's own Windows build too: three runs, three digests). Configure time now writes
  a renamed, seeded copy of the installed `kdtree_index.h` when it ignores the seed; `cpufallback` repeats through
  DepthMapFilter. **Filed 2026-10-14 as alicevision/AliceVision#2210** (`docs/upstream/alicevision-flann-random-seed.md`).
- **PopSIFT pinned at develop** (M), bda4581 then 54f42f3 (#205 merged, 3e upstream). **Built 2026-10-28 (docs/14, "Upstream's own HIP port")**: upstream's
  HIP port plus Cheshire's overlay; 3c and the texture handle are upstream now; 3g keeps the pyramid layered on HIP
  (HIP on Windows caps plain 3D arrays at 2048, ROCm/rocm-systems#14652); 4v2 makes the describer compile against the PopSIFT it links. The
  features change (upstream's fractional orientation votes). Gated on Windows (RX 9070) and Linux HIP (lgpu-pc's
  RX 6750 XT); Linux CUDA in the 0.4.6 gate (GTX 1080 Ti: the AMD packages' features exactly); RDNA2 (HIP SDK
  6.2) compiles but has not run.
- **0.4.5's Linux HIP bundle segfaults in the SIFT describer on lgpu-pc** (S-M, docs/14). **Cause found and fixed
  2026-10-30**: lgpu-pc's board has no PCIe atomics, so the Linux runtime will not dispatch a kernel that needs
  hostcall, and PopSIFT v0.10.0's orientation kernel had a debug printf. No orientations, extrema without
  descriptors, and `get_descriptors` handed the describer unfilled features. The pin already drops the printf
  (upstream 4d66f18); `scripts/check_hostcall.py`, run by `wsl-pack-bundle.sh`, now refuses any bundle with a
  kernel that needs hostcall, and apply_popsift_patch.py 3h returns an empty result instead of unfilled features.
  **Reissued for 0.4.6**: the jammy container re-created and both Linux bundles rebuilt from main (ece9d30); the HIP
  tarball gated on lgpu-pc (docs/04, "The 0.4.6 release round"). house-pc no longer has an AMD card.
- **`CHESHIRE_POPSIFT` defaults OFF in the HIP build scripts** (S). **Done 2026-09-27 (docs/04
  "0.3.6: tooling debts")**: auto in both HIP build scripts, and both HIP packagers refuse a feature
  library that does not link PopSift.
- **x86-64 ISA tiers** (L). **Measured and dropped 2026-10-10 (docs/04, "0.4.5: x86-64 ISA tiers")**: at v3
  Eigen's AVX packets reduce in another order, so the bytes differ even with contraction off; holding Eigen at SSE
  width keeps them but the v3 Linux CUDA bundle was then no faster (41 views 571 s against 571 s, every depth map
  the same). Instead the Windows bundle refuses a payload the CPU cannot run (CPUID check, exit 3, Meshroom's own
  binary under auto) rather than crashing on an AVX2 instruction.
- **Older-glibc Linux bundles** (L). **Done 2026-10-10 (docs/04, "0.4.5: Linux bundles for glibc 2.35")**: built in a jammy container, they need GLIBC_2.35 / GLIBCXX_3.4.30 and load on a bare Ubuntu 22.04; the depth maps are 0.4.4's on both cards. Was: both are built on glibc 2.39 (`docs/06-linux-build.md:22`).
  Needs a jammy or bookworm container and a test node. In the same pass, pin
  `AV_BUILD_SUITESPARSE=OFF` and add a GPL check to the Linux packagers.
- **Meshroom 2025.x** (M). Pairing, shims and gates target 2023.3 only; 2025.1.0 is declared
  untested (`docs/upstream/meshroom-issue-comments.md:20`). Moved to 0.3.6's headline.
- **`CHESHIRE_BACKEND=auto` on NVIDIA boxes** (S). `auto` returns every node to Meshroom whenever an
  NVIDIA card is present (`scripts/windows/meshroom-pair-launcher.cpp:131-135`). Record the
  package's backend at pair time and follow it. (The Linux launcher's `env.sh` order is fixed: it now
  reads `CHESHIRE_BACKEND` from the bundle's `env.sh` before deciding, 2026-09-27.) **Done
  2026-09-30** (0.3.8, above): auto follows the package, on both systems.
- **Linux stage gate** (M). The stage gates need `cheshire-run.cmd` or PowerShell
  (`scripts/verify_bundle_stages.py:32-34`), so no Linux artifact gets per-stage checks.
- **Resume cannot detect a corrupt cached input** (M). SUCCESS chunks are kept without being
  decoded (`scripts/verify_end_to_end.py:238-255`), and one damaged EXR went through Texturing
  three times.
- **End-to-end gate gaps** (M). **Done 2026-09-27 (docs/04 "0.3.6: tooling debts")**, all four. The gaps:
  - `cpufallback` never forces CPU SIFT
  - PrepareDenseScene is not in `BINARY`/`GPU_MARKERS` (`scripts/verify_end_to_end.py:114-123`)
  - no check that SfM's "edges skipped" warning is absent
  - a never-paired node is caught only at the end of the run
- **verify_packages.py stops at v0.2.16** (S). It had five markers. **Retired 2026-09-27 (docs/04
  "0.3.6: tooling debts")**: the end-to-end and stage gates cover what its literals did.
- **Patch export** (S). Seven edited upstream files are missing from `TRACKED`
  (`scripts/apply_hip_patch.py:43-88`), and the port sources outside `depthMap/cuda/hip` are
  missing from `patches/0002`.
- **Guard against the two patch hazards** (S). A scan found no live case of either (a statement
  inserted after an unbraced `if`, or a ternary passed to a log macro). Add a check that fails the
  build if either comes back.
- **Defender real-time scanning of `build/`** (S, the user's call). Two release-build steps
  failed on scanner locks (docs/04, "0.3.3 release packages"); build_targets.py now retries. An
  exclusion is a machine security setting only the user can make, so it stays optional.
- **CHOLMOD at thousands of poses** (M). There was no penalty at 884 views (304 s vs 323 s,
  `docs/04-validation.md:1049-1054`). Replay Rubble's SfM against both builds. The result is
  informational only, because CHOLMOD cannot ship.

## Upstream reports to file

### Ready to file or open

- **ROCm: layered surfaces and the false 2048 limit** (S). The layered surface calls address a mip
  level instead of an array layer (`docs/14-gpu-sift.md:64-67, :105-106`). The reproducer is
  `hip/port/popsift/bugreport_layered_surface.hip`, and the earlier draft is lost. Rerun it on the
  RX 6750 XT and file only with the user's go-ahead.
- **ROCm: other defects** (M). The fp16 `surf2Dwrite` drop (`hip/tests/surf_probe.hip`) can go in
  the same report. The `__fmul_rn`/`__fadd_rn` contraction first needs a reproducer
  (`docs/11-meshing-cpu.md:281-285`). So does the 0xC0000005 exit when `amdhip64` loads a runtime
  the driver does not support in a non-interactive session, such as a scheduled task
  (`scripts/windows/cheshire-detect.cpp:10-12`).
- **ROCm/clr#285 label** (S). The second-card comment says gfx1010, but the card is gfx1012
  (`docs/upstream/rocm-issue-second-card-comment.md:3`).
- **PopSIFT** (S). The #193 PRs are merged (#201, #202, #203) and the `LinearTexture` type is fixed upstream.
  Opened 2026-10-28: #205, the normalisation race (3e). Filed 2026-10-28 (docs/14, "Upstream's own HIP port"):
  - #206: the HIP port's plain 3D arrays cannot be allocated wider than 2048 on Windows
    (`hip/port/popsift/array3d_test.cpp`), so photographs are refused; 3g is the offered fix. The cause is a
    constant in the HIP runtime's Windows backend, filed 2026-10-30 as ROCm/rocm-systems#14652;
  - #207: its surface read does not clamp the blur level (`texFetchClamped`), where CUDA's layered fetch does: one or
    two extrema per image.
- **AliceVision races and waste** (M). None is drafted:
  - filterByPixSize: survivors depend on thread timing (4p)
  - addGridHelperPoints: shared RNG across threads (4q)
  - the kd-tree reads vertices that other threads are moving (4l)
  - about 50 M discarded slots are left in the kd-tree
  - NaN residuals break `std::sort` in AC-RANSAC (4w)
  - SfmTriangulation shares one `std::mt19937` across the OpenMP loop over tracks, so SfMExpanding
    differs from run to run (found in step 9a). **Filed 2026-10-02 as alicevision/AliceVision#2193**, with
    the nightly's own binary measured (two threaded runs 80,680 against 80,675 landmarks, centres 0.004 % of
    the radius apart; one thread: within 2e-12), the fix (9c) and the legacy engine's two loops of the same
    kind (5n).
- **AliceVision: silent CPU SIFT fallback** (S). No warning is printed when the GPU is denied
  (`feature/sift/ImageDescriber_SIFT.hpp:35`). Add a local warning step and file the same change
  upstream.
- **AliceVision: DepthMapFilter vote buffer** (S). Votes accumulate across neighbours
  (`hip/port/gpu_filter/depthMapFilterGPU.cu:263-270`). Frame it as a question, not a bug.
- **AliceVision: bundle-target fix: taken upstream, nothing to open.** Issue #2182 (filed 2026-09-20)
  was reproduced by the maintainer on 2026-10-13 and the suggested `COMMAND` + quoted list + `VERBATIM` form
  folded into their open PR alicevision/AliceVision#2148 ("fix(bundle): fix MakeBundle and RPATH issues on
  Linux", review pending). The block it adds is the one step 3c writes, plus `USES_TERMINAL`; 3c is guarded by
  `"VERBATIM" not in t`, so it skips itself once #2148 is in the submodule. Drop 3c then. **Dropped 2026-12-18:**
  3.4.0 has the quoted list and `VERBATIM` (a60c4a8, #2232), and 3c is gone from `apply_hip_patch.py`.
- **Upstream PRs against the patch set: dry run 2026-10-14** (`scripts/dryrun_patch.py`, which runs
  `apply_hip_patch.py` on another checkout through `CHESHIRE_AV_DIR` and lists every anchor that misses).
  - **alicevision/AliceVision#2202** (camera model fixes, open): its 11 commits on our f2447d4 apply with **0** misses.
    Numbers: for a camera without an `Undistortion` (every test set, Meshroom's default) `CostIntrinsicsProject` now
    multiplies by an identity weight, `1*a + 0*b`, the same values; the analytic and Grin paths call it and follow.
    Read from the diff, not yet built. The fused projection (`projectionCheshire.hpp`) took a camera with a distortion and an
    `Undistortion`, which #2202 moves to undistorted space with a weight. **Guarded 2026-10-14**: any `Undistortion`
    now keeps `CostIntrinsicsProject`. The 41 views and the engine bay give the 2026-10-06 cameras (`361ddd5cf663cfe6`,
    `af98cde31a5f153c`), as they must: no test camera has an `Undistortion`.
  - **alicevision/AliceVision#2190** (Boost to C++20 std, open): 3 misses, all `fuseCut/GraphFiller.cpp`'s
    `<cmath>` include anchor (the steps at `apply_hip_patch.py` 5555, 6h, 6p). No behaviour change claimed.
  - **develop since f2447d4** (8b23adb, 59+ commits): 6 misses. #2200 (unused includes) moves the anchors of 8d, 8e,
    10b and 13a; 795ece5 changes the `CMAKE_CUDA_ARCHITECTURES` block; #2150 (exposure on every read path) moves
    the `fileIO.cpp` profile anchor and may change what the image reads return, which Cheshire's direct readers
    (CheshireJPG, CheshireEXR, the RGBA read) must then match. Check that before the next submodule bump.
- **OpenMesh `/bigobj`** (S). Exported without a language guard
  (`docs/upstream/openmesh-bigobj-language-guard.md`).

- **Meshroom/AliceVision nightlies: the Python bindings cannot load** (S). **Commented 2026-10-02** on
  alicevision/AliceVision#2145 (open since June, no cause given) with the cause: the AliceVision nightly's
  `pyalicevision` is built for Python 3.12 (`build-windows.yml`) and the Meshroom nightly is frozen with 3.11
  (`build-binary.yml`). With the real bindings, 19 node descriptions fail to load and `meshroom_batch` still
  saves the graph and exits 0, with empty inputs downstream
  (https://github.com/alicevision/AliceVision/issues/2145#issuecomment-5953272527). alicevision/Meshroom#3149 was the same
  report, closed by its author in favour of alicevision/AliceVision#2145.

### Promised upstream

- **A functional-test pipeline for AliceVision** (after 0.3.7). In discussion #2116 AliceVision asked for our SfM
  evaluation as functional tests, "some pipeline for meshroom but located inside alicevision repository". Promised
  (2026-09-30): the SfM quality comparison as a `.mg` pipeline next to `photogrammetry.mg` in AliceVision's `meshroom/`,
  with a comparison node, on `dataset_monstree` and the new SfM nodes (TracksBuilding, SfmBootstrapping, SfmExpanding).
  The deliverable is a draft PR.
  - **Opened 2026-10-03 as draft alicevision/AliceVision#2194** (`dspl1236:dev/sfmQualityPipeline`, 4 commits on
    develop 5d73fa0). It adds `sfmQualityComparison.mg` (photogrammetry.mg's sparse chain, the last three nodes repeated
    for seeds 1 to 10, view ids from the file names), the `SfMComparing` Python node (Welch t-test on views, landmarks
    and RMSE, pose agreement after a similarity alignment, raising on FAIL), `--randomSeed` on the three new SfM programs
    (default unchanged), `pyalicevision.sfm.RMSE`, and a build-linux.yml step on monstree mini6 at 4096 resection
    iterations against a stored reference. Validated in CI's own image (alicevision-deps:2026.09.29) on four cores: the
    step replayed from the workflow passes in 64 s, ten other seeds pass, and a worse configuration fails.
  - Lessons from it: CameraInit's default view id hashes the folder of images that have no serial number or unique id
    (`sfmData/uid.cpp`), so results depend on where the dataset sits; and in pyalicevision `getPose()` returns by
    value, so `getPose(view).getTransform()` dangles.
  - Offered in the PR as separate fixes, not filed: an SfM-only configure fails (`find_package(nanoflann)` runs only
    for MVS or LIDAR, but `aliceVision_sfm` links it), and `aliceVision_sfmBootstrapping` declares `-t` twice.

### Waiting on maintainers

- **PR #2181 merged 2026-10-01** into `develop` for 3.4.0 (the UVAtlas comparator; issue #2180 closed), and **PR
  #2179 merged 2026-10-06** (the inversion count read as an int; approved and merged by the same maintainer,
  merge commit f2447d4, 3.4.0 milestone; issue #2178 closed). Both are in `develop`, 41 commits past the pinned
  submodule (2cb1a39): 13 merges, the others Ceres 2.3 support (a version-conditional `DynamicCostFunctionToFunctor`),
  Windows and Docker build changes, Python packaging, and three math fixes (the radial4 and fisheye1 Jacobians, the
  SO3 logarithm at a half turn). They touch five files the generator patches: `CMakeLists.txt`, `src/CMakeLists.txt`,
  `src/aliceVision/sfm/CMakeLists.txt`, `Mesher.cpp` and `UVAtlas.cpp`. **The submodule moved to f2447d4 the same
  day** (docs/04, "AliceVision develop f2447d4"): step 4u and `CHESHIRE_INVERT_OLD` dropped, step 7f's anchor follows
  upstream's `LEMON::lemon` line, every output on the test sets the same bytes but Texturing's, which #2181 changes
  (Cheshire left that bug alone, docs/10). The fork stays for draft #2194 (`dspl1236:dev/sfmQualityPipeline`). Issue
  #2182 was answered on 2026-10-13 (into #2148, above); popsift#193 has no maintainer reply yet.
- The #2344 SfM fix was posted with a PR offer (`docs/drafts/meshroom-2344-comment.md:93`), and
  nobody has replied.
- Discussion #2116 (2026-09-26): asked where functional tests should live (see "Functional tests
  upstream"). The maintainer prefers autodiff Jacobians upstream for now.
- The HIP backend and planner PRs (L) are blocked on discussion #2175 or #2116. The planner still
  depends on `cheshire::bridge` (`scripts/apply_hip_patch.py:228-240`).

### Corrections to posts already made

- Show-and-tell #2183: the "without checks" times for False Door (320 s, 5022 s) came from the
  earlier workaround run (`docs/drafts/alicevision-show-and-tell.md:53-54`; this run's Meshing
  without checks is 479-489 s), and the exactness row labelled "depth-map filter vote pass" is
  Meshing's filterByPixSize check (`:68`). Public edit: needs the user's OK.
- The #2116 reply (as corrected earlier today) says every CPU-stage port except the matcher has a
  self-check; the DepthMapFilter port has none either (`hip/port/gpu_filter/` has no check mode;
  `CHESHIRE_FILTER_CHECK` belongs to Meshing's filter). Public edit: needs the user's OK. Its
  "seven binaries" was true when posted.

### Outreach (the user's posts)

- r/photogrammetry, r/ROCm, r/LocalLLaMA, Level1Techs and Phoronix. Only r/LocalLLaMA has a draft
  (`docs/upstream/reddit-localllama.md`), and it needs a fact-check first.

## Parked and exploratory

### Parked from the 0.3.4 group

- **ARM: Jetson, then phones, tablets and Snapdragon laptops** (the user's idea, 2026-09-28). The
  steps, in order:
  1. **Jetson (aarch64 Linux + CUDA)** first: the CUDA backend on an ARM host. It is a
     cross-build of AliceVision's dependencies and one more CUDA target, and needs a board
     (a Jetson Orin).
  2. **A Vulkan compute backend** for the ports, the one route to Android, Windows on Snapdragon
     and Apple (through MoltenVK). It also covers the Intel spike (garage-pc). SPIR-V's
     `NoContraction` can keep the ports' no-FMA exactness.
  3. **A phone front end** over the pipeline, like the house-pc node app; Meshroom's Qt interface
     does not come along.

  The CPU side builds for arm64 as it is. On a phone the limits are shared memory and heat, which is
  the memory bridge's job. Today a phone can capture and upload to the node app.

- **Linux capped-run 110-pixel difference** (M). One view differs by 1e-6 on Linux only
  (`docs/02-memory-bridge.md:306-310`). A few hours of triage would help: repeat the uncapped run
  as a run-to-run control, which Linux has never had.
- **geogram cell numbering** (M). Identical input produces different cells on every run (c23c1ae).
  One untested lead: `GEO::initialize()` runs before the single-thread switch
  (`fuseCut/Tetrahedralization.cpp:25, :36`). A report to geogram waits on that lead.
- **Fixed-point meshing votes** (M). The design is ready. The costs are 1.2 GB against 694 MB, and
  it gives no reproducible mesh while geogram renumbers cells.
- **Parallel Delaunay** (S-M, unverified). geogram 1.9.3 ships PDEL. Nobody has checked whether our
  builds enable it or whether it gives the same cell set.
- **Fusion re-decode** (S). Filtered maps are decoded three times inside Meshing, but only a few
  seconds are at stake.
- **Direct OBJ writer scope** (M). It handles OBJ only, without normal, bump or displacement maps
  (`scripts/apply_hip_patch.py:2908-2922`). Measuring the engine-bay save once would be S.

### DepthMap

- **Large-set per-pixel slowdown** (L). About 3x slower per pixel beyond the pixel ratio
  (`docs/04-validation.md:913-914`). Profile before any kernel work.
- **rocprofv3** (M, optional). Never run. Its stated reason (a gap to the 1080 Ti) no longer holds.
- **Texture-window caching and float-accumulator SGM streams** (L each). Both change the output,
  and the GPU is already saturated (`docs/05-performance.md:67`).
- **Hand-built hardware mip chain** (L). Worth 4-9 %, at the price of per-generation descriptor
  layouts.
- **Images to host below one tile** (M). Never tried at a 1 GB cap on Linux, and it keeps byte
  identity (`docs/02-memory-bridge.md:170`).
- **Bridge under genuine pressure, and vs unified memory** (M). No real data set has spilled so far
  (`docs/18-cuda-build.md:295-317`).
- **Re-tune defaults on large sets** (M). The max-flow constants were tuned on the engine bay only
  (`hip/port/gpu_maxflow/maxflowGPU.cu:307-317`).

### Extraction and matching

- **GPU DSP-SIFT** (XL). A cheaper option (S) is a GPU sift preset, plus a line in USING.md.
- **High keypoint caps** (S). Run 50k, 100k and 200k once now that the extrema counter is fixed.
- **GPU matcher throughput** (L). Register tiling is "a project, not a patch"
  (`docs/07-gpu-matcher.md:125-129`). Smaller steps first: run the shelved sliced variant
  (`CHESHIRE_MATCHER_SLICED=1`) on RDNA1/2, and batch per search instead of per pair.
  - 2026-10-03: `dot4_peak.hip` shows `v_dot4_u32_u8` at full rate on the RX 9070 (39.4 TMAC/s, `knn2_u8` 8.3). Two
    queries per thread (`knn2_dot4q`) is now NVIDIA's default (2.03x on Pascal) but only 1.13x on the RX 9070, which
    takes the WMMA kernel anyway; on RDNA1/2 it is unmeasured (`CHESHIRE_MATCHER_KERNEL=dot4q`). The transfers (about
    0.55 ms per search) are the next cost on every card.
- **The matcher on the matrix cores, exact** (L; added 2026-10-01 from the user's question about FP8). Brute-force
  matching of 8-bit SIFT descriptors is an integer matrix multiply (every query against every database row), and
  RDNA3 and RDNA4 have WMMA with 8-bit integer inputs and 32-bit integer sums: a 16x16x16 block per instruction
  against today's packed `v_dot4_u32_u8` (four multiply-adds). Integer sums keep the distances, so the matches, exactly
  what they are (the largest dot product of two 128-byte descriptors is 128 x 255 x 255, about 8.3 M, far inside
  int32); the iu8 instruction's operand-signedness flags take the unsigned bytes. RDNA1/2 have no WMMA and keep the
  dot4 kernel; the CUDA build's counterpart would be the int8 tensor cores (sm_72+; the GTX 1080 Ti has none). FP8
  itself is no use here: it would change the output, which every port is held to.
  - Why it matters now: with the Fast Ransac counts the GPU matching phase is most of FeatureMatching on large sets
    (False Door, 0.3.9: about 375 of 443 s; geometric filtering 67 s). Measure the phase's share on the engine bay and
    the False Door first, then write the kernel behind a switch with the existing self-check
    (`CHESHIRE_GPU_MATCHER_CHECK=1`, every sampled query against upstream's brute force) as the gate.
  - Open points: the 2-NN selection still runs per query after the block products; descriptor counts are not multiples
    of 16 (pad, as the dot4 kernel's tiles do); gfx11-generic and gfx12-generic code objects must carry the WMMA
    variants of their family.
  - **Experiment done 2026-10-02** (`hip/tests/gpumatcher_wmma/`, RX 9070). `wmma_probe.hip` pinned gfx12's operand
    and result layout; six kernel versions followed (table in `wmma_matcher.hip`'s header). The keeper, v6: two or
    three 16-query tiles per wave, the database in 240-row LDS windows filled with conflict-free 8-byte stores, and per
    candidate one shift-add, a max and a min-max on a 32-bit key 256 (2 dot - rowNorm) + f. The tie field f
    (254 - row in the window, 255 for the two carried over from earlier windows) keeps the lower row on equal distances.
    On 8 engine-bay pairs of 20000 x 20000 it takes 21.0-21.4 ms against the dot4 kernel's 197 ms (9.3-9.4x), every
    query identical in rows and distances. `wmma_edge.hip` adds 570 runs per seed (database sizes 0 to 7201 around
    every tile boundary, all-0 and all-255 descriptors, and heavy exact ties: about 28 000 of 49 000 queries have equal
    nearest and second distances); three seeds, no mismatch. `wmma_peak.hip`: the card sustains 144 TMAC/s of WMMA alone
    and about 112 with v6's 3 VALU per value, so v6 (77 TMAC/s) runs at about 70 % of what this design allows.
  - What the node would gain: FeatureMatching's own profile (`CHESHIRE_GPU_MATCHER_LOG=1`, engine bay, Fast Ransac
    counts) shows 945 searches of 20000 x 20000 in 6.32 s per chunk, 6.69 ms each, of which about 6.15 ms is the
    kernel and about 0.5 ms the synchronous query upload and result download. With v6 a search would take about
    1.2 ms: the engine bay's search phase from about 38 s to about 7 s over its 6 chunks, the 41 views' from 5.5 s to
    about 1 s. After that the transfers are the larger cost (the "batch per search" item above).
  - Integration (M): `search2()` takes v6 for uint8 descriptors of dim 128 on gfx12 devices (the kernel only in gfx12
    code objects, the dot4 kernel everywhere else), plus one `rowNormsU8` launch for the query norms; the self-check
    and the gate as above. gfx11's WMMA has other operand shapes (`v4i` per lane, not `v2i`) and needs its own probe, on
    an RDNA3 card we do not have.
  - **Integrated 2026-10-03, not released yet** (`docs/07-gpu-matcher.md`, last section): `knn2_wmma` on gfx120x and
    `knn2_dot4q` (two queries per thread, 2.03x on the GTX 1080 Ti) on NVIDIA sm_61+; `CHESHIRE_MATCHER_KERNEL` picks one.
    FeatureMatching on the RX 9070: 41 views 9.9 / 8.8 s -> 4.0 / 4.0 s, engine bay 57.3 / 56.4 s -> 25.6 / 24.9 s. On
    the GTX 1080 Ti (0.4.0 CUDA bundle, matching library rebuilt): 41 views 13.1 / 13.0 s -> 9.8 / 9.8 s. Matches
    byte-identical everywhere; self-check 53,300 of 53,300 on each card. Next: the release gate with it, an RDNA2 card
    (the user can swap one in) to decide `knn2_dot4q` for RDNA1/2, and the transfers.

### Other

- **Failed EXR write segfaults** (M). Reproduce it and add a free-space preflight
  (`docs/04-validation.md:940-945`).
- **HIP RDC** (S). Never built anywhere, and blocked on Windows.
- **ROCm 6.4 fallback bundle**. Only needed if the gfx1031/1032 SIGSEGV actually shows up.
- **Segmentation on AMD** (L). Only the CUDA provider is wired up (`segmentation.cpp:58-61`).
- **Intel spike on garage-pc** (L). Stays parked. Check the toolchain route first, since the box
  runs Windows.
- **CUDA Linux bundle under WSL2 on NVIDIA**. Untried and not ruled out.

## Not planned

- Automatic tile-size planner: it breaks byte identity across caps
  (`docs/04-validation.md:353-354`).
- WSL2 as a runtime: it has no textures (`docs/06-linux-build.md:30`).
- The rejected DepthMap tuning and chunk-level parallelism (`docs/05-performance.md:63-75, :84-85`).
- The 25-descriptor PopSIFT difference between runtimes (`docs/14-gpu-sift.md:356-362`).
- AC-RANSAC on the GPU: iterations are not independent (`docs/15-acransac-cpu.md:226-238`).
- The NFA tail-bound pruning, a recorded dead end (`docs/15-acransac-cpu.md:207-224`).
- QR for the over-determined branch (never reached) and the spherical solver (no fisheye data).
- Reporting FeatureMatching's doubled count lines: they are pre- and post-grid-filter, not a bug.
- Replacing geogram (XL).
- Float-atomic votes and max-flow flow totals: the labelling is the verdict.
- Bucketing visibility votes by owner: 17 % slower, reverted.
- DepthMapFilter's second pass on the GPU: it is a cheap threshold pass.
- Global SfM: it changes the geometry. (SfM on the GPU is no longer here: see 0.3.5, "Bundle
  adjustment on the device".)
- ImageMatching and MeshFiltering speed: 37 s of a 16 h run.
- Masking or a turntable-aware pipeline.
- Vulkan compute and ZLUDA: HIP proved sufficient.
- GCN4 / Polaris: ROCm 7.2 refuses the RX 570.
- Generic RDNA1/2 code objects on Windows: code-object v6 is not production-ready.
- RX 7000/9000 on pre-AVX2 Windows CPUs. The tiers were dropped (0.4.5); since then such a machine is told why
  and runs Meshroom's own binaries instead of crashing. An AVX build of the rocm7.2 payloads would change their bytes.

## Stale text to fix

### README.md

Fixed on 2026-09-30, with 0.3.7's own changes (Grin and SfM, nine paired nodes, the 0.3.7 gate in
Status): the Meshing, Texturing and PrepareDenseScene rows, the whole-job figure's version, RDNA2's
missing mipmapped arrays, GPU SIFT on generic targets and on Vega and the APUs, the RDNA3 call for
testers (one Windows zip, both AMD packages, `scripts\run-depthmap.cmd` now runs a bundle through
its `cheshire-run.cmd`, Python requirements stated), the history list (the DepthMapFilter cache, the
texturing downscale, QR opt-in since v0.2.18, six generic targets, the CUDA build), SfM's place in
Not planned, Building, and Status. The UNTESTED claim is now stated as it is: no zip since v0.3.2
carries the list and the launcher never read it (Hardware coverage, 0.3.8).

### USING.md

- `:149`: "same poses" does not hold at 884 views.
- `:158-159`: the 13x image-spill figure is out of date, and `PLANNER=2` does not send images to
  host.
- `:167-168`: `verify` covers the Meshing checks only.
- `:201`: `=0` turns QR on.
- `:216`: lists 7 of the 12 configs.
- Missing: `CHESHIRE_GPU_RESIZE`, `CHESHIRE_GPU_RESIZE_CHECK`, `CHESHIRE_UNDISTORT_MAP`,
  `CHESHIRE_UNDISTORT_MAP_MB`, `CHESHIRE_PDS_PROFILE`, `CHESHIRE_OBJ_ASSIMP`, and a note that WSL2 is
  not a supported runtime (`CHESHIRE_INVERT_OLD` went with step 4u, 2026-10-06).

### docs/

- `docs/00-scope-and-findings.md:22` and `docs/03-port-status.md:21-23`: the option is
  `ALICEVISION_USE_HIP`. `docs/00:29-31`: DirectML segmentation still needs a port.
- `docs/01-toolchain-windows.md:79-81`: OpenMP comes from `third_party/llvm-openmp`. `:91-96`:
  superseded by `:98`.
- `docs/02-memory-bridge.md:75-76`: the bridge is not HIP-only. `:221-222`, `:326`: record that
  auto tile sizing was rejected. `:287-288` contradicts `docs/18-cuda-build.md:307-308`.
- `docs/04-validation.md`:
  - `:82-84`: "not yet profiled" is out of date.
  - `:172`: "CUDA-only" is present tense.
  - `:349-356`, `:509-510`: the sort did not make pipelines reproducible.
  - `:390`, `:563-565`: the SfM RNG is seeded but shared across threads.
  - `:441-443`: overstates the 8 GB risk.
  - `:515`: the label is wrong.
  - `:541-542`, `:553-556`: name what fusion work is actually left, and the iteration cap used.
  - `:559-561`: says Ceres links CHOLMOD.
  - `:647-649`, `:653`, `:694`, `:973`, `:1103`: the image peaks are half the true size.
  - `:680`, `:1152`: fix after the knn pragma run.
  - `:745-746`: omits the write phase.
  - `:763-765`: says the item is queued behind work that has shipped.
  - `:941-943`: crash attribution; "124 GB" was the whole cache.
  - `:944`: resume also clears ERROR, KILLED and STOPPED.
  - `:973-974`: raw log text.
  - `:1038-1039`: the CPU share omits PrepareDenseScene (the published v0.3.3 release notes,
    `docs/releases/0.3.3.md:53-54`, repeat it; a public edit, needs the user's OK). Also record
    the 30 GB Rubble trim.
  - `:376`, `:385-388`: the skull entry says incrementalSfM is not paired; 0.3.3 pairs it.
- `docs/05-performance.md:13-15`, `:33-37`, `:79`: the 1080 Ti gap was based on the 105.5 s
  figure. `:45-46`: name `CHESHIRE_SGM_LEGACY`.
- `docs/06-linux-build.md`:
  - `:53-55`, `:95-96`: the node does not use `gpu-precheck.sh`.
  - `:61-62`: RDC is untested, not "expected to work".
  - `:91-94`, `:132-133`: Meshroom 2023.3 does drive these binaries.
  - `:119`, `:126`, `:128-129`: the card is an RX 6750 XT, and gfx1031 was clean on 7.2.
  - `:166-170`: say Option 3 is parked.
  - `:213`: the zip is retired.
  - `:235`: the rule needs `bind`.
- `docs/07-gpu-matcher.md:111-112`: NVIDIA has had the GPU matcher since v0.3.0.
- `docs/09-gpu-meshing-votes.md:63-65` and `docs/11-meshing-cpu.md:51-56`: these shipped in
  v0.2.10 and v0.2.11.
- `docs/10-gpu-texturing.md:31-33`, `:52-53`: out of date after 0.3.2 and 0.3.3.
- `docs/11-meshing-cpu.md:149-156`: reproducibility claims. `:242`: `FUSION_PROFILE` was never
  committed.
- `docs/13-gpu-visibilities.md:60-63`, `:84-88`: says fusion is racy and left to do. `:66-68`: fix
  after the pragma run.
- `docs/14-gpu-sift.md`:
  - `:345-348`: says extraction order varies.
  - `:445-447`: name the two log blocks.
  - `:467-480`: RDNA1/2 have run, and the CUDA build exists.
  - `:474`: the AliceVision version disagrees with `docs/18-cuda-build.md:70, :130` and
    `docs/04-validation.md:48`.
- `docs/15-acransac-cpu.md:147-153`, `:168-171`: the RNG explanation. `:245-256`: point to docs/17.
- `docs/16-bundling.md:89-96`: generic PopSIFT does not work. `:146`: the gfx1010 matcher path
  differs.
- `docs/17-svd-nullspace.md`:
  - `:1`, `:8-9`: QR shipped in v0.2.18, not 0.3.0.
  - `:91`, `:159`: `CHESHIRE_SVD_NULLSPACE` does not exist.
  - `:93-96`: likely the 2048 vs 50000 iteration cap; confirm with one rerun.
- `docs/18-cuda-build.md:269-275`: CUDA camera images are counted since 5f. `:376`: filed as #2182.
  `:489-491`: settled by 6714ed7. `:517-519`: verified.
- `docs/upstream/alicevision-bundle-libs-paths.md:4`: filed as #2182.
  `rocm-issue-host-atomics.md:1, :14`: still labelled a draft, and the AtomicOps claim is wrong.
  `alicevision-discussion.md:13`: old title.

### Code comments

- `scripts/apply_hip_patch.py`:
  - `:113-115`: step 1a comment still describes float4.
  - `:263`: the Image class is no longer empty on CUDA.
  - `:445`: filed as #2182.
  - `:1695`: says score order; the code uses index order.
  - `:1839-1840`: says the RNG reset fixes insertion order.
  - `:2329`: `FUSION_PROFILE` does not exist.
  - `:3412-3413`: says every port file has the pragma.
- `scripts/apply_popsift_patch.py:56-59`, `:80-82`: the rationale is from before the fix.
- `scripts/verify_end_to_end.py:21`, `:33-42`, `:60-63`, `:161-163`, `:181-182`, `:185`,
  `:296-297`, `:390-394`.
- `scripts/linux/meshroom-pair.sh:4-14` and `scripts/windows/meshroom-pair.cmd:4-11`: say seven
  nodes and name the old switch.
- `hip/compat/include/cheshire/bridge.h:8`: should cite step 1j. `:15-16`, `:22-23`, `:144` and
  `hip/port/bridge_v2/planner.cpp.txt:2`: the 13x figure. `bridge.h:229`: the AtomicOps claim.
- `hip/port/gpu_knn/knnGPU.cu:10`, `hip/port/gpu_blur/simBlurGPU.hpp:9`,
  `scripts/linux/build-alicevision.sh:8-9`, `scripts/verify_bundle_stages.py:143`.
- `scripts/windows/build-ceres-nosuitesparse.cmd:2-3` and `scripts/windows/package-cuda.ps1:150`:
  control characters where backslashes were lost.

### Small decisions that ride the doc pass

- Keep or remove `CHESHIRE_TEXTURE_FLOAT4`, `CHESHIRE_SGM_LEGACY` and `CHESHIRE_MATCHER_NO_DOT4`,
  and document the ones kept (S).

### Published release pages

- GitHub v0.2.12-v0.3.2 still have hard wraps. Forgejo 102 and 103 still make the wrong gfx1012
  claim, and 100, 101, 102 and 105 need reflowing. These are public edits, so ask the user first.
