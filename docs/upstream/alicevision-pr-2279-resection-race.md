# Comment: alicevision/AliceVision#2279 (the parallel resection race, issue #2277)

Posted 2026-12-10: https://github.com/alicevision/AliceVision/pull/2279#issuecomment-7595435886

#2279 fixes, in upstream's legacy sequential SfM, the race Cheshire fixed as step 7c (0.3.7): resections computed in
parallel against a read-only scene, applied in group order, one seeded generator per view. The comment confirms the race
from a real dataset (the False Door crashed there once, 2026-09-28) and names the two places 7c differs. Reading #2279
also showed a case 7c missed: two views of one rig frame in a group, fixed as step 17b (docs/04-validation.md).

---

We hit the same race in [Cheshire](https://github.com/dspl1236/Cheshire), our HIP build of AliceVision for AMD GPUs: the legacy SfM crashed once in this loop, on a real dataset with five cameras. Our fix ([6f49af4](https://github.com/dspl1236/Cheshire/commit/6f49af4b386d603d66096532090ecd6fa40d9d06), in our releases since 0.3.7) has the same shape as this PR. The parallel loop only reads the scene, the results are applied afterwards in group order, and each view gets its own generator, seeded from the seed, the view id and the resection pass.

Our version differs in two places you may want to weigh:

1. **Refinement of a view whose intrinsic is already reconstructed.** `SfMLocalizer::refinePose` adjusts a clone of the intrinsic and only assigns it back when `refineIntrinsic` is true, so for these views it writes nothing shared. We keep their refinement in the parallel loop, and only the views of a not-yet-reconstructed intrinsic take the serial path. I haven't timed how much of a group the refinement takes with Ceres, so this may not be worth it.

2. **Several views of a new intrinsic in one group.** Here they are all localized with the intrinsic from before the group, as the description says. We resect those views one at a time, after the others, so from the second one on they are localized with the intrinsic the first one refined. That's the same as when views are resected one per group (the first `nbFirstUnstableCameras`). The cost is that those views lose the parallel loop, which in a group like the one in your test (30 views of a new intrinsic) is the whole group. Both seem valid to me; it's speed against localizing with the refined intrinsic.
