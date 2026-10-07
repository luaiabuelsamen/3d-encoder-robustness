# Handoff

## Goal
Measure what 3D structure buys and costs in robot policies, and land the useful parts in LeRobot. Fork at `~/projects/lerobot`.

## Current state
Study complete and written up (`paper/report.md`, `README.md`). Two PRs open
against huggingface/lerobot, neither reviewed yet:

- **#4696** DP3 + depth-to-point-cloud path. 1 commit, 15 files. 988 tests pass
  on the combined branch (2 failures reproduce on unmodified `main`). ruff,
  docstrings and interrogate clean (interrogate 52.7% vs a 52.0% floor; main is
  52.6%). Branch `3d-pointcloud-observations`.
- **#4709** LIBERO depth + intrinsics. 1 commit, 3 files, 7 tests. Branch
  `libero-depth-observations` (also checked out at `~/projects/lerobot-libero`).
- `benchmark-dp3-libero` merges both. Not for review; it is the test rig.

## Key results (numbers)
- **Calibration law**: eps of miscalibration displaces the reconstruction by
  `sqrt((pi/4 * d * sin eps)^2 + t^2)`. Measured/predicted **0.98**, constant
  0.5-10 deg, zero fitted constants.
- **Decoder beats input**: same pixels, regress vs heatmap+unproject, 21.9 ->
  7.5 mm.
- **Fusion buys coverage, not density**: 4 cameras nearly triple object pixels
  (30.4 -> 83.6) but the object's *share* is unchanged (0.473% -> 0.442%),
  identical at 1024 and 4096 budgets. Wins on occlusion only (5 of 7 frames).
- **6D rotation packing bug**: encoder packed rows, decoder read columns, so the
  round trip negated yaw. Offline metrics read healthy (13.3 deg) because both
  sides decoded the same wrong way. Closed loop 0.10 -> ~0.48 picked after a
  one-line fix; translation unaffected (11.0 vs 11.0 mm at 6k steps).
- **LIBERO depth verified** on GPU through the public wrapper: median 48.7 mm,
  all five objects' depth in front of their centres.
- **LIBERO depth dataset**: 500 episodes, 62,250 frames, 24 min, Modal volume
  `dp3-libero-data`. Depth 0.684-3.066 m, 1024/1024 unique points.
- **DP3 vs stock DP** (CPU, 3 seeds, same data): dp 0.1333 +- 0.0236 (15.7M), dp3 0.1359 +- 0.0057 (4.6M). Dynamics only, no rollouts.

## Known problems and overclaims
- **Closed loop is nondeterministic.** One checkpoint gave 0.33/0.47/0.53/0.60
  picked across four runs. I published 0.60 as "the result"; it was the top of
  the range. Never quote a single n=30 number. See `results/README.md`.
- **A published aggregate mixed datasets**: two seeds from the re-recorded data
  and one stale file from the old camera. Fixed; result files now carry a
  fingerprint and `scripts/summarise_dp3_vs_dp.py` refuses mismatches.
- **EVO1 cited as merge precedent was wrong**: its author is the maintainer who
  merged it. No recent case exists of an outsider landing a new policy.
- `rvt 0.40` vs `dp3_pcd 0.33` in `closed_loop_both.json` is inside the noise.
- No benchmark success rates and no Hub checkpoint for either PR.

## Next steps
1. Enable Actions on the fork (`.../settings/actions`); CI has never run, only
   "Label PR". Pre-run green CI and link it, as PR #4703's author did.
2. Consider splitting #4696 into three: the 4 `DiffusionModel` hooks (~60
   lines), the pointcloud/processor/intrinsics infrastructure, then DP3. The
   first two are the mergeable kind; one 2000-line PR is the least mergeable
   shape.
3. Publish the LIBERO depth dataset to the Hub so anyone can run the benchmark.
4. Train DP3 and stock DP on it; report LIBERO success rates (~$8 train, ~$27
   for 50 rollouts x 10 tasks x 2 policies x 3 seeds).
5. Reviewers: `imstevenpmwork` (gatekeeper) and `Maximellerbach`. Both tagged.
