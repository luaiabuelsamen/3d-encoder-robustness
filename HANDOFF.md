# Handoff

## Goal
Measure what 3D structure buys and costs in robot policies, and land the useful parts in LeRobot. Fork at `~/projects/lerobot`.

## Current state (2026-12-20)
Study complete and written up (`paper/report.md`, `README.md`). A fresh clone
runs: `make check` (about 4 min on the Jetson) needs no data; the stress-axis
check moved to `make check-data`, which records the test split first.

Four PRs open against huggingface/lerobot, all mergeable. None has a maintainer review; only
Copilot has commented. #4696 (DP3 and the depth path in one PR) was closed on
2026-10-14 in favour of a three-part split:

- **#4862** Subclassing hooks for extra global conditioning in Diffusion Policy,
  no behaviour change by default. +185/-2. Branch
  `split/4696-1-diffusion-hooks`. Rebased 2026-12-20 onto upstream's
  `pad.time.action` rename (#5760); mergeable.
- **#4863** Depth to point-cloud processor step and RealSense intrinsics.
  +1199. Branch `split/4696-2-depth-pointcloud`. Mergeable, rebased
  2026-12-09. JonnyFaeth (community) tested it and found two edge cases (empty
  frames, all-NaN depth); both fixed with tests in 40edad7. Asked them for an
  approval on 2026-12-09; no reply yet.
- **#4864** DP3 (3D Diffusion Policy), built on the two above. +2210/-2.
  Branch `split/4696-3-dp3`. Rebased 2026-12-20; mergeable. 77 PR tests and
  upstream's `test_policies.py` pass.
- **#4709** LIBERO depth + intrinsics. 1 commit, 3 files, 7 tests. Branch
  `libero-depth-observations` (also checked out at `~/projects/lerobot-libero`).
  Rebased 2026-12-20 onto upstream's env refactor (envs/libero.py moved to
  `sim/integrations/libero.py`); the test's imports were fixed to match.
  Mergeable. The LIBERO-dependent tests were run against a stub `libero`
  package; real rendering was last verified on Modal, before the rebase.
- `benchmark-dp3-libero` merges DP3 and LIBERO depth. Not for review; it is the
  test rig.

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
- No benchmark success rates and no Hub checkpoint for any of the PRs.

## Next steps
1. All four PRs are mergeable as of 2026-12-20; they need a review, and will
   drift again as main moves.
2. Re-run the LIBERO depth check on a GPU with LIBERO installed, now that
   #4709 sits on upstream's new simulator core.
3. Get CI to run. Actions is enabled on the fork but no workflow has ever run
   there, and the upstream PRs show no checks. Pre-run green CI and link it,
   as PR #4703's author did.
4. Publish the LIBERO depth dataset to the Hub so anyone can run the benchmark
   (nothing is on the Hub yet).
5. Train DP3 and stock DP on it; report LIBERO success rates (~$8 train, ~$27
   for 50 rollouts x 10 tasks x 2 policies x 3 seeds).
6. Reviewers: `imstevenpmwork` (gatekeeper) and `Maximellerbach`. Both tagged.
   Ping once CI is green.
