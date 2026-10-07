# What is in here, and which files predate the rotation fix

On 2026-09-21 a bug was found in the 6D rotation encoding: `rot_to_6d` packed a
rotation's two columns row-major while `rot6d_to_matrix` read them
column-major, so a decoded rotation about z came back with its yaw negated and
the executor drove every grasp mirrored. See §8 of `paper/report.md`.

**Translation results are unaffected.** The bug lived entirely in the rotation
path, and the retrain confirms it: the corrected run matches the old one step
for step on translation (11.0 mm vs 11.0 mm at 6000 steps, 6.4 vs 6.8 at
12000). Every grid, sweep and calibration result below therefore stands.

**Closed-loop results are affected**, because the closed loop is the only place
a predicted rotation was executed. Files are marked accordingly.

| file | status |
|---|---|
| `grid_s01.json`, `grid_seed0.json`, `grid_cross.json` | valid — translation metric |
| `calibration_law.json` | valid — no policy involved |
| `precision_cliff.json` | valid — oracle keyposes, no predicted rotation |
| `fusion.json`, `fusion_4096.json` | valid — no policy involved |
| `closed_loop_fixed.json` | **current** — 0.60 picked / 0.50 placed |
| `closed_loop_12k.json` | superseded — 0.10 picked, mirrored heading |
| `closed_loop_12k_yaw.json` | superseded — the oracle-heading diagnostic that localised the bug (0.50 picked) |
| `closed_loop_6x.json`, `closed_loop_partial.json` | superseded — mirrored heading |

The superseded files are kept deliberately. They are the measurement that
found the bug, and a repository that quietly deletes its wrong numbers is
harder to trust than one that labels them.

## Added later in the session

| file | what it is |
|---|---|
| `closed_loop_determinism.json` | the same checkpoint run **twice in one process**: 0.47/0.27 and 0.53/0.33. This is why no single 30-episode closed-loop number should be quoted. |
| `closed_loop_both.json` | rvt 0.40/0.23 against dp3_pcd 0.33/0.20 at n=30. The gap is well inside the noise above; do not read it as an ordering. |
| `closed_loop_n150.json` | **partial.** References only (expert 1.00/0.95, oracle 0.98/0.81 at n=150). The policy arms were killed before they ran. Kept because the references at n=150 are a better baseline than the n=30 ones. |
| `fusion.json`, `fusion_4096.json` | the fusion measurement; valid, no policy involved. |

**The closed-loop evaluation is not deterministic.** Four runs of one
checkpoint gave 0.33, 0.47, 0.53 and 0.60 picked. GPU rendering and inference
are not bit-reproducible and this is a closed loop, so a sub-millimetre
difference in one predicted keypose changes the next contact. The spread
matches the binomial standard error at n=30, so most of it is ordinary
sampling noise. Quote a mean over repeats, or use several hundred episodes.
See the docstring of `scripts/closed_loop.py`.

`dp3_vs_dp_s*.json` are CPU training-dynamics curves for the LeRobot pull
request, not a benchmark — see the docstring of `scripts/train_dp3_vs_dp.py`.
