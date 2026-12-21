# What does re-rendering actually buy you?

**Separating the three mechanisms inside RVT-style 3D robot policies, and
measuring what each one costs.**

Jitendra Malik, [October 2025](https://x.com/JitendraMalikCV): *"Many robotics
papers in the learning era weren't exploiting 3D structure, which IMHO is just
wasting valuable signal."* He is right, and this repository takes the point
seriously enough to ask the follow-up question: **exploiting 3D structure how,
and at what price?**

[RVT](https://robotic-view-transformer.github.io/) (Goyal et al., CoRL 2023)
unprojects RGBD into a world-frame point cloud and re-renders it from *fixed*
virtual cameras before a transformer ever sees it. It works. The field's
shorthand for why is "it uses 3D structure" — but that phrase covers three
separable mechanisms, and nobody has reported which one is doing the work:

1. **depth as extra signal** — a fourth input channel;
2. **explicit geometric decoding** — predict a pixel, then push it through known
   calibration, instead of regressing a coordinate;
3. **input canonicalisation** — the network's input stops depending on where the
   real cameras are.

This study takes them apart on one task, with one backbone, one training recipe,
and one output space, and then stresses all of it along three axes that a real
deployment actually travels.

![pipeline](figures/pipeline.png)

*The same instant, as each encoder sees it. Rendered by the study's own code
paths, so this is literally what the policies were trained on. Left to right:
RGB; depth as a fourth channel; the camera-frame point cloud (one camera, no
calibration); the world-frame cloud (four cameras fused, calibration required);
and RVT's canonical re-rendering of that cloud. Cloud colour is height.*

> **Status.** Apparatus complete and self-tested. Results below are **seed 0 of
> 3**; seeds 1–2 and the depth-noise axis are running. `results/findings.md` is
> generated, not written — including the comparisons that fail to resolve.

---

## Result 1: 3D buys invariance to where the cameras are, and pays for it in knowing where they are

This one needs no training at all, and it is the sharpest thing here. Two
stresses that the literature routinely conflates, measured on the same
reconstruction with the same metric:

| | cameras moved by 30°, recalibrated | calibration wrong by 1° |
|---|---|---|
| displacement of the reconstructed block | **2.9 mm** | **9.1 mm** |

A thirty-degree camera move costs almost nothing *provided the calibration
follows*. One degree of stale calibration costs three times more. The
representation is not "robust to viewpoint" — it is robust to viewpoint
**conditional on calibration**, and that condition is doing all the work.

![calibration law](figures/fig4_calibration_law.png)

Hand a policy extrinsics that are wrong by ε degrees and every reconstructed
point moves by an amount geometry fixes in advance:

```
displacement  =  sqrt( ( ⟨|sin θ|⟩ · d · sin ε )² + translation² ),   ⟨|sin θ|⟩ = π/4
```

where *d* is the camera-to-workspace distance. The π/4 is the mean sine of the
angle between a uniformly random rotation axis and the line of sight — only the
perpendicular component of a rotation moves a point along that ray.

And unlike the left panel, the right one is flat: the same measurement under
camera motion *with* recalibration gives 0.9 / 1.2 / 2.2 / 2.9 mm at θ = 5 /
10 / 20 / 30°, and the between-camera disagreement does not move off its
10.2 mm floor at all.

**Measured against the prediction, with zero fitted constants:**

| ε (deg) | predicted | measured, per camera | after fusing cameras | disagreement between cameras |
|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 0.0 | 10.2 |
| 0.5 | 4.6 | 4.5 | 2.7 | 10.7 |
| 1 | 9.2 | 9.1 | 5.3 | 12.2 |
| 2 | 18.5 | 18.1 | 10.7 | 17.4 |
| 5 | 46.2 | 45.4 | 26.7 | 37.5 |
| 10 | 92.0 | 90.6 | 53.8 | 73.2 |

*(mm; 60 held-out frames, block localised from MuJoCo's segmentation buffer)*

The ratio measured/predicted is **0.98, constant to two decimal places across a
twentyfold range of ε**. Three consequences:

1. **2° of calibration error moves the reconstruction by a block width.** Not
   "degrades it" — moves it, rigidly.
2. **Fusing cameras helps, but only by √n.** Independent errors partially
   cancel, which is why the fused curve sits below the per-camera one. What it
   cannot fix is the third column: cameras that disagree *smear* the object
   rather than displace it, and that disagreement grows just as fast.
3. **The budget is computable before you choose an architecture.** Set the
   predicted displacement equal to whatever error an RGB policy achieves on your
   task, and solve for ε. Beyond that, the geometry a 3D encoder is built on
   costs more than it pays.

Note the ε = 0 row: the cameras already disagree by 10.2 mm with *perfect*
calibration, because each sees a different surface of the block and depth is
quantised to a millimetre. That is the floor a multi-view method starts from.

---

## Result 2: no 3D encoder is robust to all three stresses, and they fail differently

Median next-keypose translation error, mm. 120 held-out episodes, 2 seeds
(3 for the DP3 arms), one backbone and one recipe throughout. Seed 3 of the
image arms is still training; the table is regenerated from `results/`.

| encoder | nominal | θ=30° cameras moved | ε=5° calib wrong | c=0.008 depth noise |
|---|---|---|---|---|
| proprio only (blind) | 23.6 | 23.6 | 23.6 | 23.6 |
| RGB, regress | 17.3 | 27.3 | **17.3** | **17.3** |
| RGB + depth channel, regress | 21.9 | 26.9 | **21.9** | **21.7** |
| RGB+XYZ camera frame, regress | 13.6 | 28.9 | **13.6** | 17.4 |
| **DP3 point cloud, 1 cam, camera frame** | 8.3 | 37.0 | **8.3** | **8.9** |
| **DP3 point cloud, 4 cam, world frame** | 8.8 | **9.1** | 19.9 | **9.6** |
| RGB+D, heatmap → unproject | 7.5 | 70.1 | 35.5 | 9.4 |
| RGB+XYZ world frame, heatmap → unproject | 4.8 | 45.6 | 34.8 | 6.4 |
| **RVT, canonical virtual views** | **3.6** | 11.6 | 54.3 | 22.4 |
| *proprio + joint angles* (control) | *6.2* | *6.2* | *6.2* | *6.2* |

Bold marks an entry that barely moved from nominal. Read down the columns
rather than across the rows: **every 3D encoder here is robust to some stresses
and fragile to others, and no two share a profile.**

![sweeps](figures/main/fig1_sweeps.png)

### Six findings

**1. Depth as a fourth channel is worse than no depth.** 21.9 mm against 17.3,
and 47.6 against 21.8 on grasp keyposes. A convolutional encoder reads it as
texture. This is the cheapest thing to try and it costs.

**2. The decoder does most of the work, not the input.** `RGB + depth channel,
regress` and `RGB+D, heatmap → unproject` consume *identical pixels*. The only
difference is whether the translation is regressed from a pooled token or read
off a per-view heatmap and pushed through known calibration: 21.9 → 7.5 mm.
If you take one thing from this repository, take that.

**3. An unordered point set is more viewpoint-invariant than canonical
re-rendering.** Under a 30° rig move with correct extrinsics, the DP3 world
cloud is flat (8.8 → 9.1) while RVT degrades (3.6 → 11.6) and the real-view
geometric decoders collapse entirely (45.6, 70.1). Re-rendering is canonical in
*pose* but reintroduces a sampling grid, and the grid resamples differently as
coverage changes. A point set has no grid to resample.

**4. RVT is by far the most depth-noise-sensitive 3D encoder.** 3.6 → 22.4 mm,
a six-fold degradation, where the world-frame point cloud goes 8.8 → 9.6 and
`xyz_real` barely moves at 4.8 → 6.4. Rasterising a noisy cloud onto a fixed
grid compounds the error; consuming it as a set does not. Combined with
finding 3 this is the trade canonical re-rendering actually makes: it buys
viewpoint invariance and pays in sensitivity to everything that corrupts the
geometry it is rendering.

**5. Fusing four cameras buys coverage, not density.** Counted against ground
truth from the segmentation buffer: four cameras nearly triple the object
pixels available (30.4 → 83.6), but the object's *share* of the cloud barely
moves (0.473% → 0.442%), and a uniform fixed-budget subsample only ever sees
the share. Identical at a 1024- and a 4096-point budget, so it is not a budget
that happens to be too small. That is why one camera with no calibration ties
four fused ones above. Fusion earns its calibration cost on occlusion instead:
in 7 of 60 frames the block was invisible to the single camera and fusion
recovered it in 5. Density on the object comes from the workspace crop, which
is much cheaper than another camera.

**6. A translation metric cannot see a grasp.** The policy that reads 6.8 mm
median translation error picks 0.60 and places 0.50 closed-loop, against an
oracle replaying its own demonstrations at 0.97/0.87. The gap is heading: this
gripper's fixed pad sits 11.9 mm off the tool centre, so a dozen degrees of
yaw error lands it on top of the block instead of beside it, and a median
heading error of 11.9 degrees costs more than the difference between any two
encoders measured here. Report rotation alongside translation, or the number
you publish will not be about grasping.

### So which should you build?

There is no single answer, which is the point.

| your situation | use |
|---|---|
| cameras fixed, calibration maintained | canonical views (RVT) — best nominal by 2x |
| cameras move, calibration follows | world-frame point cloud — flat across 30° |
| calibration uncertain or unmaintained | camera-frame point cloud — flat across 10° |
| depth noisy or sensor cheap | anything but canonical re-rendering |
| no depth at all | RGB regression, and do not bolt depth on as a channel |

Result 1 predicted the calibration crossover from rig geometry alone, before
any of these policies existed. The camera-frame cloud is flat along ε at 8.3 mm
throughout, so it wins from ε ≈ 0 upward — one camera with no calibration
matches four fused cameras, and stays matched while they degrade.

*(Benchmark caveat: `proprio_joints`, which sees no cameras, scores 6.2 mm —
better than five of the eight sighted encoders. Scripted demonstrations are a
deterministic function of the scene, so joint angles leak the answer. Any
3D-versus-2D comparison run on scripted data with joint-angle proprioception is
measuring almost nothing, which is why every other arm gets PerAct's four
low-dimensional numbers instead.)*

---

## A warning worth more than the findings

Two bugs in this work were invisible to every metric it reports.

`rot_to_6d` packed a rotation's two columns row-major while `rot6d_to_matrix`
read them column-major, so the round trip returned the yaw **negated** and the
robot approached every block mirrored. Training converged. The rotation metric
read a healthy 13.3 degrees, because it decoded the prediction and the target
the same wrong way and the error cancelled exactly. Closed-loop success was
0.10 against an oracle at 0.97, and fixing the one line took it to 0.60.

Separately, `LeRobotDataset` returns depth in millimetres by default while the
point-cloud processor expects metres. Points land a thousand times too far out,
the workspace crop rejects all of them, and a frame with no surviving points is
returned as zeros by design so that a dropped depth frame cannot kill a run. A
policy trains on empty clouds and no metric moves.

Both have the same shape: a quantity encoded one way and decoded another, with
every consumer applying the same wrong decode, so the error cancels everywhere
except where the number meets the physical world. **A round trip through an
encoder and its own decoder is the cheapest test that exists, and neither
encoding had one** — precisely because neither number ever leaves the model.
Both round trips are asserted now, in `check_conventions.py` and in the
LeRobot PR's tests.

## The arms

Identical transformer, identical capacity, identical optimiser and schedule,
identical rotation and gripper heads, identical data. Two things vary.

| arm | encoder input | translation decoder | input moves with the cameras? |
|---|---|---|---|
| `proprio` | nothing | regress | — |
| `rgb` | 4 real RGB views | regress | yes |
| `rgbd` | 4 real RGB+D views | regress | yes |
| `rgbd_unproj` | 4 real RGB+D views | heatmap → unproject | features yes, output no |
| `xyz_real` | 4 real RGB+world-XYZ views | heatmap → unproject | features yes, output no |
| `rvt` | 5 canonical orthographic views | heatmap → orthographic | **no** |
| `rgb_aug` | `rgb` + camera-pose augmentation | regress | yes |
| `rvt_aug` | `rvt` + camera-pose augmentation | heatmap → orthographic | no |

`xyz_real` is the arm that makes the comparison sharp. It receives *the same
world-frame coloured point cloud* as `rvt` and decodes it through *the same*
explicit geometry. The only difference is which viewpoints the cloud is
rasterised from — the real cameras' or the canonical ones'. Whatever separates
those two arms is canonicalisation proper, and nothing else.

`proprio` is not a strawman, it is the load-bearing control: a scripted expert
is nearly deterministic given the scene, so if joint angles alone predict the
next keypose well, the task does not test perception and no other row means
anything.

## The stresses

| axis | what moves | what a policy is told |
|---|---|---|
| **θ** — extrinsic shift, recalibrated | cameras move by θ | the true new extrinsics |
| **ε** — calibration error | nothing moves | extrinsics wrong by ε |
| **c** — depth noise | nothing moves | σ_z = c·z², plus 1 mm quantisation, edge holes and flying pixels |

θ and ε are usually conflated and they are not the same experiment. θ asks
whether a representation is *invariant*. ε asks what the representation costs
when the numbers it trusts are wrong — and it is the common case, because
extrinsics drift and nobody recalibrates a working cell.

The depth-noise model is not additive Gaussian, which flatters point-cloud
methods. Stereo depth fails at discontinuities, producing holes *and* flying
pixels: matches that interpolate between foreground and background and leave
points hanging in mid-air around every silhouette. Those are not zero-mean, and
the object here is a 20 mm block.

## Task and metric

SO-101 arm, MuJoCo, pick a randomised block and place it in a randomised
container. Policies predict the **next keypose** — the RVT output space — from a
single observation: end-effector translation, 6D rotation, gripper state.

Translation error is the headline because the block is 20 mm across: a
prediction 20 mm off closes the jaws on air. Errors are also reported split by
phase, because averaging the two keyposes that decide the task (closing on the
block, opening over the container) together with nine transit poses that have
centimetres of slack will hide exactly the effect being looked for.

`scripts/closed_loop.py` converts millimetres into place rates, with the
demonstration's own keyposes replayed through the identical executor as the
paired reference.

## Reproducing

```bash
make check     # geometry and renderer self-tests -- run these first, always
make data      # 500 train / 60 val / 120 test demonstrations (22 MB)
make check-data  # the three stress axes are orthogonal (needs the test split)
make train     # every arm, every seed, one shared rendered cache
make grid      # every checkpoint across the stress grid
make figures   # figures, table, and results/findings.md
```

`make check` is not a formality. It asserts the geometry against facts known
independently of the code — the table is a plane at z = 0.09, the block is where
MuJoCo's segmentation buffer says it is — and it caught three real bugs before
any model was trained, including one where MuJoCo's antialiasing blended
segmentation ids along silhouette edges and moved the block's *measured* centroid
100 mm while the actual block pixels were landing within 1 mm.

![virtual views](figures/virtual_views.png)

*Top: the four real cameras. Bottom: the five canonical orthographic views
re-rendered from their fused point cloud. The reprojection is geometric, not
learned. Under a 15° rig perturbation these images move by 1.4 virtual pixels —
the resampling floor.*

## Design notes worth knowing before you copy anything

**Episodes are stored as replayable sim states, not images.** 500 episodes are
22 MB, and the camera rig becomes a free experimental variable: any condition is
produced by re-photographing the same episodes, so nothing about a comparison
changes except the thing under test.

**One process renders each training condition once and trains every arm from
it.** Besides the hours saved, it removes a confound: every arm and seed sees
byte-identical observations, so a gap between arms cannot be a difference in
which camera jitter they happened to draw.

**Everything runs in float32.** Mixed precision would roughly double throughput,
but the measured quantity is a millimetre offset carried in metre-scale world
coordinates, and float16's mantissa gives about 3 × 10⁻³ relative precision
there — the same order as the effects. A numerical artefact that looked like a
finding would cost more than the time saved.

**No `PYTHONPATH`.** See `rvt_lerobot/device.py`. This host has two torch
installs and the shell profile's `PYTHONPATH` is what selects the working one;
replacing *or* unsetting it silently selects a build whose CUDA runtime is newer
than the driver, and training quietly completes on the CPU.

## Credits

- [NVlabs/RVT](https://github.com/NVlabs/RVT) — Goyal, Xu, Guo, Blukis, Chao,
  Fox. The method this study takes apart.
- [PerAct](https://peract.github.io/) — the keypose formulation and on-disk
  format.
- The physics scene, IK and scripted expert are vendored from a sibling project
  of the author's, where they were validated at 78% / 60% pick and place; they
  re-measure at 9/10 on the nominal scene here.
- Zhou et al., CVPR 2019, for the 6D rotation encoding.
- The framing question is Jitendra Malik's, and the 3D-reconstruction tradition
  he was pointing at is the work of human researchers over four decades —
  photogrammetry, multi-view geometry, Hartley & Zisserman, and everything
  built on them.
