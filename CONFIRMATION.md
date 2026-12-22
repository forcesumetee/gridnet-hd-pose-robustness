# Confirmation on the hidden test zones: conditions fixed before the run

Sumetee Jirapattarasakul, King Mongkut's University of Technology Thonburi. Declared on 22 December 2026, before any
prediction of this run was computed (first draft: 9 December 2026).

## Purpose

Every robustness number of the study in this repository comes from the six validation zones of GridNet-HD, and the
models were selected on the same zones. The hidden test zones so far confirm the accuracy of the final model, not its
robustness. This run evaluates the robustness result once on the nine hidden test zones, which took no part in any
choice. Everything below is fixed before the run, and the run is made once.

## What is fixed

**Models.** The trained weights of the study, without retraining: four fusion heads (seed 0) on the two frozen
backbones (LitePT-S for the point cloud, UPerNet with ConvNeXt-T for the images).

| Name | Fusion design | Camera poses in training |
|---|---|---|
| `late_a` (final model) | late fusion of class probabilities | with pose-noise augmentation |
| `late_nat_b1` | late fusion of class probabilities | delivered poses |
| `concat_a` | feature concatenation | with pose-noise augmentation |
| `concat_n` | feature concatenation | delivered poses |

The augmented heads were trained with sigma_t ~ U(0, 50 cm) and sigma_r ~ U(0, 1 deg) on half of the iterations.

**Error condition.** Independent rotation errors of the cameras, sigma_r = 1 deg per axis, one draw: draw 0 of the
protocol with seed 0 (`draw_seed(0, "rot", 1.0, 0)` = 1364827160). All four heads see the same perturbed cameras. On the
validation zones the standard deviation over ten draws at this level is 0.01 to 0.03 points on the electrical mean of
the augmented heads, 0.2 for `late_nat_b1` and 1.6 for `concat_n`.

**Protocol.** The exact form: depth maps, visibility and the choice of up to 8 views per point are computed again from
the perturbed cameras (tolerance 0.5 m). Every 5 cm voxel is predicted; a raw point takes the class of its voxel.

**Scoring.** The public GridNet-HD leaderboard, per raw point: mIoU and the IoU of every class. "Electrical mean" is
the mean IoU of pylon, conductor, structural cable and insulator.

## Submissions: seven

The result names on the leaderboard (it puts the account name in front):

| Result name | Head | Cameras |
|---|---|---|
| `LateFusion_PoseAug_rot1deg_draw0_confirmation` | `late_a` | rotation error of 1 deg |
| `LateFusion_rot1deg_draw0_confirmation` | `late_nat_b1` | rotation error of 1 deg |
| `Concat_PoseAug_rot1deg_draw0_confirmation` | `concat_a` | rotation error of 1 deg |
| `Concat_rot1deg_draw0_confirmation` | `concat_n` | rotation error of 1 deg |
| `LateFusion_delivered_confirmation` | `late_nat_b1` | delivered |
| `Concat_PoseAug_delivered_confirmation` | `concat_a` | delivered |
| `Concat_delivered_confirmation` | `concat_n` | delivered |

The first four carry the contrasts below. The last three have the delivered poses and give the loss of every head on
the test zones (the final model and the LiDAR-only reference were scored with the delivered poses on 14 November 2026);
they are descriptive and carry no contrast. Not included: a rotation error shared by all images, and a translation
error of 50 cm.

## Contrasts stated in advance

IoU in %, on the test zones with the rotation error. The validation column gives the same quantity on the six
validation zones (mean of ten draws).

| | Contrast on the test zones | Validation | Confirmed if |
|---|---|---|---|
| C1 | electrical mean, `concat_a` minus `concat_n` | +15.8 (97.81 - 82.03) | positive and larger than 5 points |
| C2 | electrical mean of `late_a` against its own score with the delivered poses, 96.83 | 0.2 lower (97.79 against 97.99) | not more than 0.6 points lower, i.e. at least 96.23 |
| C3 | electrical mean of `late_a` against the LiDAR-only entry, 95.79 | not lower (97.79 against 97.72) | not lower |
| C4 | mIoU, `late_a` minus `late_nat_b1` | +1.5 (79.03 - 77.57) | positive (descriptive: one draw) |

C1 to C3 are the claims of the study: pose-noise augmentation removes the failure of feature-level fusion, and the
final model keeps the power-line classes at the level of the LiDAR branch. The bound of C2 is the one stated for the
validation zones. 96.83 and 95.79 are the electrical means of the two existing entries as listed by the leaderboard.
**Whatever the run shows is reported, also if a contrast fails.**

## Rules

- Not allowed: a second draw, another error level, another head, or a change of a model because of what the test zones
  show. Anything of that kind is a new run, declared separately in advance.
- Before the test zones, the validation zone t1z8 passes through the same code. The test zones are predicted only if
  (a) the final model with the delivered poses is within 0.5 mIoU of its stored evaluation and (b) the loss of the
  electrical mean of each head under the declared draw differs from the loss that the protocol recorded for that draw
  by no more than 1 point or 10 % of the recorded loss, whichever is larger.
- A run that fails for a technical reason (no file, or a file the leaderboard rejects) may be repeated under exactly
  these conditions. If the fault needs a change of the code, the change and its reason are added here with their date,
  before the repeated run. No run is repeated because of its scores.
- If the leaderboard cannot be used (its organisers object to entries with perturbed poses, or it stops listing the IoU
  per class), the result is confirmed on a split held out from the training zones instead: one zone per flight area that
  is not among the eight zones of the head training, drawn with a fixed seed; both backbones and the four heads are
  trained again without them. That run would be declared here first.

## Code of the run

SHA-256 of every file of this project between the inputs and the prediction files. The run compares them with the code that it
executes and stops at a difference. The files are published with the next update of this repository; until then these
fingerprints fix their content.

```
fbfbe19fbd8de48b8b40317989dd40bf68de1a4df5140a511affc05f5ade1663  gridnet/camera.py
8414ad60acf8a83f5949a6dda39660947eff62bb7673d098f7ecbf1580b8db4e  gridnet/classes.py
c84422fc9a7a3598024ad7fb53b2e97ffe48f0053a08938f11cab1f5d67d9596  gridnet/confirmation.py
be6e9cbe19c8572d45b36fcc56d1029f386372f611408dd762ba80ccc262d6dd  gridnet/io.py
d705aaeda2f48034fc449c48dbae6e517a142020cfc1f68dd44e7e5962a5fe16  gridnet/preprocess/association.py
e42cdb0a67706ed92bb4246fa13d5ecb47c2d415edb3afe0b65d645e3d5ee1ad  gridnet/submission.py
0fa842061a108e618f3b046d5dfb6e22c7a99fa5035a510ac2981162e63baa8b  gridnet/train/assoc_gpu.py
731b2c14813bc8d55831e1a52c52de1c0897ac336a01cbe19b6d7897603875d8  gridnet/train/data.py
95e8a1f7397a235f381abd75023e8cabade22f434a2d7965f604ce86fe6c8c4a  gridnet/train/data2d.py
3c1f1191eb04277c48b3c23c37e73e0ad25a3f92cf27dfa0696424e7c3475a9c  gridnet/train/engine.py
834af5f2d68c1f2cc5375ffb3261b9b67b5f535b0673760031317a63e0a37488  gridnet/train/engine2d.py
08f2dcf94a9989f88cf667aee78008281530910d5d6ee5c96af204dbc53cbd1f  gridnet/train/engine_fusion.py
6b74d29604e7bb769fe56924e9a69bebe167425499e6cfb5b8974b2ccb0bb265  gridnet/train/fullzone.py
a325ccaf1db68a90f7349cb358b052e2b60aa7350715fdb9da42582bd25e0e41  gridnet/train/fusion.py
b6f4034c6bee8c9a0e507f8d1f362e639f54a4da27f528c62b9a5525f80cb858  gridnet/train/maps2d.py
423bf50ddb47b528158541a3c2783c2a55d821062e5af15ad6da0e70c5960900  gridnet/train/protocol.py
53132cb8ab892343f372891f875e9ac9c7a2b4fd24db9a32a3e8ba5ae930e366  gridnet/train/upernet.py
a59f56b2082521b098c034e8aefd4cade6e91d4de277794b74cdfbf18f39f98d  scripts/confirm_zones.py
e16b6c63fea65a14a0d2549c17ab010c04089bc2d02735b7be98467b56a29df6  scripts/train_upernet.py
```

## Log after the declaration

Everything above is as declared on 22 December 2026 and is not changed. Times are Thailand time (UTC+7).

- **22 to 23 December 2026, run.** The check on t1z8 passed and the nine test zones were predicted once, without a
  failure and without a change of the code.
- **23 December 2026, 03:00, upload.** All seven entries were sent. The leaderboard confirmed all seven requests but
  listed only four. `Concat_rot1deg_draw0_confirmation`, `LateFusion_PoseAug_rot1deg_draw0_confirmation` and
  `LateFusion_rot1deg_draw0_confirmation` were therefore sent again between 04:35 and 04:46.
- **23 December 2026, 04:51, wrong files under one name.** The entry `Concat_rot1deg_draw0_confirmation` submitted at
  04:35 (2026-12-22T21:35:23Z) contains the files of `Concat_PoseAug_rot1deg_draw0_confirmation`: the mIoU and the four
  electrical classes of the two entries are identical, while the prediction files differ (2.77 against 3.25 million
  points predicted as conductor). It was an error of the upload. That row is not used. The files written by the run
  for `Concat_rot1deg_draw0_confirmation` are sent next, unchanged and without a new prediction. When this was
  written, the scores of the other six entries had been read and the score of the correct files was not known.
