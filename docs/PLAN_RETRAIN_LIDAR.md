> Working notes, kept as written, mistakes included. Paths such as `mac/` and `results_mini/` are from the original working folder; here they are `src/` and `results/`. The summary is in the [README](../README.md).

# Retraining the LiDAR part for few beams (plan, 22 Dec 2026)
Paper only. Nothing here has been run, rented, downloaded or agreed to.
Recommendation: do NOT spend on this yet. Reasons in sections 1 and 2.

## 1. Why the 4-beam scores disagree
"4 beams" means different beams in different papers:
| Setting | Beams kept (0 = lowest, 31 = highest) | Published BEVFusion mAP |
|---|---|---|
| FUTR3D (2203.10642): four bands from -7.1 to +2.0 degrees, near the horizon | 18, 20, 22, 24 (our conversion from the angles) | 47.3 in 2603.07486, if it uses this setting |
| MultiCorrupt: spread out (read from its code) | 1, 9, 17, 25 | 30.5 in 2605.11799 |
| PFS (2603.05623): every 8th elevation bin | spread out; exact beams not given, and its text also says "8 beams" | 12.1 |
| Ours, 2 mini scenes, 7 types | 0, 8, 16, 24 / 4, 12, 20, 28 | 20.0 / 29.7 |
Evidence that 2603.07486 uses the FUTR3D beams: its TransFusion scores (39.2 at 4 beams, 51.5 at 16) are identical to those in CrossFusion (2304.09694), which says it follows FUTR3D. Strong, but an inference: 2603.07486 does not state its beams.
So scores from different papers must not be put in one ranking.

## 2. The score to beat is higher than we thought
| Method, full nuScenes val, FUTR3D 4-beam setting | Trained on | mAP |
|---|---|---|
| BEVFusion (in 2603.07486) | full LiDAR | 47.3 |
| Decouple-Recouple (2603.07486) | full LiDAR | 55.3 |
| **FUTR3D + cameras (2022)** | 4-beam LiDAR, as we read it | **58.0** |
FUTR3D's per-type table (one matched, smaller setup) averages 64.2 with full LiDAR and 55.0 with 4 beams, so about 9 points are missing, and some of that is information 4 beams do not contain. The paper does not say outright that the 58.0 model was trained on 4 beams; we infer it.
A car that always has 4 beams would simply be trained on 4 beams. Our method only has a purpose as ONE model for ANY number of beams.

## 3. What would be new
Known: training on random beam counts (CrossFusion), dense-to-sparse teaching (LiDAR Distillation 2203.14956), one model over mixed sensors (FUTR3D).
No match found: weighting the teaching by how much detection suffers when beams are removed. That is one loss term: thin for a paper, and it gave only about +0.7 in our simulation.

## 4. If it were done anyway
Settings fixed: FUTR3D beams AND MultiCorrupt beams, always both reported.
Stage 0, this Mac, about 2 GPU minutes: published BEVFusion on every paper's 4 beams. Confirms or refutes section 1 on our 81 frames.
Stage 1, rented GPU, quarter of the training scenes, all layers trained, 2 runs, 1 seed: (a) BEVFusion trained on random beam counts, (b) BEVFusion trained only on 4 beams.
  STOP if (b) beats (a) by under 4 mAP at 4 beams: the simple method is already near the specialist and there is no room for ours.
Stage 2, full data, 3 models x 3 seeds: (a), (a) + plain dense teacher, (a) + our weighted teacher.
  WIN = ours beats the better of the other two by at least 2.0 mAP on the mean of 4 and 1 beams, 95% interval above 0, at most 0.5 lost on full LiDAR.

## 5. Cost (estimates; same measured speed and prices as PLAN_NUSCENES.md)
| | A100 hours | At $1.39-2.09 per hour |
|---|---|---|
| Stage 0 | none | free |
| Stage 1: 2 x 17 h training, 5 h scoring, 25 h setup, 20% margin | about 77 | about $110-160 |
| Stage 2: 9 x 69 h, +20% for the teacher, 25 h setup, 20% margin | about 925 | about $1,290-1,930 |
Also needs a nuScenes account and terms, a GPU account and prepaid credit, all from the owner.

## 6. Cheaper result that is already within reach
Finding: "4-beam" robustness scores in the literature are not comparable, because the choice of beams alone moves the same model by many points, and BEVFusion's collapse comes from the LiDAR branch, not from lost camera depth.
Stage 0 would test it on this Mac. It is an evaluation result, not a better detector. On 2 scenes it supports a technical note, not a strong paper; the full validation set would be needed for that.

## 7. Stage 0 result (22 Dec 2026)
Same published BEVFusion, no training, 81 mini validation frames, 2 scenes, mAP over 7 types; full LiDAR = 82.7. Both sides cut, all sweeps. Script `mac/beam_sets.py`.
| Beams kept | mAP | scene-0103 / scene-0916 | Labelled objects within 50 m left with no points |
|---|---|---|---|
| horizon (FUTR3D) 18,20,22,24 | 67.8 | 51.1 / 69.0 | 9% |
| spread 0,8,16,24 | 20.0 | 18.5 / 20.7 | 60% |
| spread 1,9,17,25 (MultiCorrupt) | 16.5 | 15.5 / 14.7 | 72% |
| spread 2,10,18,26 | 17.2 | 14.8 / 18.0 | 70% |
| spread 3,11,19,27 | 20.1 | 16.5 / 22.3 | 59% |
| spread 4,12,20,28 | 29.7 | 23.7 / 33.6 | 45% |
| spread 5,13,21,29 | 33.9 | 23.3 / 40.3 | 38% |
| spread 6,14,22,30 | 33.3 | 21.8 / 41.2 | 41% |
| spread 7,15,23,31 | 29.0 | 24.7 / 34.4 | 48% |
- The same model with "4 beams" scores from 16.5 to 67.8: a 51.3-point range from the choice of beams alone. Among evenly spread sets alone: 17.4.
- The near-horizon set is best and the MultiCorrupt set worst in this test, in the same order as the published full-set scores (47.3 and 30.5). This supports section 1; it does not prove what 2603.07486 used.
- Score and share of objects with no points move together: correlation -0.97 over 9 sets, -0.98 over the 8 spread sets.
- Correction to DESIGN_SPARSE_LIDAR.md: its 62.7-point collapse is for a harsh beam choice. Near the horizon the loss is 14.9. The LiDAR-side cause was tested only with beams 0, 8, 16, 24.
Limits: 2 scenes, one model, simulated beam removal from one 32-beam sensor. Prior work on beam placement has NOT been searched, so do not call this new yet.

## 8. Is the section 7 finding new? (searched 22 Dec 2026: 5 searches, 4 papers opened; not exhaustive, no full citation list checked)
Mostly NOT new.
- Vodisch et al., RA-L 2022 (2201.03860): searches for the best 4 beams for 3D detection (KITTI, stereo cameras + 4 beams). The search ends with all beams near the horizon. Gain over an evenly spaced choice that was already near the horizon: +1.23 mAP for moderate cars. Detector results are for that camera + 4-beam pipeline, not a full-LiDAR model tested on fewer beams.
- MR-LiDAR, 2026 (2605.24777), roadside: beam count alone does not describe a LiDAR; "effective beam count" (beams that hit the target) does. Same idea as our objects-with-no-points measure.
Known, so do not claim: beam choice matters; near-horizon beams are best; beams on target explain the score.
No match found, so possibly new: that published "4-beam" robustness scores for camera-LiDAR fusion are not comparable because they keep different beams, and how large the effect is (16.5 to 67.8 for one published model).
Worth: a caution to people using these benchmarks. A technical note, not a method and not a strong paper.
Would need before any public claim: full validation set, at least one more model, and a check of the citing papers.
