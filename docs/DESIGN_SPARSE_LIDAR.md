> Working notes, kept as written, mistakes included. Paths such as `mac/` and `results_mini/` are from the original working folder; here they are `src/` and `results/`. The summary is in the [README](../README.md).

# Keeping BEVFusion accurate with very few LiDAR beams (design, 22 Dec 2026)
Paper design only. Nothing here has been built or trained.

## 1. The problem, with conflicting published numbers (nuScenes val mAP)
| Source | Setting | BEVFusion | Best shown there |
|---|---|---|---|
| PFS 2603.05623 | "4-ch", every 8th elevation bin | 12.1 (clean 69.2) | 33.8 (UniBEV+PFS) |
| Decouple-Recouple 2603.07486 | 4 beams | 47.3 (clean 68.5) | 55.3 (theirs, trained on clean data) |
| same | 1 beam | 11.3 | 22.8 |
| SB-BEVFusion 2605.11799 | MultiCorrupt beam reducing, level 3 | 30.5 | 39.8 (UniBEV) |
The papers do not agree on what "4 beams" costs. Reason unknown (which beams are kept and how past sweeps are treated are candidates). Our own measurement must come first, with the exact setting stated.

## 2. Why it should break
Counted on 6 validation frames, processor only, keeping every 8th beam (beam number estimated from elevation angle):
| | 32 beams | 4 beams |
|---|---|---|
| LiDAR points | 245,000 | 29,000 |
| Camera cells with a LiDAR depth | 83% | 14% |
| Median points per labelled object | 100 | 0 |
| Labelled objects with no points | 1% | 65% |
Hypothesis: BOTH branches fail together. BEVFusion's camera branch (DepthLSS) reads a depth image made from the LiDAR, so it loses its depth as well.
For: SB-BEVFusion reports BEVFusion at 1.1 mAP with camera only, against 35 for UniBEV.
Against: Lift-Attend-Splat (2312.14919) reports lift-splat fusion does as well with depth prediction removed, though with full LiDAR.
Not proven. Section 4 tests it.

## 3. Method
Published BEVFusion stays frozen. Two additions start with zero effect.
A. Depth rescue (inside the camera-to-BEV step). A small image-only network predicts depth and adds to the existing depth scores only where a cell has no LiDAR depth. Labels are free: hide beams, then use the hidden points as the answer.
B. Dense teacher, weighted by usefulness. The same frame with all 32 beams is the teacher. A small module completes the sparse LiDAR map using the camera map. Instead of copying the teacher everywhere, each spot is weighted by how much detection gets worse there when beams are hidden.

What is new, honestly:
- A: depth learned from LiDAR is known (BEVDepth); depth completion before fusion is known (DPFusion). Repairing only the missing cells of a frozen fusion detector: no match found, not exhaustively searched.
- B: dense-to-sparse teaching is known (LiDAR Distillation 2203.14956); camera-guided filling is known (BEVDilation 2512.02972). The usefulness weighting: no match found.
- Zero-effect start is known (PFS; Repair Before You Fuse 2609.35264).
The claim to earn is the cause (both branches fail together) plus a fix aimed at it.

## 3b. Option: Gaussians for the depth rescue (added 22 Dec 2026, before any run)
Published already:
- GaussianFusion (ICLR 2026, 2607.00746): camera and LiDAR both as 3D Gaussians, 71.7 mAP against 68.5 for BEVFusion on normal nuScenes val. We found no reduced-beam or sensor-failure test in it. Trained on 8 A800 GPUs, so not reproducible on this Mac.
- GaussianLSS (CVPR 2025, 2504.01957): camera only; the spread of the predicted depth sets the Gaussian's size. Its own detection table gives 26.6 mAP, below BEVDet at 28.3.
- GaussianCaR (2602.08784): camera and radar, segmentation.
So "fusion with Gaussians" is not new. We do not replace the BEV grid.

Our use, part A only. Each camera cell becomes one Gaussian placed along its ray:
- LiDAR depth present: keep the published path unchanged.
- No LiDAR depth: centre = predicted depth, length along the ray = predicted uncertainty. Unsure means long and faint; sure means short and strong.
The Gaussians are splatted into the camera map the frozen detector already reads, scaled to start at zero effect.
Possible new point: Gaussian size set by which sensor supplied the evidence, for few-beam LiDAR. No match found in three searches, not exhaustive.

Reason for doubt: BEVFusion already spreads each cell over many depth bins, which also expresses uncertainty. Gaussians may add little.
Versions: A1 = depth rescue with ordinary depth bins. A2 = the same with Gaussians.
Rule: build A1 first. Keep Gaussians only if A2 beats A1 by at least 1.0 mAP on the mean of 4 and 1 beams, 95% interval above 0, same 5 seeds. Otherwise drop them and report that.
Section 4 still decides first: if perfect depth does not help, neither A1 nor A2 is built.

## 4. Cheap tests that can kill it (no training, about 4 GPU minutes)
81 validation frames, published weights:
1. 4 beams everywhere.
2. 4 beams for the LiDAR branch, full depth for the camera branch.
3. Full LiDAR branch, 4-beam depth for the camera branch.
4. No LiDAR branch, full depth for the camera branch.
- STOP if test 1 loses under 10 mAP: too little to win.
- DROP part A if test 2 recovers under 3 mAP over test 1: perfect depth would not help, so predicted depth cannot.
- Test 2 is the upper limit for part A.

## 5. Opponents (same start, data, faults and training time)
1. Published BEVFusion, unchanged.
2. BEVFusion fine-tuned with beams hidden during training. The simplest fix and the one most likely to beat us.
3. DRUM's layer, same training.
4. A PFS-style module (our re-implementation, labelled as such).
Ablations: A only, B only, B without the usefulness weighting.

## 6. Pass rule (before any training)
Train with 16 and 8 beams; test on 4 beams and 1 beam, never trained on.
WIN = beats the best opponent by at least 2.0 mAP on the mean of 4 and 1 beams, with the whole 95% interval above 0 over 5 seeds, and loses at most 0.5 on clean data against published BEVFusion.
Usefulness weighting counts as a contribution only if it beats B without it, interval above 0.
A win on mini (2 scenes) is only permission to test on more scenes, not a result to publish.

## 7. Cost (estimates)
Section 4: about 4 GPU minutes. Training on mini: about 6 minutes per run. First go/no-go = ours against opponent 2, 3 seeds each: about 40 minutes. Everything else only if that passes.

## 8. Result of the section 4 check (22 Dec 2026)
81 mini validation frames, 2 scenes, published weights, no training, 114 s. Beams chosen by the stored beam number, in all sweeps. mAP over the 7 types present. Script `mac/beam_test.py`, numbers `results_mini/beam_test.json`.
| Test | mAP |
|---|---|
| 0. Full LiDAR (matches the earlier 82.7) | 82.7 |
| 1. 4 beams, both sides (beams 0, 8, 16, 24) | 20.0 |
| 2. 4 beams on the LiDAR side, full depth for the camera | 20.7 |
| 3. Full LiDAR side, 4-beam depth for the camera | 81.7 |
| 4. No LiDAR side, full depth for the camera | 0.7 |
| Extra: other 4 beams (4, 12, 20, 28), both sides | 29.7 |
| Extra: 1 beam (16), both sides | 3.8 |
Rule 1: loss 62.7, limit 10 -> CONTINUE.
Rule 2: perfect camera depth wins back 0.7, limit 3 -> DROP PART A, including the Gaussian version (3b).
The section 2 hypothesis (both sides fail together through depth) is WRONG for this model: the loss is on the LiDAR side.
Test 4: the published layers after fusion can barely use the camera map alone.
Limit: this holds with those layers frozen. It does not show depth would be useless if they were retrained.
Which 4 beams are kept changes the score by about 10 points, so it may explain part of the disagreement between papers. Not proven.
What is left: part B (dense teacher weighted by usefulness), with opponent 2 (simple fine-tuning with beams hidden) run FIRST to see how much of the 62.7 it already recovers.

## 9. Opponent 2, first run (22 Dec 2026): one seed, first indication only
Published weights including the fusion layer, both encoders frozen, 3 passes over 8 mini scenes, a third each of 32/16/8 beams, rate 2.5e-5 (published 2e-4 at batch 32, scaled to batch 4). Setting fixed before scoring. mAP over 7 types, 81 frames, 2 scenes. Script `mac/finetune.py`.
| Beams | 32 | 16 | 8 | 4 (not trained on) | 1 (not trained on) |
|---|---|---|---|---|---|
| Before | 82.6 | 76.2 | 51.1 | 20.0 | 3.8 |
| After | 81.3 | 75.2 | 52.9 | 21.8 | 4.3 |
Reading: 1.8 of the 62.7 lost at 4 beams came back, and full LiDAR lost 1.3 (limit in the pass rule: 0.5).
This does NOT show that a new method can win. Possible causes, not separated: too little learning (small rate, 8 scenes; the losses barely fell), frozen LiDAR encoder already losing the information, or the information not being in 4 beams at all (section 2: 65% of objects have no points).
Consequence for part B: it also sits after the frozen encoders, so if they are the cause it fails too.
Next test, before building B: train directly on 4 beams at the full 2e-4 rate, same frozen encoders. This is deliberately generous (it sees the test condition), so it estimates the most any add-on after these encoders could easily reach on this data. If it stays under 30 mAP at 4 beams, drop part B in its frozen form.

## 10. Generous test (22 Dec 2026): part B dropped in its frozen form
Trained directly on 4 beams, rate 2e-4, 3 passes, 8 mini scenes, same frozen encoders, one seed. mAP over 7 types, 81 frames, 2 scenes.
| Beams | 32 | 16 | 8 | 4 (trained on) | 1 |
|---|---|---|---|---|---|
| Before | 82.6 | 76.2 | 51.1 | 20.0 | 3.8 |
| After | 79.7 | 71.7 | 51.3 | 25.6 | 6.6 |
Rule from section 9: 25.6 is under 30 -> DROP part B in its frozen form. Nothing in section 3 is left to build.
Limits: a practical estimate, not a true maximum. One seed, 8 scenes; more data, longer training or a larger add-on could reach more. It does not separate "the frozen LiDAR encoder loses the information" from "8 scenes are too few".
Not tested: retraining the LiDAR encoder itself.
Open question to settle first, no GPU needed: Decouple-Recouple reports 47.3 for BEVFusion at 4 beams (all 10 types, full validation set); we measure 20.0 or 29.7 depending on which 4 beams (7 types, 2 scenes). How they cut the beams decides how much there is to win.

## 11. Open question answered (22 Dec 2026)
The papers keep different beams. Details, and the higher score to beat (FUTR3D, 58.0 at 4 beams), in PLAN_RETRAIN_LIDAR.md. Our own test used every 8th beam, which is harsher than the FUTR3D setting.
Update: measured. The same model scores 67.8 with the FUTR3D beams against 20.0 with ours (PLAN_RETRAIN_LIDAR.md, section 7), so the collapse described above applies to the harsh setting only.
