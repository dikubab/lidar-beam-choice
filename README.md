# Which four beams? One 3D detector, 16.5 to 67.8 mAP

**The same published 3D detector, on the same scenes, with the same number of LiDAR beams, scores anywhere from 16.5 to 67.8 mAP. Only the choice of the four beams changes.**

![Bar chart: one published BEVFusion model scores 67.8 with four beams near the horizon and between 16.5 and 33.9 with four evenly spread beams. With all 32 beams it scores 82.7.](docs/beam_choice.svg)

This is a small case study, not a new method. It started as an attempt to beat existing camera + LiDAR fusion. That attempt failed, and this page says how.

- **Model:** the published BEVFusion weights, run through a plain PyTorch rebuild on a Mac.
- **Data:** nuScenes mini. 81 validation frames from only **2 scenes**.
- **Score:** mAP over the 7 object types present, so it can't be compared with full nuScenes scores.

## 1. The beam choice decides the score

| 4 beams kept (0 = lowest, 31 = highest) | mAP | Labelled objects left with no LiDAR points |
|---|---|---|
| 18, 20, 22, 24: near the horizon, as in FUTR3D | 67.8 | 9% |
| 5, 13, 21, 29 | 33.9 | 38% |
| 6, 14, 22, 30 | 33.3 | 41% |
| 4, 12, 20, 28 | 29.7 | 45% |
| 7, 15, 23, 31 | 29.0 | 48% |
| 3, 11, 19, 27 | 20.1 | 59% |
| 0, 8, 16, 24 | 20.0 | 60% |
| 2, 10, 18, 26 | 17.2 | 70% |
| 1, 9, 17, 25: as in MultiCorrupt | 16.5 | 72% |

The score closely follows how many objects still have any LiDAR points (correlation -0.97 over the nine choices). Objects are counted within 50 m.

**Why it matters:** papers report "4-beam" robustness with different beams. FUTR3D keeps four near the horizon; the MultiCorrupt benchmark keeps 1, 9, 17 and 25. Scores from the two settings should not be ranked against each other.

### What was already known
- [Vödisch et al., 2022](https://arxiv.org/abs/2201.03860) searched for the best four beams for 3D detection. All four ended up near the horizon.
- [MR-LiDAR, 2026](https://arxiv.org/abs/2605.24777) showed, for roadside LiDAR, that the number of beams alone doesn't describe a sensor. The beams that reach the target do.

I found no earlier work on what this does to published fusion robustness scores, but the search was short.

## 2. Where the loss comes from
Beams were cut on one side of the model at a time, using beams 0, 8, 16, 24 only.

| LiDAR branch | Depth given to the camera branch | mAP |
|---|---|---|
| 32 beams | 32 beams | 82.7 |
| 4 beams | 4 beams | 20.0 |
| 4 beams | 32 beams | 20.7 |
| 32 beams | 4 beams | 81.7 |
| none | 32 beams | 0.7 |

I expected both branches to fail together, because BEVFusion's camera branch also reads LiDAR depth. **That was wrong.** Perfect camera depth won back 0.7 points. In this frozen model, nearly all of the loss is on the LiDAR side.

## 3. What was tried and dropped
Stop rules were written down before each of these tests. They were not registered anywhere public, so you have only my word for the order.

| Idea | Rule | Result | Decision |
|---|---|---|---|
| New fusion layer (simulated data, 3 seeds) | Beat DRUM's layer by 2.0 | +0.7 | Dropped |
| Fill in missing camera depth, with or without 3D Gaussians | Perfect depth must win back 3.0 | +0.7 | Dropped before building |
| Add-on after the frozen encoders | Generous test must reach 30 mAP | 25.6 | Dropped before building |

The last test, and the simple fix that came before it (one run each, 8 training scenes, beams 0, 8, 16, 24 for "4"):

| Beams at test time | 32 | 16 | 8 | 4 | 1 |
|---|---|---|---|---|---|
| Published model | 82.6 | 76.2 | 51.1 | 20.0 | 3.8 |
| Fine-tuned on 32, 16 and 8 beams | 81.3 | 75.2 | 52.9 | 21.8 | 4.3 |
| Trained directly on 4 beams | 79.7 | 71.7 | 51.3 | 25.6 | 6.6 |

A separate comparison of DRUM's layer with plain fusion was stopped after 3 of 10 planned runs, so it has no result.

Working notes, including mistakes and corrections: [design](docs/DESIGN_SPARSE_LIDAR.md) and [plan](docs/PLAN_RETRAIN_LIDAR.md).

## Limits
- Two scenes, one model. Differences of a point or two could be noise.
- Beams were removed in software from a 32-beam sensor. A real 4-beam LiDAR would differ.
- Only the layers after the encoders were retrained. Retraining the LiDAR encoder was not tested.
- A public claim about the benchmarks would need the full validation set and more models.

## Run it
You need Python 3.11, about 10 GB of disk, and two downloads that are not included here:

1. **nuScenes mini**, from [nuscenes.org](https://www.nuscenes.org/nuscenes) (account and terms required). Unpack to `nuscenes-mini/`.
2. **BEVFusion lidar-cam weights**, from [OpenMMLab's BEVFusion page](https://github.com/open-mmlab/mmdetection3d/tree/main/projects/BEVFusion). Put the `.pth` file in `weights/`.

```bash
pip install -r requirements.txt
cd src
python check_scoring.py        # scorer, overlap and loss against known answers
python beam_sets.py            # section 1
python beam_test.py            # section 2
python encode_beams.py         # section 3: save encoder maps
python finetune.py 1 3
python encode_beams.py train4
python finetune.py 1 3 generous
```

On the Mac's GPU, `beam_sets.py` took 3 minutes and `beam_test.py` 2. `DEVICE=cpu FRAMES=1` runs a quick check without saving results. In the saved fine-tuning results, `clean` means all 32 beams.

### How far the rebuild is checked
The published weights load with no missing or extra names. The image encoder matches torchvision's to about 1e-5, and the sparse 3D convolution matches a dense one to about 1e-6. It was not compared with OpenMMLab's own output, and the full validation score (68.6 mAP) was not reproduced.

## Credits and licence
- Model, loss and weights: [OpenMMLab MMDetection3D](https://github.com/open-mmlab/mmdetection3d) (Apache 2.0) and [BEVFusion](https://arxiv.org/abs/2205.13542). `bevfusion_mac.py` and `loss.py` are rewrites based on that code.
- Data: [nuScenes](https://www.nuscenes.org/), under its own non-commercial terms. None is included.
- Beam settings: [FUTR3D](https://arxiv.org/abs/2203.10642) and [MultiCorrupt](https://github.com/ika-rwth-aachen/MultiCorrupt).
- [DRUM](https://arxiv.org/abs/2612.24207) was tested in simulation. Its code is not included because its licence is more restrictive.

Code in this folder: [Apache 2.0](LICENSE). Written with help from Claude.
