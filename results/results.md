# Results — silk world model MVP

Generated 2026-12-11T20:41:10Z from `checkpoints/model.pt` (seed 0). All numbers computed in this run.

| # | Number | Model | Baseline | n |
| --- | --- | --- | --- | --- |
| 1 | Validation time-to-failure MAE (frames, from contact) | 17.42 (signed -8.23) | 15.03 (always training mean 66.6) | 64 ruptured of 100 |
| 1b | Validation survives-or-fails AUC | 0.598 | 0.5 (chance) | 100 |
| 2 | **Held-out-silk time-to-failure MAE (frames)** | **27.88** (signed -1.56) | 15.52 | 54 ruptured of 96 |
| 2b | **Held-out-silk survives-or-fails AUC** | **0.722** | 0.5 (chance) | 96 |
| 3 | Open-loop position RMSE / web radius at h = 1, 5, 10, 20, 50 (validation) | 0.0018, 0.0041, 0.0088, 0.0183, 0.0667 | — | 100 |
| 4 | Speedup, simulator vs latent rollout per frame | 282x (0.172 ms vs 48.3 ms) | 1x | 1 rollout |

Per held-out silk: silk03: MAE 33.58 vs baseline 20.88 (n=22), AUC 0.865; silk07: MAE 23.97 vs baseline 11.83 (n=32), AUC 0.500.

![Material latent, PCA](material_latent.png)

**What was measured.** A latent dynamics model (state encoder, separate material encoder, residual transition; JEPA-style latent prediction with a stop-gradient target) is given only the frame at which a dropped mass lands on a simulated orb web, plus the silk's four law parameters and the drop, and rolls forward open-loop. Its countdown head's first zero is the predicted frame of the first thread rupture. MAE is over rollouts that actually rupture (n given), against a predictor that always answers the training mean; the survives-or-fails AUC covers every rollout. Number 2 is measured on two silks whose rollouts were never seen in training. Results hold for this simulator and its bilinear silk law, which approximates the measured toughness (see `data/silks.json`).

Fallbacks and findings: FALLBACK: no-anticipation, FINDING: no cross-material generalisation.
