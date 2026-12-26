Test accuracy (%), mean +- std over 10 seeds; train accuracy (%) on 5000 un-augmented training images; seconds per run

| Precision | Level | Test acc. | Train acc. | Train s / run | Diverged | Tuning best val / median val |
|---|---|---|---|---|---|---|
| fp | none | 84.22 +- 0.21 | 100.00 | 67 | 0 | 83.44 / 80.94 |
| fp | std | 89.25 +- 0.29 | 96.79 | 67 | 0 | 86.94 / 85.45 |
| fp | cutout | 89.20 +- 0.31 | 96.29 | 68 | 0 | 86.96 / 85.00 |
| fp | strong | 89.91 +- 0.34 | 95.55 | 69 | 0 | 87.56 / 85.00 |
| absmean | none | 84.34 +- 0.22 | 100.00 | 67 | 0 | 83.11 / 81.35 |
| absmean | std | 88.66 +- 0.28 | 94.92 | 68 | 0 | 86.02 / 83.31 |
| absmean | cutout | 88.33 +- 0.21 | 94.38 | 69 | 0 | 85.39 / 81.81 |
| absmean | strong | 88.53 +- 0.29 | 94.06 | 70 | 0 | 85.73 / 80.91 |

Gain of each level over `std` (pp) and the precision interaction

| Level L | G_fp(L) [95% CI] | G_tern(L) [95% CI] | Interaction I_L [95% CI] | p (one-sided, H0 I >= -1) | p (Holm) | I_L < -1 pp shown? | 90% CI inside +-1 pp? |
|---|---|---|---|---|---|---|---|
| none | -5.02 [-5.26, -4.78] | -4.32 [-4.56, -4.08] | +0.71 [+0.38, +1.03] | 1 | (exploratory) | no | yes |
| cutout | -0.05 [-0.33, +0.23] | -0.33 [-0.57, -0.09] | -0.28 [-0.63, +0.07] | 0.9999 | 1 | no | yes |
| strong | +0.67 [+0.37, +0.97] | -0.14 [-0.40, +0.13] | -0.80 [-1.19, -0.42] | 0.8455 | 1 | no | no |

H1 (interaction I_strong < -1 pp shown, Holm over 2): **not supported**
