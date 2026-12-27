# E000086 — Does stronger data augmentation help a ternary CNN less than a dense CNN? Augmentation level by weight precision on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000086 |
| Techniques | data augmentation strength, absmean ternary weights (BitNet b1.58), cutout, photometric augmentation, independent tuning draws per cell, interaction test with Holm |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Pre-registered 2 x 4 factorial with equal tuning per cell (12 independent trials of 3 tuning seeds each) and 10 final seeds, with an explicit interaction contrast, a one-sided test against a 1 pp margin and Holm over 2 contrasts; the sign of the effect and its size are both reported with intervals; Separates the claim 'ternary weights benefit less from strong augmentation' into a size question: the interaction is -0.80 pp [-1.19, -0.42] at the strong level, so it exists but is smaller than the margin the queue set, and the no-augmentation level shows the opposite sign, which a design without that level would have missed; Reports the training accuracy and the tuning median of every cell, so the capacity reading (the ternary network fits the augmented training set less: 94.1 against 95.6 at strong) can be checked against the accuracy gap / − One small CNN (0.36M parameters), one dataset (CIFAR-10), 30 epochs, and a strong level made of cutout plus one photometric operation, not a full RandAugment policy, mixup or a longer schedule; the verdict applies only to that setting; The margin of 1 pp is the queue's pre-set size; the point estimate (-0.80 pp) is close to it and the interval reaches -1.19, so a slightly different margin or more seeds could flip the verdict; the test is under-powered for margins near 0.8 pp; Tuning used a 15-epoch proxy for 30-epoch final runs and 12 trials per cell; the median tuning trial of the ternary network under strong augmentation is 4 pp below the dense one (80.9 against 85.0), so the ternary network may be more sensitive to the hyperparameters and the tuned optimum noisier than the dense one |
| Potential benefits | A practical hint for training ternary CNNs on small image data: the standard flip-and-crop augmentation is enough, and adding cutout or a photometric operation did not help the ternary network (-0.33 and -0.14 pp) while the strong level helped the dense one (+0.67 pp) |
| Processing time | 04:00:33 |
| Conclusion | H1 is not supported by the pre-registered rule, although the effect has the predicted sign. Going from the standard augmentation (flip and crop) to the strong one (cutout plus one photometric operation) raised the test accuracy of the dense CNN by 0.67 pp [0.37, 0.97] (89.25 to 89.91) and changed that of the ternary CNN by -0.14 pp [-0.40, +0.13] (88.66 to 88.53), so the interaction is I_strong = -0.80 pp [-1.19, -0.42]: it is different from zero, but the pre-registered margin of 1 pp is not shown (one-sided p = 0.85 against H0 I >= -1, Holm p = 1), and the 90% interval is not inside +-1 pp either, so equivalence is not shown. The cutout level alone gives I = -0.28 pp [-0.63, +0.07] (ternary gain -0.33, dense -0.05), also inside the margin. Without augmentation both networks overfit completely (train accuracy 100%) and lose about the same amount against the standard level: -5.02 pp dense, -4.32 pp ternary (exploratory I = +0.71 pp [+0.38, +1.03], the ternary network loses slightly less). The ternary network never gains from a stronger augmentation than the standard one in this setup (its best level is std, 88.66), while the dense network gains 0.67 pp at the strong level; the gap tern minus dense is +0.12 pp without augmentation and -0.59, -0.87 and -1.38 pp at std, cutout and strong, and the ternary training accuracy under augmentation is lower than the dense one (94.1 against 95.6 at strong). The expectation written before the run (interaction likely smaller than 1 pp, H1 probably not shown) was right. No run diverged (80 final runs and 96 tuning cells of 12 trials). |
| Concluded on | 2026-12-26 |
| Fields that may benefit | image classification, low-bit neural networks |
| Relevance at conclusion | 2.10 |
| Relevance at last commit | 2.10 |
| DOI (Zenodo) | [10.5281/zenodo.25693960](https://doi.org/10.5281/zenodo.25693960) (all versions); v1.0.0: [10.5281/zenodo.25693961](https://doi.org/10.5281/zenodo.25693961) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000086](https://huggingface.co/datasets/Vigomba/experimentsAI-E000086) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.10 · ERS at last commit: 2.10 · Total processing time: 04:00:33 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000086` before the first tuning run.

## 1. Intention and hypothesis

Ternary networks have less capacity than dense ones, so heavy data augmentation, which makes the training task harder, may leave them under-fitted: a paper on binary and ternary weight networks reports that simpler preprocessing worked better under strong quantization [1]; another observes that quantization acts as a regularizer against over-fitting, which would call for less augmentation, not more [2]; and in a distillation setup augmentation helped quantized students by up to about 2 points [3]. The two searches of 2026-12-26 found no controlled sweep of augmentation strength for dense against ternary-weight CNNs with independent tuning per cell [1, 2, 3, 4]. This experiment measures the interaction between weight precision and augmentation strength.

- **Data and model:** CIFAR-10 (50 000 training and 10 000 test images, per-channel normalisation), the CNN of E000007 (conv 64-64-128-128 with batch norm and max-pooling, a 2-layer head of width 256, linear classifier; about 0.36 million parameters), AdamW with one-cycle schedule, batch 256, bf16 autocast. Precisions: `fp` (dense) and `absmean` (every layer except the first convolution and the classifier has ternary weights by the BitNet b1.58 absmean quantizer with a straight-through estimator, latent weights in fp32).
- **Augmentation levels (4):** `none`; `std` (random horizontal flip and a random crop from the 4-pixel reflect-padded image, the level of E000007); `cutout` (`std` plus one 8x8 square set to zero per image); `strong` (`cutout` plus one photometric operation per image, chosen uniformly among a brightness shift of up to 0.4 normalised units, a contrast scale of 0.6 to 1.4 around the image mean and no change). The strong level is a small, GPU-side subset in the spirit of RandAugment, not the full policy.
- **Cells:** 2 precisions × 4 levels = 8. **Tuning (equal budget per cell):** 12 independent random-search trials per cell (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each trained with the 3 tuning seeds 1000 to 1002 for 15 epochs on the fixed 45k/5k split with the cell's own augmentation, score = mean validation accuracy. 8 × 36 = 288 tuning runs.
- **Final runs:** 10 seeds per cell (0 to 9), 30 epochs on the full 50k training set, test accuracy at the last epoch; a diverged run is scored 10.0 (chance) and counted; 80 runs. Train accuracy on 5 000 un-augmented training images is recorded as a capacity check.
- **Confirmatory (Holm over 2):** G_p(L) is the mean accuracy of precision p at level L minus its mean accuracy at `std`; the interaction I_L = G_tern(L) - G_fp(L) for L in {`cutout`, `strong`}; H0 I_L >= -1.0 pp against H1 I_L < -1.0 pp, a one-sided Welch-Satterthwaite test of the weighted sum of four independent group means. **H1** = the interaction is shown for `strong` (the cutout contrast is confirmatory too but does not decide H1).
- **Exploratory (uncorrected):** the same interaction for `none` (the cost of removing the augmentation), whether the 90% interval of each interaction lies inside +-1 pp (equivalence), train accuracy, divergences, seconds per run.
- **Expectation written before the run:** I expect the dense network to gain about 0.5 to 1 pp from cutout and the photometric operation on this small CNN at 30 epochs, and the ternary network less, but I expect the difference to be smaller than 1 pp: with 30 epochs strong augmentation is limited by the short schedule in both precisions, so the likelier verdict is that H1 is not shown, and the experiment can tell a small interaction from a null one by its intervals.
- **Disclosure:** the analysis was tested on synthetic data; after the pre-registration commit and before any tuning or final run I ran a 2-epoch test of each of the 8 cells with one fixed untuned configuration (accuracies recorded in `logs/runs.jsonl`, not used for any decision); I know the results of E000007 for the `std` level (dense 89.64%, absmean 88.96%).
- **Literature (two real searches, 2026-12-26):** augmentation strength against low-bit networks [1, 2, 3]; the interaction of weight precision with cutout or RandAugment [4]; none gives a controlled sweep with independent tuning per cell.

## 2. Methodology

### 2.1 Data
CIFAR-10, downloaded by torchvision on first use (about 170 MB); the tuning split is the fixed 45k/5k split of E000007 (permutation seed 12345).

### 2.2 Models and schedule
As described above (`src/model.py`, `src/data.py`, `src/main.py`): AdamW, one-cycle schedule (15% warm-up), batch 256, bf16 autocast, 15 epochs for tuning and 30 for the final runs.

### 2.3 Reproduce
```bash
cd experiments/E000086-augmentation-strength-ternary-cnn
uv sync --frozen && bash scripts/reproduce.sh
```
CIFAR-10 (about 170 MB) is downloaded by torchvision on first use.

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 80 final runs (10 seeds in each of 8 cells), 0 diverged; 8 cells x 12 trials x 3 tuning seeds = 288 tuning runs; tuned configurations in `configs/best_*.yaml`. G_P(L) is the gain in test accuracy of level L over the standard level (flip and crop) for precision P; the interaction is I_L = G_tern(L) - G_fp(L).

### 3.1 Test accuracy by cell and the confirmatory interaction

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


**Reading by the pre-registered rule:** I_strong = -0.80 pp [-1.19, -0.42]; the one-sided Welch test against H0 I >= -1.0 pp gives p = 0.85 (Holm p = 1), so **H1 is not supported**: the sign is the predicted one and the interval excludes zero, but the effect is not shown to exceed 1 pp. The cutout level gives I = -0.28 pp [-0.63, +0.07] (p = 0.9999).

### 3.2 Exploratory comparisons (uncorrected)
- Dense network: strong over standard +0.67 pp [+0.37, +0.97], cutout over standard -0.05 pp, no augmentation -5.02 pp. Ternary network: strong -0.14 pp [-0.40, +0.13], cutout -0.33 pp [-0.57, -0.09], no augmentation -4.32 pp.
- Gap ternary minus dense in test accuracy: +0.12 pp (none), -0.59 pp (std), -0.87 pp (cutout), -1.38 pp (strong); the ternary network is below the dense one at every augmented level and its best level is std (88.66 against 88.53 at strong).
- Training accuracy on 5 000 un-augmented training images: 100.0 for both without augmentation; with augmentation 96.8, 96.3, 95.6 (dense) and 94.9, 94.4, 94.1 (ternary) for std, cutout and strong, so the ternary network fits the augmented training set less, as the capacity reading predicts.
- No-augmentation level (not confirmatory): I = +0.71 pp [+0.38, +1.03]; the 90% interval of the strong-level interaction is not inside +-1 pp and that of the none and cutout levels is, so the margin is not settled for the strong level.
- Tuning: the median tuning trial of the ternary network under strong augmentation is 80.9% validation accuracy against 85.0% for the dense one (best trials 85.7 and 87.6), and under cutout 81.8 against 85.0; without augmentation they are close (81.4 and 80.9). The ternary network is more sensitive to the hyperparameters when the augmentation is strong.
- Seconds per run: 67 to 70 for all cells.

#### Exploratory and unexpected findings
- The sign of the interaction flips at the no-augmentation level: the ternary network loses less than the dense one when augmentation is removed entirely, consistent with ternary weights being a mild regulariser when nothing else regularizes (and with the FATNN reading), while the dense network profits more from a rich augmentation.
- The point estimate (-0.80 pp) lies on the H0 side of the -1 pp margin: more seeds would narrow the interval but could not show I < -1 pp if the true interaction is near -0.8 pp; the interval end (-1.19) means a larger true effect cannot be excluded either.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches and the random augmentation draws; the train/test split is the fixed CIFAR-10 split (there is no random split to vary), so the intervals do not cover other splits or datasets. The tuning seeds vary the same things on the fixed 45k/5k validation split.
- **Tuning.** Every (precision, level) cell has its own 12 independent tuning draws (random-search trials) with 3 tuning seeds, an equal budget per cell, at 15 epochs while the final runs use 30 (a shorter proxy: the tuned learning rate and weight decay may be better for the short schedule, and the proxy may favour weaker augmentation, because strong augmentation needs more epochs); with 12 trials the tuned optimum is noisy.
- **Schedule length.** 30 epochs is short for strong augmentation; a longer schedule might favour the strong levels in both precisions and change the interaction, which is outside this design.
- **Augmentation levels.** The strong level is cutout plus a small photometric subset, not the full RandAugment policy, and not mixup or cutmix; stronger or different augmentation could behave differently.
- **Ternary scheme.** One scheme (absmean, first convolution and classifier in full precision, activations in bf16); the capacity argument may differ for other widths, other schemes or binary weights.
- **Threshold.** The 1 pp margin is the queue's pre-set size; different margins give different verdicts and the point estimates with intervals are reported.
- **Scope.** One small CNN, one dataset (CIFAR-10), one training length; no claim about larger networks or other datasets.
- **Multiple comparisons.** Holm over the 2 confirmatory contrasts; the other comparisons are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The strong level is cutout plus one photometric operation and the schedule is 30 epochs; a longer schedule or a heavier policy might change the interaction. The tuning proxy (15 epochs) is shorter than the final schedule. The effect (-0.80 pp) lies close to the 1 pp margin, so the verdict depends on the margin and on 10 seeds.

### 3.5 Findings registered
- **F-193 (null):** the interaction between augmentation strength and ternary weights is -0.80 pp [-1.19, -0.42] at the strong level (dense +0.67, ternary -0.14), predicted sign but not beyond 1 pp (p = 0.85); equivalence within +-1 pp not shown.
- **F-194 (positive, exploratory):** the ternary-minus-dense gap grows with the augmentation level (+0.12, -0.59, -0.87, -1.38 pp), the ternary network fits the augmented training set less, and its best level is the standard one.

## 4. Paper draft

**Abstract.** A common belief is that low-bit networks have too little capacity to profit from strong data augmentation. We tested it on CIFAR-10 with a small CNN, dense or with absmean ternary weights, at four augmentation levels (none, flip and crop, plus cutout, plus a photometric operation), each of the 8 cells tuned with 12 independent trials of 3 seeds and evaluated on 10 final seeds. The pre-registered claim was an interaction of more than 1 pp at the strong level. The dense network gains 0.67 pp from the strong level over the standard one (89.91 against 89.25) and the ternary network changes by -0.14 pp (88.53 against 88.66): the interaction is -0.80 pp [-1.19, -0.42], with the predicted sign but not beyond the margin (p = 0.85), and without augmentation the sign reverses (+0.71 pp). Scope is one 0.36M-parameter CNN, one dataset and one 30-epoch schedule.

**Discussion.** The data are consistent with the capacity argument in direction (the ternary network gains nothing from the heavier augmentations and fits the augmented training set less) but not in the size that was pre-registered. The same data are consistent with the opposite view for the no-augmentation case, where quantization acts as a mild regulariser. A longer schedule, other augmentation policies, other widths and other datasets are open; a larger seed count would settle the margin for the strong level.

**Conclusion.** The pre-registered claim (the strong augmentation helps the ternary CNN at least 1 pp less than the dense one) is not supported: the interaction is -0.80 pp [-1.19, -0.42].

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a known question in a new controlled combination, with the closest statement of the hypothesis already found, scored 2.0; E: 10 seeds, matched tuning and a confirmed interval for the interaction but the pre-registered margin not confirmed, one dataset (anchor 5 needs 2+ datasets) and a negative result at the margin, scored 2.5; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a narrow hint for small ternary CNNs, scored 1.0; C: "active topic" = 3, but the searches returned papers from 2016, 2020, 2020 and 2025 on this specific question, scored 2.5). Hand computation: 0.25·2.0 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.5 = 0.500 + 0.625 + 0.450 + 0.125 + 0.150 + 0.250 = 2.100. ERS = **2.10** (N 2.0, E 2.5, R 3.0, T 1.25, A 1.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-26 searches (snippet-level) found a ternary-network paper that says heavy augmentation takes capacity away, a paper that reads quantization as a regulariser (the opposite direction), and an augmentation study for quantized students under distillation, but no controlled sweep of the augmentation strength against the weight precision with equal tuning per cell: a known question tested in a new controlled combination, with the closest statement of the hypothesis already in the literature. |
| E evidence | 2.5 | The interaction is measured with 10 seeds per cell and equal tuning (12 independent trials of 3 seeds per cell), the dense and ternary training are matched, and the strong-level interval [-1.19, -0.42] excludes zero; but the claim at the pre-registered margin of 1 pp is not confirmed (p = 0.85, Holm p = 1), equivalence is not shown, and the evidence is one CNN, one dataset and one 30-epoch schedule (anchor 5 needs 2+ datasets), so the evidence is that of an informative null at the margin. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit d03eb214); one-command script; CIFAR-10 downloads from the standard source; 04:00:33 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.0 | A narrow practical hint for training small ternary CNNs on CIFAR-10 (keep flip-and-crop; cutout and a photometric operation did not pay off for the ternary network), measured on one 0.36M-parameter network and one 30-epoch schedule, so it is a hint for a design, not a validated rule. |
| C timeliness | 2.5 | Low-bit training is an active field, but the searches returned papers from 2016, 2020, 2020 and 2025 (one recent) and none specifically on the augmentation-strength question after 2020, so the specific topic shows less recent activity than the field. |

Search queries: "data augmentation strength binary ternary quantized neural networks underfitting capacity less augmentation needed low-bit CNN CIFAR-10"; "interaction between weight quantization precision and regularization strength cutout RandAugment ternary weights accuracy gain".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-26: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000043 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.73 |
| E000051 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| **E000086 (this)** | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.10 |

- WARN: R: sentence identical to E000043: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. RPR: Random Partition Relaxation for Training Binary and Ternary Weight Neural Networks (arXiv:2001.01091).
2. FATNN: Fast and Accurate Ternary Neural Networks (arXiv:2008.05101).
3. Data-Augmented Quantization-Aware Knowledge Distillation (arXiv:2509.03850).
4. Trained Ternary Quantization (arXiv:1612.01064).
5. E000007 (this repository), parent.
