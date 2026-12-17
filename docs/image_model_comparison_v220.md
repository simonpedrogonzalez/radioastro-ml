# Image models on v220: CNN and DINOv2 against the PICK4 families

Requested 2026-12-17. Goal: test whether models that see the imaging products directly do better than the feature models, on the same data, task and protocol as the five-family comparison of the paper (Table 2 in `docs/paper_final_evaluation.md`, `ml/paper_final/model.py`, results in `ml/runs/paper-final-v220-templatefolds/validation/table2.csv` once `docs/paper_final_template_folds.md` has run, the template-grouped refit that replaces `ml/runs/paper-final-v220`). Today the paper's claim that "the information was in the features rather than in the model" rests only on the dataset v1 three-class experiment (`docs/pretrained_cnn_ablations.md`, `docs/minimal_nn_approaches_plan.md`). This adds the v220 rows.

This is a model change only. Do not change the dataset, the targets, the splits, PICK4 or the saved family fits. Read-only on existing runs. Validation only (train → validation), no test scoring unless I ask.

## What stays identical to Table 2

- Data: v220 train (154 templates, 13,090 cases) to validation (33 templates, 2,805 cases), the same rows and row ids as `ml.paper_final` (`load_split`), and the same template groups.
- Task: the same 11 outputs ($e_C$, $e_D$, $b_k$, $\Delta e_{C,k}$, $\Delta D_k$), the same target scaling ($s_y$ from the training rows, floored at $10^{-3}$) and the same loss $J$ (equal weight of the five target groups, BCE for the presence outputs). Reuse `ml.multitask` (`decode`, scales) and `ml.fft_ablation_report.row_J` / `ml.paper_final.scores` for scoring, do not reimplement them.
- Seeds 45, 46, 47. Every metric per seed, then averaged, with the seed range.
- Scores as in `table2.csv`: $e_C$ RMSE and $R^2$, $J$, mean per-type presence macro F1, any-error macro F1, and the paired difference in $e_C$ RMSE against the MLP stack (`xgb_mlp`) with the 1000-resample paired source bootstrap interval. Load the saved `xgb_mlp` validation predictions for the paired difference, do not refit it.
- Same non-image inputs as the feature models: the PICK4 models also get $\sigma_{\rm NA}$ and the image scale $s=\max(\max_\Omega\lvert I\rvert,\sigma_{\rm NA})$. Give the image models the same two scalars ($\log_{10}s$ and $\log_{10}\sigma_{\rm NA}$), concatenated to the pooled image embedding before the head, so the comparison is about images versus features and not about metadata.

## Inputs

All imaging products of each case, on the native $256\times256$ beam-scaled grid, as channels in this order:

| Channel | Product |
|---|---|
| D | dirty image |
| PSF | point spread function |
| M | raw CLEAN model |
| C | smoothed model $C=M*B$ (restoring beam from the image header, as in the $e_C$ code) |
| R | residual |
| I | restored image |
| E_R, O_R | even and odd parts of $R$ under a $180^\circ$ rotation about the phase centre, $E=(R+R_{180})/2$, $O=(R-R_{180})/2$ |
| E_D, O_D | the same for $D$ |

- Read the products from each case's record (`products` in the case `record.json` of the v220 runs, `dirty`, `psf`, `model`, `residual`, `clean`). First check that all 18,700 train and validation cases have every product retained, and report missing ones. If products are missing for many cases, stop and tell me before re-imaging anything.
- Derive E and O on the native grid with the same rotation centre as `ml.feature_catalogue` / the parity features (Section 4.2 of the paper), then resize.
- Scaling: divide every channel except PSF and M by $\sigma_{\rm NA}$ (noise units), then compress with $\operatorname{asinh}$. M is in Jy per pixel: divide it by the image scale $s$ instead. PSF is already peak one. Then standardize each channel with a mean and std from the training rows only, stored with the checkpoint. Report the choice and the per-channel statistics.
- Resize $256\to224$ (bilinear, after deriving E and O) for both backbones.
- Augmentation: random `rot90` (k = 0..3) applied to all channels together, as in v1. No flips, to stay identical to v1.

Build the inputs once into a compact cached array per split (e.g. float16 npz or memmap, about 18,700 x 10 x 224 x 224) so that the fits do not reread FITS files. Record its hash.

## Models

Reuse `ml/resnet18.py` and `ml/dinov2.py` (and `ml/nn_common.py` where it fits), extended from 4 to 10 input channels and from a K-class classifier to the 11-output head with $J$.

- ResNet-18 (ImageNet weights): replace `conv1` with a 10-channel convolution initialized from the mean of the three pretrained channel kernels, scaled by $3/10$. Train mode `all` (fine-tune everything). Also run `head` as the cheap control.
- DINOv2-S/14 (official hub weights, pinned revision): `Conv2d(10,3,1)` adapter, backbone, then the head on the 384-dim class token plus the two scalars. Train modes `linear` (adapter + head) and `last` (adapter + head + last transformer block).
- Head: `Linear(embedding + 2, 64)`, ReLU, `Linear(64, 11)`, with the same output decoding as `ml.multitask` (sigmoid for the presence outputs).
- Early stopping and learning-rate choice on an inner hold-out of the training templates (15%, grouped by template, fixed with seed 45), never on the validation split. Then report on validation. Record epochs and settings per fit.

## Runs

1. Smoke: one seed, 2 epochs, 5 training templates, to measure time per epoch and GPU memory on CHPC. Report the estimate for the full matrix before launching it. Use a GPU partition.
2. Main matrix, 3 seeds each:
   - ResNet-18 `all`, all 10 channels.
   - ResNet-18 `head`, all 10 channels.
   - DINOv2-S/14 `linear` and `last`, all 10 channels.
3. Channel ablation for the best of those (3 seeds): products only (D, PSF, M, C, R, I), even and odd only (E_R, O_R, E_D, O_D), and residual only (R).

If the full matrix is too expensive, run step 2 first and ask me before step 3.

## Output

- New run folder, e.g. `ml/runs/image-models-v220/`, with per-fit predictions (same row ids and npz format as `ml/paper_final` predictions), settings, training curves, the input-cache hash and `report.html`.
- Report table in the format of `table2.csv`, with the five feature families and the constant baseline copied from `paper-final-v220-templatefolds/validation/table2.csv` and the new image-model rows below them, so it can go straight into the paper as extra rows of `tab:families`.
- Per-output validation scores for every image model, as in `supplement.csv`.
- One sentence answer: do image models reach the MLP stack's $e_C$ RMSE and $J$, and does adding even and odd channels matter on v220 as it did on v1?

## Done when

- The checks above pass (all products present or listed, input cache hash recorded, saved `xgb_mlp` predictions aligned by row id).
- All runs of step 2 finished with 3 seeds, or a documented reason why not.
- The report states every choice left open here (scaling, epochs, learning rate, any reduced matrix).
