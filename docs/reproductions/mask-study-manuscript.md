# Contour sensitivity of tissue alignment, spiculation and spectral shape in localized 3D breast ultrasound

Research draft · TDSC-ABUS · single-centre internal evaluation

## Abstract

**Objective.** Does radial tissue alignment preserve benign–malignant discrimination better than coronal spiculation when estimated contours replace expert contours?

**Methods.** We analysed 130 development volumes (75 malignant, 55 benign) using five-fold cross-validation. We held the image and lesion localization fixed, trained classifiers on reference contours and substituted out-of-fold predicted contours at inference. Our primary contrast was the difference between the changes in ROC AUC for two models that each included log lesion volume.

**Results.** Mean segmentation Dice was 0.706. AUC changed from 0.812 to 0.794 for radial alignment and from 0.801 to 0.790 for coronal spiculation. The difference in changes was −0.007 (95% paired bootstrap interval −0.053 to 0.038). Among 128 evaluable pairs, absolute agreement was higher for spiculation (ICC 0.924) and radial alignment (0.855) than for the first (0.481) and twentieth (0.132) area-normalized nonzero surface eigenvalues.

**Conclusion.** We found no clear advantage for radial alignment over spiculation in retaining discrimination. The two spectral measurements showed weaker agreement across contours than the image-based measurements. These findings apply to a localized, single-segmenter setting.

## Motivation

[Coronal spiculation](https://doi.org/10.1109/TMI.2012.2184549) measures the arrangement of tissue lines on ultrasound. A geometric alternative uses the intrinsic spectrum of the lesion surface, previously studied in a [hybrid classification model](https://doi.org/10.1016/j.eswa.2025.129973). Both depend on a contour, but in different ways. A shifted contour changes which pixels enter an image summary and directly changes the domain of a surface operator. To separate measurement agreement from classification performance, we evaluated both outcomes on the same cases.

## Methods

### Paired study design

We used the 100 training and 30 validation volumes of the [TDSC-ABUS challenge](https://arxiv.org/abs/2501.15588). We excluded the 70 official Test volumes from this analysis. The [protocol](mask-study.md) was frozen before the pilot. Previous analyses, including two examinations of Test, informed feature choice.

Each of five stratified folds contained 15 malignant and 11 benign cases. For each fold we trained an implementation of [Zhou et al.](https://www.sciencedirect.com/science/article/abs/pii/S1361841520302826) on the other 104 volumes for 100 epochs using a single seed. We used two refinement passes and thresholded the final probability at 0.5. A reference-centred 128 × 64 × 80 patch with 0.476 mm isotropic spacing provided identical image context for both contours. We evaluated raw overlap and the 95th percentile of pooled bidirectional surface distances (HD95), then retained the largest connected component of each mask for feature extraction.

### Features and classifiers

We measured log volume in mm³, the 90th percentile of the Tan spiculation map inside the lesion (SP90), and a strength-weighted measure of radial line alignment 2–10 mm outside the lesion on coronal planes. The latter compares line directions with the direction from the nearest lesion pixel and subtracts expected alignment from background orientations. We also extracted the first and twentieth nonzero generalized Laplace–Beltrami eigenvalues of the smoothed surface and multiplied each by surface area.

Each fold used four L2-regularized logistic regressions (C = 1). We standardized features and fitted the models on complete training reference rows. The fitted models scored both versions of each held-out case. Missing scores received the training prevalence (15/26). No classifier was retrained on predicted contours.

### Analysis

We pooled the 130 held-out probabilities for each model and condition. Change denotes predicted-mask AUC minus reference-mask AUC. The primary contrast subtracts the SP90 change from the radial change. We resampled cases within class 2,000 times, keeping all predictions for each case together, and used percentile intervals conditional on the fitted models. We repeated the comparison after excluding pairs with either mask touching a patch face. Feature agreement used Spearman rank correlation and absolute-agreement single-measure ICC(2,1) on evaluable pairs. Secondary comparisons are descriptive.

## Results

### Cohort and segmentation

All 130 cases contributed paired classification scores. Two empty predictions received zero Dice and no distance estimate. Fifteen predicted masks had multiple components. Four reference masks and one prediction touched a patch face, affecting four distinct cases. Median Dice was 0.758 (IQR 0.649–0.828). Median HD95 for nonempty predictions was 2.43 mm (IQR 1.43–4.49). Mean fold Dice ranged from 0.642 to 0.766. [Fold-level counts](../../results/mask-study/quality.csv) include every case.

### Classification

| Predictors | Reference AUC | Predicted AUC | Change (95% interval) |
| --- | ---: | ---: | ---: |
| Log volume | 0.712 | 0.687 | −0.025 (−0.076 to 0.025) |
| Log volume + radial alignment | 0.812 | 0.794 | −0.018 (−0.074 to 0.036) |
| Log volume + SP90 | 0.801 | 0.790 | −0.011 (−0.060 to 0.037) |
| Log volume + surface spectrum | 0.743 | 0.695 | −0.048 (−0.108 to 0.015) |

Changes were computed before rounding. The primary contrast was −0.007 (−0.053 to 0.038). Excluding the four boundary cases changed it to 0.003 (−0.042 to 0.046) across 126 cases. Both intervals include effects in either direction. Neither establishes equivalence.

![Agreement and changes in ROC AUC, with paired bootstrap intervals](../assets/mask-study.png)

### Measurement agreement

| Feature | Spearman ρ | ICC (95% interval) |
| --- | ---: | ---: |
| Log volume | 0.887 | 0.821 (0.625 to 0.938) |
| Radial alignment | 0.831 | 0.855 (0.768 to 0.911) |
| SP90 | 0.876 | 0.924 (0.858 to 0.962) |
| Area × λ₁ | 0.596 | 0.481 (0.375 to 0.577) |
| Area × λ₂₀ | 0.179 | 0.132 (−0.023 to 0.280) |

All five features were available for the same 128 pairs. Absolute log-volume change correlated more strongly with Dice (ρ = −0.788) than did absolute changes in the twentieth spectral measurement (ρ = −0.137). The [absolute changes](../../results/mask-study/absolute-change.csv) and [full results](../../results/mask-study/summary.csv) include secondary associations.

## Discussion

SP90 had the highest observed agreement, yet its model and the radial model showed similar discrimination after contour substitution. A high agreement coefficient alone does not establish a classification advantage. The low agreement of the twentieth spectral measurement despite area normalization suggests that removing scale dependence does not ensure robustness to the contour errors observed here. The analysis cannot separate boundary estimation, smoothing, topology and discretization effects. The point estimate of AUC loss was largest for the spectral model, but its interval also included zero.

The reference centroid supplies localization information that would be unavailable in an automatic screening pipeline. Patch extent limits the surrounding tissue visible to the line detectors. Case identifiers do not establish patient independence. We studied one site, one training seed and one segmenter. The intervals omit training variability, and predicted contours do not quantify disagreement among human readers. The feature choices reflect prior work on this cohort. Independent validation with independently localized lesions is needed before generalizing these findings.

## Reproducibility and submission status

The [notebook](../../notebooks/mask-study.ipynb) uses only aggregate outputs. The [manifest](../../results/mask-study/manifest.json) records software, checkpoints and archive hashes. Images, individual predictions and trained weights remain private. Data access is managed by the [challenge organizers](https://tdsc-abus2023.grand-challenge.org/Dataset/). Before submission the authors must confirm the applicable data agreement, ethics determination, authorship, funding and disclosures.
