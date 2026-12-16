# How do contour errors change discrimination in localized 3D ABUS?

## Frozen development protocol v1

This exploratory study measures sensitivity to segmentation in lesions localized by the
reference centroid. It cannot establish screening performance or external generalization.
The ESWA study combined spectra, radiomics and a CNN. Its reconstructed CNN remains
provisional (#28). Here the same fitted classifier scores the same image twice.

[Feature evaluation](lb-feature-evaluation.md) used Test once and [malignancy signs](lb-malignancy.md)
used it again. The size plus radial lines comparison on Test was post hoc. Those observations
informed this question. Preserve both freezes. Do not mount Test, reuse the mixed 200-case cache,
or select features from new outcomes. Earlier Zhou checkpoints trained on all development cases
are ineligible. Prior [noise experiments](lb-stability.md) provide context, not reader variability.

## Cohort and masks

Train and Validation labels give 130 unique consecutive case IDs, 100 and 30 respectively,
75 malignant (positive) and 55 benign. The tables provide case IDs and paths but no patient
key. Patient independence cannot be established. Splits and intervals assume independent cases.
Sort by numeric ID. Use protocol.folds with seed 0, five stratified folds numbered 1 through 5.
SHA-256 of the 130 one-byte fold numbers in order is
`7e0be5153e3d5cbcb5a96a65f9d605334dd6dea2a42172851b2badc12779e1c9`.
Train CMSVNetIter from revision 4c88b1c4c83a45bde6e0794d05d7033c756b80e6
on the other 104 cases for 100 epochs, seed 0, two passes, lambda 0.3, no early stopping.
One training seed limits inference about training variability. Use fold 1 for technical checks only.
Retain predictions above 0.5 on the existing 128 × 64 × 80 grid at 0.476 mm.
Record source centroid and shape, raw Dice, symmetric pooled 95th percentile surface distance
in mm, empty predictions, multiple components and contact with any crop face. Empty predictions
score Dice zero and undefined distance. Check native alignment and report failure counts.

## Paired analysis

Use the largest connected component for features. Compute the line field and Tan map once per
full patch (intensities restored to 0–255), keeping the image fixed. Size is log volume in mm³.
Compare size alone, size plus mean radial alignment (line_summary radial), size plus Tan SP90,
and size plus the first and twentieth nonzero generalized eigenvalues multiplied by surface area
(lb_stability smoothing using each mask's own volume scale). Exclude stiffness-only spectra.
Report paired Spearman and absolute-agreement ICC(2,1) for evaluable pairs with case bootstrap
intervals, and descriptive associations of absolute changes with size, Dice and surface distance.

For each fold, fit StandardScaler and L2 logistic regression (C=1, lbfgs, max_iter=1000)
on complete reference training rows only. Score held-out reference and predicted masks with
these same parameters. Use training prevalence for missing scores including empty masks.
No tuning. Pool 130 out-of-fold probabilities per condition. The primary contrast is

    (AUC predicted − AUC reference) for size + radial
    minus (AUC predicted − AUC reference) for size + SP90.

Positive values favor radial retention. Use 2,000 paired case bootstrap draws, seed 0, stratified
by malignancy, percentile 95% intervals conditional on fitted models. Keep both masks and all
features together. Repeat excluding pairs touching a crop boundary as a secondary sensitivity
check. All other comparisons are descriptive. Retain negative findings and log deviations.
