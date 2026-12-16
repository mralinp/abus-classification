# Which ultrasound features preserve discrimination under contour error?

Working methods draft · TDSC-ABUS · single-centre internal evaluation

## Objective

A segmentation can overlap most of a tumor while changing the fine boundary structure.
We ask whether substituting an estimated contour affects discrimination differently
for radial tissue alignment and coronal spiculation. The primary endpoint compares
the two changes in ROC AUC, with log lesion volume included in both models.

## Design

The study uses the 100 training and 30 validation volumes of the
[TDSC-ABUS challenge](https://arxiv.org/abs/2501.15588). Of these, 75 are labelled
malignant and 55 benign. The reference centroid determines the input region in both
conditions. Each held-out case has one segmentation model and a set of classifiers
fitted without that case. Classifiers learn from reference contours. Substitution
at inference therefore measures the effect of changing the contour under fixed
localization and training conditions. The [analysis plan](mask-study.md) specifies
the folds, measurements, failure rules and paired intervals.

## Interpretation limits

The feature choices reflect previous observations on this cohort, including two
historical analyses of the official Test set. This exploratory comparison cannot
independently confirm those findings. Case-level resampling assumes independence
that the available identifiers cannot verify. Intervals condition on fitted models.
A single training seed, one scanner setting, localization from expert masks and
limited patch context constrain generalization. Predictions from one segmenter do
not measure disagreement among readers.

## Evidence required before submission

- Cohort accounting by fold, segmentation errors, clipping and missing measurements.
- Agreement and absolute changes in image and spectral features.
- Paired discrimination estimates, primary interval and crop-boundary sensitivity analysis.
- Discussion of null or negative estimates, source permissions, ethics and data availability.
