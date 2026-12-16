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

## Run record and reproduction

Private Kaggle smoke checks `abus-mask-check-v01` version 1 on profiles A and B
both mounted 100 Train and 30 Validation images and masks with no Test directory.
Both reported Tesla T4 and torch 2.11.0+cu130. The last logged smoke checks were at
34 and 62 seconds. Synthetic forward passes matched after model reload. Downloaded
probe hashes matched. The separate CPU regression test exercises the existing Zhou
trainer on a small network and forbids optimizer updates on completed-checkpoint resume.
This does not test recovery after a Kaggle worker crash.

Fold 1 uses profile A, private `abus-mask-fold1-v01` version 1. The submitted source is
[kaggle/mask-study/run.py](../../kaggle/mask-study/run.py). Each job rebuilds only
development patches. The pilot must pass native crop alignment, checkpoint and coverage
checks before running other folds. Use A for 1/3/5 and B for 2/4 with authorized inputs.
For each additional job use a temporary copy of that directory, set the fold number
and matching unique kernel slug and title, resolve ownership privately as in
[kaggle/push.py](../../kaggle/push.py), and keep downstream jobs with their producer.
Only attach a verified checkpoint and its matching digest from the same fold and version.
Do not replace a completed job or publish its outputs.

Store the five private paired archives in data/mask-study. Run
`python -m abus_classification.mask_study data/mask-study` from the repository.
The per-fold CSVs and scores contain case information and stay private.
Review summary.csv and failure counts before exporting aggregate results.

### Running the remaining folds

After launching the pilot exactly once, run from the project root with the project Python
and Kaggle CLI on PATH. Set PYTHONPATH to the checkout root. The final argument is a
private JSON array of two [kernel owner, absolute token file path] pairs, A then B.
Keep that file outside version control. Keep the machine awake with network access.

    PYTHONPATH=. python kaggle/mask-study/finish.py data/mask-study /path/to/tdsc /private/path/profiles.json

This single batch stops after 24 hours or on a failed job or verification. It waits for
the pilot, verifies all native mask centres and three image crops per fold, then submits
2 and 3, followed by 4 and 5. It checks the completed checkpoint and each Dice value.
The submission marker prevents a duplicate push after interruption. Inspect Kaggle state
before restarting in the same directory. An interrupted worker may have no saved output.
Private run logs and checksums are kept alongside the downloads. Do not publish that directory.
See the [working manuscript](mask-study-manuscript.md).

## Completed run and v0.1.0 release candidate

All five version-1 jobs finished on Tesla T4, one seed each. Folds 1, 3 and 5 ran on
A and folds 2 and 4 on B. All checkpoint digests, epoch counts, fold IDs, labels, mask
centres and per-case Dice values passed verification. Native volume and mask resampling
matched on three checked images in each fold. No retraining or change to the primary
analysis was required. Two empty predictions were retained by the prevalence rule.

The [manifest](../../results/mask-study/manifest.json) records training and analysis revisions,
package versions, job durations and SHA-256 digests. A clean archive of 8f9eb9e re-extracted
features from all five private prediction files. Scores and aggregate results agreed within
numerical tolerance. The eight full-cohort AUCs were checked independently with scikit-learn.
This verifies analysis reproducibility given the saved predictions. GPU training was not repeated.

To reproduce the new aggregate files, run the analysis above against the private archives.
For each of size, radial, sp90, lb1 and lb20, concatenate the five paired CSVs and report the
median and quartiles of the absolute difference between nonmissing reference and predicted
values. The [notebook](../../notebooks/mask-study.ipynb) reads the aggregate CSVs without
private inputs. The repository test command and test/test_challenge.py and test/test_kaggle_push.py
passed, with the local multiprocessing test run separately. Two older tests in test/dataset_test
still import the retired datasets module and prevent unrestricted test collection.

See the [paper draft](mask-study-manuscript.md) for results and limitations. The candidate
contains code and aggregate statistics only. Exclude raw images, masks, individual scores,
logs, profiles and model weights from the public bundle. Data agreement and institutional
ethics documentation remain for author review. No release tag or journal submission yet.
