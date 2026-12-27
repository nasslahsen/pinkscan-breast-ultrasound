# Method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/steps-dark.webp">
  <img src="images/steps-light.webp" width="100%" alt="Your scan, then a 7 by 7 map of what counted, then the heatmap with the result: malignant, 0.80">
</picture>

## Preprocessing

- One function, `pinkscan.core.imaging.to_model_input`, is used for both training and inference:
  RGB conversion, then bilinear resize to 224 × 224.
- Rescaling to [-1, 1] happens inside the saved model, so training and serving cannot diverge.

## Model

- MobileNetV2 (ImageNet weights), then global average pooling, dropout 0.3 and one sigmoid unit.
- The head is trained first with the backbone frozen (learning rate 1e-3). Then the top 40
  backbone layers are fine-tuned at 1e-5, with BatchNorm kept frozen.
- Training uses class weights and mild augmentation: horizontal flip, ±3% rotation, zoom,
  translation and contrast.
- Early stopping monitors validation AUC.

## Grouping and split

- Curation removed exact duplicates, but repeat frames of the same lesion remain, for example benign
  images 125 and 126 show the same cyst in the same frame.
- Every image is reduced to a 16 × 16 grayscale thumbnail. Two images of the same class are
  linked when the normalised cross-correlation (NCC) of their thumbnails is at least 0.93. The
  connected components of that graph are the *lesion groups*.
- Why 0.93, and why same-class only: I inspected every pair of Curated BUSI images scoring
  between 0.93 and 0.96. The repeat frames go down to about 0.934. Three benign/malignant pairs
  at 0.930 to 0.942 are clearly different lesions that only share a bright-top, dark-bottom layout.
  No single threshold separates the two, but restricting links to same-class pairs does:
  - every repeat frame found stays with its group;
  - unrelated lesions are never merged across classes, and the cross-class pairs left unlinked
    are counted in `evaluation.json`.
- Whole groups are then assigned to train, validation and test (70/15/15), stratified by class,
  with a fixed seed (`pinkscan/training/splitting.py`).

## Operating threshold

- The threshold is the highest one that reaches at least 90% sensitivity on the validation set,
  which maximises validation specificity under that constraint.
- The test set is scored once, after the threshold is fixed.
- The app, the evaluation script and the tests all call the same function,
  `pinkscan.core.inference.apply_threshold`.

## Grad-CAM

Grad-CAM ([Selvaraju *et al.*, ICCV 2017](https://doi.org/10.1109/ICCV.2017.74)) weights
MobileNetV2's last 7 × 7 feature map by the gradient of the score for the predicted class.

- It is coarse: the map is 7 × 7, then upsampled to the original image's aspect ratio.
- It is not an outline: it shows where the evidence came from, not the lesion boundary.
- It can mislead: it can point at calipers, text or surrounding tissue, which is exactly why
  it is shown.

In the test-set examples shown in the [results](results.md#grad-cam-examples), drawn at random
with one image per outcome:

- True positive: the map covers the mass.
- False positive: the "malignant" evidence sits in the dark posterior acoustic shadow below
  the lesion, not in the lesion itself.
- False negative: the "benign" evidence comes from surrounding tissue at the image edge.

These are plausible failure modes for a model trained on a few hundred images, and worth testing
directly, for example by masking regions and re-scoring.

## Discussion

The results tables and the limitations are in [results.md](results.md).
Three points that the tables do not show on their own:

- The drop from validation to test is expected at this size. Validation and test hold only about
  25 malignant images each, so a threshold chosen on one transfers imprecisely to the other.
  That is the reason the test set was kept untouched until the end.
- The numbers are lower than many published BUSI results. Those often come from image-level
  random splits of the uncurated release, where repeat frames of a lesion sit in both training
  and test. This project avoids that on purpose.
- Next steps that would make the model more useful: training on images from several hospitals and
  scanners, and calibration of the score.

## Cross-validation

`scripts/cross_validate.py` divides the lesion groups into five folds, stratified by class. Each
fold is the test set once, the next one is its validation set, and a fresh model is trained on the
other three with the recipe above. The threshold comes from the validation fold only.

- Three ImageNet backbones share the same folds and settings. None was tuned for this comparison,
  and the shipped model was not changed because of it.
- The ROC AUC is averaged over folds, because the scores of different models are not on one scale.
  Sensitivity and specificity pool the decisions of the five models over all images.
- Training sets are smaller than for the shipped model: three fifths of the images instead of 70%.
- The images are the same 386 as before, so this narrows the estimate for this hospital. It says
  nothing about other hospitals.

## External test

`scripts/external_test.py` scores the 1,875 images of
[BUS-BRA](https://doi.org/10.5281/zenodo.8231412) (1,064 patients, Brazil, biopsy-proven labels)
with the shipped model and its threshold, both unchanged. The AUC interval resamples patients. The
other intervals treat images as independent, so they are slightly too narrow.
