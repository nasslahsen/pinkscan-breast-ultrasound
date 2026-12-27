# Data

**BUSI**, the Breast Ultrasound Images dataset (Al-Dhabyani *et al.*, *Data in Brief*
28:104863, 2020, [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863)),
contains 780 PNG images from 600 women aged 25 to 75. The images were acquired in 2018 at Baheya
Hospital, Cairo, on LOGIQ E9 and LOGIQ E9 Agile scanners, and labelled normal, benign or
malignant.

**Curated BUSI** (Aumente-Maestro, Díez and Remeseiro,
[doi:10.5281/zenodo.19047974](https://doi.org/10.5281/zenodo.19047974), CC BY 4.0) removes
BUSI's duplicate and problematic cases using automated duplicate detection followed by manual
review. The method is described in *Comput. Methods Programs Biomed.* 260:108540 (2025),
[doi:10.1016/j.cmpb.2024.108540](https://doi.org/10.1016/j.cmpb.2024.108540). The curated release
keeps 450 images: 222 benign, 164 malignant and 64 normal.

PinkScan uses the 386 benign and malignant images. The model assumes a lesion is present; it
does not detect lesions, and it never sees "normal" images.

Known issues with BUSI, and how PinkScan handles each:

| Issue | Consequence | What PinkScan does |
|---|---|---|
| 780 images from 600 patients; no patient IDs released | Images of the same patient or lesion can land in both training and test, which inflates results | Groups near-identical frames and splits by group; audits similarity between test and training images; documents the residual risk |
| Duplicates, inconsistent labels and annotation errors in the original release | Leakage and label noise | Uses the curated release (780 → 450 images) |
| Single centre, two scanner models | Results may not transfer to other hospitals, devices or populations | Tested on BUS-BRA: ROC AUC drops from 0.80 to 0.70 |
| Burned-in calipers, text and scanner glyphs | Possible shortcut features | Listed as a limitation; visible in Grad-CAM examples |
| Class imbalance (222 benign vs. 164 malignant after curation) | Accuracy is misleading | Reports sensitivity and specificity, and uses class weights |

`scripts/download_data.py` fetches the dataset from Zenodo and verifies every file against its
published checksum. The dataset itself is not committed. The six demo images in
`data/samples/` are redistributed with attribution (see
[`data/README.md`](../data/README.md)).

## References

- Curated BUSI: Aumente-Maestro C., Díez J., Remeseiro B.
  [doi:10.5281/zenodo.19047974](https://doi.org/10.5281/zenodo.19047974), CC BY 4.0. Curation
  method: *A multi-task framework for breast cancer segmentation and classification in
  ultrasound imaging.* Comput. Methods Programs Biomed. 260:108540 (2025),
  [doi:10.1016/j.cmpb.2024.108540](https://doi.org/10.1016/j.cmpb.2024.108540).
- BUSI: Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. *Dataset of breast ultrasound images.*
  Data in Brief 28:104863 (2020),
  [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863).
- MobileNetV2: Sandler M. *et al.* *MobileNetV2: Inverted Residuals and Linear Bottlenecks.*
  CVPR 2018, [doi:10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474).
- Grad-CAM: Selvaraju R. R. *et al.* *Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization.* ICCV 2017,
  [doi:10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74).
- BUS-BRA: Gómez-Flores W., Gregorio-Calas M. J., Pereira W. C. A. *BUS-BRA: A Breast Ultrasound
  Dataset for Assessing Computer-aided Diagnosis Systems.* Medical Physics 51:3110-3123 (2024),
  [doi:10.1002/mp.16812](https://doi.org/10.1002/mp.16812).

To cite PinkScan itself, use [CITATION.cff](../CITATION.cff).
