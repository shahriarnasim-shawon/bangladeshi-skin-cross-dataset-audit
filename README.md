# Cross-Dataset Generalization of Skin Disease Classifiers on Bangladeshi Clinical Images: A Leakage-Aware Evaluation

Official code, evaluation notebooks, diagnostic scripts, and summary results for our ICEEICT 2027 paper:

> **Cross-Dataset Generalization of Skin Disease Classifiers on Bangladeshi Clinical Images: A Leakage-Aware Evaluation**  
> Md Shahriar Nasim Shawon, Sumiya Afrin, Sumaya Sanzida, Farzana Hossain Mimi, Md Rashedul Islam, Fahima Tabassum, and Jasia Fairiz Raisa  
> *7th International Conference on Electrical Engineering and Information & Communication Technology (ICEEICT 2027), MIST, Dhaka, Bangladesh.*

---

## Key Findings
- **Evaluation Leakage:** Naive 70/30 image-level random splitting inflates macro-F1 to **1.000** on SkinDiseaseBD (99.7% of test images share a duplicate group with training) and **0.817-0.841** on SkinDisNet (90.1% share a patient with training). Leakage-aware 5-fold group/patient CV reduces macro-F1 to **0.642-0.673** (SkinDiseaseBD, 94 independent four-class groups) and **0.539-0.559** (SkinDisNet, 398 four-class patients).
- **Cross-Hospital Generalization Collapse:** Evaluating across hospitals drops macro-F1 by **0.273 to 0.444** across EfficientNet-B0, ResNet-50, and ConvNeXt-Tiny (3 seeds, group-bootstrap 95% CIs), with cross-dataset AUROC near chance (**0.475-0.576**).
- **Failure Diagnosis:** A binary hospital-origin classifier identifies the source dataset **99%** of the time even after bicubic resolution matching (`176x176`). Visual anatomical body-site screening reveals strong site divergence behind identical labels (e.g., Contact Dermatitis is 71.5% hand/finger in SkinDiseaseBD vs. 19.1% in SkinDisNet).
- **Simulated Acquisition Variation Remedy:** Photometric, blur, JPEG, shadow, and noise perturbations yield modest, inconsistent cross-hospital macro-F1 changes (**-0.004 to +0.108**; 95% CI > 0 in 4 of 6 settings) at an in-domain cost of ~0.02.

---

## Repository Structure

```text
bangladeshi-skin-cross-dataset-audit/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── grouping/
│   └── build_skindiseasebd_groups.py         # Stage-1 histogram + SIFT grouping & contact sheet generator
├── manifests/
│   ├── skindiseasebd_groups_v2.csv           # Add locally before pushing (1,612 rows, 94 4-class groups)
│   └── skindisnet_manifest_harmonized.csv    # Add locally before pushing (1,631 4-class rows, 398 patients)
├── audit/
│   ├── body_site_comparison.csv              # Table VI & Fig. 3 anatomical body-site percentages
│   └── skindiseasebd_group_audit.csv         # 94-group visual screening table
├── notebooks/
│   ├── kaggle_A_other_architectures_updated.ipynb  # Main benchmark (E1b, E3b, E2, E4-E8) + bootstrap CIs
│   ├── kaggle_B_diagnostics.ipynb                  # Hospital classifier, t-SNE, Grad-CAM, E9/E10 resolution check
│   └── kaggle_C_naive_vs_grouped.ipynb             # Naive 70/30 vs. grouped holdout leakage audit (E1a, E3a)
└── results/
    ├── efficientnet_b0_results_table.csv
    ├── efficientnet_b0_in_robust_results_table.csv
    ├── efficientnet_b0_comparison_table.csv
    ├── efficientnet_b0_per_class_auroc.csv
    ├── resnet50_results_table.csv
    ├── resnet50_comparison_table.csv
    ├── resnet50_per_class_auroc.csv
    ├── convnext_tiny_results_table.csv
    ├── convnext_tiny_comparison_table.csv
    ├── convnext_tiny_per_class_auroc.csv
    ├── naive_vs_grouped_summary.csv
    └── naive_vs_grouped_runs.csv
```

---

## Datasets (Not Redistributed)
To respect dataset licensing and patient privacy, raw clinical images and contact sheets are **not** included in this repository. Download the original public datasets from their authors:
1. **SkinDisNet** (Sultana et al., 2025): Mendeley Data `doi:10.17632/yj3md44hxg.2` (use the `Preprocessed/` folder; do not use `Augmented/`).
2. **SkinDiseaseBD** (Hossain et al., 2026): Mendeley Data `doi:10.17632/9ggd3shdr7.3` (use the `Updated Images/` folder).

---

## Experimental Setup & Reproducibility
- **Harmonized Classes (4):** `Contact Dermatitis`, `Eczema` (Atopic Dermatitis merged into Eczema for SkinDisNet), `Scabies`, `Tinea` (Tinea Corporis mapped to Tinea Ringworm).
- **Architectures:** `EfficientNet-B0` (`IMAGENET1K_V1`, dropout `0.3`, `lr=3e-4`), `ResNet-50` (`IMAGENET1K_V2`, dropout `0.3`, `lr=3e-4`), `ConvNeXt-Tiny` (`IMAGENET1K_V1`, `lr=1e-4`).
- **Fixed Training Recipe:** `256x256` bicubic cache, `224x224` input, ImageNet normalization, inverse-frequency class-weighted cross-entropy, `AdamW` (`wd=1e-4`), per-batch cosine annealing, batch size `32`, FP16 AMP, fixed `12` epochs (final-epoch weights, no early stopping), `3` random seeds (`0, 1, 2`).
- **Two-Stage SkinDiseaseBD Grouping:**
  - *Stage 1:* Within each class, link image pairs with HSV/RGB colour-histogram correlation `>= 0.97`, OR `>= 10` matching SIFT features with correlation `>= 0.95`, OR `>= 30` matching SIFT features; extract connected components.
  - *Stage 2:* Render per-class contact sheets to merge missed zoomed variants and confirm zero false merges.

### Running Locally or on Kaggle
```bash
pip install -r requirements.txt

# Optional: reproduce Stage-1 SkinDiseaseBD near-duplicate groups
python grouping/build_skindiseasebd_groups.py     --bd-dir "/path/to/Updated Images"     --out-csv manifests/skindiseasebd_groups_stage1.csv
```
For GPU training, upload `manifests/` alongside the original `Preprocessed/` and `Updated Images/` folders as a private Kaggle dataset and run the notebooks in `notebooks/` (`kaggle_A` -> `kaggle_B` -> `kaggle_C`).

---

## Citation
```bibtex
@inproceedings{shawon2027crossdataset,
  title     = {Cross-Dataset Generalization of Skin Disease Classifiers on Bangladeshi Clinical Images: A Leakage-Aware Evaluation},
  author    = {Shawon, Md Shahriar Nasim and Afrin, Sumiya and Sanzida, Sumaya and Mimi, Farzana Hossain and Islam, Md Rashedul and Tabassum, Fahima and Raisa, Jasia Fairiz},
  booktitle = {2027 7th International Conference on Electrical Engineering and Information \& Communication Technology (ICEEICT)},
  year      = {2027},
  organization = {IEEE}
}
```
