# Blue Carbon Estimation in Arid Mangroves with Vision Transformers and Multi-Sensor Remote Sensing

Code for the MSc project **"Deep Learning Framework for Blue Carbon Estimation in Arid Mangrove Ecosystems: Integrating Vision Transformers and Multi-Sensor Remote Sensing"** (King Faisal University, College of Computer Sciences and Information Technology, 2026).

The project estimates aboveground carbon density (Mg C/ha) of the mangroves on the Jazan coast, Saudi Arabia, from Sentinel-1, Sentinel-2 and two ancillary layers. It compares a hybrid model (tabular features + CNN on image patches + frozen Vision Transformer embeddings) with classical and neural baselines under spatial cross-validation, and produces a wall-to-wall carbon map with uncertainty and an area of applicability.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <img src="results/figures/Fig05_Carbon_classes_Jazan.png" width="85%" alt="Carbon classes of the Jazan mangroves: reference and prediction">
</p>

---

## Contents

- [Method in brief](#method-in-brief)
- [Main results](#main-results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the results](#reproducing-the-results)
- [Dashboard](#dashboard)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Method in brief

| Step | What is done |
|---|---|
| Study area | Jazan coast, 41.5–43.5° E, 16.3–17.8° N; mangrove polygons from Global Mangrove Watch v3.0 |
| Inputs (13 features) | Sentinel-1 VV, VH, VV/VH; Sentinel-2 NDVI, EVI, NDRE1, CIre, NDWI, NDMI; GLCM contrast and entropy of B8; ETH canopy height; OpenLandMap soil organic carbon. Sentinel composites are 2023 medians |
| Image input | 32 × 32 pixel Sentinel-2 RGB patch centred on each cell (about 320 m) |
| Target | NASA/ORNL aboveground living biomass carbon density, 2010, 300 m (`agb` band) |
| Sampling unit | 15,000 random 10 m points inside the mangroves, aggregated to the 300 m label grid: features = mean, target = median → **145 cells** |
| Hybrid model | Tabular branch (13 → 32) + CNN branch on the patch + frozen ViT-Tiny (ImageNet) embedding (192 → 16), concatenated and passed to a small regression head; 8,081 trainable parameters |
| Image enhancement | Residual CNN (38,755 parameters) trained self-supervised to restore blurred and noisy patches, applied before the image branches |
| Validation | 5-fold spatial cross-validation with 0.02° blocks (48 blocks), stratified by target class; 95% confidence intervals and paired differences by spatial block bootstrap (2,000 replicates); neural models averaged over 3 seeds per fold |
| Stricter validation | 1 km and 2 km exclusion buffers around the held-out cells, and latitudinal bands |
| Map | All 726 mangrove cells of the study area on the 300 m label grid; 15-model ensemble with standard deviation; area of applicability (Meyer and Pebesma 2021) |

---

## Main results

### Unified spatial 5-fold cross-validation (145 cells)

Same folds and same protocol for every model. Classical models are fitted on all cells outside the held-out fold; neural models use an inner validation part for early stopping only.

| Model | Seeds per fold | RMSE (Mg C/ha) | R² pooled | R² 95% CI |
|---|---|---|---|---|
| Mean-only baseline | – | 2.964 | −0.072 | [−0.510, −0.026] |
| SVR (fixed settings) | – | 2.345 | 0.329 | [−0.159, 0.474] |
| **SVR, nested-tuned** | – | **2.237** | **0.389** | [0.059, 0.494] |
| XGBoost, nested-tuned | – | 2.352 | 0.325 | [0.146, 0.421] |
| Random Forest, nested-tuned | – | 2.448 | 0.269 | [−0.275, 0.435] |
| MLP (tabular only) | 3 | 2.406 | 0.293 | [−0.051, 0.429] |
| Fusion CNN (enhanced patches) | 3 | 2.288 | 0.361 | [−0.175, 0.559] |
| CNN + ViT hybrid (raw patches) | 3 | 2.498 | 0.239 | [−0.539, 0.414] |
| **CNN + ViT hybrid (enhanced patches)** | 3 | **2.242** | **0.387** | [−0.151, 0.508] |
| CNN + ViT attention fusion (enhanced patches) | 3 | 2.367 | 0.316 | [−0.162, 0.423] |

Full table: [`results/tables/unified_spatial_cv.csv`](results/tables/unified_spatial_cv.csv).

- The hybrid and the nested-tuned SVR perform the same (paired difference in RMSE 0.005, 95% CI [−0.265, 0.346]); both are significantly better than the mean-only baseline.
- Enhanced patches are significantly better than raw patches for the hybrid (ΔRMSE −0.255, 95% CI [−0.446, −0.005]). Gaussian smoothing gives a similar gain, so the enhancer acts mainly as a smoother (experiment E3).
- Soil organic carbon is the only tabular feature whose permutation raises the error clearly; the image branches carry about two thirds of the hybrid's Shapley share (experiment E5).

<p align="center">
  <img src="results/figures/Fig02_Estimated_vs_Measured.png" width="80%" alt="Estimated versus measured carbon density for six models">
</p>

### Stricter spatial validation (pooled R²)

| Model | Standard 5-fold | Buffer 1 km | Buffer 2 km | Latitudinal bands |
|---|---|---|---|---|
| Mean-only baseline | −0.072 | −0.087 | −0.102 | −0.116 |
| SVR (fixed settings) | 0.329 | 0.177 | 0.165 | 0.427 |
| SVR, nested-tuned (inner CV with the same separation rule) | 0.389 | 0.182 | 0.144 | 0.368 |
| Tabular MLP | 0.293 | 0.335 | 0.195 | 0.357 |
| CNN + ViT hybrid (enhanced patches) | 0.387 | 0.308 | 0.076 | 0.267 |

All models lose accuracy as the separation grows. The hybrid has the lowest point estimate under the 2 km buffer and the latitudinal bands, but none of its paired differences with the tuned SVR excludes zero. The 2 km buffer also removes 28–41 training cells per fold.

### Wall-to-wall map

726 mangrove cells were mapped; 82.6% lie inside the area of applicability. Against the NASA/ORNL reference in cells not used for training, the hybrid reaches R² = 0.389 (r = 0.65, 73 cells) where all 13 features come from the same pixels as in training, and is weaker where soil carbon or canopy height had to be filled from a neighbouring cell. Details: [`results/tables/map_agreement_with_reference.csv`](results/tables/map_agreement_with_reference.csv).

---

## Repository structure

```
mangrove-blue-carbon-jazan/
├── notebooks/
│   ├── final_M4_v7.ipynb          # initial pipeline: data preparation, models, SHAP, single test split
│   └── final_M5_R_map.ipynb       # experiments E1–E5, audits R1–R3, map (M), publication figures (P), dashboard screenshots (S)
├── gee/
│   ├── GEE_export_M4.js           # training table (15,000 points, 13 features)
│   ├── GEE_export_Label.js        # NASA/ORNL target layer for Jazan
│   ├── GEE_export_Map_Grid.js     # 13 features averaged on the 300 m grid (every mangrove pixel)
│   └── GEE_export_Map_Grid_Valid.js  # same, only pixels with all 13 features (rule used for the training points)
├── dashboard/
│   └── app.py                     # Streamlit dashboard of all results
├── results/
│   ├── figures/                   # Fig01–Fig07 (preview resolution; the notebook writes 600 dpi TIFF, PNG and PDF)
│   └── tables/                    # main result tables as CSV
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Installation

The notebooks were developed and run on **Google Colab with a T4 GPU**. The first code cell installs the packages that Colab does not provide and mounts Google Drive, so no setup is needed there.

To run elsewhere:

```bash
git clone https://github.com/mona-9i/mangrove-blue-carbon-jazan.git
cd mangrove-blue-carbon-jazan
pip install -r requirements.txt
```

Then set `project_path` in the configuration cell of each notebook to the local data folder.

---

## Data

Rasters and the training table are not stored in the repository (size and third-party licences). They are produced with the Earth Engine scripts in `gee/` and placed in one folder, by default `MyDrive/Mangrove_Project`.

| File | Produced by | Content |
|---|---|---|
| `Mangrove_Dataset_M4_v4.csv` | `gee/GEE_export_M4.js` | 13 features at 15,000 random 10 m points in the mangroves |
| `Jazan_Carbon_Label.tif` | `gee/GEE_export_Label.js` | Target: NASA/ORNL AGB carbon density 2010, Mg C/ha |
| `Copy of S2_RGB_Image_Fixed.tif` | Earth Engine (Sentinel-2 RGB composite of the study area) | Source of the 32 × 32 image patches |
| `Jazan_Mangrove_Features_Grid_Valid.tif` | `gee/GEE_export_Map_Grid_Valid.js` | Features of every mangrove cell for the map |
| `Jazan_Mangrove_Features_Grid.tif` | `gee/GEE_export_Map_Grid.js` | Fallback features for cells with no complete pixel |
| `enhancer_residual.pth` | `final_M4_v7.ipynb` (trained if missing) | Weights of the image enhancer |

In Earth Engine, import the Global Mangrove Watch v3.0 polygons and name the import `table` before running the scripts.

### Data sources and licences

| Dataset | Licence / terms of use | Reference |
|---|---|---|
| Sentinel-1 GRD and Sentinel-2 MSI (Copernicus) | Free, full and open access (Copernicus Sentinel Data Legal Notice). Attribution: "Contains modified Copernicus Sentinel data [2023]" | European Union, Copernicus programme |
| Global Mangrove Watch v3.0 | CC BY 4.0 | Bunting et al. (2022), *Remote Sensing* 14, 3657; doi:10.5281/zenodo.6894273 |
| ETH Global Canopy Height 2020, 10 m | CC BY 4.0 | Lang et al. (2023), *Nature Ecology & Evolution*; doi:10.1038/s41559-023-02206-6 |
| OpenLandMap Soil Organic Carbon v02 | CC BY-SA 4.0 | Hengl and Wheeler (2018); doi:10.5281/zenodo.1475457 |
| NASA/ORNL Biomass Carbon Density v1 (2010) | Public domain, no restriction on use | Spawn and Gibbs (2020), ORNL DAAC; doi:10.3334/ORNLDAAC/1763 |

---

## Reproducing the results

All random processes use seed 42; the five spatial folds are saved and reused, so every table is computed on the same cells. Neural networks run on a GPU are not bit-for-bit deterministic, so neural-model scores can differ in the third decimal between runs; classical models and the folds reproduce exactly.

### Step 1: export the data from Earth Engine

1. Open [code.earthengine.google.com](https://code.earthengine.google.com/), create a script, import the Global Mangrove Watch v3.0 polygons as `table`.
2. Paste and run each script in `gee/`, then start the export in the **Tasks** tab:
   - `GEE_export_M4.js` → `Mangrove_Dataset_M4_v4.csv`
   - `GEE_export_Label.js` → `Jazan_Carbon_Label.tif`
   - `GEE_export_Map_Grid_Valid.js` → `Jazan_Mangrove_Features_Grid_Valid.tif` (about 25 minutes)
   - `GEE_export_Map_Grid.js` → `Jazan_Mangrove_Features_Grid.tif`
3. Put all exported files and the Sentinel-2 RGB image in `MyDrive/Mangrove_Project/`.

### Step 2: run the initial pipeline

Open `notebooks/final_M4_v7.ipynb` in Colab (Runtime → Change runtime type → **T4 GPU**) and run all cells. It prepares the 145 cells, trains the enhancer, runs the first model comparison and writes the `M4_*` files used by the audit in step 3 (`M4_Split_Assignment.csv`, `M4_Predictions_OOF.csv`, `M4_Spatial_CV_Comparison.csv`).

### Step 3: run the experiments, audits, map and figures

Open `notebooks/final_M5_R_map.ipynb`, select a T4 GPU and run all cells. The flags in the configuration cell choose what runs; results go to `Mangrove_Project/M5_results/`.

| Flag | Section | What it produces | Main output files |
|---|---|---|---|
| `RUN_DIAG` | D | Training curves and seed variance | `M5_D_*` |
| `RUN_E1` | E1 | Modality and feature-group ablation (also saves the 15 hybrid models used for the map) | `M5_E1_Ablation.csv`, `M5_E1_Paired.csv` |
| `RUN_E2` | E2 | Zero-inflated and robust losses (Huber, L1, log1p, hurdle) | `M5_E2_*` |
| `RUN_E3` | E3 | Enhancement audit: raw, degraded, enhanced, Gaussian, bilateral, fold-wise enhancer | `M5_E3_*` |
| `RUN_E4` | E4 | Nested spatial-CV tuning of RF, XGBoost, LightGBM, CatBoost, SVR, Ridge, ElasticNet; frozen-embedding baselines | `M5_E4_*` |
| `RUN_E5` | E5 | Integrated Gradients, exact Shapley modality importance, permutation importance, NDVI-stratified errors | `M5_E5_*` |
| `RUN_OPTIONAL` | O | Moran's I, buffered and latitudinal CV | `M5_O_*` |
| `RUN_AUDIT` | R1 | Explains the difference between the initial and extended baseline scores by refitting both protocols on the same folds | `M5_R1_*` |
| `RUN_UNIFIED` | R2 | Unified 3-seed table of all models (the main results table above) | `M5_Unified_CV_Table.csv`, `M5_Unified_Paired.csv` |
| `RUN_STRICT` | R3 | Stricter spatial CV with the nested-tuned SVR | `M5_Strict_Spatial_CV.csv`, `M5_Strict_Paired.csv` |
| `RUN_MAP` | M | Wall-to-wall GeoTIFF map with uncertainty and area of applicability | `M5_Map_Jazan_Carbon.tif`, `M5_Map_*.csv` |
| `RUN_FIGS` | P | Publication figures, 600 dpi TIFF, PNG and PDF | `figures/Fig01`–`Fig07`, `figures/Table_Area_per_Carbon_Class.csv` |
| `RUN_SHOTS` | S | Screenshots of the Streamlit dashboard (needs `app.py` in the project folder) | `M5_Dashboard_*.png` |

Every experiment saves its out-of-fold predictions as it goes. If a run stops, run all cells again: finished models are read back instead of retrained. To redo only one part, set the other flags to `False`.

### Map GeoTIFF bands (`M5_Map_Jazan_Carbon.tif`, EPSG:4326, NoData −9999)

| Band | Content |
|---|---|
| 1 | Carbon density, hybrid (mean of 15 models, Mg C/ha) |
| 2 | Standard deviation between the 15 models |
| 3 | Carbon density, nested-tuned SVR |
| 4 | NASA/ORNL 2010 reference on the same grid |
| 5 | Difference hybrid − reference |
| 6 | Dissimilarity index |
| 7 | Inside the area of applicability (1/0) |
| 8 | Training cell (1/0) |
| 9 | Mangrove fraction of the cell |
| 10 | Number of features filled from the nearest cell |
| 11 | Feature source (0 = same pixels as training, 1 = all-pixel mean, 2 = gap-filled) |

---

## Dashboard

```bash
pip install streamlit
M4_RESULTS_DIR=/path/to/Mangrove_Project M5_RESULTS_DIR=/path/to/Mangrove_Project/M5_results \
  streamlit run dashboard/app.py
```

The dashboard shows every result table and figure, the training curves, the explainability outputs and the carbon map, and offers the GeoTIFF for download.

---

## Limitations

- **Sample size.** 145 independent cells; confidence intervals are wide and most differences between the better models are not significant.
- **Target.** The target is a global model product (NASA/ORNL, 2010) rather than field plots, and it is 13 years older than the 2023 imagery.
- **Spatial transfer.** Accuracy falls as test cells move away from training cells; the map should be read together with its uncertainty and area-of-applicability bands.
- **Ancillary gaps.** Soil carbon and canopy height are missing over water and parts of the coast; map cells filled from a neighbour agree less with the reference.

---

## Citation

```bibtex
@mastersthesis{alanzi2026bluecarbon,
  author = {Al-anzi, Mona Hameed},
  title  = {Deep Learning Framework for Blue Carbon Estimation in Arid Mangrove Ecosystems:
            Integrating Vision Transformers and Multi-Sensor Remote Sensing},
  school = {King Faisal University},
  year   = {2026},
  type   = {MSc project}
}
```

---

## License

The code is released under the [MIT License](LICENSE). The input datasets keep their own licences (see [Data sources and licences](#data-sources-and-licences)); maps derived from OpenLandMap soil carbon fall under its CC BY-SA 4.0 terms.

## Acknowledgements

Supervisor: Dr. Eid Albalawi. Committee: Prof. Sankaranarayanan Suresh and Dr. Khaled Riad. College of Computer Sciences and Information Technology, King Faisal University.
