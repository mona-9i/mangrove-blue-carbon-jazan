# Method details: EVI, GLCM texture and area of applicability

This file documents three settings that the code applies but that are not obvious from the README.

## EVI

Computed in Earth Engine (`gee/GEE_export_M4.js`) from the 2023 Sentinel-2 median composite (`COPERNICUS/S2_HARMONIZED`, scenes with less than 10% cloud, reflectance = DN / 10000):

```
EVI = 2.5 * (NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1)
NIR = B8, RED = B4, BLUE = B2
```

Coefficients: G = 2.5, C1 = 6, C2 = 7.5, L = 1 (standard MODIS EVI coefficients).

## GLCM texture (GLCM_contrast, GLCM_entropy)

| Setting | Value |
|---|---|
| Input band | Sentinel-2 B8 (NIR), 2023 median composite |
| Quantisation | `unitScale(0, 0.5)`, `clamp(0, 1)`, `× 255`, cast to integer: 256 grey levels; reflectance above 0.5 is set to 255 |
| Function | `ee.Image.glcmTexture({size: 3})` |
| Window | 7 × 7 pixels (size 3 is the radius: size 1 = 3 × 3, size 2 = 5 × 5, size 3 = 7 × 7), i.e. 70 m × 70 m at 10 m |
| Offsets | Earth Engine default kernel: distance 1 pixel in four directions, offsets (−1, −1), (0, −1), (1, −1), (−1, 0), i.e. 135°, 90°, 45° and 0° |
| Directions combined | `average = true` (default): each metric is the mean of the four directional values, so the texture is rotation-invariant |
| Metrics used | `B8_contrast` → `GLCM_contrast`, `B8_ent` → `GLCM_entropy` |

## Dissimilarity index and area of applicability (AOA)

Implemented in section M of `notebooks/final_M5_R_map.ipynb`, following Meyer and Pebesma (2021, *Methods in Ecology and Evolution* 12, 1620–1633), without variable weights.

1. **Standardisation.** Each of the 13 features is z-scored with the mean and standard deviation of the 145 training cells; the same transformation is applied to every map cell.
2. **Mean training distance.** d̄ = mean Euclidean distance over all pairs of training cells in the standardised space.
3. **DI of a map cell.** DI = (distance to the nearest training cell) / d̄.
4. **DI of the training cells (cross-validated).** For each training cell, the distance to the nearest training cell **in another outer fold** of the spatial cross-validation, divided by d̄.
5. **Threshold.** Upper outlier limit of the training DI: threshold = Q75 + 1.5 × (Q75 − Q25).
6. **AOA.** A map cell is inside the AOA when DI ≤ threshold.

Result for the Jazan map: threshold = 0.52 (exact value stored in the GeoTIFF tag `aoa_threshold` and in `settings/aoa_settings.json` of the reproducibility package); 82.6% of the 726 mapped cells are inside the AOA. Bands 6 and 7 of `M5_Map_Jazan_Carbon.tif` hold the DI and the AOA flag.

## Reproducibility package

Section X of `notebooks/final_M5_R_map.ipynb` writes `repro_package.zip` with:

| Folder | Content |
|---|---|
| `data/cells_145.csv` | The 145 cells: grid index, longitude, latitude, spatial block, outer fold, number of 10 m points, 13 features, target (Mg C/ha) |
| `data/fold_assignment.csv` | Role of each cell (train / validation for early stopping / test) in each of the 5 outer folds |
| `predictions/` | Out-of-fold predictions of every experiment (`*_oof.csv`, one column per model, same row order as `cells_145.csv`) and the map cell table |
| `models/` | Weights of the 15 full-hybrid models (5 folds × 3 seeds) and of the image enhancer |
| `settings/` | Tuned hyper-parameters, run configuration, `feature_settings.json` (EVI, GLCM), `aoa_settings.json` |
