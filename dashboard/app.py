import os
import glob
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title='Mangrove Blue Carbon Estimation', layout='wide', initial_sidebar_state='collapsed')

DEFAULT_DIR = os.environ.get('M4_RESULTS_DIR', '/content/drive/MyDrive/Mangrove_Project')
results_dir = st.sidebar.text_input('Results folder', DEFAULT_DIR)
m5_dir = st.sidebar.text_input('M5 results folder', os.environ.get('M5_RESULTS_DIR', os.path.join(results_dir, 'M5_results')))

def path(name):
    return os.path.join(results_dir, name)

def exists(name):
    return os.path.exists(path(name))

@st.cache_data
def load_csv(file_path, mtime):
    return pd.read_csv(file_path)

@st.cache_data
def load_json(file_path, mtime):
    with open(file_path) as f:
        return json.load(f)

LABELS = [('SVR untuned (v7)', 'SVR (fixed settings)'), ('Random Forest untuned (v7)', 'Random Forest (fixed settings)'),
          ('XGBoost untuned (v7)', 'XGBoost (fixed settings)'), ('untuned (v7)', '(fixed settings)'),
          ('(v7 settings)', '(fixed settings)'), ('v7 settings', 'fixed settings'), ('(v7)', '(fixed settings)'),
          ('(v7 replication)', '(initial-run replication)'), ('v7 protocol', 'initial protocol'),
          ('E1 folds', 'standard folds')]


def clean_label(v):
    if not isinstance(v, str):
        return v
    for a, b in LABELS:
        v = v.replace(a, b)
    return v


def clean_frame(data):
    data = data.copy()
    data.columns = [clean_label(c) for c in data.columns]
    for c in data.columns:
        if data[c].dtype == object or pd.api.types.is_string_dtype(data[c]):
            data[c] = data[c].map(clean_label)
    return data


def interval_chart(data, title):
    if data is None or 'R2 pooled' not in data.columns or 'R2 95% CI' not in data.columns:
        return
    d = data.sort_values('R2 pooled')
    lo_hi = np.array([[float(v) for v in str(s).strip('[]').split(',')] for s in d['R2 95% CI']])
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(d) + 1.2))
    y = np.arange(len(d))
    ax.errorbar(d['R2 pooled'], y, xerr=[d['R2 pooled'] - lo_hi[:, 0], lo_hi[:, 1] - d['R2 pooled']],
                fmt='o', color='#4c72b0', ecolor='#9a9a9a', capsize=3, markersize=5)
    ax.set_yticks(y)
    ax.set_yticklabels(d['Model'], fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Pooled R2 under spatial 5-fold CV (whiskers: 95% block-bootstrap CI)')
    ax.set_title(title)
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)


def table(name, caption=None, folder=None, show_table=True):
    if folder is not None:
        name = os.path.join(folder, name)
    if not exists(name):
        st.info(f'{name} is not in the results folder yet.')
        return None
    data = clean_frame(load_csv(path(name), os.path.getmtime(path(name))))
    if show_table:
        if caption:
            st.caption(caption)
        st.dataframe(data, hide_index=True)
    return data

def image(name, caption=None, folder=None):
    if folder is not None:
        name = os.path.join(folder, name)
    if not exists(name):
        st.info(f'{name} is not in the results folder yet.')
        return
    st.image(path(name), caption=caption)

def read_json(name):
    if not exists(name):
        return None
    return load_json(path(name), os.path.getmtime(path(name)))

st.title('Mangrove Blue Carbon Estimation')

if not os.path.isdir(results_dir):
    st.error(f'Folder not found: {results_dir}')
    st.stop()

found = sorted(os.path.basename(p) for p in glob.glob(path('M4_*')))
st.sidebar.write(f'{len(found)} result files found')
summary = read_json('M4_Run_Summary.json') or {}
label_meta = read_json('M4_Label_Metadata.json') or {}
unit = summary.get('carbon_unit', '')

tabs = st.tabs(['Experiments', 'Overview', 'Model comparison', 'Additional checks', 'Explainability',
                'Image enhancement', 'Carbon map', 'Reproducibility'])

with tabs[0]:
    st.header('Experimental Results')
    if not os.path.isdir(m5_dir):
        st.info(f'Results folder not found: {m5_dir}')
    else:
        st.caption('Spatial 5-fold cross-validation on all cells; 95% confidence intervals from a spatial block bootstrap.')
        st.subheader('Unified evaluation of all models')
        un = table('M5_Unified_CV_Table.csv', folder=m5_dir, show_table=False)
        interval_chart(un, 'All models: same folds, same protocol, 3 seeds per neural model')
        if un is not None:
            st.dataframe(un, hide_index=True)
        table('M5_Unified_Paired.csv', 'Paired block-bootstrap differences', folder=m5_dir)
        st.subheader('E1. Modality and feature-group ablation')
        e1 = table('M5_E1_Ablation.csv', folder=m5_dir, show_table=False)
        interval_chart(e1, 'E1: modality and feature-group ablation')
        if e1 is not None:
            st.caption('Spatial 5-fold CV, all cells')
            st.dataframe(e1, hide_index=True)
        table('M5_E1_Paired.csv', 'Paired block-bootstrap differences', folder=m5_dir)
        st.subheader('E2. Zero-inflated and robust-loss modelling')
        image('M5_E2_Observed_vs_Predicted.png', folder=m5_dir)
        table('M5_E2_ZeroInflation.csv', 'All, non-zero and zero cells', folder=m5_dir)
        table('M5_E2_Hurdle_Classifier.csv', folder=m5_dir)
        st.subheader('E3. Enhancement protocol audit')
        image('M5_E3_Enhancement_Audit.png', folder=m5_dir)
        table('M5_E3_Enhancement_Audit.csv', folder=m5_dir)
        table('M5_E3_Restoration_Baselines.csv', 'Restoration of degraded patches', folder=m5_dir)
        table('M5_E3_Patch_Statistics.csv', 'What each variant does to the patches', folder=m5_dir)
        image('M5_E3_Patch_Examples.png', folder=m5_dir)
        st.subheader('E4. Nested spatial-CV tuning and frozen-embedding baselines')
        table('M5_E4_Tuned_Baselines.csv', folder=m5_dir)
        table('M5_E4_Paired.csv', folder=m5_dir)
        st.subheader('E5. Diagnostics')
        image('M5_E5_Jazan_Map.png', 'Observed, predicted and residual carbon density for the reference cells', folder=m5_dir)
        left, right = st.columns(2)
        with left:
            image('M5_E5_Observed_vs_Predicted.png', folder=m5_dir)
        with right:
            image('M5_E5_Modality_Importance.png', folder=m5_dir)
        table('M5_E5_Modality_Shapley.csv', 'Modality-level importance', folder=m5_dir)
        image('M5_E5_IG_Overlays.png', 'Integrated Gradients overlays', folder=m5_dir)
        table('M5_E5_IG_Summary.csv', folder=m5_dir)
        image('M5_E5_NDVI_Stratified.png', folder=m5_dir)
        table('M5_E5_NDVI_Stratified.csv', folder=m5_dir)
        map_tif = os.path.join(m5_dir, 'M5_E5_Jazan_Cell_Map.tif')
        if os.path.exists(map_tif):
            with open(map_tif, 'rb') as f:
                st.download_button('Download the sample-cell map (GeoTIFF)', f, file_name='M5_E5_Jazan_Cell_Map.tif')
        st.subheader('Training curves and seed variance')
        image('M5_D_Training_Curves.png', folder=m5_dir)
        table('M5_D_Seed_Variance.csv', folder=m5_dir)
        st.subheader('Spatial autocorrelation and stricter spatial cross-validation')
        table('M5_O_Morans_I.csv', folder=m5_dir)
        image('figures/Fig04_Accuracy_by_CV_scheme.png', folder=m5_dir)
        table('M5_Strict_Spatial_CV.csv', 'Standard folds, 1 km and 2 km buffers, latitudinal bands; nested-tuned SVR included', folder=m5_dir)
        table('M5_Strict_Paired.csv', 'Paired differences within each scheme', folder=m5_dir)
        st.subheader('Wall-to-wall carbon map of the Jazan mangroves')
        image('figures/Fig05_Carbon_classes_Jazan.png', folder=m5_dir)
        image('figures/Fig06_Carbon_classes_zoom.png', folder=m5_dir)
        image('figures/Fig07_Uncertainty_AOA.png', folder=m5_dir)
        table('M5_Map_Summary.csv', folder=m5_dir)
        table('M5_Map_Agreement.csv', 'Agreement with the NASA/ORNL reference in cells not used for training', folder=m5_dir)
        table('figures/Table_Area_per_Carbon_Class.csv', 'Mangrove area per carbon class', folder=m5_dir)
        map5 = os.path.join(m5_dir, 'M5_Map_Jazan_Carbon.tif')
        if os.path.exists(map5):
            with open(map5, 'rb') as f:
                st.download_button('Download the carbon map (GeoTIFF)', f, file_name='M5_Map_Jazan_Carbon.tif')

with tabs[1]:
    if summary:
        cols = st.columns(5)
        cols[0].metric('Samples', summary.get('N_samples'))
        cols[1].metric('Train / val / test', f"{summary.get('N_train')} / {summary.get('N_val')} / {summary.get('N_test')}")
        cols[2].metric('Features', summary.get('n_features'))
        cols[3].metric('Block size (deg)', summary.get('block_deg'))
        cols[4].metric('Unit', unit)
    else:
        st.info('M4_Run_Summary.json is not in the results folder yet.')
    st.subheader('Target variable')
    table('M4_Target_Statistics.csv')
    if label_meta:
        st.subheader('Label raster')
        left, right = st.columns(2)
        left.write({
            'Declared product': label_meta.get('declared_product'),
            'Quantity': label_meta.get('declared_quantity'),
            'Year': label_meta.get('declared_year'),
            'Unit': label_meta.get('declared_unit'),
            'Consistent with the raster metadata': label_meta.get('consistent_with_declared_product'),
            'Source confirmed by the data owner': label_meta.get('source_confirmed_by_data_owner'),
        })
        right.write({
            'CRS': label_meta.get('crs'),
            'Pixel size (m)': label_meta.get('pixel_size_m'),
            'Estimated native resolution (m)': label_meta.get('estimated_native_resolution_m'),
            'Band descriptions': label_meta.get('band_descriptions'),
            'Bounds': label_meta.get('bounds'),
        })
    st.subheader('Target distribution across the spatial subsets')
    image('M4_Target_Distribution.png')
    table('M4_Target_Distribution.csv')

with tabs[2]:
    st.subheader('Spatial 5-fold cross-validation')
    cv = table('M4_Spatial_CV_Comparison.csv', f'Pooled out-of-fold predictions. Unit: {unit}')
    if cv is not None and 'R2 pooled' in cv.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 0.45 * len(cv) + 1.5))
        order = cv.sort_values('RMSE', ascending=False)
        axes[0].barh(order['Model'], order['RMSE'], color='#4c78a8')
        axes[0].set_xlabel(f'RMSE ({unit})')
        axes[1].barh(order['Model'], order['R2 pooled'], color='#59a14f')
        axes[1].axvline(0, color='black', linewidth=0.8)
        axes[1].set_xlabel('R2 (pooled)')
        axes[1].set_yticklabels([])
        plt.tight_layout()
        st.pyplot(fig)
    st.subheader('95% confidence intervals (spatial block bootstrap)')
    table('M4_Bootstrap_CI.csv')
    st.subheader('Paired differences between models')
    table('M4_Bootstrap_Differences.csv')
    st.subheader('Independent test blocks')
    table('M4_Final_Comparison.csv', f'Unit: {unit}')
    with st.expander('Per-fold metrics'):
        table('M4_Spatial_CV_Folds.csv')
    st.subheader('Training curves')
    image('M4_Training_Curves.png')

with tabs[3]:
    st.subheader('Target-leakage check for SOC and CanopyHeight')
    table('M4_Feature_Provenance.csv')
    table('M4_Leakage_Association.csv')
    table('M4_Leakage_Check.csv', 'Same spatial folds in every configuration')
    table('M4_Leakage_Delta.csv')
    st.subheader('Attention fusion ablation')
    table('M4_Attention_Ablation_Test.csv')
    table('M4_Attention_Weights.csv', 'Learned branch weights on the test samples')
    st.subheader('Raw versus enhanced image patches')
    table('M4_RQ2_Raw_vs_Enhanced.csv')
    st.subheader('Feature-group ablation')
    table('M4_Ablation.csv')
    st.subheader('Errors by vegetation density')
    table('M4_Density_Stratified.csv')

with tabs[4]:
    st.subheader('Hybrid CNN + ViT model: tabular features with the image held fixed')
    image('M4_SHAP_Hybrid.png')
    image('M4_SHAP_Hybrid_Local.png', 'Contributions for the lowest, median and highest prediction')
    st.subheader('Hybrid CNN + ViT model: image branch (Integrated Gradients)')
    image('M4_IG_Image_Branch.png')
    table('M4_IG_Image_Branch.csv')
    st.subheader('Mean absolute SHAP value per feature')
    table('M4_SHAP_Ranking.csv')
    left, mid, right = st.columns(3)
    with left:
        image('M4_SHAP_XGBoost.png', 'XGBoost')
    with mid:
        image('M4_SHAP_RandomForest.png', 'Random Forest')
    with right:
        image('M4_SHAP_DeepMLP.png', 'Tabular MLP')

with tabs[5]:
    st.subheader('Settings compared on validation patches')
    table('M4_Enhancement_Selection.csv')
    st.subheader('Selected setting on held-out test patches')
    table('M4_Enhancement_Metrics.csv')
    image('M4_Enhancement_Examples.png')

with tabs[6]:
    map_file = path('M4_Carbon_Map.tif')
    if not os.path.exists(map_file):
        st.info('M4_Carbon_Map.tif has not been produced yet. It appears here after section 12 of the notebook has run with the feature rasters.')
    else:
        import rasterio
        stats = read_json('M4_Carbon_Map_Stats.json') or {}
        if stats:
            cols = st.columns(4)
            cols[0].metric('Mapped area (ha)', f"{stats.get('mapped_area_ha', 0):,.1f}")
            cols[1].metric(f'Mean ({unit})', stats.get('mean'))
            cols[2].metric(f'Max ({unit})', stats.get('max'))
            cols[3].metric('Predicted pixels', f"{stats.get('predicted_pixels', 0):,}")
        with rasterio.open(map_file) as src:
            scale = max(1, int(np.ceil(max(src.width, src.height) / 1500)))
            band = st.radio('Band', ['Prediction', 'Standard deviation between seed runs'], horizontal=True)
            arr = src.read(1 if band == 'Prediction' else 2,
                           out_shape=(max(1, src.height // scale), max(1, src.width // scale))).astype(float)
            nodata = src.nodata
            bounds = src.bounds
            st.caption(f'{src.width} x {src.height} pixels | CRS {src.crs} | pixel size {src.res} | NoData {nodata}')
        arr[arr == nodata] = np.nan
        if np.isfinite(arr).any():
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.set_facecolor('#e6e6e6')
            im = ax.imshow(arr, cmap='viridis', extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
                           vmin=0, vmax=float(np.nanpercentile(arr, 98)) or 1.0, interpolation='nearest')
            plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label=unit)
            ax.ticklabel_format(useOffset=False)
            st.pyplot(fig)
        with open(map_file, 'rb') as f:
            st.download_button('Download M4_Carbon_Map.tif', f, file_name='M4_Carbon_Map.tif')
        st.subheader('Reference, prediction and difference')
        image('M4_Carbon_Map_Comparison.png')
        table('M4_Map_Agreement.csv')

with tabs[7]:
    st.subheader('Data sources')
    table('M4_Data_Sources.csv')
    env = read_json('M4_Environment.json')
    cfg = read_json('M4_Run_Config.json')
    left, right = st.columns(2)
    with left:
        st.subheader('Software environment')
        st.json(env if env else {})
    with right:
        st.subheader('Run configuration')
        st.json(cfg if cfg else {})
    if exists('GEE_export_M4.js'):
        st.subheader('Earth Engine export script')
        with open(path('GEE_export_M4.js')) as f:
            st.code(f.read(), language='javascript')
    st.subheader('Result files')
    st.write(found)
