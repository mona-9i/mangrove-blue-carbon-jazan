// Wall-to-wall feature grid for the Jazan carbon map
// ---------------------------------------------------
// Same 13 features as GEE_export_M4.js (part 1), computed at 10 m inside the mangrove polygons
// and averaged over every cell of the label grid (NASA/ORNL biomass_carbon_density/v1, 1/360 degree, about 300 m).
// The averaging repeats what the training table does: the 10 m sample points inside a cell are averaged.
// Import the same mangrove polygon asset as for the training table and name it "table".
// Output: Jazan_Mangrove_Features_Grid_Valid.tif (15 bands), to be copied to the project folder in Google Drive.
// The first export (Jazan_Mangrove_Features_Grid.tif, every mangrove pixel per band) is still used for the cells
// that have no pixel with all 13 bands; keep both files in the project folder.

var GRID_DEG = 1 / 360;   // label grid; keep this value for the paper map

var jazan = ee.Geometry.Rectangle([41.5, 16.3, 43.5, 17.8]);
Map.centerObject(jazan, 8);
var mangrove_jazan = table.filterBounds(jazan);

var s2 = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
  .filterBounds(jazan)
  .filterDate('2023-01-01', '2023-12-31')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
  .select(['B2','B3','B4','B5','B7','B8','B8A','B11'])
  .median()
  .divide(10000);

var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(jazan)
  .filterDate('2023-01-01', '2023-12-31')
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .select(['VV','VH'])
  .median();

var VV    = s1.select('VV').rename('VV');
var VH    = s1.select('VH').rename('VH');
var VV_VH = VV.divide(VH).rename('VV_VH');
var NDVI  = s2.normalizedDifference(['B8','B4']).rename('NDVI');
var EVI   = s2.expression(
  '2.5 * ((NIR-RED)/(NIR + 6*RED - 7.5*BLUE + 1))',
  {'NIR': s2.select('B8'), 'RED': s2.select('B4'), 'BLUE': s2.select('B2')}
).rename('EVI');
var NDRE1 = s2.normalizedDifference(['B8A','B5']).rename('NDRE1');
var CIre  = s2.select('B7').divide(s2.select('B5')).subtract(1).rename('CIre');
var NDWI  = s2.normalizedDifference(['B3','B8']).rename('NDWI');
var NDMI  = s2.normalizedDifference(['B8','B11']).rename('NDMI');
var gray  = s2.select('B8').unitScale(0, 0.5).clamp(0, 1).multiply(255).toInt32();
var glcm  = gray.glcmTexture({size: 3});
var GLCM_contrast = glcm.select('B8_contrast').rename('GLCM_contrast');
var GLCM_entropy  = glcm.select('B8_ent').rename('GLCM_entropy');
var CanopyHeight  = ee.Image('users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1').rename('CanopyHeight');
var SOC = ee.Image('OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02').select('b0').rename('SOC');

var featureStack = ee.Image.cat([
  VV, VH, VV_VH, NDVI, EVI, NDRE1, CIre, NDWI, NDMI,
  GLCM_contrast, GLCM_entropy, CanopyHeight, SOC
]).toFloat();

// 10 m mangrove mask (1 inside the polygons, 0 outside)
var mangrove01 = ee.Image(0).byte().paint(mangrove_jazan, 1).rename('mangrove_fraction');
// featureStack.sample() used for the training table drops every 10 m pixel where any of the 13 bands is empty
// (SOC and CanopyHeight are empty over water and parts of the coast). The same rule is applied here, so the
// cell means are taken over the same kind of pixels as the training points.
var allBandsValid = featureStack.mask().reduce(ee.Reducer.min());
var fine = ee.Image.cat([
  featureStack.updateMask(mangrove01).updateMask(allBandsValid),
  mangrove01.toFloat()
]).setDefaultProjection({crs: 'EPSG:4326', scale: 10});

var gridTransform = [GRID_DEG, 0, -180, 0, -GRID_DEG, 90];

// Mean of the 10 m mangrove pixels in each cell (features) and fraction of the cell covered by mangrove
var cellMean = fine.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 4096})
  .reproject({crs: 'EPSG:4326', crsTransform: gridTransform});
// Number of 10 m mangrove pixels with all 13 features in each cell
var cellCount = fine.select('NDVI').reduceResolution({reducer: ee.Reducer.count(), maxPixels: 4096})
  .reproject({crs: 'EPSG:4326', crsTransform: gridTransform})
  .rename('n_pixels_10m').toFloat();

var gridImage = cellMean.addBands(cellCount)
  .updateMask(cellMean.select('mangrove_fraction').gt(0));

// Map.addLayer(gridImage.select('NDVI'), {min: 0, max: 0.6, palette: ['white', 'green']}, 'NDVI on the label grid');
print('Bands:', gridImage.bandNames());

Export.image.toDrive({
  image: gridImage.unmask(-9999),
  description: 'Jazan_Mangrove_Features_Grid_Valid',
  fileNamePrefix: 'Jazan_Mangrove_Features_Grid_Valid',
  region: jazan,
  crs: 'EPSG:4326',
  crsTransform: gridTransform,
  maxPixels: 1e10,
  shardSize: 16,          // small computation tiles: each tile averages about 250,000 10 m pixels per band
  fileFormat: 'GeoTIFF',
  formatOptions: {noData: -9999}
});
