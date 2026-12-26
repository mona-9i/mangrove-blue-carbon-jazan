print('Part 1: sample table with the 13 features (Mangrove_Dataset_M4_v4.csv)');

var jazan = ee.Geometry.Rectangle([41.5, 16.3, 43.5, 17.8]);
Map.centerObject(jazan, 8);

var mangrove_jazan = table.filterBounds(jazan);
var mangroveGeom = mangrove_jazan.geometry();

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

var NDVI = s2.normalizedDifference(['B8','B4']).rename('NDVI');
var EVI  = s2.expression(
  '2.5 * ((NIR-RED)/(NIR + 6*RED - 7.5*BLUE + 1))',
  {'NIR': s2.select('B8'), 'RED': s2.select('B4'), 'BLUE': s2.select('B2')}
).rename('EVI');

var NDRE1 = s2.normalizedDifference(['B8A','B5']).rename('NDRE1');
var CIre  = s2.select('B7').divide(s2.select('B5')).subtract(1).rename('CIre');
var NDWI  = s2.normalizedDifference(['B3','B8']).rename('NDWI');
var NDMI  = s2.normalizedDifference(['B8','B11']).rename('NDMI');

var gray = s2.select('B8').unitScale(0, 0.5).clamp(0, 1).multiply(255).toInt32();
var glcm = gray.glcmTexture({size: 3});
var GLCM_contrast = glcm.select('B8_contrast').rename('GLCM_contrast');
var GLCM_entropy  = glcm.select('B8_ent').rename('GLCM_entropy');

var CanopyHeight = ee.Image('users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1')
  .rename('CanopyHeight');

var SOC = ee.Image('OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02')
  .select('b0').rename('SOC');

var featureStack = ee.Image.cat([
  VV, VH, VV_VH,
  NDVI, EVI,
  NDRE1, CIre,
  NDWI, NDMI,
  GLCM_contrast, GLCM_entropy,
  CanopyHeight, SOC
]);

var samples = featureStack.sample({
  region: mangroveGeom,
  scale: 10,
  numPixels: 15000,
  geometries: true,
  seed: 42,
  tileScale: 8
});

Export.table.toDrive({
  collection: samples,
  description: 'Mangrove_Dataset_M4_v4',
  fileFormat: 'CSV'
});

print('Part 2: the same 13 features as rasters inside the mangrove mask (Mangrove_Features_M4*.tif)');

var mangroveMask = ee.Image().byte().paint(mangrove_jazan, 1);
var rasterStack = featureStack.toFloat().updateMask(mangroveMask);

Export.image.toDrive({
  image: rasterStack,
  description: 'Mangrove_Features_M4',
  fileNamePrefix: 'Mangrove_Features_M4',
  region: mangroveGeom.bounds(),
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e11,
  fileDimensions: 4096,
  skipEmptyTiles: true,
  fileFormat: 'GeoTIFF',
  formatOptions: {noData: -9999}
});

print('Part 3: mangrove-specific reference layer (Jazan_Mangrove_AGB_Simard.tif)');

var simardAGB = ee.ImageCollection('projects/sat-io/open-datasets/global_mangrove_distribution/agb')
  .filterBounds(jazan)
  .mosaic()
  .rename('agb_simard')
  .toFloat();

Map.addLayer(simardAGB, {min: 0, max: 150, palette: ['ffffcc', '78c679', '006837']}, 'Simard mangrove AGB');

Export.image.toDrive({
  image: simardAGB.unmask(-9999),
  description: 'Jazan_Mangrove_AGB_Simard',
  fileNamePrefix: 'Jazan_Mangrove_AGB_Simard',
  region: jazan,
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e10,
  fileFormat: 'GeoTIFF'
});
