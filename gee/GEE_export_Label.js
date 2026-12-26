// Target layer for Jazan: NASA/ORNL aboveground living biomass carbon density, 2010 (Spawn and Gibbs 2020)
// Output: Jazan_Carbon_Label.tif (Mg C/ha), to be copied to the project folder in Google Drive.
// The product has a native resolution of about 300 m (1/360 degree); the file is written on a 30 m grid,
// as the label file used in the notebooks, and the notebooks aggregate the samples back to the native grid.

var jazan = ee.Geometry.Rectangle([41.5, 16.3, 43.5, 17.8]);
var agb = ee.ImageCollection('NASA/ORNL/biomass_carbon_density/v1').first().select('agb').toFloat();

Map.centerObject(jazan, 8);
Map.addLayer(agb.clip(jazan), {min: 0, max: 20, palette: ['ffffcc', '78c679', '006837']}, 'AGB carbon density 2010');

Export.image.toDrive({
  image: agb.clip(jazan).unmask(-9999),
  description: 'Jazan_Carbon_Label',
  fileNamePrefix: 'Jazan_Carbon_Label',
  region: jazan,
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e10,
  fileFormat: 'GeoTIFF',
  formatOptions: {noData: -9999}
});
