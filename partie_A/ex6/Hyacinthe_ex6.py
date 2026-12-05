import ee

# Initialisation de GEE (version moderne)
ee.Initialize()

# 1. Définir la zone d'étude (rectangle [lon_min, lat_min, lon_max, lat_max])
zone = ee.Geometry.Rectangle([-0.60, 11.42, -0.50, 11.52])

# 2. Charger la collection Sentinel-2 Surface Reflectance (corrigée atmosphériquement)
s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(zone)  # Correction #2 : 'zone' au lieu de 'zones'
      .filterDate('2024-11-01', '2025-05-01'))  # Correction #3 : saison sèche

# 3. Fonction pour masquer les nuages (bonne pratique)
def maskClouds(img):
    qa = img.select('QA60')
    cloud_mask = qa.bitwiseAnd(1 << 10).eq(0)  # Masque les nuages opaques
    cirrus_mask = qa.bitwiseAnd(1 << 11).eq(0)  # Masque les cirrus
    return img.updateMask(cloud_mask).updateMask(cirrus_mask)

s2_clean = s2.map(maskClouds)

# 4. Composite médian (plus robuste aux valeurs extrêmes)
composite = s2_clean.median()  # Correction #4 : median() au lieu de mean()

# 5. Appliquer le facteur d'échelle (Correction #6)
# Les bandes SR sont stockées ×10000, il faut diviser pour obtenir la réflectance réelle
scale_factor = 10000
composite_scaled = composite.divide(scale_factor)

# 6. Calculer le NDVI (Correction #5 : ordre des bandes inversé)
# NDVI = (B8 - B4) / (B8 + B4)
ndvi = composite_scaled.normalizedDifference(['B8', 'B4']).rename('NDVI')

# 7. Calculer le BSI (Bare Soil Index)
# BSI = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))
bsi = composite_scaled.expression(
    '((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))',
    {
        'B11': composite_scaled.select('B11'),
        'B4': composite_scaled.select('B4'),
        'B8': composite_scaled.select('B8'),
        'B2': composite_scaled.select('B2')
    }
).rename('BSI')

# 8. Combiner les bandes utiles + indices
result = composite_scaled.select(['B2', 'B3', 'B4', 'B8', 'B11']).addBands(ndvi).addBands(bsi)

# 9. Exporter vers Google Drive (Corrections #7, #8, #9)
task = ee.batch.Export.image.toDrive(
    image=result,
    description='composite_saison_seche',
    scale=10,  # Correction #7 : 10 mètres au lieu de 1000
    region=zone,  # Correction #9 : spécifier la zone d'export
    maxPixels=1e13,  # Correction #8 : valeur réaliste pour une image satellite
    fileFormat='GeoTIFF'
)
task.start()
print('Export lancé avec succès !')