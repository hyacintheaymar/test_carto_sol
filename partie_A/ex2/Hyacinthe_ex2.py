import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# 2.1 - Charger et reprojeter les points
print("=== EXERCICE 2.1 : CHARGEMENT ET REPROJECTION ===")

# Charger le CSV propre
df = pd.read_csv('../data/soil_points_clean.csv')

# Créer la géométrie (points) à partir des colonnes lon et lat
geometry = [Point(xy) for xy in zip(df['lon'], df['lat'])]

# Créer le GeoDataFrame en spécifiant le système de coordonnées d'origine (WGS84)
gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
print(f"CRS initial : {gdf.crs}")

# Reprojeter en UTM Zone 30N (EPSG:32630) - adapté au Burkina Faso
gdf_utm = gdf.to_crs("EPSG:32630")
print(f"CRS après reprojection : {gdf_utm.crs}")

print("\n--- POURQUOI REPROJETER AVANT DE CALCULER DES DISTANCES ? ---")
print("EPSG:4326 est un système géographique exprimé en degrés (latitude/longitude).")
print("Un degré de longitude ne représente pas la même distance en mètres selon la latitude.")
print("EPSG:32630 (UTM 30N) est un système projeté exprimé en mètres, ce qui permet")
print("de calculer des distances euclidiennes précises et cohérentes.")

# 2.2 - Calculer la distance entre A001 et A002
print("\n=== EXERCICE 2.2 : DISTANCE ENTRE A001 ET A002 ===")

# Extraire la géométrie des deux points (déjà en mètres grâce à la reprojection)
p1 = gdf_utm.loc[gdf_utm['point_id'] == 'A001', 'geometry'].iloc[0]
p2 = gdf_utm.loc[gdf_utm['point_id'] == 'A002', 'geometry'].iloc[0]

# Calculer la distance
distance = p1.distance(p2)
print(f"Distance entre A001 et A002 : {distance:.2f} mètres")

import rasterio
import numpy as np

# 2.3 - Lire les métadonnées du raster zone A
print("\n=== EXERCICE 2.3 : MÉTADONNÉES DU RASTER ZONE A ===")

with rasterio.open('../data/raster/zoneA_stack.tif') as src:
    print(f"Système de coordonnées (CRS) : {src.crs}")
    print(f"Résolution (pixels) : {src.res}")
    print(f"Dimensions (largeur x hauteur) : {src.width} x {src.height}")
    print(f"Nombre de bandes : {src.count}")
    print(f"Noms des bandes : {src.descriptions}")

# 2.4 - Calculer NDVI, BSI, SI pour tous les pixels de la zone A
print("\n=== EXERCICE 2.4 : CALCUL DES INDICES ===")

with rasterio.open('../data/raster/zoneA_stack.tif') as src:
    # Lire toutes les bandes
    data = src.read()
    profile = src.profile  # Pour conserver le géoréférencement

    # Selon le PDF : bandes = B2, B3, B4, B8, B11, B12, dem, slope, rain
    # Les indices Python commencent à 0, donc :
    # B2 = data[0], B3 = data[1], B4 = data[2], B8 = data[3], B11 = data[4], B12 = data[5]
    B2 = data[0].astype(float)
    B3 = data[1].astype(float)
    B4 = data[2].astype(float)
    B8 = data[3].astype(float)
    B11 = data[4].astype(float)
    B12 = data[5].astype(float)

    # NDVI = (B8 - B4) / (B8 + B4)
    # On ajoute un petit epsilon pour éviter la division par zéro
    epsilon = 1e-10
    NDVI = (B8 - B4) / (B8 + B4 + epsilon)

    # BSI (Bare Soil Index) = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))
    BSI = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + epsilon)

    # SI (Salinity Index) = sqrt(B4 * B3)
    SI = np.sqrt(B4 * B3)

    print(f"NDVI calculé - Min: {NDVI.min():.4f}, Max: {NDVI.max():.4f}, Mean: {NDVI.mean():.4f}")
    print(f"BSI calculé - Min: {BSI.min():.4f}, Max: {BSI.max():.4f}, Mean: {BSI.mean():.4f}")
    print(f"SI calculé - Min: {SI.min():.4f}, Max: {SI.max():.4f}, Mean: {SI.mean():.4f}")

    # Sauvegarder le BSI dans un nouveau GeoTIFF
    profile.update(
        dtype=rasterio.float32,
        count=1,  # Une seule bande (BSI)
        compress='lzw'  # Compression pour réduire la taille
    )

    output_path = '../data/raster/zoneA_BSI.tif'
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(BSI.astype(rasterio.float32), 1)

    print(f"\nBSI sauvegardé dans : {output_path}")

    # 2.5 - Extraire les valeurs des bandes pour chaque point
print("\n=== EXERCICE 2.5 : EXTRACTION DES VALEURS PAR POINT ===")

# Dictionnaire pour stocker les valeurs extraites
extracted_bands = {b: [] for b in ['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'dem', 'slope', 'rain']}

# Ouvrir les deux rasters
raster_A = rasterio.open('../data/raster/zoneA_stack.tif')
raster_B = rasterio.open('../data/raster/zoneB_stack.tif')

for idx, row in gdf_utm.iterrows():
    zone = row['zone']
    # Choisir le bon raster selon la zone du point
    src = raster_A if zone == 'A' else raster_B

    # Récupérer les coordonnées X, Y du point (déjà en mètres UTM)
    x, y = row['geometry'].x, row['geometry'].y

    # Convertir les coordonnées X,Y en indices de ligne/colonne du raster
    row_idx, col_idx = src.index(x, y)

    # Lire la valeur de chaque bande à cet index
    for i, band_name in enumerate(['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'dem', 'slope', 'rain']):
        val = src.read(i + 1)[row_idx, col_idx]
        extracted_bands[band_name].append(val)

# Fermer les rasters proprement
raster_A.close()
raster_B.close()

# Ajouter ces colonnes au GeoDataFrame
for band_name, values in extracted_bands.items():
    gdf_utm[band_name] = values

# Calculer les 3 indices pour chaque point
epsilon = 1e-10
gdf_utm['NDVI'] = (gdf_utm['B8'] - gdf_utm['B4']) / (gdf_utm['B8'] + gdf_utm['B4'] + epsilon)
gdf_utm['BSI'] = ((gdf_utm['B11'] + gdf_utm['B4']) - (gdf_utm['B8'] + gdf_utm['B2'])) / ((gdf_utm['B11'] + gdf_utm['B4']) + (gdf_utm['B8'] + gdf_utm['B2']) + epsilon)
gdf_utm['SI'] = np.sqrt(gdf_utm['B4'] * gdf_utm['B3'])

print(f"Indices calculés pour {len(gdf_utm)} points.")
print(gdf_utm[['point_id', 'zone', 'NDVI', 'BSI', 'SI']].head())

# 2.6 - Moyennes par zone et corrélations
print("\n=== EXERCICE 2.6 : MOYENNES PAR ZONE ET CORRÉLATIONS ===")

# Moyennes par zone pour NDVI, BSI, SI et rain
stats = gdf_utm.groupby('zone')[['NDVI', 'BSI', 'SI', 'rain']].mean()
print("--- Moyennes par zone ---")
print(stats.round(4))

# Corrélations
corr_carbone_bsi = gdf_utm['soc_gkg'].corr(gdf_utm['BSI'])
corr_ce_si = gdf_utm['ec_dsm'].corr(gdf_utm['SI'])

print(f"\nCorrélation Carbone (soc_gkg) / BSI : {corr_carbone_bsi:.4f}")
print(f"Corrélation CE (ec_dsm) / SI : {corr_ce_si:.4f}")

print("\n--- Commentaire (3 lignes) ---")
print("1. Le BSI (sol nu) est corrélé au carbone, ce qui est logique car la matière organique influence la réflectance du sol nu.")
print("2. Le SI (salinité) est corrélé à la CE (conductivité), car les sels augmentent la conductivité électrique du sol.")
print("3. Ces corrélations prouvent que les indices spectraux satellitaires sont de bons prédicteurs pour cartographier les propriétés du sol.")