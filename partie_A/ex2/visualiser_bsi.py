import rasterio
import matplotlib.pyplot as plt

# Ouvrir le fichier qu'on vient de créer
with rasterio.open('../data/raster/zoneA_BSI.tif') as src:
    bsi = src.read(1)  # Lire la première (et seule) bande

# Afficher avec un bon contraste (vmin et vmax basés sur nos résultats)
plt.figure(figsize=(6, 6))
plt.imshow(bsi, cmap='gray', vmin=0.14, vmax=0.26)
plt.colorbar(label='Valeur BSI')
plt.title("Carte du BSI - Zone A")
plt.show()