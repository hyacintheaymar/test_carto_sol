# Cartographie du carbone organique des sols

## Présentation

Ce projet rassemble des exercices de préparation et d'analyse de données
pédologiques et satellitaires, ainsi que des modèles de prédiction du carbone
organique du sol (SOC) pour les zones A et B du Burkina Faso.

## Architecture du projet

```text
.
├── partie_A/
│   ├── data/
│   │   ├── soil_points_raw.csv
│   │   ├── soil_points_clean.csv
│   │   └── raster/
│   │       ├── zoneA_stack.tif
│   │       ├── zoneB_stack.tif
│   │       └── zoneA_BSI.tif
│   ├── ex1/       # Inspection et nettoyage des points de sol
│   ├── ex2/       # Reprojection, analyse raster et extraction aux points
│   └── ex6/       # Script Google Earth Engine pour Sentinel-2
├── partie_B/
│   ├── train_table.csv  # Variables explicatives et cible pour les modèles
│   ├── patches.npz      # Vignettes raster utilisées par le CNN
│   ├── ex3/             # Régression Random Forest
│   ├── ex4/             # Validation spatiale et interprétation
│   └── ex5/             # Modèle CNN avec PyTorch
├── partie_C/
│   └── ex7/
│       ├── app.py       # Application interactive Streamlit
│       └── README_streamlit.txt
├── patches.npz          # Copie de l'archive de partie_B
└── env_carto/            # Environnement Python local
```

Les fichiers `resultat_ex*.txt` placés dans les dossiers d'exercices résument
les résultats et les interprétations associés.

## Organisation des analyses

- **Partie A — préparation des données :** l'ex1 examine les données brutes et
  les problèmes de qualité; l'ex2 travaille avec les points nettoyés, reprojette
  les coordonnées, analyse les rasters et extrait des variables satellitaires.
  L'ex6 présente un script de traitement Sentinel-2 dans Google Earth Engine.
- **Partie B — modélisation :** l'ex3 entraîne un modèle Random Forest, l'ex4
  compare les validations aléatoire et spatiale, et l'ex5 entraîne un CNN sur
  des vignettes d'images. `train_table.csv` sert aux exercices 3 et 4;
  `patches.npz` fournit les entrées de l'exercice 5.
- **Partie C — présentation :** l'ex7 est une application Streamlit qui explore
  les données de terrain, affiche un graphique interactif et présente une
  comparaison des performances des modèles.

## Données et exécution

Les scripts utilisent des chemins relatifs. Pour que les fichiers soient
trouvés comme prévu, lancez chaque script depuis le dossier de son exercice.
L'application Streamlit doit être lancée depuis `partie_C/ex7`, comme indiqué
dans [README_streamlit.txt](partie_C/ex7/README_streamlit.txt).

L'ex6 nécessite une installation et une authentification Google Earth Engine.
L'ex5 nécessite PyTorch. L'application Streamlit utilise Streamlit, pandas et
Matplotlib.

Les deux fichiers `patches.npz` (à la racine et dans `partie_B`) sont des copies
identiques de la même archive NumPy.

## Aide à la réalisation

J'ai effectivement été aidé par Copilot et Qwen. J'ai relu leurs propositions
de code afin de les comprendre et de les assimiler. Ces outils m'ont servi
d'assistance; j'ai étudié leurs suggestions avant de retenir le code utilisé
dans le projet.
