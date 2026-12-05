APPLICATION STREAMLIT - CARTOGRAPHIE DU CARBONE ORGANIQUE DES SOLS
==================================================================

Présentation
------------
Cette application interactive explore les mesures de sol du Burkina Faso
(zones A et B) et illustre les résultats de modèles de prédiction du carbone
organique (SOC).

Fonctionnalités
---------------
- Affiche des statistiques descriptives des colonnes numériques (hors
  longitude et latitude).
- Présente le nombre de points dans chaque zone et le nombre total de points.
- Trace le carbone organique (soc_gkg) en fonction d'une variable
  physico-chimique choisie dans la barre latérale. Les variables proposées
  sont celles qui existent dans le CSV parmi ph_h2o, ec_dsm, n_gkg et p_mgkg.
- Compare les performances affichées du modèle naïf, de Random Forest et du
  CNN, puis rappelle l'importance de la validation spatiale.

Prérequis
---------
- Python 3.10 ou plus récent.
- Les bibliothèques Python : streamlit, pandas et matplotlib.
- Le fichier de données :
  partie_A/data/soil_points_clean.csv

PyTorch n'est pas nécessaire pour lancer cette application : les résultats
du CNN sont présentés sous forme de valeurs fixes et aucun modèle n'est chargé
ou exécuté par app.py.

Installation et lancement (Windows PowerShell)
-----------------------------------------------
Depuis la racine du projet, créez un environnement virtuel et installez les
dépendances :

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install streamlit pandas matplotlib

Lancez ensuite l'application depuis son dossier, afin que le chemin relatif du
fichier CSV soit résolu correctement :

    Set-Location .\partie_C\ex7
    python -m streamlit run app.py

Streamlit affiche alors l'adresse locale de l'application dans le terminal
(généralement http://localhost:8501). Ouvrez cette adresse dans un navigateur.

Dépannage
---------
Si l'application indique que le fichier de données est introuvable, vérifiez
que soil_points_clean.csv se trouve dans partie_A/data et que Streamlit a été
lancé depuis partie_C/ex7.