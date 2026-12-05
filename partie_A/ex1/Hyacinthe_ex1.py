import pandas as pd

# 1. Charger le fichier CSV
df = pd.read_csv('../data/soil_points_raw.csv')

# 2. Afficher la taille du tableau (nombre de lignes, nombre de colonnes)
print("--- TAILLE DU FICHIER ---")
print(f"Nombre de lignes : {df.shape[0]}")
print(f"Nombre de colonnes : {df.shape[1]}")

# 3. Afficher les types de données de chaque colonne
print("\n--- TYPES DE COLONNES ---")
print(df.dtypes)

# 4. Compter les valeurs manquantes (NaN) par colonne
print("\n--- VALEURS MANQUANTES ---")
print(df.isnull().sum())

# 5. Inspecter les colonnes suspectes pour trouver les anomalies
print("\n--- ANOMALIES DANS 'date_prelevement' ---")
print(df['date_prelevement'].unique())

print("\n--- ANOMALIES DANS 'soc_unit' ---")
print(df['soc_unit'].unique())

print("\n--- ANOMALIES DANS 'source' ---")
print(df['source'].unique())

# 1.2 - Détection et suppression des doublons
print("\n=== EXERCICE 1.2 : DOUBLONS ===")

# Compter les doublons avant suppression
nb_doublons = df.duplicated().sum()
print(f"Nombre de doublons détectés : {nb_doublons}")

# Supprimer les doublons
df = df.drop_duplicates()

# Vérifier après suppression
print(f"Nombre de lignes après suppression : {len(df)}")
print(f"Nombre de lignes supprimées : {nb_doublons}")

# 1.3 - Harmonisation du carbone organique en g/kg
print("\n=== EXERCICE 1.3 : HARMONISATION CARBONE ===")

# 1. Créer un masque booléen pour identifier les lignes où l'unité est '%'
mask_pourcent = df['soc_unit'] == '%'

# 2. Compter combien de lignes doivent être converties
nb_convertis = mask_pourcent.sum()
print(f"Nombre de lignes converties (de % vers g/kg) : {nb_convertis}")

# 3. Appliquer la conversion uniquement sur ces lignes (1% = 10 g/kg)
# On utilise .loc pour éviter les warnings de pandas (SettingWithCopyWarning)
df.loc[mask_pourcent, 'soc_gkg'] = df.loc[mask_pourcent, 'soc_gkg'] * 10

# 4. (Bonne pratique) Uniformiser la colonne 'soc_unit' pour qu'elle ne contienne plus que 'g/kg'
df.loc[mask_pourcent, 'soc_unit'] = 'g/kg'

# 5. Vérification rapide
print("Valeurs uniques de soc_unit après harmonisation :", df['soc_unit'].unique())

# 1.4 - Détection et correction des coordonnées
print("\n=== EXERCICE 1.4 : COORDONNÉES ===")

# Copies de travail (on ne touche pas aux colonnes d'origine tant qu'on n'a pas validé)
lon_c = df['lon'].copy()
lat_c = df['lat'].copy()

# ÉTAPE A — Détection d'inversion lat/lon.
# Au BF : une vraie latitude est ~[10;15] et une vraie longitude ~[-2;0].
# Si la 'latitude' ressemble à une longitude ET la 'longitude' à une latitude → on échange.
swap = lat_c.between(-2, 0) & lon_c.between(10, 15)
lon_c[swap], lat_c[swap] = lat_c[swap].values, lon_c[swap].values
print(f"Inversions lat/lon corrigées : {swap.sum()}")

# ÉTAPE B — Correction des signes.
# BF = hémisphère Nord (lat > 0) et à l'Ouest de Greenwich (lon < 0).
sign_lat = lat_c < 0
lat_c[sign_lat] *= -1
sign_lon = lon_c > 0
lon_c[sign_lon] *= -1
print(f"Signes latitude corrigés : {sign_lat.sum()}")
print(f"Signes longitude corrigés : {sign_lon.sum()}")

# ÉTAPE C — Validation finale : on garde uniquement ce qui tombe dans la zone d'étude.
valid = lat_c.between(10, 15) & lon_c.between(-2, 0)
nb_ecartes = (~valid).sum()

# On écrit les colonnes corrigées et on écarte les invalides
df['lon'] = lon_c
df['lat'] = lat_c
df = df[valid].copy()

print(f"Lignes écartées (coordonnées impossibles) : {nb_ecartes}")
print(f"Nombre de lignes restantes : {len(df)}")

# 1.5 - Valeurs aberrantes (règles physiques justifiées)
print("\n=== EXERCICE 1.5 : VALEURS ABERRANTES ===")

# Bornes plausibles pour des sols (justification en réponse écrite) :
#   pH : sols naturels ~ [3 ; 11]
#   carbone (g/kg) : [0 ; 100]  (100 g/kg = 10 %, limite haute réaliste)
#   CE (dS/m) : [0 ; 10]         (au-delà = sol très salin, invraisemblable ici)
regles = {
    'ph_h2o': (3, 11),
    'soc_gkg': (0, 100),
    'ec_dsm': (0, 10),
}

for col, (lo, hi) in regles.items():
    aberrant = (df[col] < lo) | (df[col] > hi)
    nb = aberrant.sum()
    df.loc[aberrant, col] = pd.NA   # on remplace par une valeur manquante
    print(f"{col} : {nb} valeur(s) aberrante(s) mise(s) à NaN")

    # 1.6 - Harmonisation des dates, filtrage et statistiques finales
print("\n=== EXERCICE 1.6 : DATES, FILTRAGE ET STATISTIQUES ===")

# 1. Fonction pour parser les 3 formats de dates différents
def parse_date(date_str):
    date_str = str(date_str).strip()
    # Format YYYY-MM-DD (ex: '2025-04-30')
    if len(date_str) == 10 and date_str[4] == '-':
        return pd.to_datetime(date_str, format='%Y-%m-%d')
    # Format DD-MM-YY (ex: '12-04-25')
    elif len(date_str) == 8 and date_str[2] == '-':
        return pd.to_datetime(date_str, format='%d-%m-%y')
    # Format DD/MM/YYYY (ex: '26/04/2025')
    elif len(date_str) == 10 and date_str[2] == '/':
        return pd.to_datetime(date_str, format='%d/%m/%Y')
    return pd.NaT

# Appliquer la fonction
df['date_prelevement'] = df['date_prelevement'].apply(parse_date)
print(f"Dates converties. Valeurs invalides (NaT) : {df['date_prelevement'].isna().sum()}")

# 2. Ne garder que les mesures réelles
nb_avant_filtrage = len(df)
df = df[df['source'] == 'measured'].copy()
nb_modeled_exclus = nb_avant_filtrage - len(df)
print(f"Lignes 'modeled' exclues : {nb_modeled_exclus}")
print(f"Nombre de lignes finales : {len(df)}")

# 3. Statistiques par zone
print("\n--- MOYENNES PAR ZONE ---")
stats_zone = df.groupby('zone')[['soc_gkg', 'ec_dsm']].mean()
print(stats_zone)

# 4. Réponse à la question conceptuelle
print("\n--- POURQUOI EXCLURE 'modeled' DU JEU DE VALIDATION ? ---")
print("Les données 'modeled' sont des estimations produites par un modèle.")
"Si on les utilise pour valider un nouveau modèle, on évalue la capacité du modèle"
"à reproduire les prédictions d'un autre modèle, et non la réalité du terrain."
"Cela crée une fuite de données (data leakage) et donne une fausse impression"
"de performance (surapprentissage aux biais du modèle source)."