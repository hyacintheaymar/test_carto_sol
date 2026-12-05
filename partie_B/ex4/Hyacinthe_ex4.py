import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt

RANDOM_STATE = 42

print("=== EXERCICE 4 : VALIDATION SPATIALE ET INTERPRÉTATION ===\n")

# Charger les données
df = pd.read_csv('../train_table.csv')

# Calcul des indices
epsilon = 1e-10
df['NDVI'] = (df['b8'] - df['b4']) / (df['b8'] + df['b4'] + epsilon)
df['BSI'] = ((df['b11'] + df['b4']) - (df['b8'] + df['b2'])) / ((df['b11'] + df['b4']) + (df['b8'] + df['b2']) + epsilon)
df['SI'] = np.sqrt(df['b4'] * df['b3'])

# Variables explicatives (sans lon/lat pour l'instant)
features = ['b2', 'b3', 'b4', 'b8', 'b11', 'b12', 'dem', 'slope', 'rain', 'NDVI', 'BSI', 'SI']

# Séparation train/test
train = df[df['is_test'] == False].copy()
test = df[df['is_test'] == True].copy()

X_train = train[features]
y_train = train['soc_gkg']
X_test = test[features]
y_test = test['soc_gkg']

# ==============================================================================
# 4.1 - Comparaison validation aléatoire vs spatiale
# ==============================================================================
print("--- 4.1 - VALIDATION ALÉATOIRE vs SPATIALE ---")

# Validation croisée aléatoire (5 plis)
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
r2_random = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    X_tr = X_train.iloc[train_idx]
    y_tr = y_train.iloc[train_idx]
    X_val = X_train.iloc[val_idx]
    y_val = y_train.iloc[val_idx]

    rf = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
    rf.fit(X_tr, y_tr)
    y_val_pred = rf.predict(X_val)
    r2 = r2_score(y_val, y_val_pred)
    r2_random.append(r2)
    print(f"  Pli aléatoire {fold} : R² = {r2:.4f}")

r2_random_mean = np.mean(r2_random)
print(f"\nMoyenne R² validation aléatoire : {r2_random_mean:.4f}")

# Validation croisée spatiale (par fold_id)
folds = train['fold_id'].unique()
r2_spatial = []

for fold in sorted(folds):
    val_idx = train['fold_id'] == fold
    tr_idx = train['fold_id'] != fold

    X_tr = train.loc[tr_idx, features]
    y_tr = train.loc[tr_idx, 'soc_gkg']
    X_val = train.loc[val_idx, features]
    y_val = train.loc[val_idx, 'soc_gkg']

    rf = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
    rf.fit(X_tr, y_tr)
    y_val_pred = rf.predict(X_val)
    r2 = r2_score(y_val, y_val_pred)
    r2_spatial.append(r2)

r2_spatial_mean = np.mean(r2_spatial)
print(f"Moyenne R² validation spatiale : {r2_spatial_mean:.4f}")

print(f"\nÉcart entre les deux : {r2_random_mean - r2_spatial_mean:.4f}")
print("La validation aléatoire est plus optimiste car des points voisins (très corrélés)")
print("se retrouvent à la fois dans l'entraînement et le test, créant une fuite de données spatiale.")

# ==============================================================================
# 4.2 - Ajout de lon et lat comme variables
# ==============================================================================
print("\n--- 4.2 - AJOUT DE LON/LAT ---")

features_with_coords = features + ['lon', 'lat']
X_train_coords = train[features_with_coords]
X_test_coords = test[features_with_coords]

# Validation aléatoire avec coordonnées
r2_random_coords = []
for fold, (train_idx, val_idx) in enumerate(KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X_train_coords)):
    X_tr = X_train_coords.iloc[train_idx]
    y_tr = y_train.iloc[train_idx]
    X_val = X_train_coords.iloc[val_idx]
    y_val = y_train.iloc[val_idx]

    rf = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
    rf.fit(X_tr, y_tr)
    r2 = r2_score(y_val, rf.predict(X_val))
    r2_random_coords.append(r2)

print(f"R² validation aléatoire avec lon/lat : {np.mean(r2_random_coords):.4f}")

# Validation spatiale avec coordonnées
r2_spatial_coords = []
for fold in sorted(folds):
    val_idx = train['fold_id'] == fold
    tr_idx = train['fold_id'] != fold

    X_tr = train.loc[tr_idx, features_with_coords]
    y_tr = train.loc[tr_idx, 'soc_gkg']
    X_val = train.loc[val_idx, features_with_coords]
    y_val = train.loc[val_idx, 'soc_gkg']

    rf = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
    rf.fit(X_tr, y_tr)
    r2 = r2_score(y_val, rf.predict(X_val))
    r2_spatial_coords.append(r2)

print(f"R² validation spatiale avec lon/lat : {np.mean(r2_spatial_coords):.4f}")

print("\nConclusion : Ajouter lon/lat gonfle artificiellement les performances en validation")
print("aléatoire (le modèle mémorise la géographie), mais n'aide pas en validation spatiale")
print("(car les coordonnées des plis de validation sont différentes de l'entraînement).")
print("Il ne faut JAMAIS utiliser les coordonnées comme variables en cartographie.")

# ==============================================================================
# 4.3 - Importance par permutation
# ==============================================================================
print("\n--- 4.3 - IMPORTANCE PAR PERMUTATION ---")

# Entraîner sur tout le train
rf_final = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
rf_final.fit(X_train, y_train)

# Calculer l'importance par permutation sur le test
perm_importance = permutation_importance(rf_final, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE)

# Trier par importance décroissante
importance_df = pd.DataFrame({
    'variable': features,
    'importance': perm_importance.importances_mean
}).sort_values('importance', ascending=False)

print("\nTop 3 variables les plus importantes :")
for i, row in importance_df.head(3).iterrows():
    print(f"  {row['variable']}: {row['importance']:.4f}")

print("\nPlausibilité pédologique :")
print("1. Si BSI ou NDVI sont en top : logique, la végétation et le sol nu influencent le carbone.")
print("2. Si dem ou slope sont importants : logique, le relief influence l'érosion et l'accumulation.")
print("3. Si rain est important : logique, la pluie influence la productivité végétale.")

# ==============================================================================
# 4.4 - Explication pour un non-spécialiste
# ==============================================================================
print("\n--- 4.4 - EXPLICATION SIMPLE ---")
print("""
La validation croisée aléatoire mélange tous les points au hasard. En cartographie des sols,
des points proches géographiquement ont des valeurs très similaires (autocorrélation spatiale).
Si on mélange au hasard, des points voisins se retrouvent à la fois dans l'entraînement et le test.
Le modèle "reconnaît" alors ces zones et semble très performant, mais c'est une illusion : il ne
sait pas prédire sur de nouvelles zones inconnues. C'est comme apprendre par cœur les réponses
d'un quiz au lieu de comprendre la leçon.

La validation spatiale, elle, entraîne le modèle sur certaines zones géographiques et le teste
sur d'autres zones complètement différentes. Cela simule la vraie utilisation du modèle : prédire
le carbone dans une région où on n'a pas fait de mesures. C'est la méthode à utiliser dans le
mémoire pour avoir une estimation réaliste des performances.
""")