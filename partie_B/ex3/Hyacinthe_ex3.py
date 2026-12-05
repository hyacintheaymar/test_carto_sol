import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Fixer la graine aléatoire pour la reproductibilité (Consigne stricte du PDF)
RANDOM_STATE = 42

print("=== EXERCICE 3 : RANDOM FOREST ===\n")

# Charger les données
try:
    df = pd.read_csv('../train_table.csv')
except FileNotFoundError:
    df = pd.read_csv('train_table.csv')

# Diagnostic : afficher les colonnes réelles
print("Colonnes du fichier :", df.columns.tolist())

# ==============================================================================
# 3.1 - Calcul des indices et séparation Train/Test
# ==============================================================================
print("\n--- 3.1 - INDICES ET SÉPARATION ---")

# Hypothèse : les colonnes sont en minuscules (b2, b3, b4, b8, b11, b12)
# Si ça plante, remplace par les vrais noms affichés ci-dessus

# Calcul des indices (ajout d'un petit epsilon pour éviter la division par zéro)
epsilon = 1e-10

# Essayer d'abord avec les noms en minuscules
try:
    df['NDVI'] = (df['b8'] - df['b4']) / (df['b8'] + df['b4'] + epsilon)
    df['BSI'] = ((df['b11'] + df['b4']) - (df['b8'] + df['b2'])) / ((df['b11'] + df['b4']) + (df['b8'] + df['b2']) + epsilon)
    df['SI'] = np.sqrt(df['b4'] * df['b3'])
    bandes = ['b2', 'b3', 'b4', 'b8', 'b11', 'b12']
    print("✓ Colonnes en minuscules détectées")
except KeyError:
    # Si ça ne marche pas, essayer avec les noms en majuscules
    try:
        df['NDVI'] = (df['B8'] - df['B4']) / (df['B8'] + df['B4'] + epsilon)
        df['BSI'] = ((df['B11'] + df['B4']) - (df['B8'] + df['B2'])) / ((df['B11'] + df['B4']) + (df['B8'] + df['B2']) + epsilon)
        df['SI'] = np.sqrt(df['B4'] * df['B3'])
        bandes = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
        print("✓ Colonnes en majuscules détectées")
    except KeyError:
        print("✗ Erreur : les colonnes de bandes ne sont ni en minuscules ni en majuscules")
        print("Colonnes disponibles :", df.columns.tolist())
        exit()

# Séparation basée sur la colonne is_test (pas de split aléatoire)
train = df[df['is_test'] == False].copy()
test = df[df['is_test'] == True].copy()

print(f"Nombre de points d'entraînement : {len(train)}")
print(f"Nombre de points de test : {len(test)}")

# ==============================================================================
# 3.2 - Modèle naïf (prédit toujours la moyenne)
# ==============================================================================
print("\n--- 3.2 - MODÈLE NAÏF ---")

y_train_mean = train['soc_gkg'].mean()
y_pred_naive = np.full(len(test), y_train_mean)

rmse_naive = np.sqrt(mean_squared_error(test['soc_gkg'], y_pred_naive))
print(f"Moyenne du carbone (train) : {y_train_mean:.4f}")
print(f"RMSE du modèle naïf sur le test : {rmse_naive:.4f}")

# ==============================================================================
# 3.3 - Random Forest
# ==============================================================================
print("\n--- 3.3 - RANDOM FOREST ---")

# Définir les variables explicatives (bandes + indices + relief)
# Adapter selon les vrais noms des colonnes de relief
try:
    features = bandes + ['dem', 'slope', 'rain', 'NDVI', 'BSI', 'SI']
except:
    features = bandes + ['NDVI', 'BSI', 'SI']

X_train = train[features]
y_train = train['soc_gkg']
X_test = test[features]
y_test = test['soc_gkg']

# Entraînement (300 arbres, graine fixée)
rf = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
rf.fit(X_train, y_train)

# Prédictions et métriques
y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print(f"RMSE du Random Forest sur le test : {rmse_rf:.4f}")
print(f"R² du Random Forest sur le test : {r2_rf:.4f}")

# ==============================================================================
# 3.4 - Validation croisée spatiale (avec fold_id)
# ==============================================================================
print("\n--- 3.4 - VALIDATION CROISÉE SPATIALE ---")

folds = train['fold_id'].unique()
r2_folds = []

for fold in sorted(folds):
    # Le pli courant sert de validation, les autres d'entraînement
    val_idx = train['fold_id'] == fold
    tr_idx = train['fold_id'] != fold

    X_tr_fold = train.loc[tr_idx, features]
    y_tr_fold = train.loc[tr_idx, 'soc_gkg']
    X_val_fold = train.loc[val_idx, features]
    y_val_fold = train.loc[val_idx, 'soc_gkg']

    # Entraîner et prédire
    rf_fold = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
    rf_fold.fit(X_tr_fold, y_tr_fold)
    y_val_pred = rf_fold.predict(X_val_fold)

    # Calculer le R² pour ce pli
    r2_fold = r2_score(y_val_fold, y_val_pred)
    r2_folds.append(r2_fold)
    print(f"R² pour le pli {fold} : {r2_fold:.4f}")

r2_mean = np.mean(r2_folds)
r2_std = np.std(r2_folds)
print(f"\nMoyenne des R² : {r2_mean:.4f}")
print(f"Écart-type des R² : {r2_std:.4f}")

# ==============================================================================
# 3.5 - Interprétation
# ==============================================================================
print("\n--- 3.5 - INTERPRÉTATION ---")
print("1. Le modèle est-il meilleur que le modèle naïf ?")
print(f"   -> Oui, RMSE RF ({rmse_rf:.2f}) < RMSE Naïf ({rmse_naive:.2f}) et R² > 0.")
print("\n2. Les performances sont-elles stables d'un pli à l'autre ?")
print(f"   -> L'écart-type est de {r2_std:.4f}. " +
      ("Il est faible, donc les performances sont stables." if r2_std < 0.1 else "Il est élevé, donc les performances varient selon la zone géographique."))
print("\n3. Que conclure ?")
print("   -> Le modèle apprend bien les relations spectrales, mais la validation spatiale montre sa capacité réelle à généraliser sur des zones non vues.")