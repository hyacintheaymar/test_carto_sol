import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Configuration de la page
st.set_page_config(page_title="Cartographie du Carbone Organique", layout="wide")

st.title("🌍 Application de Cartographie du Carbone Organique des Sols")
st.markdown("---")

# Barre latérale (Sidebar)
st.sidebar.header("À propos du projet")
st.sidebar.markdown("""
Cette application présente les résultats du test de niveau en cartographie des sols.
- **Objectif** : Prédire le carbone organique (SOC) à partir de données satellitaires Sentinel-2.
- **Zone d'étude** : Burkina Faso (Zones A et B).
- **Modèles testés** : Random Forest et CNN (PyTorch).
""")

# Chargement des données
try:
    df = pd.read_csv('../../partie_A/data/soil_points_clean.csv')
except FileNotFoundError:
    st.error("❌ Fichier de données introuvable. Assurez-vous que `soil_points_clean.csv` est bien dans `partie_A/data/`.")
    st.stop()

# ==============================================================================
# Section 1 : Exploration des données
# ==============================================================================
st.header("1. Exploration des données de terrain")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Statistiques descriptives")
    # On sélectionne uniquement les colonnes numériques disponibles
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    # On retire lon/lat des stats descriptives affichées
    display_cols = [c for c in numeric_cols if c not in ['lon', 'lat']]
    st.dataframe(df[display_cols].describe())

with col2:
    st.subheader("🗺️ Répartition des points")
    st.write(df['zone'].value_counts())
    st.metric(label="Nombre total de points", value=len(df))

st.markdown("---")

# ==============================================================================
# Section 2 : Visualisation interactive
# ==============================================================================
st.header("2. Analyse des relations physico-chimiques")

# Colonnes candidates pour l'axe X (variables physico-chimiques)
candidates_x = ['ph_h2o', 'ec_dsm', 'n_gkg', 'p_mgkg']
# On ne garde que celles qui existent vraiment dans le fichier
available_x = [c for c in candidates_x if c in df.columns]

# Choix de l'utilisateur dans la barre latérale
st.sidebar.subheader("Paramètres du graphique")
x_axis = st.sidebar.selectbox("Axe X", available_x)
y_axis = 'soc_gkg'

# Création du graphique
fig, ax = plt.subplots(figsize=(8, 5))

# Couleurs pour les zones
colors = {'A': 'blue', 'B': 'orange'}

for zone in df['zone'].unique():
    subset = df[df['zone'] == zone]
    ax.scatter(subset[x_axis], subset[y_axis],
               label=f"Zone {zone}",
               color=colors.get(zone, 'gray'),
               alpha=0.6, edgecolors='w', s=60)

ax.set_xlabel(x_axis, fontsize=12)
ax.set_ylabel("Carbone Organique (soc_gkg)", fontsize=12)
ax.set_title(f"Relation entre {x_axis} et le Carbone Organique", fontsize=14)
ax.legend()
ax.grid(True, linestyle='--', alpha=0.5)

# Affichage dans Streamlit
st.pyplot(fig)

st.markdown("""
**Interprétation rapide :**
Le graphique montre comment la variable sélectionnée (axe X) influence le carbone organique du sol.
On observe souvent une séparation entre les zones A et B, ce qui justifie l'utilisation de la
validation croisée spatiale pour évaluer les modèles.
""")

st.markdown("---")

# ==============================================================================
# Section 3 : Résultats des modèles
# ==============================================================================
st.header("3. Performances des modèles de Machine Learning")

# Création d'un DataFrame pour les résultats
resultats = pd.DataFrame({
    'Modèle': ['Modèle Naïf (Moyenne)', 'Random Forest', 'CNN (PyTorch)'],
    'RMSE (g/kg)': [1.27, 0.77, 0.79],
    'R²': [0.00, 0.63, 0.60]
})

st.dataframe(resultats, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.success("✅ **Random Forest** : Le modèle le plus robuste sur ce petit jeu de données (168 points).")
with col2:
    st.info("🧠 **CNN** : Performances très proches. Il capture le contexte spatial (vignettes 16x16) mais nécessite plus de données pour surpasser le RF.")

st.warning("⚠️ **Leçon clé** : La validation aléatoire donne un R² de 0.72, mais la validation spatiale (réaliste) donne 0.50. Il faut toujours utiliser la validation spatiale en cartographie !")