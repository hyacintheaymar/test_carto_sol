import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score

RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("=== EXERCICE 5 : CNN PYTORCH ===\n")

# ==============================================================================
# 5.1 - Chargement et exploration des données
# ==============================================================================
print("--- 5.1 - CHARGEMENT ET EXPLORATION ---")

# Charger les vignettes (patches)
try:
    patches_data = np.load('../patches.npz', allow_pickle=True)
except FileNotFoundError:
    patches_data = np.load('patches.npz', allow_pickle=True)

print("Clés dans le fichier .npz :", list(patches_data.keys()))
print("Forme de X (patches) :", patches_data['X'].shape)
print("Forme de y_soc (cibles) :", patches_data['y_soc'].shape)

# ==============================================================================
# Extraire les données
# ==============================================================================
X = patches_data['X']          # (N, 6, 16, 16) - N vignettes, 6 bandes, 16x16 pixels
y = patches_data['y_soc']      # (N,) - valeurs de carbone organique
is_test = patches_data['is_test']  # booléen : True si point de test
fold_id = patches_data['fold_id']  # numéro de pli pour validation spatiale
point_id = patches_data['point_id']  # identifiant du point

print(f"\nNombre total de points : {len(X)}")
print(f"Type de X : {X.dtype}, Type de y : {y.dtype}")

# ==============================================================================
# Séparation train/test selon is_test
# ==============================================================================
train_mask = is_test == False
test_mask = is_test == True

X_train = X[train_mask]
y_train = y[train_mask]
X_test = X[test_mask]
y_test = y[test_mask]

print(f"\nVignettes d'entraînement : {len(X_train)}")
print(f"Vignettes de test : {len(X_test)}")

# ==============================================================================
# Normalisation (statistiques calculées UNIQUEMENT sur le train)
# ==============================================================================
# Calculer la moyenne et l'écart-type par bande sur le train
# X_train a la forme (N, 6, 16, 16) -> on veut des stats par bande
mean_per_band = X_train.mean(axis=(0, 2, 3))  # Moyenne sur N, H, W -> (6,)
std_per_band = X_train.std(axis=(0, 2, 3))    # Écart-type sur N, H, W -> (6,)

print(f"\nMoyenne par bande (train) : {mean_per_band}")
print(f"Écart-type par bande (train) : {std_per_band}")

# Fonction de normalisation
def normalize(X, mean, std):
    # X : (N, C, H, W), mean/std : (C,)
    return (X - mean[None, :, None, None]) / (std[None, :, None, None] + 1e-10)

X_train_norm = normalize(X_train, mean_per_band, std_per_band)
X_test_norm = normalize(X_test, mean_per_band, std_per_band)

print(f"\nAprès normalisation - Train : mean={X_train_norm.mean():.4f}, std={X_train_norm.std():.4f}")
print(f"Après normalisation - Test  : mean={X_test_norm.mean():.4f}, std={X_test_norm.std():.4f}")

# ==============================================================================
# Classe Dataset personnalisée
# ==============================================================================
class SoilDataset(Dataset):
    """Dataset pour les vignettes de sol."""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)  # (N, 6, 16, 16)
        self.y = torch.FloatTensor(y)  # (N,)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Créer les datasets
train_dataset = SoilDataset(X_train_norm, y_train)
test_dataset = SoilDataset(X_test_norm, y_test)

print(f"\nDataset train : {len(train_dataset)} échantillons")
print(f"Dataset test  : {len(test_dataset)} échantillons")

# Test rapide : récupérer un échantillon
sample_X, sample_y = train_dataset[0]
print(f"\nÉchantillon test :")
print(f"  Forme de X : {sample_X.shape}")
print(f"  Valeur de y : {sample_y.item():.4f}")

# ==============================================================================
# 5.2 - Architecture du CNN léger
# ==============================================================================
print("\n--- 5.2 - ARCHITECTURE DU CNN ---")

class SoilCNN(nn.Module):
    """CNN léger pour la prédiction du carbone organique à partir de vignettes 16x16 à 6 bandes."""

    def __init__(self, in_channels=6):
        super(SoilCNN, self).__init__()

        # Bloc 1 : Conv2d → BatchNorm → ReLU → MaxPool
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        # Bloc 2 : Conv2d → BatchNorm → ReLU → MaxPool
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        # Bloc 3 : Conv2d → BatchNorm → ReLU → AdaptiveAvgPool (pooling global)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # Couche de sortie : régression (1 neurone, pas d'activation)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        # Bloc 1
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.max_pool2d(x, 2)  # 16x16 → 8x8

        # Bloc 2
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.max_pool2d(x, 2)  # 8x8 → 4x4

        # Bloc 3
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))  # 4x4 → 1x1 (pooling global)

        # Flatten et couche de sortie
        x = x.view(x.size(0), -1)  # (N, 64)
        x = self.fc(x)  # (N, 1)

        return x.squeeze()  # (N,) - on retire la dimension inutile

# Créer le modèle
model = SoilCNN(in_channels=6)
print("Architecture du CNN :")
print(model)

# Compter les paramètres
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nNombre total de paramètres : {total_params}")
print(f"Paramètres entraînables : {trainable_params}")

# ==============================================================================
# 5.3 - Boucle d'entraînement avec arrêt précoce
# ==============================================================================
print("\n--- 5.3 - ENTRAÎNEMENT AVEC ARRÊT PRÉCOCE ---")

# Créer les DataLoaders
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# Fonction de perte (MSE pour régression)
criterion = nn.MSELoss()

# Optimiseur (Adam avec learning rate classique)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Paramètres d'entraînement
num_epochs = 100
patience = 10
best_val_loss = float('inf')
epochs_without_improvement = 0
best_model_state = None

# Historique pour visualisation
train_losses = []
val_losses = []

print(f"Entraînement pour {num_epochs} epochs maximum (patience = {patience})\n")

for epoch in range(num_epochs):
    # ========== Phase d'entraînement ==========
    model.train()
    train_loss = 0.0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()  # Réinitialiser les gradients
        predictions = model(batch_X)  # Forward pass
        loss = criterion(predictions, batch_y)  # Calcul de la perte
        loss.backward()  # Backward pass (calcul des gradients)
        optimizer.step()  # Mise à jour des poids

        train_loss += loss.item() * len(batch_X)

    train_loss /= len(train_dataset)

    # ========== Phase de validation ==========
    model.eval()
    val_loss = 0.0

    with torch.no_grad():  # Pas de calcul de gradients en validation
        for batch_X, batch_y in test_loader:
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            val_loss += loss.item() * len(batch_X)

    val_loss /= len(test_dataset)

    # Sauvegarder l'historique
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # Affichage tous les 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

    # ========== Arrêt précoce ==========
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0
        best_model_state = model.state_dict().copy()  # Sauvegarder le meilleur modèle
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print(f"\nArrêt précoce à l'epoch {epoch+1} (pas d'amélioration depuis {patience} epochs)")
            break

# Charger le meilleur modèle
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    print(f"Meilleur modèle chargé (Val Loss: {best_val_loss:.4f})")

print(f"\nNombre total d'epochs effectués : {len(train_losses)}")

# ==============================================================================
# 5.4 - Évaluation finale et comparaison avec le Random Forest
# ==============================================================================
print("\n--- 5.4 - ÉVALUATION ET COMPARAISON ---")

# 1. Évaluation du CNN sur le test
model.eval()
cnn_preds = []
cnn_trues = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        preds = model(batch_X)
        cnn_preds.extend(preds.numpy())
        cnn_trues.extend(batch_y.numpy())

cnn_preds = np.array(cnn_preds)
cnn_trues = np.array(cnn_trues)

rmse_cnn = np.sqrt(mean_squared_error(cnn_trues, cnn_preds))
r2_cnn = r2_score(cnn_trues, cnn_preds)

print(f"RMSE du CNN sur le test : {rmse_cnn:.4f}")
print(f"R² du CNN sur le test   : {r2_cnn:.4f}")

# 2. Comparaison avec le Random Forest (valeurs de l'exercice 3)
rmse_rf = 0.7680
r2_rf = 0.6271

print(f"\n--- COMPARAISON ---")
print(f"Métrique | Random Forest | CNN      ")
print(f"RMSE     | {rmse_rf:.4f}      | {rmse_cnn:.4f}")
print(f"R²       | {r2_rf:.4f}      | {r2_cnn:.4f}")

# 3. Interprétation (Réponse à la question conceptuelle)
print("\n--- POURQUOI UN CNN PLUTÔT QU'UN RANDOM FOREST ? ---")
print("Le Random Forest de l'exercice 3 traitait chaque point de manière isolée (un pixel = une ligne).")
print("Le CNN, lui, reçoit une vignette de 16x16 pixels (le contexte spatial autour du point).")
print("Cela lui permet de capturer des motifs locaux : texture du sol, hétérogénéité, voisinage.")
print("Même si le RF est très robuste sur les petits jeux de données, le CNN est théoriquement")
print("plus adapté pour cartographier des phénomènes qui dépendent de la structure spatiale du paysage.")