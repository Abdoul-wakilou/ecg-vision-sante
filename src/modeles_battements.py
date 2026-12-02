"""Modèles de classification des battements (exercice 1) et métriques par classe.

Utilisé par notebooks/04_modeles_aleatoire_vs_patient.ipynb, qui explique les choix.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from torch import nn

GRAINE = 42


# --- Métriques --------------------------------------------------------------

def metriques_par_classe(y_vrai, y_pred, classes):
    """Sensibilité (Se), valeur prédictive positive (VPP) et F1 pour chaque classe.

    Se  = part des battements de la classe que le modèle retrouve
    VPP = part des prédictions de la classe qui sont justes
    F1  = moyenne harmonique de Se et VPP
    Renvoie un DataFrame (classes en lignes) et l'accuracy globale.
    """
    cm = confusion_matrix(y_vrai, y_pred, labels=classes)
    vp = np.diag(cm).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = vp / cm.sum(axis=1)
        vpp = vp / cm.sum(axis=0)
        f1 = 2 * se * vpp / (se + vpp)
    tableau = pd.DataFrame({"Se": se, "VPP": vpp, "F1": np.nan_to_num(f1),
                            "effectif": cm.sum(axis=1)}, index=classes)
    return tableau, vp.sum() / cm.sum()


# --- Random Forest ----------------------------------------------------------

def caracteristiques_rf(fenetres, rr, pas=4):
    """Forme sous-échantillonnée (1 point sur `pas`, soit 90 Hz) + 5 caractéristiques RR."""
    return np.hstack([fenetres[:, ::pas], rr])


def random_forest():
    """Forêt aléatoire avec poids de classe équilibrés dans chaque arbre.

    Sans ces poids, les arbres optimisent surtout la classe N (90 % des données).
    """
    return RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                  min_samples_leaf=2, n_jobs=-1, random_state=GRAINE)


# --- CNN 1D -------------------------------------------------------------------

class CNN1D(nn.Module):
    """Trois blocs convolution → normalisation → ReLU → max-pooling sur la forme du
    battement, puis concaténation avec les caractéristiques RR avant la décision.

    Les convolutions apprennent elles-mêmes les motifs utiles (largeur du QRS,
    présence de l'onde P...), au lieu de les calculer à la main.
    """

    def __init__(self, n_rr=5, n_classes=4):
        super().__init__()

        def bloc(c_in, c_out, k):
            return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2),
                                 nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))

        self.forme = nn.Sequential(bloc(1, 16, 7), bloc(16, 32, 5), bloc(32, 64, 3),
                                   nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.tete = nn.Sequential(nn.Linear(64 + n_rr, 64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, n_classes))

    def forward(self, fenetre, rr):
        return self.tete(torch.cat([self.forme(fenetre.unsqueeze(1)), rr], dim=1))


def entrainer_cnn(X, rr, y, n_classes, epoques=10, taille_lot=256, lr=1e-3, verbeux=True):
    """Entraîne le CNN 1D pendant un nombre d'époques fixé à l'avance.

    - Pas d'arrêt précoce : il faudrait un jeu de validation, et on ne regarde
      jamais le test pour choisir quand s'arrêter.
    - Perte d'entropie croisée pondérée par la racine de l'inverse de la
      fréquence de chaque classe : les classes rares comptent davantage, sans
      que les quelques centaines de F n'écrasent tout le reste.
    - Les RR sont standardisés avec la moyenne et l'écart-type de l'entraînement.

    Renvoie (modèle, fonction de prédiction, historique des pertes).
    """
    torch.manual_seed(GRAINE)
    np.random.seed(GRAINE)
    moy, et = rr.mean(0), rr.std(0) + 1e-8

    Xt = torch.tensor(X, dtype=torch.float32)
    Rt = torch.tensor((rr - moy) / et, dtype=torch.float32)
    Yt = torch.tensor(y, dtype=torch.long)

    freq = np.bincount(y, minlength=n_classes) / len(y)
    poids = torch.tensor(np.sqrt(1 / freq) / np.sqrt(1 / freq).sum() * n_classes,
                         dtype=torch.float32)

    modele = CNN1D(n_rr=rr.shape[1], n_classes=n_classes)
    optim = torch.optim.Adam(modele.parameters(), lr=lr)
    perte_fn = nn.CrossEntropyLoss(weight=poids)
    gen = torch.Generator().manual_seed(GRAINE)

    historique = []
    for ep in range(epoques):
        modele.train()
        ordre = torch.randperm(len(Yt), generator=gen)
        total = 0.0
        for i in range(0, len(ordre), taille_lot):
            idx = ordre[i:i + taille_lot]
            optim.zero_grad()
            perte = perte_fn(modele(Xt[idx], Rt[idx]), Yt[idx])
            perte.backward()
            optim.step()
            total += perte.item() * len(idx)
        historique.append(total / len(Yt))
        if verbeux:
            print(f"  époque {ep + 1:2d}/{epoques}  perte {historique[-1]:.4f}")

    def predire(X_new, rr_new):
        modele.eval()
        with torch.no_grad():
            sortie = modele(torch.tensor(X_new, dtype=torch.float32),
                            torch.tensor((rr_new - moy) / et, dtype=torch.float32))
        return sortie.argmax(1).numpy()

    return modele, predire, historique
