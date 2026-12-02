"""Chargement de MIT-BIH, classes AAMI, découpage DS1/DS2 et extraction des battements.

Les choix faits ici sont expliqués dans notebooks/03_battements_aami_ds1ds2.ipynb.
"""

from pathlib import Path

import numpy as np
import wfdb

# --- Enregistrements ------------------------------------------------------

# Patients porteurs d'un pacemaker : exclus selon la recommandation AAMI (EC57)
PACEMAKER = ["102", "104", "107", "217"]

# Découpage par patient de de Chazal et al. (2004), devenu la référence :
# 22 enregistrements pour l'entraînement (DS1), 22 pour le test (DS2).
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

# --- Annotations ----------------------------------------------------------

# Tous les symboles qui désignent un battement (les autres annotations marquent
# un changement de rythme, du bruit, etc.)
SYMBOLES_BATTEMENT = set("NLRBAaJSVrFejnE/fQ?")

# Regroupement des symboles MIT-BIH en 5 classes AAMI
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # normal et blocs de branche
    "A": "S", "a": "S", "J": "S", "S": "S",             # supraventriculaire ectopique
    "V": "V", "E": "V",                                 # ventriculaire ectopique
    "F": "F",                                           # fusion
    "/": "Q", "f": "Q", "Q": "Q",                       # stimulé ou inclassable
}
CLASSES_AAMI = ["N", "S", "V", "F", "Q"]


def charger_signal(data_dir, record, derivation="MLII"):
    """Renvoie (signal en mV, fréquence d'échantillonnage) pour une dérivation choisie par son nom.

    On cherche la dérivation par son nom et non par sa position, car MLII est en
    seconde position dans l'enregistrement 114.
    """
    rec = wfdb.rdrecord(str(Path(data_dir) / record))
    if derivation not in rec.sig_name:
        raise ValueError(f"{record} : pas de dérivation {derivation} ({rec.sig_name})")
    return rec.p_signal[:, rec.sig_name.index(derivation)], rec.fs


def charger_battements(data_dir, record):
    """Renvoie (positions en échantillons, symboles) des annotations de battement uniquement."""
    ann = wfdb.rdann(str(Path(data_dir) / record), "atr")
    garder = np.array([s in SYMBOLES_BATTEMENT for s in ann.symbol])
    return ann.sample[garder], np.array(ann.symbol)[garder]


def caracteristiques_rr(positions, fs, n_local=10):
    """Intervalles RR de chaque battement, en secondes et normalisés.

    Renvoie un tableau (n_battements, 5) :
      rr_avant, rr_apres, rr_local (moyenne des n_local RR précédents),
      rr_avant / rr_local, rr_apres / rr_local.

    Les deux ratios rendent les intervalles comparables entre patients dont la
    fréquence cardiaque de base diffère : un battement prématuré arrive « tôt »
    par rapport au rythme habituel du patient, pas par rapport à une valeur fixe.
    """
    rr = np.diff(positions) / fs
    rr_avant = np.concatenate([[rr[0]], rr])        # le 1er battement copie son voisin
    rr_apres = np.concatenate([rr, [rr[-1]]])
    cumul = np.concatenate([[0.0], np.cumsum(rr_avant)])
    idx = np.arange(len(rr_avant))
    debut = np.maximum(0, idx - n_local + 1)
    rr_local = (cumul[idx + 1] - cumul[debut]) / (idx + 1 - debut)
    return np.column_stack([rr_avant, rr_apres, rr_local,
                            rr_avant / rr_local, rr_apres / rr_local])


def extraire_battements(signal, fs, positions, symboles, avant_s=0.25, apres_s=0.40):
    """Découpe une fenêtre autour de chaque pic R annoté.

    Renvoie (fenetres, rr, labels, positions_gardees). Les battements dont la
    fenêtre dépasse le début ou la fin du signal, et ceux dont le symbole n'a pas
    de classe AAMI, sont écartés. Chaque fenêtre est recentrée sur sa médiane
    pour retirer la ligne de base résiduelle.
    """
    a, b = int(round(avant_s * fs)), int(round(apres_s * fs))
    rr = caracteristiques_rr(positions, fs)

    fenetres, rr_gardes, labels, gardees = [], [], [], []
    for i, (p, s) in enumerate(zip(positions, symboles)):
        if s not in AAMI or p - a < 0 or p + b > len(signal):
            continue
        f = signal[p - a:p + b]
        fenetres.append(f - np.median(f))
        rr_gardes.append(rr[i])
        labels.append(AAMI[s])
        gardees.append(p)
    return (np.array(fenetres, dtype=np.float32), np.array(rr_gardes, dtype=np.float32),
            np.array(labels), np.array(gardees))
