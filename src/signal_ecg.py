"""Filtrage du signal ECG, détection des pics R (Pan-Tompkins) et évaluation de la détection.

Les étapes sont expliquées et tracées une par une dans
notebooks/02_filtrage_detection_R.ipynb.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


# --- Filtrage -------------------------------------------------------------

def passe_bande(signal, fs, bas=0.5, haut=40.0, ordre=3):
    """Filtre passe-bande Butterworth à phase nulle.

    - 0,5 Hz retire la dérive de la ligne de base (respiration, mouvements).
    - 40 Hz retire le bruit musculaire et le 50/60 Hz du secteur.
    - filtfilt applique le filtre dans les deux sens : aucun décalage temporel,
      donc les pics R restent exactement à leur place. En contrepartie, le
      filtre a besoin de tout le signal : il ne convient pas au temps réel.
    """
    b, a = butter(ordre, [bas, haut], btype="bandpass", fs=fs)
    return filtfilt(b, a, signal)


# --- Pan-Tompkins (1985) --------------------------------------------------

def pan_tompkins(signal, fs, renvoyer_etapes=False):
    """Détecte les complexes QRS et renvoie la position des pics R (en échantillons).

    Étapes :
      1. passe-bande 5-15 Hz : garde la bande où le QRS concentre son énergie ;
      2. dérivée : le QRS est la pente la plus raide du battement ;
      3. mise au carré : tout devient positif, les grandes pentes ressortent ;
      4. intégration sur 150 ms (durée d'un QRS large) : un seul bloc par QRS ;
      5. seuils adaptatifs : un pic est un QRS s'il dépasse un seuil placé
         entre le niveau moyen des QRS (SPKI) et celui du bruit (NPKI), mis à
         jour à chaque pic ;
      6. recherche arrière : si aucun QRS n'est vu pendant 1,66 RR moyen, on
         repasse sur la zone avec un seuil deux fois plus bas ;
      7. rejet des ondes T : un pic à moins de 360 ms du QRS précédent dont
         la pente est deux fois plus faible est une onde T, pas un QRS.

    Simplification par rapport à l'article : un seul jeu de seuils (sur le
    signal intégré) au lieu de deux, et une moyenne RR simple sur 8 battements.
    """
    # 1-4 : transformation du signal
    filtre = passe_bande(signal, fs, 5.0, 15.0, ordre=1)
    derivee = np.gradient(filtre)
    carre = derivee ** 2
    w = int(0.150 * fs)
    integre = np.convolve(carre, np.ones(w) / w, mode="same")

    # Candidats : maxima locaux séparés d'au moins 200 ms (période réfractaire)
    candidats, _ = find_peaks(integre, distance=int(0.200 * fs))

    # Initialisation des niveaux sur les 2 premières secondes
    debut = integre[: 2 * fs]
    spki, npki = debut.max() / 3, debut.mean() / 2
    qrs, pentes, rr_recents = [], [], []

    def pente_max(p):
        return np.abs(derivee[max(0, p - w):p + 1]).max()

    def accepter(p, valeur):
        nonlocal spki
        spki = 0.125 * valeur + 0.875 * spki
        if qrs:
            rr_recents.append(p - qrs[-1])
            del rr_recents[:-8]
        qrs.append(p)
        pentes.append(pente_max(p))

    for i, p in enumerate(candidats):
        seuil1 = npki + 0.25 * (spki - npki)
        valeur = integre[p]

        # 6. recherche arrière si un QRS semble manqué
        if qrs and rr_recents:
            rr_moy = np.mean(rr_recents)
            if p - qrs[-1] > 1.66 * rr_moy:
                zone = [c for c in candidats[:i]
                        if c > qrs[-1] + 0.2 * fs and integre[c] > 0.5 * seuil1]
                if zone:
                    meilleur = max(zone, key=lambda c: integre[c])
                    spki = 0.25 * integre[meilleur] + 0.75 * spki
                    qrs.append(meilleur)
                    pentes.append(pente_max(meilleur))
                    rr_recents.append(qrs[-1] - qrs[-2])
                    del rr_recents[:-8]

        if valeur > seuil1:
            # 7. rejet des ondes T
            if qrs and p - qrs[-1] < 0.36 * fs and pente_max(p) < 0.5 * pentes[-1]:
                npki = 0.125 * valeur + 0.875 * npki
                continue
            accepter(p, valeur)
        else:
            npki = 0.125 * valeur + 0.875 * npki

    # Le pic du signal intégré marque le centre du bloc d'énergie du QRS (la
    # moyenne glissante est centrée, mode="same"), pas le pic R lui-même. On
    # cherche le vrai pic R (maximum en valeur absolue du signal filtré) à
    # ± 100 ms autour. Le premier essai ne cherchait qu'avant ce point et ratait
    # le pic R dès qu'il tombait après : Se globale de 97,7 % au lieu de 99,7 %.
    ecg = passe_bande(signal, fs)
    demi = int(0.100 * fs)
    r = []
    for p in qrs:
        a, b = max(0, p - demi), min(len(ecg), p + demi + 1)
        r.append(a + int(np.argmax(np.abs(ecg[a:b]))))
    r = np.unique(r)

    if renvoyer_etapes:
        etapes = {"filtre_5_15": filtre, "derivee": derivee, "carre": carre,
                  "integre": integre, "qrs_integre": np.array(qrs)}
        return r, etapes
    return r


# --- Évaluation de la détection --------------------------------------------

def comparer_detections(reference, detections, fs, tolerance_s=0.150):
    """Apparie détections et battements de référence à ± tolerance_s près.

    Chaque battement de référence est apparié au plus à une détection.
    Renvoie un dict avec VP, FN, FP, sensibilité (Se) et valeur prédictive
    positive (VPP).
      Se  = VP / (VP + FN) : part des vrais battements retrouvés
      VPP = VP / (VP + FP) : part des détections qui sont de vrais battements
    """
    tol = int(round(tolerance_s * fs))
    detections = np.sort(detections)
    utilisee = np.zeros(len(detections), dtype=bool)
    manques = []
    for ref in reference:
        i = np.searchsorted(detections, ref - tol)
        trouve = False
        while i < len(detections) and detections[i] <= ref + tol:
            if not utilisee[i]:
                utilisee[i] = trouve = True
                break
            i += 1
        if not trouve:
            manques.append(ref)
    vp = int(utilisee.sum())
    fn = len(reference) - vp
    fp = len(detections) - vp
    return {"VP": vp, "FN": fn, "FP": fp,
            "Se": vp / (vp + fn) if vp + fn else np.nan,
            "VPP": vp / (vp + fp) if vp + fp else np.nan,
            "positions_FN": np.array(manques, dtype=int),
            "positions_FP": detections[~utilisee]}
