# Manuel de maintenance turbofan (version pédagogique)

> Document fictif rédigé pour le projet INDP3 AIM, inspiré de la structure des moteurs simulés par NASA C-MAPSS. Il ne remplace pas la documentation d'un motoriste.

## GEN-01 Seuils de RUL et niveaux d'intervention
Capteurs concernés : tous.
- Vert (RUL > 60 cycles) : surveillance normale, inspection selon le programme standard.
- Orange (RUL entre 30 et 60 cycles) : planifier une inspection boroscopique dans les 10 prochains cycles et commander les pièces probables.
- Rouge (RUL < 30 cycles) : intervention obligatoire. Limiter le moteur aux vols de convoyage, inspection boroscopique sous 48 h, dépose du moteur si la dégradation est confirmée.
Priorité du ticket : P1 si RUL < 15 cycles, P2 si RUL entre 15 et 30 cycles, P3 en orange.

## HPC-01 Compresseur haute pression (HPC) : perte d'efficacité
Capteurs concernés : s3 (T30), s4 (T50), s7 (P30), s11 (Ps30), s12 (phi), s9 (Nc), s14 (NRc).
Symptômes : hausse progressive de la température de sortie HPC (T30) et de la température de sortie turbine basse pression (T50), hausse de la pression statique Ps30, baisse de la pression P30 et du ratio phi. La vitesse core (Nc, NRc) augmente pour compenser.
Causes probables : encrassement des aubes, érosion des bords d'attaque, augmentation des jeux en bout d'aube.
Procédure :
1. Inspection boroscopique des étages 1 à 9 du HPC (référence tâche HPC-BSI-72).
2. Si encrassement sans dommage : lavage compresseur (water wash) puis vol d'essai.
3. Si érosion ou jeux hors tolérance : dépose du module HPC pour révision en atelier.
Pièces : jeu d'aubes HPC, joints abradables, kit de lavage.
Durée estimée : 6 h (inspection), 2 h (lavage), 3 à 5 jours (dépose).

## FAN-01 Soufflante (Fan) : dégradation
Capteurs concernés : s8 (Nf), s13 (NRf), s15 (BPR), s2 (T24).
Symptômes : dérive de la vitesse fan corrigée NRf, variation du taux de dilution BPR, hausse de la température en sortie LPC (T24).
Causes probables : impact d'objet étranger (FOD), érosion des aubes de soufflante, déséquilibre.
Procédure :
1. Inspection visuelle des aubes de soufflante et du cône d'entrée.
2. Contrôle de balourd (vibrations N1).
3. Remplacement des aubes endommagées par paire diamétralement opposée.
Pièces : aubes de soufflante, kit d'équilibrage.
Durée estimée : 4 h.

## LPC-01 Compresseur basse pression (LPC)
Capteurs concernés : s2 (T24), s8 (Nf).
Symptômes : hausse de T24 à régime constant.
Procédure : inspection boroscopique LPC, contrôle des vannes de décharge (bleed valves).
Durée estimée : 3 h.

## HPT-01 Turbine haute pression (HPT) et refroidissement
Capteurs concernés : s20 (W31), s4 (T50), s17 (htBleed).
Symptômes : baisse du débit de refroidissement W31, hausse de T50, variation de l'enthalpie de prélèvement htBleed.
Causes probables : obstruction des canaux de refroidissement, oxydation des aubes HPT.
Procédure :
1. Inspection boroscopique des aubes et distributeurs HPT.
2. Contrôle du circuit d'air de refroidissement.
Durée estimée : 5 h.

## LPT-01 Turbine basse pression (LPT)
Capteurs concernés : s21 (W32), s4 (T50).
Symptômes : baisse du débit de refroidissement W32, hausse de T50.
Procédure : inspection boroscopique LPT, contrôle des joints inter-étages.
Durée estimée : 5 h.

## GEN-02 Rédaction d'un ticket d'intervention
Un ticket contient : identifiant du moteur, cycle, RUL prédite, priorité, composant suspecté, capteurs en cause (avec leur contribution), procédure du manuel à appliquer (référence de section), pièces à prévoir, délai d'intervention. Ne jamais inventer une référence de tâche absente du manuel.
