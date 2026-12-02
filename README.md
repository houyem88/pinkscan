# 🎗️ PinkScan — Détection du cancer du sein par réseau de neurones

> **L'IA conseille, le médecin décide.**

PinkScan est une application d'**aide au diagnostic** du cancer du sein. À partir des **30 mesures** du noyau des cellules prélevées par ponction (FNA), un réseau de neurones estime le risque de malignité, affiche un **feu tricolore** (vert / orange / rouge) et explique sa décision avec **SHAP**. Les cas incertains partent en **second avis**.

Projet Machine Learning — **ESPRIT**, classe **4CCE16** — encadrant : **M. Fares Hasni** — année 2026-2027.

---

## 👥 Équipe

| Partie | Membre | Contenu |
|---|---|---|
| 1. Données et prétraitement | **Khalifa Houyem** | Chargement des 3 jeux, exploration, découpage stratifié, normalisation |
| 2. Réplication de l'ANN | **Khemir Mariem** | Réseau 30 → 15 → 2 (Keras), plan Taguchi L9 |
| 3. Innovations du modèle | **Hammami Nour** | Pondération des classes, calibration, feu tricolore, modèles de comparaison |
| 4. Évaluation et explicabilité | **Omrani Molka** | Validation croisée 10 × 5, test de McNemar, SHAP, 3 jeux |
| 5. Application | **Jalloul Youssef** | API FastAPI + site web de 6 pages |

---

## 📄 Article de référence

Rahman, M. A., et al. (2021). *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer.* **PeerJ Computer Science**, 7, e344.

Résultat de l'article sur WDBC : **98,8 %** d'accuracy, 99,1 % de sensibilité, 98,4 % de spécificité.
Règle du projet : nous n'utilisons que des méthodes antérieures à 2021, pour une comparaison honnête.

---

## 📊 Données (université du Wisconsin, dépôt UCI)

| Jeu | Question | Patientes | Variables | Particularité |
|---|---|---|---|---|
| **WDBC** (principal) | Bénin ou malin ? | 569 (357 B / 212 M) | 30 mesures | Aucune valeur manquante — inclus dans scikit-learn |
| **WBCD** | Bénin ou malin ? | 699 (691 après suppression de 8 copies exactes) | 9 scores de 1 à 10 | 16 valeurs manquantes (`bare_nuclei`) |
| **WPBC** | Récidive ? | 198 (47 récidives, 23,7 %) | 30 mesures + taille + ganglions | 4 valeurs manquantes (`lymph_nodes`) |

Fichiers : `data/wbcd.data`, `data/wpbc.data`, `data/wpbc.names`.

---

## 🗂️ Structure du dépôt

```
pinkscan/
├── README.md
├── requirements.txt            ← bibliothèques (Colab)
├── requirements-app.txt        ← bibliothèques pour l'application (PC)
├── data/                       ← jeux WBCD et WPBC
├── src/                        ← code partagé
│   ├── preprocessing.py        ← Houyem
│   ├── replication.py          ← Mariem
│   ├── innovations.py          ← Nour
│   └── evaluation.py           ← Molka
├── notebooks/                  ← un notebook Colab par membre
│   ├── 1_Houyem_donnees.ipynb
│   ├── 2_Mariem_replication.ipynb
│   ├── 3_Nour_innovations.ipynb
│   ├── 4_Molka_evaluation.ipynb
│   └── 5_Youssef_modele_api.ipynb
├── models/                     ← modèle final sauvegardé (Youssef)
├── api/main.py                 ← API FastAPI (Youssef)
└── frontend/                   ← site web, 6 pages (Youssef)
```

---

## 🚀 Démarrer

### 1. Partie Machine Learning (Google Colab)

Mettre le dossier du projet dans « Mon Drive », ouvrir un notebook avec Google Colaboratory, puis exécuter la première cellule. Elle connecte le Drive et trouve le dossier automatiquement.

```python
from preprocessing import load_dataset, split, make_preprocessor
from replication import ANNClassifier

X, y = load_dataset("wdbc")                  # ou "wbcd", "wpbc" ; y = 1 pour malin / récidive
X_train, X_test, y_train, y_test = split(X, y)

prep = make_preprocessor()                    # médiane + normalisation
X_train_s = prep.fit_transform(X_train)       # fit sur le TRAIN seulement (pas de fuite de données)
X_test_s = prep.transform(X_test)

model = ANNClassifier().fit(X_train_s, y_train)   # réseau de l'article : 30 -> 15 -> 2
```

### 2. Application (PC)

```bash
git clone https://github.com/<pseudo>/pinkscan.git
cd pinkscan
pip install -r requirements-app.txt
uvicorn api.main:app --reload
```

- Site : http://127.0.0.1:8000
- Documentation et test de l'API : http://127.0.0.1:8000/docs

---

## 🖥️ L'application PinkScan

| Page | Rôle |
|---|---|
| 1. Connexion | Accès réservé aux médecins |
| 2. Tableau de bord | Activité : nombre de cas vert / orange / rouge |
| 3. Nouvelle analyse | Saisie ou import des 30 mesures |
| 4. Résultat et explication | Risque en %, feu tricolore, 5 mesures SHAP, décision du médecin |
| 5. Cas incertain | Cas orange envoyés en second avis |
| 6. Historique | Toutes les analyses, filtres par zone |

**Feu tricolore :** 🟢 vert < 10 % (bénin probable) · 🟠 orange 10–90 % (doute → second avis) · 🔴 rouge > 90 % (malin probable)

| Route | Rôle |
|---|---|
| `POST /api/predict` | 30 mesures → probabilité + zone |
| `POST /api/explain` | les 5 mesures qui expliquent la décision (SHAP) |
| `GET /api/history` | historique des analyses (filtre par zone) |
| `GET /api/stats` | nombre d'analyses par zone |
| `POST /api/decision` | enregistre la décision du médecin |

---

## 📈 Résultats (en cours)

| Étape | Résultat |
|---|---|
| Exploration WDBC | Mesure la plus liée au cancer : `worst concave points` (0,79) ; l'ACP garde 63 % de l'information en 2 axes |
| Exploration WPBC | Corrélations faibles (meilleure : `worst area`, 0,24) : la récidive est difficile à prédire |
| Réplication de l'ANN (test, 114 patientes) | **97,4 %** d'accuracy, 92,9 % de sensibilité, 100 % de spécificité — 3 cancers ratés sur 42 |
| Plan Taguchi L9 | Le taux d'apprentissage a le plus d'effet ; le nombre de neurones très peu (< 1 point) |
| Innovations (Nour) | *à venir* |
| Évaluation 10 × 5, McNemar, SHAP (Molka) | *à venir* |

---

## 🧭 Démarche : CRISP-DM

1. **Compréhension du métier** : diagnostic du cancer du sein ; rater un cancer est l'erreur la plus grave.
2. **Compréhension des données** : exploration des 3 jeux du Wisconsin.
3. **Préparation** : valeurs manquantes, découpage stratifié, normalisation sans fuite de données.
4. **Modélisation** : réplication de l'ANN de l'article, puis innovations.
5. **Évaluation** : même protocole pour tous les modèles, sensibilité prioritaire, test statistique.
6. **Déploiement** : l'application PinkScan.

---

## ⚖️ Éthique

- PinkScan est un **outil d'aide** : la décision finale appartient toujours au médecin.
- Aucune donnée nominative : les patientes sont identifiées par un code.
- Les jeux du Wisconsin sont publics et anonymisés (dépôt UCI).

---

## 📚 Références

- Rahman et al. (2021). *PeerJ Computer Science*, 7, e344.
- Wolberg, W. H., Street, W. N., & Mangasarian, O. L. *Breast Cancer Wisconsin (Diagnostic, Original, Prognostic)*. UCI Machine Learning Repository.
- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*.
- Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions* (SHAP). NeurIPS.
