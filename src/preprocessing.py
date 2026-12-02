"""Chargement et préparation des trois jeux du Wisconsin (partie de Houyem)."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

WBCD_COLS = ["id", "clump", "size_unif", "shape_unif", "adhesion", "epith_size",
             "bare_nuclei", "chromatin", "nucleoli", "mitoses", "cls"]
# Mêmes 30 mesures que WDBC (moyenne, erreur standard, pire), dans le même ordre
WPBC_COLS = (["id", "outcome", "time"] + list(load_breast_cancer().feature_names)
             + ["tumor_size", "lymph_nodes"])


def load_dataset(name):
    """Renvoie X (mesures) et y (1 = malin ou récidive, 0 = sinon)."""
    if name == "wdbc":
        d = load_breast_cancer(as_frame=True)
        X = d.data
        y = 1 - d.target                       # scikit-learn : malin = 0 -> on inverse
    elif name == "wbcd":
        df = pd.read_csv("data/wbcd.data", names=WBCD_COLS, na_values="?")
        df = df.drop_duplicates()              # lignes 100 % identiques (même id)
        X = df.drop(columns=["id", "cls"])
        y = (df["cls"] == 4).astype(int)       # 2 = bénin, 4 = malin
    elif name == "wpbc":
        df = pd.read_csv("data/wpbc.data", names=WPBC_COLS, na_values="?")
        X = df.drop(columns=["id", "outcome", "time"])
        y = (df["outcome"] == "R").astype(int) # R = récidive
    else:
        raise ValueError("Jeu inconnu : choisir wdbc, wbcd ou wpbc")
    return X.reset_index(drop=True), y.reset_index(drop=True)


def split(X, y, test_size=0.2, seed=42):
    """Découpage 80/20 qui garde la même proportion de malades."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def make_preprocessor():
    """Compléter les manquants (médiane), puis normaliser (moyenne 0, écart-type 1)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
