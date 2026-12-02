"""Réplication de l'ANN de Rahman et al. (2021) : réseau 30 -> 15 -> 2 (partie de Mariem)."""
import numpy as np
import tensorflow as tf
from sklearn.base import BaseEstimator, ClassifierMixin


def build_ann(n_inputs=30, n_hidden=15, lr=0.01):
    """Construit le réseau : entrée -> couche cachée sigmoïde -> 2 sorties softmax."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_inputs,)),               # une entrée par mesure
        tf.keras.layers.Dense(n_hidden, activation="sigmoid"),  # couche cachée
        tf.keras.layers.Dense(2, activation="softmax"),         # bénin / malin
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy",       # y vaut 0 ou 1
                  metrics=["accuracy"])
    return model


class ANNClassifier(BaseEstimator, ClassifierMixin):
    """Le réseau, utilisable comme un modèle scikit-learn (fit, predict, predict_proba)."""

    def __init__(self, n_hidden=15, lr=0.01, epochs=100, batch_size=32,
                 class_weight=None, seed=42):
        self.n_hidden = n_hidden
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.seed = seed

    def fit(self, X, y):
        tf.keras.utils.set_random_seed(self.seed)               # résultats reproductibles
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y)
        self.model_ = build_ann(X.shape[1], self.n_hidden, self.lr)
        self.history_ = self.model_.fit(X, y, epochs=self.epochs, batch_size=self.batch_size,
                                        class_weight=self.class_weight, verbose=0)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict(np.asarray(X, dtype="float32"), verbose=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
