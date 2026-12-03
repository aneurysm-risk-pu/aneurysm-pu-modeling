"""
Standaryzacja cech dla modeli, które jej wymagają (np. regresja logistyczna, SVM, sieci),
dopasowywana wyłącznie na części treningowej układu (#51).

Imputacja zwraca foldy w jednostkach badań: jej MinMaxScaler służy tylko imputerowi i jest po imputacji
odwracany. Model, który potrzebuje skali, dopasowuje ją sam, znowu tylko na treningu.

    # 1. jawnie, gdy potrzebne są same macierze
    skaler, X_trening_s, X_ocena_s = standaryzuj_fold(X_trening, X_ocena)

    # 2. jako część modelu: skaler dopasowuje się przy model.fit(X_trening, y_trening)
    model = z_standaryzacja(LogisticRegression(max_iter=1000))

Modele drzewiaste (lasy, boosting) standaryzacji nie potrzebują.
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def dopasuj_standaryzacje(X_trening) -> StandardScaler:
    """StandardScaler dopasowany tylko na treningu (dane po imputacji, bez braków)."""
    X = np.asarray(X_trening, dtype=float)
    if np.isnan(X).any():
        raise ValueError("standaryzacja oczekuje danych po imputacji (bez braków)")
    return StandardScaler().fit(X)


def standaryzuj_fold(X_trening, X_ocena) -> tuple:
    """(skaler, trening, ocena): dopasowanie na treningu, część oceny tylko przeliczana."""
    skaler = dopasuj_standaryzacje(X_trening)
    return (skaler,
            skaler.transform(np.asarray(X_trening, dtype=float)),
            skaler.transform(np.asarray(X_ocena, dtype=float)))


def z_standaryzacja(model) -> Pipeline:
    """Model poprzedzony standaryzacją: fit całości dopasowuje skaler tylko na danych z fit."""
    return Pipeline([("standaryzacja", StandardScaler()), ("model", model)])
