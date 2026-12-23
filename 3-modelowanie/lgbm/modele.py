"""Modele LightGBM dla wspólnej oceny etapu 3."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

import etap2
from kontrole.cechy import zestawy_cech
from ocena.przebieg import PROFIL, Model
from regresja.modele import nazwa_profilu

from . import config


def ziarno_modelu(ziarno=None) -> int:
    """random_state dla ziarna przebiegu [ziarno modeli, lista ukrytych, fold oceny]."""
    czesci = [] if ziarno is None else [int(z) for z in ziarno]
    return int(np.random.SeedSequence([config.ZIARNO_LGBM, *czesci]).generate_state(1)[0] % (2 ** 31 - 1))


def parametry(zmiany: dict = None) -> dict:
    """Parametry LGBMClassifier: ustawienia wyniku głównego z ewentualnymi zmianami wariantu."""
    return {**config.LGBM, **(zmiany or {})}


class LightGBM:
    """Estymator dla przebieg(): fit(X, y), predict_proba(X) i ważność cech z gainów."""

    def __init__(self, parametry: dict, ziarno: int = 0):
        self.parametry, self.ziarno = dict(parametry), int(ziarno)

    def _dane_modelu(self, X: pd.DataFrame) -> pd.DataFrame:
        if list(X.columns) != self.cechy_:
            raise ValueError("LightGBM otrzymał cechy w innej kolejności niż podczas fit")
        # LightGBM odrzuca część znaków specjalnych w nazwach; nazwy źródłowe zachowujemy do raportu.
        return X.set_axis(self.cechy_modelu_, axis=1)

    def fit(self, X: pd.DataFrame, y):
        self.cechy_ = list(X.columns)
        self.cechy_modelu_ = [f"cecha_{i}" for i in range(len(self.cechy_))]
        self.model_ = LGBMClassifier(**self.parametry, random_state=self.ziarno)
        self.model_.fit(self._dane_modelu(X), np.asarray(y, dtype=int))
        gain = self.model_.booster_.feature_importance(importance_type="gain")
        zysk = pd.Series(gain, index=self.cechy_, dtype=float)
        suma = zysk.sum()
        self.zysk_ = zysk / suma if suma > 0 else zysk
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self._dane_modelu(X))


class Budowa:
    """budowa(ziarno) dla przebieg(); zapamiętuje dopasowania do analizy ważności cech."""

    def __init__(self, zmiany: dict = None):
        self.parametry = parametry(zmiany)
        self.zbudowane = []

    def __call__(self, ziarno=None):
        model = LightGBM(self.parametry, ziarno_modelu(ziarno))
        self.zbudowane.append((None if ziarno is None else tuple(int(z) for z in ziarno), model))
        return model


def zestawy_lgbm(rekordy: pd.DataFrame) -> dict:
    """Zestawy kontroli i profil bez imputacji, liczone z rekordów przed imputacją."""
    return {**zestawy_cech(rekordy), config.PROFIL_BEZ_IMPUTACJI: etap2.profil(rekordy)}


def modele() -> tuple:
    """(lista modeli i wariantów profilu) do wspólnej oceny."""
    lista, profile = [Model(config.WYNIK_GLOWNY, PROFIL, Budowa())], {}
    for nazwa, zmiana in config.WARIANTY.items():
        cechy = zmiana.get("cechy", PROFIL)
        if "profil" in zmiana:
            cechy = nazwa_profilu(zmiana["profil"])
            profile[cechy] = dict(zmiana["profil"])
        lista.append(Model(nazwa, cechy, Budowa(zmiana.get("lgbm"))))
    lista.append(Model(config.KONTROLA_TA_SAMA_METODA, config.ZESTAW_KONTROLI, Budowa()))
    return lista, profile
