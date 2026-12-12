"""
Modele XGBoost dla wspólnej oceny (3-modelowanie/ocena): wynik główny, warianty analizy wrażliwości, kontrola
tą samą metodą („wszystkie skróty”) oraz modele po strojeniu (ustawienia wybrane osobno w każdym układzie).

Przed importem tego modułu na macOS trzeba wywołać xgb.srodowisko.przygotuj() (biblioteka OpenMP).
"""

import os

import numpy as np
import pandas as pd
import xgboost

import etap2
from kontrole.cechy import zestawy_cech
from ocena.przebieg import PROFIL, Model
from regresja.modele import nazwa_profilu

from . import config


def watki() -> int:
    """Liczba wątków XGBoost: zmienna XGB_WATKI albo wszystkie rdzenie. Wynik od niej nie zależy."""
    return int(os.environ.get("XGB_WATKI") or os.cpu_count() or 1)


def ziarno_modelu(ziarno=None) -> int:
    """random_state z ziarna przebiegu [ziarno modeli, lista ukrytych, fold oceny (, fold wewnętrzny)]."""
    czesci = [] if ziarno is None else [int(z) for z in ziarno]
    return int(np.random.SeedSequence([config.ZIARNO_XGB, *czesci]).generate_state(1)[0] % (2 ** 31 - 1))


def parametry(zmiany: dict = None) -> dict:
    """Parametry XGBClassifier: ustawienia wyniku głównego z ewentualnymi zmianami wariantu."""
    return {**config.XGB, **(zmiany or {})}


def gotowe_parametry(p: dict, y) -> dict:
    """Parametry do XGBClassifier: scale_pos_weight="balanced" zamienia na liczbę zer przez liczbę jedynek y."""
    p = dict(p)
    if p.get("scale_pos_weight") == "balanced":
        y = np.asarray(y)
        p["scale_pos_weight"] = float((y == 0).sum() / max(int((y == 1).sum()), 1))
    return p


class XGB:
    """Estymator dla przebieg(): fit(X, y) i predict_proba(X) wokół xgboost.XGBClassifier.

    predict_proba liczy prawdopodobieństwo z marginesu (log-szansy) w float64, żeby zaokrąglenie float32
    nie tworzyło sztucznych remisów. shap=True: przy predict_proba zapamiętuje średnie |SHAP| każdej cechy
    na pacjentach, którym model daje wynik (pula oceny)."""

    def __init__(self, parametry: dict, ziarno: int = 0, watki: int = 1, shap: bool = False):
        self.parametry, self.ziarno, self.watki, self.shap = dict(parametry), int(ziarno), int(watki), shap

    def fit(self, X: pd.DataFrame, y):
        self.cechy_ = list(X.columns)
        self.model_ = xgboost.XGBClassifier(**gotowe_parametry(self.parametry, y), random_state=self.ziarno,
                                            n_jobs=self.watki)
        self.model_.fit(X, np.asarray(y))
        zysk = pd.Series(self.model_.get_booster().get_score(importance_type="total_gain"), dtype=float)
        zysk = zysk.reindex(self.cechy_).fillna(0.0)
        self.zysk_ = zysk / zysk.sum() if zysk.sum() > 0 else zysk
        return self

    def margines(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self.cechy_], output_margin=True).astype(np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.shap:
            wklady = self.model_.get_booster().predict(xgboost.DMatrix(X[self.cechy_], nthread=self.watki),
                                                       pred_contribs=True)
            self.shap_ = pd.Series(np.abs(wklady[:, :-1]).mean(axis=0), index=self.cechy_)
        p = 1.0 / (1.0 + np.exp(-self.margines(X)))
        return np.column_stack([1.0 - p, p])


class Budowa:
    """budowa(ziarno) dla przebieg(): nowy XGB o podanych parametrach.

    parametry_ukladow: {fold oceny: parametry} dla modelu po strojeniu; wtedy model w układzie bierze
    ustawienia wybrane na foldach wewnętrznych treningu tego układu (fold oceny to ziarno[2]).
    Zapamiętuje każdy zbudowany model z ziarnem, bo przebieg() go nie zwraca, a ważność cech czytamy po
    przebiegu."""

    def __init__(self, zmiany: dict = None, shap: bool = False, parametry_ukladow: dict = None):
        self.parametry = parametry(zmiany)
        self.shap = shap
        self.parametry_ukladow = parametry_ukladow
        self.zbudowane = []

    def __call__(self, ziarno=None):
        p = self.parametry
        if self.parametry_ukladow is not None:
            p = parametry(self.parametry_ukladow[int(ziarno[2])])
        model = XGB(p, ziarno_modelu(ziarno), watki(), self.shap)
        self.zbudowane.append((None if ziarno is None else tuple(int(z) for z in ziarno), model))
        return model


def zestawy_xgb(rekordy: pd.DataFrame) -> dict:
    """Zestawy cech z rekordów przed imputacją dla przebieg(zestawy=...): skróty kontroli (kontrole/cechy.py)
    i profil bez imputacji (mediana zmierzonych wartości pacjenta, braki zostają)."""
    return {**zestawy_cech(rekordy), config.PROFIL_BEZ_IMPUTACJI: etap2.profil(rekordy)}


def modele() -> tuple:
    """(lista Model: wynik główny, warianty z config.WARIANTY i kontrola tą samą metodą; warianty profilu
    dla przebieg(profile=...)). Zestawy cech dla przebieg(zestawy=...) daje zestawy_xgb."""
    lista = [Model(config.WYNIK_GLOWNY, PROFIL, Budowa(shap=config.WYNIK_GLOWNY in config.SHAP_DLA))]
    profile = {}
    for nazwa, zmiana in config.WARIANTY.items():
        cechy = zmiana.get("cechy", PROFIL)
        if "profil" in zmiana:
            cechy = nazwa_profilu(zmiana["profil"])
            profile[cechy] = dict(zmiana["profil"])
        lista.append(Model(nazwa, cechy, Budowa(zmiana.get("xgb"), shap=nazwa in config.SHAP_DLA)))
    lista.append(Model(config.KONTROLA_TA_SAMA_METODA, config.ZESTAW_KONTROLI,
                       Budowa(shap=config.KONTROLA_TA_SAMA_METODA in config.SHAP_DLA)))
    return lista, profile


def modele_po_strojeniu(wybrane: dict) -> list:
    """Wynik główny i kontrola przed strojeniem oraz po nim, do jednego przebiegu (porównania sparowane).
    wybrane: {"model": {fold oceny: parametry}, "kontrola": {fold oceny: parametry}}."""
    return [Model(config.WYNIK_GLOWNY, PROFIL, Budowa()),
            Model(config.KONTROLA_TA_SAMA_METODA, config.ZESTAW_KONTROLI, Budowa()),
            Model(config.PO_STROJENIU, PROFIL, Budowa(parametry_ukladow=wybrane["model"])),
            Model(config.KONTROLA_PO_STROJENIU, config.ZESTAW_KONTROLI, Budowa(parametry_ukladow=wybrane["kontrola"]))]
