"""Modele TabNet dla wspólnej oceny etapu 3."""

import random

import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.model_selection import train_test_split

import etap2
from kontrole.cechy import zestawy_cech
from ocena.przebieg import PROFIL, Model
from regresja.modele import nazwa_profilu

from . import config


def ziarno_modelu(ziarno=None) -> int:
    """Ziarno modelu z [ziarno modeli, lista ukrytych, fold oceny]."""
    czesci = [] if ziarno is None else [int(z) for z in ziarno]
    return int(np.random.SeedSequence([config.ZIARNO_TABNET, *czesci]).generate_state(1)[0] % (2 ** 32 - 1))


def ustaw_ziarna(ziarno: int) -> None:
    """Ustawia ziarna Python, NumPy i PyTorch przed każdym dopasowaniem."""
    random.seed(ziarno)
    np.random.seed(ziarno)
    torch.manual_seed(ziarno)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ziarno)
    torch.set_num_threads(config.TORCH_THREADS)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TabNet:
    """Estymator z walidacją i standaryzacją ograniczonymi do treningu."""

    def __init__(self, parametry: dict, ziarno: int, weights: int = 0):
        self.parametry, self.ziarno, self.weights = dict(parametry), int(ziarno), int(weights)

    def fit(self, X: pd.DataFrame, y):
        ustaw_ziarna(self.ziarno)
        self.cechy_ = list(X.columns) if isinstance(X, pd.DataFrame) else [
            f"cecha_{i}" for i in range(np.asarray(X).shape[1])]
        y = np.asarray(y, dtype=np.int64).ravel()
        if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2 or np.bincount(y, minlength=2).min() < 2:
            raise ValueError("TabNet wymaga co najmniej dwóch przykładów każdej klasy do walidacji wewnętrznej")

        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=config.WALIDACJA, random_state=self.ziarno, stratify=y)
        self.potok_ = etap2.z_standaryzacja(TabNetClassifier(**self.parametry, seed=self.ziarno, verbose=0))
        self.skaler_ = self.potok_.named_steps["standaryzacja"]
        self.model_ = self.potok_.named_steps["model"]
        X_tr = self.skaler_.fit_transform(X_tr).astype(np.float32)
        X_val = self.skaler_.transform(X_val).astype(np.float32)
        if not np.isfinite(X_tr).all() or not np.isfinite(X_val).all():
            raise ValueError("TabNet wymaga skończonych danych po imputacji i standaryzacji")

        self.model_.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_name=["walidacja_wewnetrzna"],
            eval_metric=["auc"],
            max_epochs=config.MAX_EPOCHS,
            patience=config.PATIENCE,
            batch_size=config.BATCH_SIZE,
            virtual_batch_size=config.VIRTUAL_BATCH_SIZE,
            num_workers=config.NUM_WORKERS,
            drop_last=False,
            weights=self.weights,
        )
        waznosc = pd.Series(self.model_.feature_importances_, index=self.cechy_, dtype=float)
        suma = waznosc.sum()
        self.waznosc_ = waznosc / suma if suma > 0 else waznosc
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and list(X.columns) != self.cechy_:
            raise ValueError("TabNet otrzymał cechy w innej kolejności niż podczas fit")
        X = self.skaler_.transform(X).astype(np.float32)
        return self.model_.predict_proba(X)


class Budowa:
    """budowa(ziarno) dla przebieg(); zapamiętuje dopasowania do analizy ważności cech."""

    def __init__(self, weights: int = 0):
        self.weights = weights
        self.parametry = dict(config.TABNET)
        self.zbudowane = []

    def __call__(self, ziarno=None):
        z = ziarno_modelu(ziarno)
        model = TabNet(self.parametry, z, self.weights)
        self.zbudowane.append((None if ziarno is None else tuple(int(x) for x in ziarno), model))
        return model


def zestawy_tabnet(rekordy: pd.DataFrame) -> dict:
    """Zestawy kontroli liczone z rekordów przed imputacją."""
    return zestawy_cech(rekordy)


def modele() -> tuple:
    """(lista modeli i wariantów profilu) do wspólnej oceny."""
    lista, profile = [Model(config.WYNIK_GLOWNY, PROFIL, Budowa())], {}
    for nazwa, zmiana in config.WARIANTY.items():
        cechy = PROFIL
        if "profil" in zmiana:
            cechy = nazwa_profilu(zmiana["profil"])
            profile[cechy] = dict(zmiana["profil"])
        lista.append(Model(nazwa, cechy, Budowa(weights=zmiana.get("weights", 0))))
    lista.append(Model(config.KONTROLA_TA_SAMA_METODA, config.ZESTAW_KONTROLI, Budowa()))
    return lista, profile
