"""Testy TabNet, walidacji wewnętrznej i stałych ziaren. Uruchom z katalogu głównego repo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ocena.przebieg import PROFIL, Model  # noqa: E402
from regresja.modele import nazwa_profilu  # noqa: E402
from tabnet import analiza, config, modele as modul_modeli  # noqa: E402
from tabnet.modele import Budowa, TabNet, modele, ustaw_ziarna, ziarno_modelu  # noqa: E402


def _dane(n=360, ziarno=13):
    rng = np.random.default_rng(ziarno)
    X = pd.DataFrame({"INR": rng.normal(size=n), "HGB": rng.normal(size=n), "sygnal": rng.normal(size=n)})
    y = pd.Series((X["sygnal"] + rng.normal(size=n) * 0.6 > 0.5).astype(int))
    return X, y


class _TabNetTestDouble:
    ostatni = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _TabNetTestDouble.ostatni = self

    def fit(self, X, y, **kwargs):
        self.X_tr = X.copy()
        self.y_tr = np.asarray(y).copy()
        self.eval_set = kwargs["eval_set"]
        self.eval_name = kwargs["eval_name"]
        self.eval_metric = kwargs["eval_metric"]
        self.weights = kwargs["weights"]
        self.feature_importances_ = np.arange(1, X.shape[1] + 1, dtype=float)
        return self

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-X[:, 0]))
        return np.column_stack([1.0 - p, p])


def test_ustawienia_i_lista_modeli():
    assert config.WALIDACJA == 0.2 and config.MAX_EPOCHS == 100 and config.PATIENCE == 15
    assert config.VIRTUAL_BATCH_SIZE <= config.BATCH_SIZE and config.TORCH_THREADS == 1
    assert len(config.WARIANTY) == len(set(config.WARIANTY))
    assert config.WARIANTY["TabNet: wagi klas zbalansowane"] == {"weights": 1}
    lista, profile = modele()
    nazwy = [m.nazwa for m in lista]
    assert nazwy == [config.WYNIK_GLOWNY] + list(config.WARIANTY) + [config.KONTROLA_TA_SAMA_METODA]
    assert lista[0].cechy == PROFIL and lista[-1].cechy == config.ZESTAW_KONTROLI
    assert lista[1].budowa.weights == 1 and lista[-1].budowa.weights == 0
    assert profile == {
        nazwa_profilu({"regula": "pierwszy_rekord"}): {"regula": "pierwszy_rekord"},
        nazwa_profilu({"zestaw": "34_bez_NEUT_NRBC"}): {"zestaw": "34_bez_NEUT_NRBC"},
    }


def test_walidacja_i_skaler_sa_wylacznie_wewnatrz_treningu():
    X, y = _dane()
    seed = 41
    idx_tr, idx_val, _, _ = train_test_split(
        np.arange(len(X)), y.to_numpy(), test_size=config.WALIDACJA, random_state=seed, stratify=y)
    oczekiwany_skaler = StandardScaler().fit(X.iloc[idx_tr])

    oryginal = modul_modeli.TabNetClassifier
    modul_modeli.TabNetClassifier = _TabNetTestDouble
    try:
        model = TabNet(config.TABNET, seed, weights=1).fit(X, y)
        spy = _TabNetTestDouble.ostatni
        assert len(spy.y_tr) == len(idx_tr) and len(spy.eval_set[0][1]) == len(idx_val)
        assert np.allclose(model.skaler_.mean_, oczekiwany_skaler.mean_)
        assert spy.eval_name == ["walidacja_wewnetrzna"] and spy.eval_metric == ["auc"]
        assert spy.weights == 1 and spy.kwargs["seed"] == seed
        assert model.predict_proba(X).shape == (len(X), 2)
        assert model.waznosc_.idxmax() == "sygnal"
    finally:
        modul_modeli.TabNetClassifier = oryginal


def test_powtarzalne_ziarna_pytorch_i_analiza_waznosci():
    ustaw_ziarna(734)
    a = torch.rand(5)
    ustaw_ziarna(734)
    b = torch.rand(5)
    assert torch.equal(a, b)
    assert ziarno_modelu([0, 1, 2]) == ziarno_modelu([0, 1, 2])
    assert ziarno_modelu([0, 1, 2]) != ziarno_modelu([0, 2, 2])

    X, y = _dane()
    builder = Budowa()
    original = modul_modeli.TabNetClassifier
    modul_modeli.TabNetClassifier = _TabNetTestDouble
    try:
        for z in range(2):
            builder([0, z, 0]).fit(X, y)
    finally:
        modul_modeli.TabNetClassifier = original
    wynik = analiza.waznosc_cech([Model(config.WYNIK_GLOWNY, PROFIL, builder)])
    assert len(wynik) == X.shape[1] and (wynik["dopasowań"] == 2).all()
    assert wynik.iloc[0]["cecha"] == "sygnal"
    assert abs(wynik["udział ważności"].sum() - 1.0) < 1e-12


def test_rzeczywiste_dopasowanie_z_wczesnym_zatrzymaniem():
    X, y = _dane(n=240)
    ustawienia = {k: getattr(config, k) for k in ("MAX_EPOCHS", "PATIENCE", "BATCH_SIZE", "VIRTUAL_BATCH_SIZE")}
    config.MAX_EPOCHS, config.PATIENCE = 3, 2
    config.BATCH_SIZE, config.VIRTUAL_BATCH_SIZE = 64, 16
    try:
        model = TabNet(config.TABNET, 8, weights=1).fit(X, y)
        p = model.predict_proba(X)
        p_repeat = TabNet(config.TABNET, 8, weights=1).fit(X, y).predict_proba(X)
        assert p.shape == (len(X), 2) and np.isfinite(p).all()
        assert np.allclose(p.sum(axis=1), 1.0)
        assert len(model.waznosc_) == X.shape[1] and np.isfinite(model.waznosc_).all()
        assert np.array_equal(p, p_repeat), "te same ziarno nie odtworzyło predykcji TabNet"
    finally:
        for klucz, wartosc in ustawienia.items():
            setattr(config, klucz, wartosc)


def test_budowa_i_wersje_zaleznosci():
    model = Budowa()([0, 1, 2])
    assert model.ziarno == ziarno_modelu([0, 1, 2])
    wymagane = {
        "pytorch-tabnet==4.1.0",
        "torch==2.5.1",
    }
    requirements = (Path(__file__).resolve().parents[3] / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert wymagane <= set(requirements)


def test_zapisane_wyniki_bez_id_i_z_20_dopasowaniami():
    wyniki = Path(__file__).resolve().parents[1] / "results"
    if not (wyniki / "opis.json").exists():
        print("    [pominięty] brak wyników TabNet: uruchom python 3-modelowanie/tabnet/uruchom.py")
        return
    for plik in wyniki.glob("*.csv"):
        assert "patient_id" not in pd.read_csv(plik, nrows=1).columns, f"{plik.name}: identyfikator pacjenta"
    assert not list(wyniki.rglob("*.parquet")), "predykcje pacjentów mają być poza results/"
    miary = pd.read_csv(wyniki / "miary_przebiegow.csv")
    assert (miary.groupby("model").size() == 20).all()
    assert (miary.groupby("model")["ziarno"].nunique() == 5).all()
    waznosc = pd.read_csv(wyniki / "waznosc_cech.csv")
    assert (waznosc.groupby("model")["dopasowań"].first() == 20).all()
    from ocena.przebieg import wyniki_ziaren
    assert (wyniki_ziaren(miary).groupby("model").size() == 5).all()
    assert set(pd.read_csv(wyniki / "sprawdzian.csv")["werdykt"]) <= {
        "pobija", "nie pobija", "nierozstrzygnięte"}


if __name__ == "__main__":
    testy = [(nazwa, fn) for nazwa, fn in dict(globals()).items() if nazwa.startswith("test_")]
    bledy = 0
    for nazwa, fn in testy:
        try:
            fn()
            print(f"  OK   {nazwa}")
        except AssertionError as e:
            bledy += 1
            print(f"  BŁĄD {nazwa}: {e}")
    print(f"\n{len(testy) - bledy}/{len(testy)} testów przeszło")
    sys.exit(1 if bledy else 0)
