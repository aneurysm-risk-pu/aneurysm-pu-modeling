"""Testy LightGBM na danych syntetycznych. Uruchom z katalogu głównego repo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kontrole import modele as kontrole  # noqa: E402
from ocena.przebieg import PROFIL  # noqa: E402
from regresja.modele import nazwa_profilu  # noqa: E402
from lgbm import analiza, config  # noqa: E402
from lgbm.modele import LightGBM, Budowa, modele, parametry, ziarno_modelu  # noqa: E402


def _dane(n=500, ziarno=11):
    rng = np.random.default_rng(ziarno)
    X = pd.DataFrame({
        "INR": rng.normal(size=n),
        "braki: HGB": rng.normal(size=n),
        "sygnal": rng.normal(size=n),
    })
    X.loc[rng.random(n) < 0.1, "braki: HGB"] = np.nan
    y = pd.Series((X["sygnal"].fillna(0) + rng.normal(size=n) * 0.5 > 0.7).astype(int))
    return X, y


def test_ustawienia_i_lista_modeli():
    assert config.LGBM["n_estimators"] == kontrole.HGB["max_iter"] == 300
    assert config.LGBM["learning_rate"] == kontrole.HGB["learning_rate"] == 0.05
    assert config.LGBM["deterministic"] and config.LGBM["force_col_wise"] and config.LGBM["n_jobs"] == 1
    requirements = (Path(__file__).resolve().parents[3] / "requirements.txt").read_text(
        encoding="utf-8").splitlines()
    assert "lightgbm==4.6.0" in requirements
    assert config.KONTROLA_TA_SAMA_METODA == "kontrola: wszystkie skróty (LightGBM)"
    assert len(config.WARIANTY) == len(set(config.WARIANTY))
    for nazwa, zmiana in config.WARIANTY.items():
        assert len(zmiana) == 1, nazwa
        if "lgbm" in zmiana:
            assert parametry(zmiana["lgbm"]) != config.LGBM

    lista, profile = modele()
    nazwy = [m.nazwa for m in lista]
    assert nazwy == [config.WYNIK_GLOWNY] + list(config.WARIANTY) + [config.KONTROLA_TA_SAMA_METODA]
    assert lista[0].cechy == PROFIL and lista[0].budowa.parametry == config.LGBM
    assert lista[-1].cechy == config.ZESTAW_KONTROLI and lista[-1].budowa.parametry == config.LGBM
    assert profile == {
        nazwa_profilu({"regula": "pierwszy_rekord"}): {"regula": "pierwszy_rekord"},
        nazwa_profilu({"zestaw": "34_bez_NEUT_NRBC"}): {"zestaw": "34_bez_NEUT_NRBC"},
    }


def test_model_powtarzalny_obsluguje_braki_i_nazwy_kontroli():
    X, y = _dane()
    p = {**config.LGBM, "n_estimators": 30, "num_leaves": 7, "min_child_samples": 5}
    a = LightGBM(p, ziarno=19).fit(X, y)
    b = LightGBM(p, ziarno=19).fit(X, y)
    pred = a.predict_proba(X)
    assert pred.shape == (len(X), 2) and np.isfinite(pred).all()
    assert np.allclose(pred.sum(axis=1), 1.0)
    assert np.array_equal(pred, b.predict_proba(X))
    assert a.zysk_.idxmax() == "sygnal" and abs(a.zysk_.sum() - 1.0) < 1e-12


def test_model_sprawdza_kolejnosc_cech():
    X, y = _dane(n=100)
    p = {**config.LGBM, "n_estimators": 5, "min_child_samples": 2}
    model = LightGBM(p).fit(X, y)
    try:
        model.predict_proba(X[["sygnal", "INR", "braki: HGB"]])
    except ValueError as e:
        assert "innej kolejności" in str(e)
    else:
        raise AssertionError("zmieniona kolejność cech powinna zakończyć się błędem")


def test_ziarna_i_waznosc_cech():
    assert ziarno_modelu([0, 1, 2]) == ziarno_modelu([0, 1, 2])
    assert ziarno_modelu([0, 1, 2]) != ziarno_modelu([0, 2, 2])
    X, y = _dane()
    builder = Budowa({"n_estimators": 20, "min_child_samples": 5})
    for z in range(2):
        builder([0, z, 0]).fit(X, y)
    from ocena.przebieg import Model
    waznosc = analiza.waznosc_cech([Model(config.WYNIK_GLOWNY, PROFIL, builder)])
    sygnal = waznosc[waznosc["cecha"] == "sygnal"].iloc[0]
    assert sygnal["ranga zysku"] == 1 and sygnal["dopasowań"] == 2
    assert abs(waznosc["udział zysku"].sum() - 1.0) < 1e-12
    assert waznosc.loc[waznosc["cecha"] == "INR", "skrót okresu badań"].iloc[0] != ""


def test_zapisane_wyniki_bez_id_i_z_20_dopasowaniami():
    folder = Path(__file__).resolve().parents[1]
    wyniki = folder / "results"
    if not (wyniki / "opis.json").exists():
        print("    [pominięty] brak wyników LightGBM: uruchom python 3-modelowanie/lgbm/uruchom.py")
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
