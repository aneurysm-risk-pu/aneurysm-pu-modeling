"""
Testy regresji na profilu pacjenta: ustawienia wyniku głównego są takie jak w kontrolach z regresją, każdy
wariant zmienia jedno ustawienie, współczynniki są po standaryzacji, a kontrola numeryczna działa. Na danych
syntetycznych; ostatni test sprawdza zapisane wyniki (pomijany, jeśli ich nie ma).

Uruchomienie z katalogu głównego: python 3-modelowanie/regresja/tests/test_regresja.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import regresja  # noqa: E402,F401  (dodaje 2-foldy do ścieżki)
from etap2 import config as config2  # noqa: E402
from kontrole import modele as kontrole  # noqa: E402
from ocena import config as config_oceny  # noqa: E402
from ocena.przebieg import PROFIL, Model  # noqa: E402
from regresja import analiza, config  # noqa: E402
from regresja.modele import Budowa, modele, nazwa_profilu  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1]


def _dane(n=3000, ziarno=0):
    """Cechy: a podnosi szansę etykiety 1, c ją obniża, b to szum w dużej skali (×1000)."""
    rng = np.random.default_rng(ziarno)
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": 1000 * rng.standard_normal(n), "c": rng.standard_normal(n)})
    logit = -3 + 2.0 * X["a"] - 1.0 * X["c"]
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), index=X.index)
    return X, y


def test_wynik_glowny_to_ustawienia_kontroli_z_regresja():
    assert config.REGRESJA == kontrole.REGRESJA
    model = Budowa()(None).named_steps["model"].get_params()
    assert model == kontrole.regresja().named_steps["model"].get_params()
    assert model["penalty"] == "l2" and model["C"] == 1.0 and model["solver"] == "lbfgs"
    assert model["class_weight"] is None
    assert [nazwa for nazwa, _ in Budowa()(None).steps] == ["standaryzacja", "model"]


def test_kazdy_wariant_zmienia_jedno_ustawienie():
    assert len(config.WARIANTY) == len(set(config.WARIANTY)) and config.WYNIK_GLOWNY not in config.WARIANTY
    for nazwa, zmiana in config.WARIANTY.items():
        assert len(zmiana) == 1 and set(zmiana) <= {"regresja", "profil"}, nazwa
        (rodzaj, ustawienia), = zmiana.items()
        assert len(ustawienia) == 1, f"{nazwa}: zmienia więcej niż jedno ustawienie"
        if rodzaj == "regresja":
            assert {**config.REGRESJA, **ustawienia} != config.REGRESJA, f"{nazwa}: to wynik główny"
    zmiany = [z for zmiana in config.WARIANTY.values() for z in zmiana.values()]
    assert sorted(z["C"] for z in zmiany if "C" in z) == [0.01, 0.1, 10.0]
    assert {"class_weight": "balanced"} in zmiany and {"regula": "pierwszy_rekord"} in zmiany
    assert {"zestaw": config.ZESTAW_BEZ_NEUT_NRBC} in zmiany


def test_lista_modeli_i_warianty_profilu():
    lista, profile = modele()
    assert [m.nazwa for m in lista] == [config.WYNIK_GLOWNY] + list(config.WARIANTY)
    assert lista[0].cechy == PROFIL and lista[0].budowa.parametry == config.REGRESJA
    assert profile == {nazwa_profilu({"regula": "pierwszy_rekord"}): {"regula": "pierwszy_rekord"},
                       nazwa_profilu({"zestaw": config.ZESTAW_BEZ_NEUT_NRBC}): {"zestaw": config.ZESTAW_BEZ_NEUT_NRBC}}
    assert PROFIL not in profile
    for m in lista:
        assert m.cechy == PROFIL or m.cechy in profile
        zmiana = config.WARIANTY.get(m.nazwa, {}).get("regresja", {})
        assert m.budowa.parametry == {**config.REGRESJA, **zmiana}
    assert config.KONTROLA_TA_SAMA_METODA in [k.nazwa for k in kontrole.KONTROLE]
    assert config.KONTROLA_TA_SAMA_METODA == f"kontrola: wszystkie skróty ({config.METODA})"


def test_zestaw_bez_neut_nrbc():
    kolumny = config2.META + ["patient_age", "patient_sex", "HGB", "NEUT", "%NEUT", "NRBC", "%NRBC", "IG"]
    rekordy = pd.DataFrame(columns=kolumny)
    assert analiza.cechy_bez_neut_nrbc(rekordy) == ["patient_age", "patient_sex", "HGB", "IG"]
    assert set(config.BEZ_POMIARU_PRZED_2016) <= set(config.CECHY_CZESCI_LAT)


def test_wspolczynniki_po_standaryzacji():
    """Współczynnik cechy nie zależy od jej skali (b ×1000), a ranga i znak odpowiadają danym."""
    X, y = _dane()
    m = Model("x", PROFIL, Budowa())
    for ziarno in range(3):
        m.budowa([0, ziarno, 0]).fit(X, y)
    X2 = X.assign(b=X["b"] / 1000)
    m2 = Model("x/1000", PROFIL, Budowa())
    m2.budowa([0, 0, 0]).fit(X2, y)
    w = analiza.wspolczynniki([m, m2]).set_index(["model", "cecha"])
    assert w.loc[("x", "a"), "ranga"] == 1 and w.loc[("x", "a"), "średnia"] > 0
    assert w.loc[("x", "c"), "ranga"] == 2 and w.loc[("x", "c"), "średnia"] < 0
    assert w.loc[("x", "a"), "znak stały"] and w.loc[("x", "a"), "dopasowań"] == 3
    assert abs(w.loc[("x", "b"), "średnia"] - w.loc[("x/1000", "b"), "średnia"]) < 1e-6
    assert analiza.iteracje([m]) == {"x": max(p.named_steps["model"].n_iter_[0] for _, p in m.budowa.zbudowane)}


def test_kontrola_numeryczna_zgodna_z_innym_solverem():
    X, y = _dane(n=20000)
    X_oc, y_oc = _dane(n=5000, ziarno=1)
    w = analiza.kontrola_numeryczna(X, y, X_oc, ukryci=y_oc.to_numpy() == 1)
    assert w["wszystko skończone"]
    assert w["max |Δ p| lbfgs − newton-cholesky"] < 1e-3
    assert w["max |X·w przez BLAS − einsum|"] < 1e-9
    assert w["wspólna część górnych 5%"] > 0.95
    assert abs(w["R@5% lbfgs"] - w["R@5% newton-cholesky"]) < 0.02


def test_zapisane_wyniki_bez_identyfikatorow_i_z_ustawieniami_z_config():
    wyniki, predykcje = config_oceny.katalogi(FOLDER)
    if not (wyniki / "opis.json").exists():
        print("    [pominięty] brak wyników regresji: uruchom python 3-modelowanie/regresja/uruchom.py")
        return
    for plik in wyniki.glob("*.csv"):
        assert config2.KOL_PACJENT not in pd.read_csv(plik, nrows=1).columns, f"{plik.name}: identyfikator pacjenta"
    assert not list(wyniki.glob("*.parquet")), "predykcje dla pacjentów mają być poza results/"
    opis = json.loads((wyniki / "opis.json").read_text(encoding="utf-8"))
    u = opis["ustawienia_modeli"]
    assert u["regresja"] == config.REGRESJA and u["warianty"] == config.WARIANTY
    assert u["data_zapisu"] == config.DATA_ZAPISU and opis["modele"] == [config.WYNIK_GLOWNY] + list(config.WARIANTY)
    s = pd.read_csv(wyniki / "sprawdzian.csv")
    assert set(s["model"]) == set(opis["modele"]) and set(s["werdykt"]) <= {"pobija", "nie pobija", "nierozstrzygnięte"}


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
