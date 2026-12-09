"""
Testy modeli kontrolnych: cechy skrótów nie zależą od etykiety i nie zawierają wyników badań,
a lista kontroli ma każdy zestaw z regresją i z HGB.

Uruchomienie z katalogu głównego: python 3-modelowanie/kontrole/tests/test_kontrole.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import kontrole  # noqa: E402,F401
from etap2 import config as config2  # noqa: E402
from kontrole.cechy import ZESTAWY, zestawy_cech  # noqa: E402
from kontrole.modele import KONTROLE, dla_metody, hgb  # noqa: E402
from ocena.przebieg import LOSOWY  # noqa: E402


def _rekordy():
    return pd.DataFrame({
        config2.KOL_PACJENT: [1, 1, 2, 3], config2.KOL_REKORD: ["a", "b", "c", "d"],
        config2.KOL_DATA: pd.to_datetime(["2020-01-06", "2021-03-01", "2015-06-01", "2020-07-01"]),
        config2.KOL_ETYKIETA: [0, 0, 1, 0], "patient_age": [60, 61, 50, 70], "patient_sex": [1, 1, 0, 0],
        "HGB": [13.0, np.nan, 12.0, 14.0], "CRP": [np.nan, np.nan, 5.0, 1.0]})


def test_cechy_kontroli_nie_zaleza_od_etykiety():
    rek = _rekordy()
    a = zestawy_cech(rek)
    b = zestawy_cech(rek.assign(**{config2.KOL_ETYKIETA: 1 - rek[config2.KOL_ETYKIETA]}))
    for nazwa in a:
        pd.testing.assert_frame_equal(a[nazwa], b[nazwa])
    assert a["liczba badań"].loc[1, "n_rek"] == 2
    assert a["wzorzec braków"].loc[1, "HGB"] == 0.5 and a["wzorzec braków"].loc[1, "CRP"] == 0.0
    assert abs(a["okres badań"].loc[2, "pierwsze"] - (2015 + 151 / 365.25)) < 1e-9


def test_wszystkie_skroty_to_cztery_zestawy_razem():
    z = zestawy_cech(_rekordy())
    s = z["wszystkie skróty"]
    oczekiwane = (list(z["wiek i płeć"].columns) + ["n_rek", "pierwsze", "ostatnie"]
                  + [f"braki: {c}" for c in z["wzorzec braków"].columns])
    assert list(s.columns) == oczekiwane and s.columns.is_unique
    assert s.loc[1, "braki: HGB"] == 0.5 and s.loc[1, "patient_age"] == 60.5


def test_kontrole_nie_widza_wynikow_badan():
    """Żadna kontrola nie bierze profilu pacjenta (wyników badań po imputacji)."""
    assert all(m.cechy != "profil" for m in KONTROLE)
    assert KONTROLE[0] is LOSOWY and LOSOWY.cechy is None


def test_kazdy_zestaw_obiema_metodami():
    nazwy = [m.nazwa for m in KONTROLE]
    assert len(nazwy) == len(set(nazwy)) == 1 + 2 * len(ZESTAWY)
    for z in ZESTAWY:
        assert f"kontrola: {z} (regresja)" in nazwy and f"kontrola: {z} (HGB)" in nazwy
    assert [m.cechy for m in dla_metody("x", hgb)] == list(ZESTAWY)


def test_wartosci_cech_skrotow_bez_wynikow_badan():
    """Wzorzec braków mówi tylko, czy badanie zrobiono (0–1), nie jaki był wynik."""
    rek = _rekordy()
    z = zestawy_cech(rek.assign(HGB=rek["HGB"] * 100, CRP=rek["CRP"] - 7))
    pd.testing.assert_frame_equal(z["wzorzec braków"], zestawy_cech(rek)["wzorzec braków"])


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
