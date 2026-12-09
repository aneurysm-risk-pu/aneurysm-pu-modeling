"""
Testy części „ocena” etapu 3: etykieta treningu, pula oceny i cechy kontroli na małych danych syntetycznych
oraz przebieg na zamrożonych wynikach etapu 2 (pomijany, jeśli ich nie ma).

Uruchomienie z katalogu głównego: python 3-modelowanie/tests/test_przebieg.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import etap3  # noqa: E402,F401  (dodaje 2-foldy do ścieżki)
import etap2  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap3.dane import etykieta_treningu, pula_oceny  # noqa: E402
from etap3.kontrole import KONTROLE, LOSOWY, Model, regresja, zestawy_cech  # noqa: E402
from etap3.przebieg import przebieg, przewaga, wyniki_ziaren  # noqa: E402

# 8 pacjentów: 1-3 KOR, 4-8 chorzy; ukryci: 5 (trening) i 8 (ocena).
ETYKIETA = pd.Series([0, 0, 0, 1, 1, 1, 1, 1], index=range(1, 9))
UKRYCI = {5, 8}


def test_etykieta_treningu_ukryci_jako_nieoznaczeni():
    trening = pd.Index([1, 2, 4, 5, 6])
    y = etykieta_treningu(trening, ETYKIETA, UKRYCI)
    assert y.to_dict() == {1: 0, 2: 0, 4: 1, 5: 0, 6: 1}, "ukryty chory ma mieć 0, widoczny 1, KOR 0"


def test_pula_oceny_to_kor_i_ukryci():
    ocena = pd.Index([3, 7, 8])
    assert list(pula_oceny(ocena, ETYKIETA, UKRYCI)) == [3, 8], "widoczny chory (7) nie wchodzi do puli"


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


def test_przebieg_na_zamrozonych_wynikach_etapu_2():
    """Losowy ranking i model na profilu: pula to KOR i ukryci foldu oceny, losowy ranking daje około q,
    a przewaga modelu nad samym sobą wynosi zero."""
    try:
        etap2.wczytaj_ukrytych()
        etap2.wczytaj_profil(etap2.uklady(etap2.wczytaj_rekordy())[0].nazwa)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"    [pominięty] brak zamrożonych wyników etapu 2: {e}")
        return
    profil = Model("regresja (profil)", "profil", lambda ziarno: regresja())
    m, predykcje, opis = przebieg([LOSOWY, profil])
    ukryci = etap2.wczytaj_ukrytych()
    przydzial, _ = etap2.wczytaj_przydzial()
    assert int(przydzial.max()) not in set(przydzial.reindex(predykcje[config2.KOL_PACJENT]))
    for (model, z, uklad), g in predykcje.groupby(["model", "ziarno", "uklad"]):
        fold = int(uklad.split("_")[1])
        ukr = set(ukryci.loc[(ukryci["seed"] == z) & (ukryci["fold"] == fold), config2.KOL_PACJENT])
        assert ukr <= set(g[config2.KOL_PACJENT]), f"{model}, {uklad}, ziarno {z}: brak ukrytego w puli"
    z = wyniki_ziaren(m)
    assert abs(z.loc[z["model"] == LOSOWY.nazwa, "R@5%"].mean() - 0.05) < 0.02
    assert (przewaga(z, profil.nazwa, profil.nazwa).abs() < 1e-12).all().all()
    assert opis["etap2"]["regula_profilu"] == "mediana"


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
