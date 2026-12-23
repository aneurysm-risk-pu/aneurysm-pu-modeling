"""
Testy pliku dla etapu 3 (etap2/dane_do_modeli.py): data/processed/dane_do_modeli.parquet.

Bez tego pliku testy są pomijane. Uruchomienie z katalogu głównego: python 2-foldy/tests/test_dane_do_modeli.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import etap2  # noqa: E402
from etap2 import config  # noqa: E402

DANE = pd.read_parquet(config.DANE_DO_MODELI) if config.DANE_DO_MODELI.exists() else None


def test_kazdy_pacjent_raz_w_ukladzie_i_bez_foldu_testowego():
    assert not DANE.duplicated(["fold_oceny", "pacjent"]).any()
    assert set(DANE["fold"]) == set(DANE["fold_oceny"]) == set(range(config.LICZBA_FOLDOW - 1))
    assert config.KOL_PACJENT not in DANE.columns


def test_w_kazdym_foldzie_ukryty_jest_ten_sam_odsetek_chorych():
    for ziarno in config.ZIARNA_UKRYWANIA:
        ukryty = DANE[f"ukryty_{ziarno}"]
        assert DANE.loc[ukryty, "chory"].all(), "ukryty pacjent, który nie jest chory"
        for _, fold in DANE.groupby(["fold_oceny", "fold"]):
            assert fold[f"ukryty_{ziarno}"].sum() == round(config.UDZIAL_UKRYTYCH * fold["chory"].sum())


def test_cechy_sa_takie_jak_w_profilu_i_bez_brakow():
    trening, ocena = etap2.wczytaj_profil("roboczy_0")
    profil = pd.concat([trening, ocena]).sort_index()
    wiersze = DANE[DANE["fold_oceny"] == 0].sort_values("pacjent")
    assert not DANE.isna().any().any()
    assert (abs(wiersze[profil.columns].to_numpy() - profil.to_numpy()) < 1e-9).all()


if __name__ == "__main__":
    if DANE is None:
        print("[pominięte] brak pliku z danymi: uruchom python 2-foldy/uruchom.py")
        sys.exit()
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
