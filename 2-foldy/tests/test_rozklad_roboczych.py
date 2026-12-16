"""
Testy porównania foldów roboczych (2-foldy/rozklad_roboczych.py).

Na danych syntetycznych: fold testowy nie bierze udziału w rachunku, SMD ma znane wartości, losowy
przydział zachowuje liczebności warstw w foldach. Ostatni test sprawdza zapisany plik wyników: same liczby
zbiorcze, bez foldu testowego; bez pliku jest pomijany.

Uruchomienie z katalogu głównego: python 2-foldy/tests/test_rozklad_roboczych.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rozklad_roboczych as rr  # noqa: E402
from etap2 import config  # noqa: E402

P, R, D, E = config.KOL_PACJENT, config.KOL_REKORD, config.KOL_DATA, config.KOL_ETYKIETA


def dane(n_pac=1000, liczba_foldow=5, seed=0):
    """Rekordy i przydział; pacjenci foldu testowego mają skrajne wartości, żeby ich udział był widoczny."""
    rng = np.random.default_rng(seed)
    przydzial = pd.Series(np.arange(1, n_pac + 1) % liczba_foldow, index=np.arange(1, n_pac + 1), name="fold")
    test = liczba_foldow - 1
    wiersze = []
    for p in przydzial.index:
        chory = int(p % 7 == 0)  # chorzy we wszystkich foldach
        start = pd.Timestamp("2014-01-01") if chory and rng.random() < 0.8 else pd.Timestamp("2020-06-01")
        wiek = 500.0 if przydzial[p] == test else float(rng.normal(55, 15))
        plec = int(rng.random() < 0.5)
        for k in range(int(rng.integers(1, 4))):
            wiersze.append({P: p, R: f"{p}-{k}", D: start + pd.Timedelta(days=7 * k), E: chory,
                            "patient_age": wiek, "patient_sex": plec})
    return pd.DataFrame(wiersze), przydzial


class TestRozkladRoboczych(unittest.TestCase):
    def test_fold_testowy_pominiety(self):
        rekordy, przydzial = dane()
        pac = rr.pacjenci_robocze(rekordy, przydzial)
        self.assertEqual(set(pac["fold"]), {0, 1, 2, 3})
        self.assertEqual(len(pac), int((przydzial < 4).sum()))
        self.assertLess(pac["wiek"].max(), 500.0)

    def test_smd_znane_wartosci(self):
        a = np.array([0.0, 2.0])
        b = np.array([2.0, 4.0])
        self.assertAlmostEqual(rr.smd(a, b, "ciągła"), -2.0 / np.sqrt(2.0))
        self.assertAlmostEqual(rr.smd(a, a, "ciągła"), 0.0)
        self.assertAlmostEqual(rr.smd(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]), "udział"),
                               0.25 / np.sqrt((0.25 + 0.1875) / 2))

    def test_losowy_przydzial_zachowuje_warstwy(self):
        rekordy, przydzial = dane()
        pac = rr.pacjenci_robocze(rekordy, przydzial)
        fold = rr.losowy_przydzial(pac, np.random.default_rng(1))
        przed = pd.crosstab(pac["warstwa"], pac["fold"])
        po = pd.crosstab(pac["warstwa"], fold)
        self.assertTrue((przed.to_numpy() == po.to_numpy()).all())
        self.assertFalse((fold == pac["fold"].to_numpy()).all())

    def test_tabela_na_danych_syntetycznych(self):
        rekordy, przydzial = dane()
        pac = rr.pacjenci_robocze(rekordy, przydzial)
        t = rr.tabela(pac, losowania=20)
        self.assertEqual(set(t["grupa"]), set(rr.GRUPY))
        self.assertTrue(t["udział losowań z większym |SMD|"].between(0, 1).all())

    def test_zapisany_plik(self):
        plik = config.WYNIKI / "rozklad_roboczych.csv"
        if not plik.exists():
            self.skipTest("brak 2-foldy/results/rozklad_roboczych.csv: uruchom python 2-foldy/rozklad_roboczych.py")
        t = pd.read_csv(plik)
        self.assertNotIn(P, t.columns)
        self.assertFalse(t.astype(str).apply(lambda k: k.str.contains("fold 4")).any().any())
        self.assertEqual(set(t["grupa"]), set(rr.GRUPY))


if __name__ == "__main__":
    unittest.main(verbosity=2)
