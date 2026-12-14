"""
Testy sprawdzianu 2 na danych syntetycznych: ustawienia zgodne z zapisem, pula „wszyscy chorzy” liczy także
widocznych chorych foldu oceny, a pula „ukryci chorzy” tylko ukrytych; wynik główny to średnia różnic par;
fold testowy zatrzymuje przebieg. Ostatni test sprawdza zapisane wyniki (pomijany, jeśli ich nie ma).

Uruchomienie z katalogu głównego: python 3-modelowanie/sprawdzian2/tests/test_sprawdzian2.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xgb import srodowisko  # noqa: E402

srodowisko.przygotuj()

from kontrole.modele import REGRESJA  # noqa: E402
from ocena.sprawdzian import bootstrap_okna  # noqa: E402
from sprawdzian2 import config, modele  # noqa: E402

WYNIKI = Path(__file__).resolve().parents[1] / "results"


def tabela_pacjentow(n_kor=40):
    """Dwa foldy: w każdym n_kor KOR i dwóch chorych w oknie (ukryty i widoczny) oraz jeden KOR poza oknem."""
    wiersze, pid = [], 0
    for fold in (0, 1):
        for etykieta, w_oknie in [(0, True)] * n_kor + [(1, True), (1, True), (0, False)]:
            wiersze.append({"patient_id": pid, "fold": fold, "label": etykieta, "w_oknie": w_oknie})
            pid += 1
    return pd.DataFrame(wiersze).set_index("patient_id")


class TestUstawien(unittest.TestCase):
    def test_zapis(self):
        self.assertEqual(config.DATA_ZAPISU, "2026-12-14")
        self.assertEqual(config.REGRESJA, REGRESJA)
        self.assertEqual(config.WEZLY, (0.1, 0.5, 0.9))
        self.assertEqual(config.PULA_GLOWNA, "wszyscy chorzy")
        self.assertEqual(config.OKNO_GLOWNE, "co najmniej połowa")

    def test_pary_maja_wspolna_budowe(self):
        lista = modele.modele()
        self.assertEqual(len(lista), 2 * len(config.PARY_GLOWNE))
        for i in range(0, len(lista), 2):
            (_, zk, bk), (_, zm, bm) = lista[i], lista[i + 1]
            self.assertEqual((zk, zm), ("skróty", "razem"))
            self.assertIs(bk, bm)


class TestPuli(unittest.TestCase):
    def setUp(self):
        self.pac = tabela_pacjentow()
        chorzy = self.pac.index[self.pac["label"] == 1]
        self.ukryty = [chorzy[0], chorzy[2]]           # w każdym foldzie pierwszy chory ukryty, drugi widoczny
        self.ukryci = pd.DataFrame({"seed": 0, "patient_id": self.ukryty})
        okno = self.pac.index[self.pac["w_oknie"]]
        # Model stawia widocznych chorych najwyżej, a ukrytych najniżej.
        wynik = pd.Series(0.5, index=okno)
        wynik[[chorzy[1], chorzy[3]]] = 1.0
        wynik[self.ukryty] = 0.0
        self.pred = pd.DataFrame({"model": "m", "ziarno": 0, "patient_id": okno, "wynik": wynik.to_numpy(),
                                  "uklad": [f"roboczy_{f}" for f in self.pac.loc[okno, "fold"]]})

    def test_wszyscy_chorzy(self):
        tab = modele.wszyscy_chorzy(self.pac, self.ukryci)
        self.assertEqual(set(tab["patient_id"]), set(self.pac.index[self.pac["label"] == 1]))
        punkt, _ = bootstrap_okna(self.pred, ["m"], self.pac, tab, liczba=3)
        self.assertAlmostEqual(punkt[0], 0.5)            # widoczny w górnych 5%, ukryty na dnie

    def test_ukryci_chorzy(self):
        punkt, _ = bootstrap_okna(self.pred, ["m"], self.pac, self.ukryci, liczba=3)
        self.assertAlmostEqual(punkt[0], 0.0)            # widocznych nie ma w puli

    def test_wynik_glowny_to_srednia_par(self):
        pac, ukryci = self.pac, self.ukryci
        rng = np.random.default_rng(0)
        okno = pac.index[pac["w_oknie"]]
        pred = pd.concat([pd.DataFrame({"model": n, "ziarno": 0, "patient_id": okno, "wynik": rng.random(len(okno)),
                                        "uklad": [f"roboczy_{f}" for f in pac.loc[okno, "fold"]]})
                          for n, _, _ in modele.modele()])
        t = modele.ocena(pred, pac, ukryci, pac["w_oknie"], liczba=5)
        r = t["roznice"]
        for (okno_, pula), g in r.groupby(["okno", "pula"]):
            pary = g[~g["porównanie"].str.startswith("średnia")]["różnica"]
            glowny = g[g["porównanie"].str.startswith("średnia")]["różnica"].iloc[0]
            self.assertAlmostEqual(glowny, pary.mean())
        self.assertEqual(len(t["sprawdzian"]), 1)
        self.assertEqual(t["sprawdzian"].loc[0, "pula"], "wszyscy chorzy")


class TestFolduTestowego(unittest.TestCase):
    def test_fold_testowy_zatrzymuje(self):
        pac = tabela_pacjentow().assign(fold=4)
        rekordy = pd.DataFrame({"patient_id": pac.index})
        with self.assertRaises(PermissionError):
            modele.przebieg(rekordy, pac, pd.DataFrame(columns=["seed", "patient_id"]), fold_test=4)


class TestZapisanychWynikow(unittest.TestCase):
    @unittest.skipUnless((WYNIKI / "wyniki.csv").exists(), "brak zapisanych wyników")
    def test_bez_identyfikatorow(self):
        for plik in WYNIKI.glob("*.csv"):
            kolumny = set(pd.read_csv(plik, nrows=0).columns)
            self.assertFalse(kolumny & {"patient_id", "custom_id"}, plik.name)


if __name__ == "__main__":
    unittest.main()
