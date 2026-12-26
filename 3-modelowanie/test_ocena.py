"""
Testy wspólnej oceny na małych, wymyślonych danych.

Uruchomienie z katalogu głównego: python 3-modelowanie/test_ocena.py
"""

import numpy as np
import pandas as pd

from ocena import LISTY, ilu_w_czolowce, podsumuj, podziel, porownaj, recall, recall_5, ucz_i_ocen


def wymyslone_dane():
    """Cztery foldy po 100 pacjentów: 80 KOR i 20 chorych, z których 6 jest ukrytych na każdej liście."""
    los = np.random.default_rng(0)
    pacjenci = pd.DataFrame({"pacjent": range(400), "fold": np.repeat([0, 1, 2, 3], 100)})
    pacjenci["chory"] = pacjenci["pacjent"] % 100 >= 80
    pacjenci["z_lat_2020_2021"] = ~pacjenci["chory"] | (pacjenci["pacjent"] % 2 == 0)      # KOR i co drugi chory
    for lista in LISTY:
        ukryci = [los.choice(range(100 * fold + 80, 100 * fold + 100), 6, replace=False) for fold in range(4)]
        pacjenci[f"ukryty_{lista}"] = pacjenci["pacjent"].isin(np.concatenate(ukryci))
    pacjenci["badanie"] = los.normal(size=400) + pacjenci["chory"]
    return pd.concat([pacjenci.assign(fold_oceny=fold) for fold in range(4)], ignore_index=True)


class Podgladacz:
    """Udaje model: zapamiętuje, na czym się uczył, a jako wynik zwraca wartość badania."""

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict_proba(self, X):
        return np.column_stack([-X["badanie"], X["badanie"]])

    def __sklearn_clone__(self):
        return Podgladacz()


def test_liczenie_w_czolowce():
    wynik = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    ukryty = np.array([True, False, False, True, False, False, False, False, False, False])
    assert ilu_w_czolowce(wynik, ukryty, 20) == 1      # dwa pierwsze miejsca: jeden ukryty
    assert ilu_w_czolowce(wynik, ukryty, 40) == 2      # cztery pierwsze miejsca: obaj


def test_remis_na_granicy_liczy_sie_ulamkowo():
    wynik = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    ukryty = np.array([False, True, False, False, False, False, False, False, False, False])
    assert ilu_w_czolowce(wynik, ukryty, 20) == 0.25   # drugie miejsce dzieli czterech pacjentów


def test_model_nie_widzi_foldu_oceny_ani_ukrytych_chorych():
    dane = wymyslone_dane()
    wyniki, model = ucz_i_ocen(Podgladacz(), dane[dane["fold_oceny"] == 2], ["badanie"], fold=2, lista=0)
    uczenie = dane.loc[model.X.index]
    assert set(uczenie["fold"]) == {0, 1, 3}
    assert (model.y == (uczenie["chory"] & ~uczenie["ukryty_0"])).all()
    assert model.y.sum() == 3 * (20 - 6)               # tylu chorych widzi model
    assert len(wyniki) == 80 + 6 and wyniki["ukryty"].sum() == 6


def test_idealny_ranking_daje_100_procent():
    dane = wymyslone_dane()
    wyniki = pd.concat([ucz_i_ocen(Podgladacz(), dane[dane["fold_oceny"] == fold], ["badanie"], fold, lista)[0]
                        for fold in range(4) for lista in LISTY])
    idealne = wyniki.assign(wynik=wyniki["ukryty"].astype(float))
    assert recall(podziel(idealne), procent=7) == 100
    assert podsumuj(idealne)["AUC"] == 1
    assert (porownaj(idealne, idealne, dane, losowan=20).loc["różnica"] == 0).all()


def test_osobno_chorzy_z_innych_lat_i_z_lat_2020_2021():
    # Ranking: dwóch chorych z innych lat na górze, potem 96 pacjentów KOR, a na dole dwóch chorych z lat 2020-2021.
    wyniki = pd.DataFrame({
        "lista": 0, "fold": 0, "pacjent": range(100), "wynik": np.arange(100, 0, -1),
        "ukryty": [True] * 2 + [False] * 96 + [True] * 2,
        "z_lat_2020_2021": [False] * 2 + [True] * 98,
    })
    tabela = podsumuj(wyniki)
    assert tabela["R@5%"] == 50                        # dwóch z czterech
    assert tabela["R@5% inne lata"] == 100
    assert tabela["R@5% lata 2020-2021"] == 0


def test_miara_do_strojenia():
    X = pd.DataFrame({"badanie": np.arange(100.0)})
    y = np.zeros(100, dtype=int)
    y[[99, 98, 10, 20]] = 1                            # dwóch z czterech chorych jest w górnych 5%
    assert recall_5(Podgladacz(), X, y) == 0.5


if __name__ == "__main__":
    for nazwa, test in list(globals().items()):
        if nazwa.startswith("test_"):
            test()
            print("OK", nazwa)
