"""
Wyrównanie płci, wieku i liczby rekordów między foldami roboczymi (0–3). Uzupełnia rozklad_foldow.py,
który porównuje każdy fold tylko z foldem testowym. Z katalogu głównego repo:

    python 2-foldy/rozklad_roboczych.py

Fold testowy nie bierze tu udziału w żadnym rachunku: rekordy jego pacjentów są odrzucane zaraz po
wczytaniu, a okno dat liczy się z rekordów foldów roboczych.

Trzy porównania, osobno dla wszystkich pacjentów, KOR, chorych i chorych w oknie dat:
1. każda para foldów roboczych (6 par);
2. trening i ocena w każdym układzie roboczym (3 foldy wobec czwartego);
3. odniesienie losowe: ten sam rachunek po losowym przydziale foldów w obrębie warstw podziału (te same
   liczebności warstw w foldach, 1000 losowań, ziarno 0). Mówi, jakie różnice daje sam przypadek przy
   tej liczbie pacjentów.

Miara różnicy: standaryzowana różnica średnich (SMD). Obok testy jednorodności między foldami 0–3:
chi-kwadrat dla płci i Kruskal–Wallis dla wieku. Zapisuje tylko liczby zbiorcze do
2-foldy/results/rozklad_roboczych.csv. Nie zmienia przydziału ani list ukrytych.
"""

import sys
from itertools import combinations
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import etap2  # noqa: E402
from etap2.config import KOL_PACJENT, WYNIKI  # noqa: E402
from etap2.podzial import fold_testowy, sciezka_do_zapisu, tabela_pacjentow  # noqa: E402

PROG_SMD = 0.1
LOSOWANIA = 1000
ZIARNO = 0
ZMIENNE = {"wiek": "ciągła", "plec": "udział", "n_rek": "ciągła"}
GRUPY = ("wszyscy", "KOR", "chorzy", "chorzy w oknie dat")


def pacjenci_robocze(rekordy: pd.DataFrame, przydzial: pd.Series) -> pd.DataFrame:
    """Jeden wiersz na pacjenta foldów roboczych: fold, etykieta, warstwa, okno, płeć, wiek, liczba
    rekordów. Rekordy pacjentów foldu testowego odrzucamy przed jakimkolwiek rachunkiem."""
    test = fold_testowy(przydzial)
    robocze = przydzial.index[przydzial < test]
    rekordy = rekordy[rekordy[KOL_PACJENT].isin(robocze)]
    g = rekordy.groupby(KOL_PACJENT)
    plec = g["patient_sex"].agg(["min", "max"])
    assert (plec["min"] == plec["max"]).all(), "pacjent z różną płcią w rekordach"
    pac = tabela_pacjentow(rekordy).set_index(KOL_PACJENT)
    pac["plec"] = plec["min"]
    pac["wiek"] = g["patient_age"].median()
    pac["fold"] = przydzial.reindex(pac.index).astype(int)
    if (pac["fold"] >= test).any():
        raise PermissionError("fold testowy nie może brać udziału w porównaniu foldów roboczych")
    return pac


def maski(pac: pd.DataFrame) -> dict:
    return {
        "wszyscy": np.ones(len(pac), dtype=bool),
        "KOR": (pac["label"] == 0).to_numpy(),
        "chorzy": (pac["label"] == 1).to_numpy(),
        "chorzy w oknie dat": ((pac["label"] == 1) & pac["w_oknie"]).to_numpy(),
    }


def smd(a: np.ndarray, b: np.ndarray, rodzaj: str) -> float:
    """SMD jak w rozklad_foldow.py: różnica średnich przez pierwiastek ze średniej wariancji (dla udziału
    wariancja p(1 − p))."""
    if rodzaj == "udział":
        p1, p2 = a.mean(), b.mean()
        s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    else:
        s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def porownania(pac: pd.DataFrame, fold: np.ndarray) -> list:
    """(grupa, zmienna, porównanie, SMD) dla par foldów i dla trening wobec oceny w każdym układzie."""
    foldy = sorted(np.unique(fold))
    wynik = []
    for grupa, m in maski(pac).items():
        f = fold[m]
        for zm, rodzaj in ZMIENNE.items():
            x = pac[zm].to_numpy(dtype=float)[m]
            for a, b in combinations(foldy, 2):
                wynik.append((grupa, zm, f"fold {a} wobec fold {b}", smd(x[f == a], x[f == b], rodzaj)))
            for o in foldy:
                wynik.append((grupa, zm, f"trening wobec oceny (ocena: fold {o})",
                              smd(x[f != o], x[f == o], rodzaj)))
    return wynik


def najwieksze(wiersze: list) -> pd.DataFrame:
    """Największe |SMD| w grupie i zmiennej, osobno dla par foldów i dla trening wobec oceny."""
    df = pd.DataFrame(wiersze, columns=["grupa", "zmienna", "porównanie", "SMD"])
    df["rodzaj"] = np.where(df["porównanie"].str.startswith("trening"), "trening wobec oceny", "para foldów")
    return df.assign(abs_smd=df["SMD"].abs()).groupby(["grupa", "zmienna", "rodzaj"])["abs_smd"].max()


def losowy_przydzial(pac: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Foldy przetasowane w obrębie warstw podziału: każda warstwa zachowuje liczebności w foldach."""
    fold = pac["fold"].to_numpy().copy()
    for idx in pac.groupby("warstwa").indices.values():
        fold[idx] = rng.permutation(fold[idx])
    return fold


def odniesienie(pac: pd.DataFrame, losowania: int = LOSOWANIA, ziarno: int = ZIARNO) -> pd.DataFrame:
    rng = np.random.default_rng(ziarno)
    proby = [najwieksze(porownania(pac, losowy_przydzial(pac, rng))) for _ in range(losowania)]
    return pd.concat(proby, axis=1)


def jednorodnosc(pac: pd.DataFrame) -> pd.DataFrame:
    wiersze = []
    for grupa, m in maski(pac).items():
        p = pac[m]
        _, p_plec, _, _ = stats.chi2_contingency(pd.crosstab(p["fold"], p["plec"]))
        _, p_wiek = stats.kruskal(*[g["wiek"].to_numpy() for _, g in p.groupby("fold")])
        wiersze.append({"grupa": grupa, "pacjenci": int(m.sum()),
                        "pacjenci na fold (min)": int(p["fold"].value_counts().min()),
                        "p chi-kwadrat płeć × fold": p_plec, "p Kruskal–Wallis wiek × fold": p_wiek})
    return pd.DataFrame(wiersze)


def tabela(pac: pd.DataFrame, losowania: int = LOSOWANIA, ziarno: int = ZIARNO) -> pd.DataFrame:
    obs = najwieksze(porownania(pac, pac["fold"].to_numpy()))
    los = odniesienie(pac, losowania, ziarno).reindex(obs.index)
    t = pd.DataFrame({
        "największe |SMD|": obs,
        "losowo: mediana": los.median(axis=1),
        "losowo: 95. percentyl": los.quantile(0.95, axis=1),
        "udział losowań z większym |SMD|": los.ge(obs.to_numpy()[:, None]).mean(axis=1),
    }).reset_index()
    return t.merge(jednorodnosc(pac), on="grupa")


def main() -> None:
    rekordy = etap2.wczytaj_rekordy()
    przydzial, _ = etap2.wczytaj_przydzial()
    pac = pacjenci_robocze(rekordy, przydzial)
    t = tabela(pac)
    plik = WYNIKI / "rozklad_roboczych.csv"
    t.round(6).to_csv(plik, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"Foldy robocze 0–{fold_testowy(przydzial) - 1}; fold testowy pominięty.")
    print(t.round(3).to_string(index=False))
    print(f"\nZapisano: {sciezka_do_zapisu(plik)}")


if __name__ == "__main__":
    main()
