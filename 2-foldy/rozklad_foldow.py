"""
Rozkład pacjentów w foldach: płeć, wiek, liczba rekordów, okno dat i lata badań (uwaga prowadzącego
ze spotkania 11.12.2026: sprawdzić rozkład w zbiorach treningowych i testowym). Z katalogu głównego repo:

    python 2-foldy/rozklad_foldow.py

Porównuje każdy fold i foldy robocze razem (0–3) z foldem testowym (4), osobno dla wszystkich pacjentów,
KOR i chorych. Fold testowy jest tu tylko w demografii i zmiennych podziału, bez wartości badań, braków,
uzupełnień i list ukrytych (rozszerzenie decyzji 3 z 2-foldy/README.md o wiek i płeć).

Miara różnicy: standaryzowana różnica średnich (SMD); |SMD| < 0,1 uznajemy za zrównoważone. Obok testy
jednorodności między 5 foldami: chi-kwadrat dla płci i Kruskal–Wallis dla wieku. Zapisuje tylko liczby
zbiorcze do 2-foldy/results/rozklad_foldow.csv. Nie zmienia przydziału ani list ukrytych.
"""

import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import etap2  # noqa: E402
from etap2.config import KOL_DATA, KOL_PACJENT, WYNIKI  # noqa: E402
from etap2.podzial import sciezka_do_zapisu, tabela_pacjentow  # noqa: E402

PROG_SMD = 0.1


def pacjenci() -> pd.DataFrame:
    """Jeden wiersz na pacjenta: fold, etykieta, płeć, wiek (mediana z rekordów), liczba rekordów, okno dat
    i rok pierwszego badania. Tylko zmienne podziału i demografia."""
    rekordy = etap2.wczytaj_rekordy()
    przydzial, _ = etap2.wczytaj_przydzial()
    g = rekordy.groupby(KOL_PACJENT)
    plec = g["patient_sex"].agg(["min", "max"])
    assert (plec["min"] == plec["max"]).all(), "pacjent z różną płcią w rekordach"
    pac = tabela_pacjentow(rekordy).set_index(KOL_PACJENT)
    pac["plec"] = plec["min"]
    pac["wiek"] = g["patient_age"].median()
    pac["rok_pierwszego_badania"] = g[KOL_DATA].min().dt.year
    pac["fold"] = przydzial.reindex(pac.index)
    assert pac["fold"].notna().all(), "pacjent bez foldu"
    return pac


def opis(p: pd.DataFrame) -> dict:
    return {
        "pacjenci": len(p),
        "udział chorych": p["label"].mean(),
        "płeć = 1": p["plec"].mean(),
        "wiek średnio": p["wiek"].mean(),
        "wiek SD": p["wiek"].std(),
        "wiek Q1": p["wiek"].quantile(0.25),
        "wiek mediana": p["wiek"].median(),
        "wiek Q3": p["wiek"].quantile(0.75),
        "rekordy na pacjenta": p["n_rek"].mean(),
        "w oknie dat": p["w_oknie"].mean(),
        "pierwsze badanie przed 2016": (p["rok_pierwszego_badania"] < 2016).mean(),
    }


def smd_sredniej(a: pd.Series, b: pd.Series) -> float:
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def smd_udzialu(a: pd.Series, b: pd.Series) -> float:
    p1, p2 = a.mean(), b.mean()
    s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return float((p1 - p2) / s) if s > 0 else 0.0


def tabela(pac: pd.DataFrame) -> pd.DataFrame:
    """Wiersz na grupę × zbiór: opis i SMD względem foldu testowego (dla foldu 4 i foldów 0–3 razem)."""
    test = int(pac["fold"].max())
    wiersze = []
    for grupa, maska in (("wszyscy", pac["label"].notna()), ("KOR", pac["label"] == 0), ("chorzy", pac["label"] == 1)):
        p = pac[maska]
        t = p[p["fold"] == test]
        zbiory = [(f"fold {int(f)}", p[p["fold"] == f]) for f in sorted(p["fold"].unique())]
        zbiory.append((f"foldy robocze 0–{test - 1} razem", p[p["fold"] < test]))
        for nazwa, s in zbiory:
            w = {"grupa": grupa, "zbiór": nazwa, **opis(s)}
            if not nazwa.startswith(f"fold {test}"):
                w["SMD wiek wobec testu"] = smd_sredniej(s["wiek"], t["wiek"])
                w["SMD płeć wobec testu"] = smd_udzialu(s["plec"], t["plec"])
                w["SMD rekordy wobec testu"] = smd_sredniej(s["n_rek"], t["n_rek"])
            wiersze.append(w)
    return pd.DataFrame(wiersze)


def testy(pac: pd.DataFrame) -> pd.DataFrame:
    """Jednorodność między wszystkimi foldami: chi-kwadrat (płeć × fold), Kruskal–Wallis (wiek × fold)."""
    wiersze = []
    for grupa, maska in (("wszyscy", pac["label"].notna()), ("KOR", pac["label"] == 0), ("chorzy", pac["label"] == 1)):
        p = pac[maska]
        chi2, p_plec, _, _ = stats.chi2_contingency(pd.crosstab(p["fold"], p["plec"]))
        kw, p_wiek = stats.kruskal(*[g["wiek"].to_numpy() for _, g in p.groupby("fold")])
        wiersze.append({"grupa": grupa, "p chi-kwadrat płeć × fold": p_plec, "p Kruskal–Wallis wiek × fold": p_wiek})
    return pd.DataFrame(wiersze)


def main() -> None:
    pac = pacjenci()
    t = tabela(pac)
    p = testy(pac)
    plik = WYNIKI / "rozklad_foldow.csv"
    t.merge(p, on="grupa").round(6).to_csv(plik, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    kol = ["grupa", "zbiór", "pacjenci", "udział chorych", "płeć = 1", "wiek średnio", "wiek mediana",
           "rekordy na pacjenta", "w oknie dat", "pierwsze badanie przed 2016"]
    print("Rozkład w foldach (fold 4 = test; tylko demografia i zmienne podziału):")
    print(t[kol].round(3).to_string(index=False))
    smd = [c for c in t.columns if c.startswith("SMD")]
    print("\nStandaryzowana różnica wobec foldu testowego (|SMD| < 0,1 = zrównoważone):")
    print(t[["grupa", "zbiór"] + smd].dropna().round(3).to_string(index=False))
    najw = t[smd].abs().max().max()
    print(f"    największe |SMD|: {najw:.3f} ({'zrównoważone' if najw < PROG_SMD else 'do sprawdzenia'})")
    print("\nJednorodność między 5 foldami (p > 0,05 = brak dowodu różnicy):")
    print(p.round(3).to_string(index=False))
    print(f"\nZapisano: {sciezka_do_zapisu(plik)}")


if __name__ == "__main__":
    main()
