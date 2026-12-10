"""
Analizy wyniku regresji, które nie zmieniają modelu:
  - zestaw bez NEUT, %NEUT, NRBC i %NRBC: osobna imputacja przez etap2.imputuj_zestaw (liczona raz),
  - współczynniki po standaryzacji z każdego dopasowania (4 układy × 5 list ukrytych),
  - sprawdzian każdego wariantu z najsilniejszą kontrolą (werdykt) i z kontrolą tą samą metodą (obok),
  - porównanie z kontrolami we wszystkich ocenach (ocena.sprawdzian.porownanie),
  - kontrola numeryczna: czy ostrzeżenia „encountered in matmul” (numpy 2.0 z BLAS Accelerate na macOS) to
    fałszywy alarm.
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import etap2
from etap2.config import META
from ocena.miary import trafieni
from ocena.sprawdzian import porownanie, sprawdzian

from . import config

KOMUNIKAT_MATMUL = "encountered in matmul"


def cechy_bez_neut_nrbc(rekordy: pd.DataFrame) -> list:
    """Cechy z rekordy.csv bez NEUT, %NEUT, NRBC i %NRBC (34 cechy, kolejność jak w pliku)."""
    return [c for c in etap2.kolumny_cech(rekordy) if c not in config.BEZ_POMIARU_PRZED_2016]


def przygotuj_zestaw_bez_neut_nrbc(rekordy: pd.DataFrame, wypisz=print) -> None:
    """Imputacja zestawu bez NEUT, %NEUT, NRBC i %NRBC w układach roboczych. Jeśli jest zapisana i zgodna
    z obecnym etapem 2 (odciski sprawdza etap2.wczytaj_uklad), nic nie liczy; inaczej liczy ją raz."""
    cechy, zestaw = cechy_bez_neut_nrbc(rekordy), config.ZESTAW_BEZ_NEUT_NRBC
    try:
        zgodna = all([c for c in etap2.wczytaj_uklad(u.nazwa, zestaw)[0].columns if c not in META] == cechy
                     for u in etap2.uklady(rekordy))
    except (FileNotFoundError, RuntimeError, KeyError):
        zgodna = False
    if zgodna:
        wypisz(f"    imputacja zestawu {zestaw} ({len(cechy)} cech) jest zapisana i zgodna z etapem 2")
        return
    wypisz(f"    imputacja zestawu {zestaw} ({len(cechy)} cech): liczę raz przez etap2.imputuj_zestaw")
    t0 = time.time()
    etap2.imputuj_zestaw(cechy, zestaw)
    wypisz(f"    imputacja gotowa w {(time.time() - t0) / 60:.1f} min")


def wspolczynniki(modele: list) -> pd.DataFrame:
    """Współczynniki regresji po standaryzacji, czyli zmiana logitu na jedno odchylenie standardowe cechy
    w treningu, z każdego dopasowania każdego modelu. Jeden wiersz na model i cechę: średnia, najmniejsza
    i największa wartość z dopasowań, czy znak jest stały, ranga według |średniej| w modelu i uwaga o skrócie
    okresu badań (config.CECHY_CZESCI_LAT).

    modele: lista Model z budową modele.Budowa, po przebiegu (dopasowane modele są w budowa.zbudowane)."""
    wiersze = []
    for m in modele:
        for _, model in m.budowa.zbudowane:
            lr = model.named_steps["model"]
            wiersze += [{"model": m.nazwa, "cecha": c, "w": float(w)}
                        for c, w in zip(model.feature_names_in_, lr.coef_[0])]
    s = (pd.DataFrame(wiersze).groupby(["model", "cecha"], sort=False)["w"]
         .agg(["mean", "min", "max", "size"]).reset_index())
    s.columns = ["model", "cecha", "średnia", "najmniej", "najwięcej", "dopasowań"]
    s["znak stały"] = np.sign(s["najmniej"]) == np.sign(s["najwięcej"])
    s["ranga"] = (s.groupby("model", sort=False)["średnia"]
                  .transform(lambda x: x.abs().rank(ascending=False, method="first")).astype(int))
    s["skrót okresu badań"] = s["cecha"].map(config.CECHY_CZESCI_LAT).fillna("")
    kolejnosc = s["model"].map({m.nazwa: i for i, m in enumerate(modele)})
    return s.assign(_k=kolejnosc).sort_values(["_k", "ranga"], kind="stable").drop(columns="_k").reset_index(drop=True)


def iteracje(modele: list) -> dict:
    """Najwięcej iteracji solvera w dopasowaniach każdego modelu (limit: max_iter z ustawień)."""
    return {m.nazwa: int(max(model.named_steps["model"].n_iter_[0] for _, model in m.budowa.zbudowane))
            for m in modele}


def sprawdziany(predykcje: pd.DataFrame, nazwy: list) -> pd.DataFrame:
    """Sprawdzian każdego modelu (decyzje 7 i 8 w #56): z najsilniejszą kontrolą, czyli werdykt, i obok z kontrolą
    tą samą metodą (config.KONTROLA_TA_SAMA_METODA). Jeden wiersz na model i kontrolę; R@5% w oknie dat,
    przedziały 95% z bootstrapu po pacjentach."""
    wiersze = []
    for nazwa in nazwy:
        for rodzaj, kontrola in (("najsilniejsza kontrola", None),
                                 ("ta sama metoda", config.KONTROLA_TA_SAMA_METODA)):
            s = sprawdzian(predykcje, nazwa, kontrola=kontrola)
            wiersze.append({
                "model": nazwa, "porównanie": rodzaj, "kontrola": s["kontrola"],
                "wynik modelu": s["wynik modelu"], "model od": s["wynik modelu przedział"][0],
                "model do": s["wynik modelu przedział"][1],
                "wynik kontroli": s["wynik kontroli"], "kontrola od": s["wynik kontroli przedział"][0],
                "kontrola do": s["wynik kontroli przedział"][1],
                "różnica": s["różnica"], "różnica od": s["różnica przedział"][0],
                "różnica do": s["różnica przedział"][1], "werdykt": s["werdykt"]})
    return pd.DataFrame(wiersze)


def porownania(z: pd.DataFrame, nazwy: list, z_kontroli: pd.DataFrame) -> pd.DataFrame:
    """porownanie() każdego modelu: w każdej ocenie (cała pula, okno dat, grupy braków, grupy liczby rekordów)
    wynik modelu, najsilniejsza kontrola i przewaga nad nią w tym samym ziarnie, obok kontrola tą samą metodą."""
    tabele = []
    for nazwa in nazwy:
        t = porownanie(z, nazwa, z_kontroli, metoda=config.METODA).reset_index()
        t = t.rename(columns={"model": "wynik modelu"})
        t.insert(0, "model", nazwa)
        tabele.append(t)
    return pd.concat(tabele, ignore_index=True)


def kontrola_numeryczna(X_tr: pd.DataFrame, y: pd.Series, X_oc: pd.DataFrame, ukryci=None,
                        q: float = 0.05) -> dict:
    """Czy ostrzeżenia „encountered in matmul” to fałszywy alarm.

    Ta sama regresja (wynik główny) dopasowana solverem lbfgs (jak w modelu) i newton-cholesky (inny algorytm,
    ten sam cel), a iloczyn cech i współczynników policzony przez BLAS (@) i bez BLAS (einsum). ukryci: maska
    ukrytych w X_oc; wtedy także RecallHidden@q obu solverów. Wynik zależy od komputera (BLAS), więc tylko się
    go wypisuje."""
    with warnings.catch_warnings(record=True) as zlapane:
        warnings.simplefilter("always")
        a = etap2.z_standaryzacja(LogisticRegression(**config.REGRESJA)).fit(X_tr, y)
        b = etap2.z_standaryzacja(LogisticRegression(**{**config.REGRESJA, "solver": "newton-cholesky"})).fit(X_tr, y)
        p_a, p_b = a.predict_proba(X_oc)[:, 1], b.predict_proba(X_oc)[:, 1]
        lr = a.named_steps["model"]
        Z = a.named_steps["standaryzacja"].transform(X_oc)
        z_blas = Z @ lr.coef_[0]
    z_einsum = np.einsum("ij,j->i", Z, lr.coef_[0])
    k = int(np.ceil(q * len(p_a)))
    gora_a, gora_b = set(np.argsort(-p_a, kind="stable")[:k]), set(np.argsort(-p_b, kind="stable")[:k])
    wynik = {
        "ostrzeżeń matmul": sum(KOMUNIKAT_MATMUL in str(w.message) for w in zlapane),
        "wszystko skończone": bool(np.isfinite(lr.coef_).all() and np.isfinite(p_a).all() and np.isfinite(p_b).all()),
        "max |Δ współczynnika| lbfgs − newton-cholesky": float(np.abs(lr.coef_ - b.named_steps["model"].coef_).max()),
        "max |Δ p| lbfgs − newton-cholesky": float(np.abs(p_a - p_b).max()),
        f"wspólna część górnych {q:.0%}": len(gora_a & gora_b) / k,
        "max |X·w przez BLAS − einsum|": float(np.abs(z_blas - z_einsum).max()),
    }
    if ukryci is not None:
        h = np.asarray(ukryci, dtype=bool)
        wynik[f"R@{q:.0%} lbfgs"] = trafieni(p_a, h, q) / h.sum()
        wynik[f"R@{q:.0%} newton-cholesky"] = trafieni(p_b, h, q) / h.sum()
    return wynik
