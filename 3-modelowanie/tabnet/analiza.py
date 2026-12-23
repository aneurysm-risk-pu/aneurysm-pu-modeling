"""Sprawdzian, porównanie i ważność cech dla przebiegów TabNet."""

import pandas as pd

from ocena.sprawdzian import porownanie, sprawdzian

from . import config


def kontrole_z_przebiegu(z: pd.DataFrame, predykcje: pd.DataFrame, nazwy: list) -> tuple:
    """Wyniki i predykcje kontroli tą samą metodą do sprawdzianu."""
    return z[z["model"].isin(nazwy)], predykcje[predykcje["model"].isin(nazwy)]


def waznosc_cech(modele: list) -> pd.DataFrame:
    """Średni, minimalny i maksymalny udział ważności cechy z każdego dopasowania."""
    tabele = []
    for m in modele:
        dopasowania = [model.waznosc_ for _, model in m.budowa.zbudowane]
        if not dopasowania:
            raise ValueError(f"{m.nazwa}: brak dopasowań do policzenia ważności cech")
        waznosc = pd.DataFrame(dopasowania)
        t = pd.DataFrame({
            "model": m.nazwa,
            "cecha": waznosc.columns,
            "udział ważności": waznosc.mean().to_numpy(),
            "udział ważności min": waznosc.min().to_numpy(),
            "udział ważności max": waznosc.max().to_numpy(),
            "dopasowań": len(waznosc),
        })
        t["ranga"] = t["udział ważności"].rank(ascending=False, method="first").astype(int)
        tabele.append(t.sort_values("ranga", kind="stable"))
    wynik = pd.concat(tabele, ignore_index=True)
    wynik["skrót okresu badań"] = wynik["cecha"].map(config.CECHY_OKRESU).fillna("")
    return wynik


def sprawdziany(predykcje: pd.DataFrame, nazwy: list, kontrole_przebiegu: tuple) -> pd.DataFrame:
    """Sprawdzian każdego wariantu względem najsilniejszej kontroli i kontroli TabNet."""
    wiersze = []
    for nazwa in nazwy:
        for rodzaj, kontrola in (("najsilniejsza kontrola", None),
                                 ("ta sama metoda", config.KONTROLA_TA_SAMA_METODA)):
            s = sprawdzian(predykcje, nazwa, kontrola=kontrola, kontrole_przebiegu=kontrole_przebiegu)
            wiersze.append({
                "model": nazwa, "porównanie": rodzaj, "kontrola": s["kontrola"],
                "wynik modelu": s["wynik modelu"], "model od": s["wynik modelu przedział"][0],
                "model do": s["wynik modelu przedział"][1],
                "wynik kontroli": s["wynik kontroli"], "kontrola od": s["wynik kontroli przedział"][0],
                "kontrola do": s["wynik kontroli przedział"][1],
                "różnica": s["różnica"], "różnica od": s["różnica przedział"][0],
                "różnica do": s["różnica przedział"][1], "werdykt": s["werdykt"],
            })
    return pd.DataFrame(wiersze)


def porownania(z: pd.DataFrame, nazwy: list, z_kontroli: pd.DataFrame) -> pd.DataFrame:
    """Porównanie każdego modelu z najsilniejszą kontrolą i kontrolą TabNet we wszystkich ocenach."""
    tabele = []
    for nazwa in nazwy:
        t = porownanie(z, nazwa, z_kontroli, metoda=config.METODA).reset_index()
        t = t.rename(columns={"model": "wynik modelu"})
        t.insert(0, "model", nazwa)
        tabele.append(t)
    return pd.concat(tabele, ignore_index=True)
