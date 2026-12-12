"""
Analizy wyniku XGBoost, które nie zmieniają modelu:
  - ważność cech z każdego dopasowania: udział w łącznym zysku podziałów i średnie |SHAP| na pacjentach puli,
    z oznaczeniem cech okresu badań (config.CECHY_OKRESU);
  - sprawdzian każdego modelu z najsilniejszą kontrolą (werdykt) i z kontrolą tą samą metodą, policzoną
    w tym samym przebiegu (ocena.sprawdzian.sprawdzian z kontrole_przebiegu);
  - porównanie z kontrolami we wszystkich ocenach (ocena.sprawdzian.porownanie).
"""

import numpy as np
import pandas as pd

from ocena.sprawdzian import porownanie, sprawdzian

from . import config


def kontrole_z_przebiegu(z: pd.DataFrame, predykcje: pd.DataFrame, nazwy: list) -> tuple:
    """(wyniki ziaren, predykcje) kontroli policzonych w przebiegu, dla sprawdzian(kontrole_przebiegu=...)."""
    return z[z["model"].isin(nazwy)], predykcje[predykcje["model"].isin(nazwy)]


def waznosc_cech(modele: list) -> pd.DataFrame:
    """Jeden wiersz na model i cechę, z dopasowań w 4 układach × 5 listach ukrytych:
      - udział zysku: udział cechy w łącznym zysku podziałów (total_gain) dopasowania; średnia, najmniejsza
        i największa wartość z dopasowań oraz ranga według średniej;
      - |SHAP|: średnia z dopasowań średniego |wkładu SHAP| cechy na pacjentach puli (w log-szansach), tylko
        dla modeli z config.SHAP_DLA, oraz ranga;
      - skrót okresu badań: uwaga z config.CECHY_OKRESU.

    modele: lista Model z budową modele.Budowa, po przebiegu (dopasowane modele są w budowa.zbudowane)."""
    tabele = []
    for m in modele:
        zysk = pd.DataFrame([model.zysk_ for _, model in m.budowa.zbudowane])
        t = pd.DataFrame({"model": m.nazwa, "cecha": zysk.columns, "udział zysku": zysk.mean().to_numpy(),
                          "udział zysku min": zysk.min().to_numpy(), "udział zysku max": zysk.max().to_numpy(),
                          "dopasowań": len(zysk)})
        t["ranga zysku"] = t["udział zysku"].rank(ascending=False, method="first").astype(int)
        shap = [model.shap_ for _, model in m.budowa.zbudowane if hasattr(model, "shap_")]
        if shap:
            t["|SHAP| średnio"] = pd.DataFrame(shap).mean().reindex(t["cecha"]).to_numpy()
            t["ranga SHAP"] = t["|SHAP| średnio"].rank(ascending=False, method="first").astype(int)
        tabele.append(t.sort_values("ranga zysku", kind="stable"))
    w = pd.concat(tabele, ignore_index=True)
    for kol in ("|SHAP| średnio", "ranga SHAP"):
        if kol not in w:
            w[kol] = np.nan
    w["ranga SHAP"] = w["ranga SHAP"].astype("Int64")
    w["skrót okresu badań"] = w["cecha"].map(config.CECHY_OKRESU).fillna("")
    return w


def _wiersz(s: dict, model: str, rodzaj: str) -> dict:
    return {"model": model, "porównanie": rodzaj, "kontrola": s["kontrola"],
            "wynik modelu": s["wynik modelu"], "model od": s["wynik modelu przedział"][0],
            "model do": s["wynik modelu przedział"][1],
            "wynik kontroli": s["wynik kontroli"], "kontrola od": s["wynik kontroli przedział"][0],
            "kontrola do": s["wynik kontroli przedział"][1],
            "różnica": s["różnica"], "różnica od": s["różnica przedział"][0],
            "różnica do": s["różnica przedział"][1], "werdykt": s["werdykt"]}


def sprawdziany(predykcje: pd.DataFrame, nazwy: list, kontrole_przebiegu: tuple, ta_sama_metoda: str) -> pd.DataFrame:
    """Sprawdzian każdego modelu (decyzje 7 i 8 w #56): z najsilniejszą kontrolą, czyli werdykt, i obok z kontrolą
    tą samą metodą. Kontrole z przebiegu liczą się także przy wyborze najsilniejszej. Jeden wiersz na model
    i kontrolę; R@5% w oknie dat, przedziały 95% z bootstrapu po pacjentach."""
    wiersze = []
    for nazwa in nazwy:
        for rodzaj, kontrola in (("najsilniejsza kontrola", None), ("ta sama metoda", ta_sama_metoda)):
            s = sprawdzian(predykcje, nazwa, kontrola=kontrola, kontrole_przebiegu=kontrole_przebiegu)
            wiersze.append(_wiersz(s, nazwa, rodzaj))
    return pd.DataFrame(wiersze)


def przyjecie(predykcje: pd.DataFrame, z: pd.DataFrame) -> dict:
    """Kryterium przyjęcia ustawień po strojeniu (config.PRZYJECIE): różnica (po strojeniu − wynik główny)
    w oknie dat z przedziałem bootstrap; przyjęte, jeśli przedział nie leży cały poniżej zera."""
    para = kontrole_z_przebiegu(z, predykcje, [config.WYNIK_GLOWNY])
    s = sprawdzian(predykcje, config.PO_STROJENIU, kontrola=config.WYNIK_GLOWNY, kontrole_przebiegu=para)
    w = _wiersz(s, config.PO_STROJENIU, "przyjęcie: wynik główny")
    w["przyjęte"] = s["werdykt"] != "nie pobija"
    return w


def porownania(z: pd.DataFrame, nazwy: list, z_kontroli: pd.DataFrame) -> pd.DataFrame:
    """porownanie() każdego modelu: w każdej ocenie (cała pula, okno dat, grupy braków, grupy liczby rekordów)
    wynik modelu, najsilniejsza kontrola i przewaga nad nią w tym samym ziarnie, obok kontrola tą samą metodą.
    z_kontroli: zapisane kontrole razem z kontrolą tą samą metodą z przebiegu."""
    tabele = []
    for nazwa in nazwy:
        t = porownanie(z, nazwa, z_kontroli, metoda=config.METODA).reset_index()
        t = t.rename(columns={"model": "wynik modelu"})
        t.insert(0, "model", nazwa)
        tabele.append(t)
    return pd.concat(tabele, ignore_index=True)
