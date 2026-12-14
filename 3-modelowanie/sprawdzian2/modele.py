"""
Pary sprawdzianu 2, przebieg po układach roboczych i ocena w oknie dat.

Przed importem na macOS trzeba wywołać xgb.srodowisko.przygotuj() (biblioteka OpenMP dla XGBoost).

Pula „wszyscy chorzy”: KOR i wszyscy chorzy NEURO foldu oceny. Model nie widzi foldu oceny, więc podział
chorych tego foldu na ukrytych i widocznych nie zmienia rankingu; lista ukrytych zmienia tylko etykiety
treningu. Pula „ukryci chorzy” to dotychczasowa pula (KOR i ukryci chorzy foldu oceny). Predykcje liczymy
raz, dla wszystkich pacjentów okna foldu oceny, a pule wybiera ocena.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer

from etap2.config import KOL_PACJENT
from ocena.dane import etykieta_treningu
from ocena.sprawdzian import bootstrap_okna, przedzial
from xgb.modele import Budowa

from . import config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wartosc_badan"))
import jedna_wizyta  # noqa: E402  (zestawy z pierwszego tygodnia i strażnik foldu testowego)


def odcinki(q: np.ndarray) -> np.ndarray:
    """Ciągły efekt każdej cechy z osobnym nachyleniem między węzłami na skali rang."""
    return np.column_stack([q] + [np.maximum(q - prog, 0.0) for prog in config.WEZLY])


def regresja_odcinkowa(ziarno=None):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         QuantileTransformer(n_quantiles=config.LICZBA_KWANTYLI, subsample=None),
                         FunctionTransformer(odcinki), LogisticRegression(**config.REGRESJA))


def modele() -> list:
    """(nazwa, zestaw cech z jedna_wizyta.zestawy, budowa). Kontrola i model pary mają tę samą budowę."""
    budowy = {"regresja odcinkowa": regresja_odcinkowa, "XGBoost": Budowa()}
    lista = []
    for metoda, kontrola, model in config.PARY_GLOWNE:
        lista += [(kontrola, "skróty", budowy[metoda]), (model, "razem", budowy[metoda])]
    return lista


def przebieg(rekordy: pd.DataFrame, pac: pd.DataFrame, ukryci: pd.DataFrame, fold_test: int) -> tuple:
    """(predykcje, liczebności treningu). Trening: pacjenci foldów roboczych z rekordem w okresie; ocena:
    wszyscy pacjenci okna dat („co najmniej połowa”) foldu oceny, także widoczni chorzy."""
    jedna_wizyta.sprawdz_robocze(rekordy, pac, fold_test)
    cechy = jedna_wizyta.zestawy(rekordy, config.OD, config.DO)
    pac = pac.loc[cechy["profil"].index]
    lista = modele()
    predykcje, liczebnosci = [], []
    for fold in sorted(pac["fold"].unique()):
        trening = pac.index[pac["fold"] != fold]
        ocena = pac.index[(pac["fold"] == fold) & pac["w_oknie"].astype(bool)]
        for z, l in ukryci.groupby("seed"):
            y = etykieta_treningu(trening, pac["label"], set(l[KOL_PACJENT]))
            liczebnosci.append({"fold oceny": int(fold), "ziarno": int(z), "pacjenci treningu": len(y),
                                "widoczni NEURO w treningu": int(y.sum()), "pacjenci okna oceny": len(ocena),
                                "chorzy okna oceny": int(pac.loc[ocena, "label"].sum())})
            for nazwa, zestaw, budowa in lista:
                X = cechy[zestaw]
                model = budowa([config.ZIARNO_MODELI, int(z), int(fold)]).fit(X.loc[y.index], y)
                wynik = model.predict_proba(X.loc[ocena])[:, 1]
                if not np.isfinite(wynik).all():
                    raise ValueError(f"{nazwa}: wynik nieskończony albo NaN")
                predykcje.append(pd.DataFrame({"model": nazwa, "ziarno": int(z), "uklad": f"roboczy_{fold}",
                                               KOL_PACJENT: ocena, "wynik": wynik}))
    return pd.concat(predykcje, ignore_index=True), pd.DataFrame(liczebnosci)


def wszyscy_chorzy(pac: pd.DataFrame, ukryci: pd.DataFrame) -> pd.DataFrame:
    """Tabela w układzie list ukrytych (seed, patient_id), w której dla każdej listy „ukryci” to wszyscy
    chorzy foldów roboczych. Do oceny puli „wszyscy chorzy”; etykiet treningu nie zmienia."""
    chorzy = pac.index[pac["label"] == 1]
    return pd.DataFrame([(int(z), p) for z in sorted(ukryci["seed"].unique()) for p in chorzy],
                        columns=["seed", KOL_PACJENT])


def werdykt(dolna: float, gorna: float) -> str:
    if dolna > 0:
        return "wartości pomagają"
    if gorna < 0:
        return "wartości nie pomagają"
    return "nierozstrzygnięte"


def ocena(predykcje: pd.DataFrame, pac: pd.DataFrame, ukryci: pd.DataFrame, scisle_okno: pd.Series,
          liczba: int = None) -> dict:
    """Wyniki modeli, różnice par i wynik główny dla każdego okna i puli. Losowania bootstrap są wspólne
    dla modeli, więc różnice są sparowane."""
    nazwy = [n for n, _, _ in modele()]
    tabele_pul = {"wszyscy chorzy": wszyscy_chorzy(pac, ukryci), "ukryci chorzy": ukryci}
    maski = {"co najmniej połowa": pac["w_oknie"].astype(bool),
             "wszystkie rekordy": scisle_okno.reindex(pac.index).fillna(False).astype(bool)}
    kw = {} if liczba is None else {"liczba": liczba}
    wyniki, roznice, liczebnosci = [], [], []
    for okno in config.OKNA:
        pac_okno = pac.assign(w_oknie=maski[okno])
        for pula in config.PULE:
            tab = tabele_pul[pula]
            w_oknie = pac_okno.index[pac_okno["w_oknie"]]
            for z, l in tab.groupby("seed"):
                liczebnosci.append({"okno": okno, "pula": pula, "ziarno": int(z),
                                    "KOR": int((pac_okno.loc[w_oknie, "label"] == 0).sum()),
                                    "chorzy w puli": int(l[KOL_PACJENT].isin(w_oknie).sum())})
            punkt, proby = bootstrap_okna(predykcje, nazwy, pac_okno, tab, **kw)
            for i, nazwa in enumerate(nazwy):
                dol, gora = przedzial(proby[:, i])
                wyniki.append({"okno": okno, "pula": pula, "model": nazwa, "R@5%": punkt[i], "od": dol, "do": gora})
            d_punkt, d_proby = [], []
            for metoda, kontrola, model in config.PARY_GLOWNE:
                i, j = nazwy.index(model), nazwy.index(kontrola)
                d_punkt.append(punkt[i] - punkt[j])
                d_proby.append(proby[:, i] - proby[:, j])
                dol, gora = przedzial(d_proby[-1])
                roznice.append({"okno": okno, "pula": pula, "porównanie": metoda, "różnica": d_punkt[-1],
                                "od": dol, "do": gora, "werdykt": werdykt(dol, gora)})
            dol, gora = przedzial(np.mean(d_proby, axis=0))
            roznice.append({"okno": okno, "pula": pula, "porównanie": "średnia par (wynik główny)",
                            "różnica": float(np.mean(d_punkt)), "od": dol, "do": gora,
                            "werdykt": werdykt(dol, gora)})
    roznice = pd.DataFrame(roznice)
    glowny = roznice[(roznice["okno"] == config.OKNO_GLOWNE) & (roznice["pula"] == config.PULA_GLOWNA)
                     & roznice["porównanie"].str.startswith("średnia")]
    return {"wyniki": pd.DataFrame(wyniki), "roznice": roznice, "sprawdzian": glowny.reset_index(drop=True),
            "liczebnosci": pd.DataFrame(liczebnosci)}
