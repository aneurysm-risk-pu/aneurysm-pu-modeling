"""Trening i predykcja z pierwszego dostępnego tygodnia we wspólnym okresie."""

import numpy as np
import pandas as pd

import etap2
from etap2.config import DEMOGRAFIA, KOL_DATA, KOL_PACJENT
from ocena.dane import etykieta_treningu, pula_oceny
from ocena.przebieg import Model
from xgb.modele import Budowa

LR_PROFIL = "jeden tydzień: regresja odcinkowa na profilu"
LR_K = "jeden tydzień: regresja odcinkowa na skrótach"
LR_PLUS = "jeden tydzień: regresja odcinkowa na skrótach i wartościach"
XGB_PROFIL = "jeden tydzień: XGBoost na profilu"
XGB_K = "jeden tydzień: XGBoost na skrótach"
XGB_PLUS = "jeden tydzień: XGBoost na skrótach i wartościach"


def zestawy(rekordy, od, do):
    w_oknie = rekordy[rekordy[KOL_DATA].between(od, do)]
    pierwszy = (w_oknie.sort_values([KOL_PACJENT, KOL_DATA])
                .drop_duplicates(KOL_PACJENT).set_index(KOL_PACJENT))
    profil = pierwszy[etap2.kolumny_cech(rekordy)]
    badania = profil.drop(columns=DEMOGRAFIA)
    skroty = profil[DEMOGRAFIA].assign(dzien=(pierwszy[KOL_DATA] - pd.Timestamp(od)).dt.days)
    skroty = skroty.join(badania.notna().astype(int).add_prefix("zmierzono "))
    return {"profil": profil, "skróty": skroty, "razem": skroty.join(badania)}


def sprawdz_robocze(rekordy, pac, fold_test):
    """Zatrzymuje analizę, gdy trafił do niej fold testowy albo rekord pacjenta spoza foldów roboczych."""
    if pac["fold"].isna().any() or (pac["fold"] >= fold_test).any():
        raise PermissionError("fold testowy nie może brać udziału w analizie jednego tygodnia")
    if not rekordy[KOL_PACJENT].isin(pac.index).all():
        raise PermissionError("rekordy pacjentów spoza foldów roboczych")


def przebieg(rekordy, pac, ukryci, od, do, budowa_regresji, fold_test):
    sprawdz_robocze(rekordy, pac, fold_test)
    cechy = zestawy(rekordy, od, do)
    pac = pac.loc[cechy["profil"].index]
    rodzaje = [Model(LR_PROFIL, "profil", budowa_regresji), Model(LR_K, "skróty", budowa_regresji),
               Model(LR_PLUS, "razem", budowa_regresji), Model(XGB_PROFIL, "profil", Budowa()),
               Model(XGB_K, "skróty", Budowa()), Model(XGB_PLUS, "razem", Budowa())]
    predykcje, liczebnosci = [], []
    for fold in sorted(pac.fold.unique()):
        trening = pac.index[pac.fold != fold]
        ocena = pac.index[(pac.fold == fold) & pac.w_oknie]
        for z, lista in ukryci.groupby("seed"):
            ukr = set(lista[KOL_PACJENT])
            y = etykieta_treningu(trening, pac.label, ukr)
            pula = pula_oceny(ocena, pac.label, ukr)
            liczebnosci.append({"fold oceny": fold, "ziarno": z, "pacjenci treningu": len(y),
                                "widoczni NEURO": y.sum(), "pacjenci puli oceny": len(pula)})
            for m in rodzaje:
                X = cechy[m.cechy]
                model = m.budowa([0, z, fold]).fit(X.loc[y.index], y)
                wynik = model.predict_proba(X.loc[pula])[:, 1]
                if not np.isfinite(wynik).all():
                    raise ValueError(f"{m.nazwa}: wynik nieskończony albo NaN")
                predykcje.append(pd.DataFrame({"model": m.nazwa, "ziarno": z, "uklad": f"roboczy_{fold}",
                                               KOL_PACJENT: pula, "wynik": wynik}))
    return pd.concat(predykcje, ignore_index=True), pd.DataFrame(liczebnosci)
