"""Ocena wartości dodanej 36 badań i wrażliwości rankingu na definicję okna dat."""

import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))
from xgb import srodowisko

srodowisko.przygotuj()

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer

import etap2
import jedna_wizyta as wizyta
from etap2.config import DEMOGRAFIA, KOL_DATA, KOL_PACJENT
from kontrole.cechy import zestawy_cech
from kontrole.modele import KONTROLE, REGRESJA, regresja
from ocena import config
from ocena.dane import pacjenci_robocze
from ocena.przebieg import Model, PROFIL, przebieg, zapisz
from ocena.sprawdzian import bootstrap_okna, przedzial
from xgb.config import XGB as USTAWIENIA_XGB
from xgb.modele import Budowa
from xgboost import __version__ as wersja_xgb

SKROTY = "wszystkie skróty"
SUROWE = "profil zmierzony"
RAZEM = "skróty i wartości badań"
LR = "regresja: wynik główny"
XGB = "xgboost: wynik główny"
HGB = "kontrola: wszystkie skróty (HGB)"
LR_PROFIL = "regresja odcinkowa: profil zmierzony"
LR_K = "regresja odcinkowa: skróty"
LR_PLUS = "regresja odcinkowa: skróty i wartości"
XGB_K = "kontrola: wszystkie skróty (XGBoost)"
XGB_PLUS = "xgboost: skróty i wartości"
# Granice zamrożone w opisie etapu 2. Ta analiza korzysta tylko z pacjentów roboczych.
OD, DO = "2019-12-29", "2021-12-26"
WEZLY = (0.1, 0.5, 0.9)


def zestawy(rekordy):
    kontrolne = zestawy_cech(rekordy)
    profil = etap2.profil(rekordy)
    badania = profil.drop(columns=DEMOGRAFIA)
    return {**kontrolne, SUROWE: profil,
            RAZEM: kontrolne[SKROTY].join(badania, validate="one_to_one")}


def odcinki(q):
    """Ciągły efekt każdej cechy z osobnym nachyleniem między węzłami na skali rang."""
    return np.column_stack([q] + [np.maximum(q - prog, 0.0) for prog in WEZLY])


def regresja_odcinkowa(ziarno=None):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         QuantileTransformer(n_quantiles=100, subsample=None),
                         FunctionTransformer(odcinki), LogisticRegression(**REGRESJA))


def modele():
    return [*KONTROLE, Model(LR, PROFIL, regresja), Model(XGB, PROFIL, Budowa()),
            Model(LR_PROFIL, SUROWE, regresja_odcinkowa), Model(LR_K, SKROTY, regresja_odcinkowa),
            Model(LR_PLUS, RAZEM, regresja_odcinkowa), Model(XGB_K, SKROTY, Budowa()),
            Model(XGB_PLUS, RAZEM, Budowa())]


def ocena_okien(predykcje, pac, ukryci, wszystkie_w_oknie):
    nazwy = list(predykcje["model"].unique())
    wyniki, roznice, liczebnosci = [], [], []
    for okno, maska in [("co najmniej połowa", pac["w_oknie"]), ("wszystkie rekordy", wszystkie_w_oknie)]:
        pac_okno = pac.assign(w_oknie=maska)
        grupa = pac_okno[pac_okno["w_oknie"]]
        h = ukryci[ukryci[KOL_PACJENT].isin(grupa.index)]
        for z in sorted(ukryci["seed"].unique()):
            liczebnosci.append({"okno": okno, "ziarno": z, "KOR": (grupa.label == 0).sum(),
                                "NEURO": grupa.label.sum(), "ukryci": (h.seed == z).sum(),
                                "unikalni ukryci we wszystkich listach": h[KOL_PACJENT].nunique()})
        punkt, proby = bootstrap_okna(predykcje, nazwy, pac_okno, ukryci)
        for i, nazwa in enumerate(nazwy):
            dol, gora = przedzial(proby[:, i])
            wyniki.append({"okno": okno, "model": nazwa, "R@5%": punkt[i], "od": dol, "do": gora})
        for model, kontrola in [(LR_PROFIL, LR), (LR_PLUS, LR_K), (XGB_PLUS, XGB_K),
                                (LR_PLUS, HGB), (XGB_PLUS, HGB), (LR_PROFIL, HGB),
                                (wizyta.LR_PROFIL, LR), (wizyta.XGB_PROFIL, XGB),
                                (wizyta.LR_PLUS, wizyta.LR_K), (wizyta.XGB_PLUS, wizyta.XGB_K),
                                (wizyta.LR_PROFIL, wizyta.LR_K), (wizyta.XGB_PROFIL, wizyta.XGB_K),
                                (wizyta.LR_PROFIL, HGB), (wizyta.XGB_PROFIL, HGB),
                                (wizyta.LR_PLUS, HGB), (wizyta.XGB_PLUS, HGB)]:
            i, j = nazwy.index(model), nazwy.index(kontrola)
            dol, gora = przedzial(proby[:, i] - proby[:, j])
            roznice.append({"okno": okno, "model": model, "odniesienie": kontrola,
                            "różnica": punkt[i] - punkt[j], "od": dol, "do": gora})
    return {"okna": pd.DataFrame(wyniki), "roznice": pd.DataFrame(roznice),
            "liczebnosci": pd.DataFrame(liczebnosci)}


def main():
    lista = modele()
    wyniki, katalog_predykcji = config.katalogi(FOLDER)
    m, pred, opis = przebieg(lista, zestawy=zestawy, postep=print)
    opis["wersje"]["xgboost"] = wersja_xgb
    opis["analiza"] = {"okno": [OD, DO], "losowania": config.LICZBA_BOOTSTRAPOW,
                       "ziarno_bootstrapu": config.ZIARNO_BOOTSTRAPU, "xgb": USTAWIENIA_XGB,
                       "regresja": REGRESJA, "wezly_rang": WEZLY, "liczba_kwantyli": 100}
    rekordy = etap2.wczytaj_rekordy()
    przydzial, _ = etap2.wczytaj_przydzial()
    pac = pacjenci_robocze(rekordy, przydzial)
    robocze = rekordy[rekordy[KOL_PACJENT].isin(pac.index)]
    daty = robocze[KOL_DATA].between(OD, DO).groupby(robocze[KOL_PACJENT])
    if not daty.mean().ge(0.5).reindex(pac.index).equals(pac["w_oknie"]):
        raise ValueError("Granice dat nie odtwarzają okna etapu 2")
    ukryci = etap2.wczytaj_ukrytych()
    pred_wizyty, trening_wizyty = wizyta.przebieg(robocze, pac, ukryci, OD, DO, regresja_odcinkowa,
                                                  fold_test=int(przydzial.max()))
    tabele = ocena_okien(pd.concat([pred, pred_wizyty], ignore_index=True), pac, ukryci, daty.all())
    tabele["trening_wizyty"] = trening_wizyty
    opis["analiza"]["modele_pierwszego_tygodnia"] = list(pred_wizyty["model"].unique())
    zapisz(m, pred, opis, wyniki, katalog_predykcji, "wartosc_badan")
    pred_wizyty.to_parquet(katalog_predykcji / "jeden_tydzien_predykcje.parquet", index=False)
    for nazwa, tabela in tabele.items():
        tabela.round(10).to_csv(wyniki / f"{nazwa}.csv", index=False)


if __name__ == "__main__":
    main()
