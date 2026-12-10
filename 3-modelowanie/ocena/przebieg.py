"""
Przebieg etapu 3: dowolna lista modeli w każdym układzie roboczym i dla każdej listy ukrytych, oceniana
tą samą funkcją oceny. Pakiet nie zna konkretnych modeli: dostaje je jako listę Model(...).

W układzie (trening = foldy robocze bez jednego, ocena = ten jeden fold) i dla ziarna ukrywania:
  1. etykieta treningu: 1 = widoczny chory, 0 = KOR i ukryci chorzy z foldów treningu (dane.py);
  2. pula oceny: KOR i ukryci chorzy z foldu oceny;
  3. model uczy się na pacjentach treningu i daje jeden wynik każdemu pacjentowi puli;
  4. miary: RecallHidden@q i AUC na całej puli oraz RecallHidden@5% bez części skrótów (miary.miary).

Wynik ziarna łączy foldy robocze (PLAN_MODELOWANIA §13.3). W podsumowaniu pokazujemy średnią i zakres
z ziaren. Fold testowy nie jest używany.
"""

import json
import platform
from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd
import sklearn

import etap2
from etap2 import config as config2
from etap2.config import KOL_PACJENT
from etap2.podzial import odcisk_pliku

from . import config
from .dane import etykieta_treningu, pacjenci_robocze, pula_oceny
from .miary import MIARY, miary, polacz


class Model(NamedTuple):
    """Model w przebiegu: nazwa, skąd bierze cechy i jak go zbudować.

    cechy: "profil" (profil pacjenta z etapu 2, 38 cech po imputacji), nazwa wariantu profilu przekazanego
    do przebieg(profile=...), nazwa zestawu przekazanego do przebieg(zestawy=...) albo None (losowy ranking,
    budowa niepotrzebna).
    budowa: funkcja (ziarno) -> nowy estymator z fit i predict_proba; ziarno to [ziarno modeli, ziarno
    ukrywania, fold oceny], więc model losowy różni się między układami, a drugie uruchomienie daje to samo."""
    nazwa: str
    cechy: Optional[str]
    budowa: Optional[Callable] = None


LOSOWY = Model("losowy ranking", None)
PROFIL = "profil"     # profil pacjenta z etapu 2 w ustawieniach domyślnych (38 cech, mediana)


def wejscie(meta: dict = None) -> dict:
    """Odciski wyników etapu 2, na których liczymy: dane, przydział, listy ukrytych, grupy braków, imputacja.
    Dwa przebiegi można porównywać tylko przy tych samych odciskach."""
    if meta is None:
        _, meta = etap2.wczytaj_przydzial()
    return {"odcisk_danych_sha256": meta["odcisk_danych_sha256"],
            "odcisk_przydzialu_sha256": meta["odcisk_przydzialu_sha256"],
            **{plik: odcisk_pliku(config2.WYNIKI / plik) for plik in
               ("ukryci_pacjenci.csv", "grupy_brakow_pacjenci.csv", "imputacja_38.json")}}


def _pacjenci(rekordy: pd.DataFrame, pozycje) -> pd.Index:
    return pd.Index(np.sort(rekordy[KOL_PACJENT].iloc[pozycje].unique()), name=KOL_PACJENT)


def przebieg(modele: list, zestawy: Optional[Callable] = None, ziarno_modeli: int = 0, postep=None,
             profile: Optional[dict] = None) -> tuple:
    """(miary: model × ziarno × układ, predykcje: model × ziarno × pacjent puli, opis wejścia i ustawień).

    modele: lista Model. cechy="profil" daje profil pacjenta z etapu 2 (etap2.wczytaj_profil), cechy=None
    losowy ranking, a inna nazwa wariant profilu z `profile` albo zestaw z `zestawy`.
    zestawy: funkcja (rekordy pacjentów foldów roboczych przed imputacją) -> {nazwa: cechy na pacjenta};
    tak dostają swoje cechy modele kontrolne.
    profile: warianty profilu do analizy wrażliwości, {nazwa: ustawienia etap2.wczytaj_profil}, np.
    {"profil pierwszy_rekord": {"regula": "pierwszy_rekord"}} albo {"profil 34": {"zestaw": "34"}}. Jak
    "profil", liczą się w każdym układzie osobno, z foldów po imputacji tego układu."""
    assert PROFIL not in (profile or {}), f"'{PROFIL}' to profil domyślny etapu 2; wariant nazwij inaczej"
    profile = {PROFIL: {}, **(profile or {})}
    rekordy = etap2.wczytaj_rekordy()
    przydzial, meta = etap2.wczytaj_przydzial()
    ukryci = etap2.wczytaj_ukrytych()                          # tylko foldy robocze
    uklady = etap2.uklady(rekordy, przydzial)                  # tylko układy robocze
    pac = pacjenci_robocze(rekordy, przydzial)
    etykieta = pac["label"]
    dodatkowe = zestawy(rekordy[rekordy[KOL_PACJENT].isin(pac.index)]) if zestawy else {}
    assert not set(dodatkowe) & set(profile), "ta sama nazwa w zestawach cech i w wariantach profilu"
    brak = {m.cechy for m in modele} - set(dodatkowe) - set(profile) - {None}
    assert not brak, f"brak zestawów cech: {brak}"
    ziarna = sorted(int(z) for z in ukryci["seed"].unique())
    uzyte_profile = [p for p in profile if any(m.cechy == p for m in modele)]

    wiersze, predykcje = [], []
    for uklad in uklady:
        p_tr, p_oc = _pacjenci(rekordy, uklad.trening), _pacjenci(rekordy, uklad.ocena)
        assert set(pac.loc[p_oc, "fold"]) == {uklad.fold_oceny}
        assert uklad.fold_oceny not in set(pac.loc[p_tr, "fold"])
        cechy = dict(dodatkowe)
        for p in uzyte_profile:
            X_tr, X_oc = etap2.wczytaj_profil(uklad.nazwa, **profile[p])
            assert X_tr.index.equals(p_tr) and X_oc.index.equals(p_oc), f"{uklad.nazwa}: {p} inny niż układ"
            cechy[p] = pd.concat([X_tr, X_oc])
        for z in ziarna:
            ukr = set(ukryci.loc[ukryci["seed"] == z, KOL_PACJENT])
            y = etykieta_treningu(p_tr, etykieta, ukr)
            pula = pula_oceny(p_oc, etykieta, ukr)
            oczekiwani = int(((ukryci["seed"] == z) & (ukryci["fold"] == uklad.fold_oceny)).sum())
            assert int(pula.isin(list(ukr)).sum()) == oczekiwani, "pula nie zawiera wszystkich ukrytych foldu"
            for m in modele:
                if m.cechy is None:
                    rng = np.random.default_rng([config.ZIARNO_LOSOWEGO_RANKINGU, z, uklad.fold_oceny])
                    wynik = rng.random(len(pula))
                else:
                    X = cechy[m.cechy]
                    model = m.budowa([ziarno_modeli, z, uklad.fold_oceny]).fit(X.loc[y.index], y)
                    wynik = model.predict_proba(X.loc[pula])[:, 1]
                w = pd.Series(wynik, index=pula)
                assert np.isfinite(w.to_numpy()).all(), f"{m.nazwa}: wynik nieskończony albo NaN"
                wiersze.append({"model": m.nazwa, "ziarno": z, "uklad": uklad.nazwa, **miary(w, ukr, pac)})
                predykcje.append(pd.DataFrame({"model": m.nazwa, "ziarno": z, "uklad": uklad.nazwa,
                                               KOL_PACJENT: pula.to_numpy(), "wynik": w.to_numpy()}))
        if postep:
            postep(f"    {uklad.nazwa}: trening {len(p_tr):,} pacjentów (widocznych chorych {int(y.sum())}), "
                   f"pula {len(pula):,}, ukrytych {oczekiwani}; ziarna {ziarna} gotowe")

    opis = {
        "modele": [m.nazwa for m in modele],
        "uklady": [u.nazwa for u in uklady],
        "ziarna_ukrywania": ziarna,
        "etap2": {"wariant": config2.WARIANT, "liczba_foldow": config2.LICZBA_FOLDOW,
                  "udzial_ukrytych": config2.UDZIAL_UKRYTYCH, "regula_profilu": config2.REGULA_PROFILU},
        "ocena": {"Q": list(config.Q), "Q_GLOWNE": config.Q_GLOWNE,
                  "MIN_UKRYTYCH_W_GRUPIE": config.MIN_UKRYTYCH_W_GRUPIE,
                  "MIN_KOR_W_GRUPIE": config.MIN_KOR_W_GRUPIE,
                  "ZIARNO_LOSOWEGO_RANKINGU": config.ZIARNO_LOSOWEGO_RANKINGU, "ziarno_modeli": ziarno_modeli},
        "wejscie": wejscie(meta),
        "liczebnosci": {"pacjenci_foldow_roboczych": int(len(pac)), "chorzy": int(etykieta.sum()),
                        "KOR": int((etykieta == 0).sum())},
        "wersje": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                   "pandas": pd.__version__, "numpy": np.__version__},
    }
    warianty_profilu = {p: profile[p] for p in uzyte_profile if p != PROFIL}
    if warianty_profilu:                    # tylko wtedy, żeby opis przebiegów bez wariantów się nie zmienił
        opis["profile"] = warianty_profilu
    return pd.DataFrame(wiersze), pd.concat(predykcje, ignore_index=True), opis


def wyniki_ziaren(m: pd.DataFrame) -> pd.DataFrame:
    """Jeden wiersz na model × ziarno: foldy robocze połączone (PLAN §13.3), AUC jako średnia foldów,
    pokrycie = jaka część ukrytych wchodzi do oceny bez skrótu."""
    wiersze = []
    for (model, z), g in m.groupby(["model", "ziarno"], sort=False):
        w = {"model": model, "ziarno": z, **{kol: polacz(g[kol], g[n]) for kol, n in MIARY}, "AUC": g["AUC"].mean()}
        for kol, n in MIARY[3:]:
            w[f"pokrycie {kol[5:]}"] = g[n].sum() / g["n_ukrytych"].sum()
        wiersze.append(w)
    return pd.DataFrame(wiersze)


def podsumuj(z: pd.DataFrame) -> pd.DataFrame:
    """Średnia z ziaren; dla R@5% także najmniejsza i największa wartość ziarna."""
    kolumny = [k for k, _ in MIARY] + ["AUC"] + [k for k in z.columns if k.startswith("pokrycie")]
    s = z.groupby("model", sort=False)[kolumny].mean()
    s.insert(1, "R@5% min", z.groupby("model", sort=False)["R@5%"].min())
    s.insert(2, "R@5% max", z.groupby("model", sort=False)["R@5%"].max())
    return s


def przewaga(z: pd.DataFrame, model: str, kontrola: str) -> pd.DataFrame:
    """Różnica model − kontrola w tym samym ziarnie (te same pule i ukryci): średnia i zakres z ziaren."""
    kolumny = ["R@5%", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów"]
    t = z.set_index(["model", "ziarno"])[kolumny]
    d = t.loc[model] - t.loc[kontrola]
    return pd.DataFrame({"średnio": d.mean(), "najmniej": d.min(), "najwięcej": d.max()})


def zapisz(m: pd.DataFrame, predykcje: pd.DataFrame, opis: dict, wyniki, katalog_predykcji, nazwa: str) -> None:
    """Miary i podsumowania (bez identyfikatorów pacjentów) do `wyniki`, predykcje dla pacjentów do
    `katalog_predykcji` jako <nazwa>_predykcje.parquet (config.katalogi daje oba katalogi). Pliki nie mają
    znaczników czasu, więc drugie uruchomienie daje identyczne."""
    wyniki.mkdir(parents=True, exist_ok=True)
    katalog_predykcji.mkdir(parents=True, exist_ok=True)
    z = wyniki_ziaren(m)
    m.round(10).to_csv(wyniki / "miary_przebiegow.csv", index=False)
    z.round(10).to_csv(wyniki / "wyniki_ziaren.csv", index=False)
    podsumuj(z).round(10).to_csv(wyniki / "podsumowanie.csv")
    (wyniki / "opis.json").write_text(json.dumps(opis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    predykcje.to_parquet(katalog_predykcji / f"{nazwa}_predykcje.parquet", index=False)
