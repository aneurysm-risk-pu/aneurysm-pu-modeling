"""
Imputacja MICE w układach foldów (#47), dla dowolnej listy cech.

Każdy układ dopasowuje się wyłącznie na swojej części treningowej (#51):
  1. MinMaxScaler na kompletnych wierszach treningu,
  2. IterativeImputer (MICE: ExtraTrees, 7 iteracji, 78 drzew, głębokość 10) na przeskalowanym treningu,
  3. część oceny tylko przeliczana (transform, nigdy fit),
  4. powrót do jednostek badań (odwrócenie skalera).
W układach roboczych fold testowy nie trafia ani do treningu, ani do oceny, więc imputer go nie widzi.

Powtarzalność (decyzja z 02.12.2026): drzewa dopasowują się równolegle, a predykcja idzie w jednym
wątku, więc predykcje drzew sumują się zawsze w tej samej kolejności i dwa przebiegi dają identyczne
pliki. Przy predykcji równoległej wyniki różniły się między przebiegami o ok. 1e-13. Odcisk wyniku
(wartości zaokrąglone do 6 miejsc) służy do porównań między komputerami i wersjami bibliotek.

Wynik: data/processed/foldy_imputowane/<zestaw>/<układ>_{trening,ocena}.parquet (kolumny meta i cechy)
oraz opis przebiegu opis_{robocze,koncowy}.json obok nich: dane, przydział, parametry, wersje, odciski.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import warnings
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pyarrow
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import MinMaxScaler

from .config import (FOLDY_IMPUTOWANE, KOL_ETYKIETA, KOL_PACJENT, KOL_REKORD, META, MICE, ZESTAW_CECH,
                     ZIARNO_MICE)
from .podzial import (fold_testowy, foldy_robocze, kolumny_cech, uklady, wczytaj_przydzial, wersje,
                      zapisz_json)


class ExtraTreesStalaKolejnosc(ExtraTreesRegressor):
    """ExtraTreesRegressor, którego predykcja idzie w jednym wątku, w stałej kolejności drzew."""

    def predict(self, X):
        n_jobs, self.n_jobs = self.n_jobs, 1
        try:
            return super().predict(X)
        finally:
            self.n_jobs = n_jobs


def zbuduj_imputer(parametry: dict = MICE, ziarno: int = ZIARNO_MICE) -> IterativeImputer:
    drzewa = ExtraTreesStalaKolejnosc(n_estimators=parametry["n_estimators"], max_depth=parametry["max_depth"],
                                      random_state=ziarno, n_jobs=-1)
    return IterativeImputer(estimator=drzewa, max_iter=parametry["max_iter"], min_value=0.0, max_value=1.0,
                            random_state=ziarno, verbose=0)


def dopasuj(X_trening: pd.DataFrame, parametry: dict = MICE, ziarno: int = ZIARNO_MICE) -> tuple:
    """(skaler, imputer, trening po imputacji w skali [0, 1]): dopasowanie wyłącznie na treningu.

    MinMaxScaler uczy się zakresów z kompletnych wierszy treningu; przy przeliczaniu braki zostają brakami.
    """
    kompletne = X_trening.dropna()
    if kompletne.empty:
        raise ValueError("w treningu nie ma kompletnych wierszy, więc skaler nie ma na czym się dopasować")
    skaler = MinMaxScaler().fit(kompletne.to_numpy(dtype=float))
    imputer = zbuduj_imputer(parametry, ziarno)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_trening_skal = imputer.fit_transform(skaler.transform(X_trening.to_numpy(dtype=float)))
    if X_trening_skal.shape[1] != X_trening.shape[1]:
        raise ValueError("cecha bez żadnej wartości w treningu: imputer by ją pominął")
    return skaler, imputer, X_trening_skal


def imputuj(X_trening: pd.DataFrame, X_ocena: pd.DataFrame, parametry: dict = MICE,
            ziarno: int = ZIARNO_MICE) -> tuple:
    """Imputacja jednego układu: (trening, ocena) po imputacji, w jednostkach badań."""
    skaler, imputer, X_trening_skal = dopasuj(X_trening, parametry, ziarno)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_ocena_skal = imputer.transform(skaler.transform(X_ocena.to_numpy(dtype=float)))  # nigdy fit
    return skaler.inverse_transform(X_trening_skal), skaler.inverse_transform(X_ocena_skal)


def odcisk_wyniku(X_trening_imp: np.ndarray, X_ocena_imp: np.ndarray) -> str:
    """Skrót wartości po imputacji zaokrąglonych do 6 miejsc: ten sam na dwóch komputerach = ten sam wynik."""
    h = hashlib.sha256()
    for X in (X_trening_imp, X_ocena_imp):
        h.update(np.round(X, 6).astype(np.float64).tobytes())
    return h.hexdigest()[:16]


def udzial_uzupelnionych(X: pd.DataFrame, etykiety: pd.Series) -> dict:
    """Odsetek komórek, które uzupełnia MICE, osobno w KOR i NEURO."""
    braki = X.isna().to_numpy()
    wynik = {}
    for nazwa, k in (("KOR", 0), ("NEURO", 1)):
        maska = (etykiety == k).to_numpy()
        wynik[nazwa] = round(float(braki[maska].mean()), 6) if maska.any() else None
    return wynik


def uzupelnione(rekordy: pd.DataFrame, czesc: pd.DataFrame, cechy: Optional[list] = None) -> pd.DataFrame:
    """True tam, gdzie wartość w części po imputacji wpisało MICE (w rekordy.csv był brak).

    Wiersze i kolumny jak w `czesc` (bez kolumn meta); rekordy łączone po custom_id.
    """
    cechy = [c for c in czesc.columns if c not in META] if cechy is None else list(cechy)
    przed = rekordy.set_index(KOL_REKORD).loc[czesc[KOL_REKORD].to_numpy(), cechy]
    return pd.DataFrame(przed.isna().to_numpy(), index=czesc.index, columns=cechy)


def _sprawdz_zestaw(zestaw: str, cechy: list, rekordy: pd.DataFrame) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", zestaw):
        raise ValueError(f"nazwa zestawu {zestaw!r}: dozwolone litery, cyfry, '_' i '-'")
    if not cechy or len(set(cechy)) != len(cechy):
        raise ValueError("lista cech jest pusta albo ma powtórzenia")
    zle = [c for c in cechy if c in META or c not in rekordy.columns]
    if zle:
        raise ValueError(f"to nie są cechy z rekordy.csv: {zle}")


def imputuj_uklady(rekordy: pd.DataFrame, przydzial: pd.Series, meta_przydzialu: dict,
                   cechy: Optional[list] = None, zestaw: str = ZESTAW_CECH, test_koncowy: bool = False,
                   katalog_foldow: Path = FOLDY_IMPUTOWANE, katalog_opisu: Optional[Path] = None,
                   parametry: dict = MICE, wypisz: Callable = print) -> dict:
    """Imputuje układy robocze (albo, po jawnym test_koncowy=True, układ końcowy) i zapisuje je jako
    parquet z opisem przebiegu. Opis trafia też do `katalog_opisu`, jeśli jest podany (w etapie 2:
    2-foldy/results/imputacja_<zestaw>[_koncowy].json)."""
    cechy = kolumny_cech(rekordy) if cechy is None else list(cechy)
    _sprawdz_zestaw(zestaw, cechy, rekordy)
    katalog = Path(katalog_foldow) / zestaw
    katalog.mkdir(parents=True, exist_ok=True)
    X, y = rekordy[cechy], rekordy[KOL_ETYKIETA]

    opisy, ocenieni = [], []
    for uklad in uklady(rekordy, przydzial, test_koncowy):
        t0 = time.time()
        X_tr, X_oc = X.iloc[uklad.trening].reset_index(drop=True), X.iloc[uklad.ocena].reset_index(drop=True)
        X_tr_imp, X_oc_imp = imputuj(X_tr, X_oc, parametry)
        for nazwa, X_imp in (("trening", X_tr_imp), ("ocena", X_oc_imp)):
            assert not np.isnan(X_imp).any(), f"{uklad.nazwa}: braki w części {nazwa} po imputacji"
            assert (X_imp >= 0).all(), f"{uklad.nazwa}: wartości ujemne w części {nazwa} po imputacji"
        ocena_pacjenci = rekordy[KOL_PACJENT].iloc[uklad.ocena]
        ocenieni.extend(ocena_pacjenci.unique())
        opis = {
            "uklad": uklad.nazwa,
            "fold_oceny": uklad.fold_oceny,
            "foldy_treningu": sorted(int(f) for f in przydzial.loc[rekordy[KOL_PACJENT].iloc[uklad.trening].unique()].unique()),
            "rekordy_trening": int(len(uklad.trening)),
            "rekordy_ocena": int(len(uklad.ocena)),
            "pacjenci_ocena": int(ocena_pacjenci.nunique()),
            "udzial_chorych_rekordy_ocena": round(float(y.iloc[uklad.ocena].mean()), 6),
            "uzupelnione_trening": udzial_uzupelnionych(X_tr, y.iloc[uklad.trening]),
            "uzupelnione_ocena": udzial_uzupelnionych(X_oc, y.iloc[uklad.ocena]),
            "odcisk_wyniku": odcisk_wyniku(X_tr_imp, X_oc_imp),
        }
        opisy.append(opis)
        for czesc, pozycje, X_imp in (("trening", uklad.trening, X_tr_imp), ("ocena", uklad.ocena, X_oc_imp)):
            wynik = pd.concat([rekordy[META].iloc[pozycje].reset_index(drop=True),
                               pd.DataFrame(X_imp, columns=cechy)], axis=1)
            wynik.to_parquet(katalog / f"{uklad.nazwa}_{czesc}.parquet", index=False)
        uzup = {k: "—" if v is None else f"{v:.1%}" for k, v in opis["uzupelnione_ocena"].items()}
        wypisz(f"    {uklad.nazwa}: trening {opis['rekordy_trening']:,} rekordów, ocena {opis['rekordy_ocena']:,}; "
               f"uzupełnione w ocenie KOR {uzup['KOR']}, NEURO {uzup['NEURO']}; "
               f"{(time.time() - t0) / 60:.1f} min; odcisk {opis['odcisk_wyniku']}")

    fold_rekordu = rekordy[KOL_PACJENT].map(przydzial)
    foldy_oceny = [fold_testowy(przydzial)] if test_koncowy else foldy_robocze(przydzial)
    oczekiwani = set(rekordy.loc[fold_rekordu.isin(foldy_oceny), KOL_PACJENT])
    assert len(ocenieni) == len(set(ocenieni)) and set(ocenieni) == oczekiwani, \
        "pacjent pominięty albo powtórzony w częściach oceny"

    tryb = "koncowy" if test_koncowy else "robocze"
    przebieg = {
        "zestaw": zestaw,
        "tryb": tryb,
        "plik_danych": meta_przydzialu["plik_danych"],
        "odcisk_danych_sha256": meta_przydzialu["odcisk_danych_sha256"],
        "odcisk_przydzialu_sha256": meta_przydzialu["odcisk_przydzialu_sha256"],
        "mice": {**parametry, "ziarno": ZIARNO_MICE,
                 "estymator": "ExtraTreesRegressor, dopasowanie równoległe, predykcja w jednym wątku",
                 "skaler": "MinMaxScaler na kompletnych wierszach treningu, odwracany po imputacji"},
        "cechy": cechy,
        "uklady": opisy,
        "wersje": {**wersje(), "pyarrow": pyarrow.__version__},
    }
    zapisz_json(przebieg, katalog / f"opis_{tryb}.json")
    if katalog_opisu is not None:
        zapisz_json(przebieg, Path(katalog_opisu) / f"imputacja_{zestaw}{'_koncowy' if test_koncowy else ''}.json")
    return przebieg


def wczytaj_uklad(nazwa: str, zestaw: str = ZESTAW_CECH, test_koncowy: bool = False,
                  katalog_foldow: Path = FOLDY_IMPUTOWANE, meta_przydzialu: Optional[dict] = None) -> tuple:
    """(trening, ocena) układu po imputacji: kolumny meta i cechy zestawu.

    Układ końcowy ("koncowy") tylko po jawnym test_koncowy=True. Sprawdza, że pliki powstały z obecnego
    przydziału i danych oraz że ich treść zgadza się z odciskiem w opisie przebiegu.
    """
    if nazwa == "koncowy" and not test_koncowy:
        raise PermissionError("układ końcowy (fold testowy) wymaga jawnego test_koncowy=True")
    if meta_przydzialu is None:
        _, meta_przydzialu = wczytaj_przydzial()
    katalog = Path(katalog_foldow) / zestaw
    tryb = "koncowy" if nazwa == "koncowy" else "robocze"
    plik_opisu = katalog / f"opis_{tryb}.json"
    if not plik_opisu.exists():
        raise FileNotFoundError(f"brak {plik_opisu}: uruchom imputację tego zestawu")
    opis = json.loads(plik_opisu.read_text(encoding="utf-8"))
    for klucz in ("odcisk_danych_sha256", "odcisk_przydzialu_sha256"):
        if opis[klucz] != meta_przydzialu[klucz]:
            raise RuntimeError(f"foldy zestawu {zestaw} powstały z innych danych albo innego przydziału; "
                               "uruchom imputację ponownie")
    zapis = [u for u in opis["uklady"] if u["uklad"] == nazwa]
    if not zapis:
        raise KeyError(f"brak układu {nazwa} w {plik_opisu.name}")
    trening = pd.read_parquet(katalog / f"{nazwa}_trening.parquet")
    ocena = pd.read_parquet(katalog / f"{nazwa}_ocena.parquet")
    cechy = opis["cechy"]
    if list(trening.columns) != META + cechy or list(ocena.columns) != META + cechy:
        raise RuntimeError(f"{nazwa}: kolumny inne niż w opisie przebiegu")
    if odcisk_wyniku(trening[cechy].to_numpy(dtype=float), ocena[cechy].to_numpy(dtype=float)) != zapis[0]["odcisk_wyniku"]:
        raise RuntimeError(f"{nazwa}: pliki różnią się od opisu przebiegu (odcisk)")
    return trening, ocena
