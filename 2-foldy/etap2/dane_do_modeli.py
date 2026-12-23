"""
Jeden plik dla etapu 3: data/processed/dane_do_modeli.parquet.

Zbiera w jednej tabeli wszystko, czego potrzebują notatniki z modelami: cechy pacjenta (mediana jego
rekordów po imputacji), fold, etykietę i informację, na których listach chory jest ukryty.

Imputację liczymy osobno w każdym układzie (trzy foldy uczą, czwarty jest oceną), więc każdy pacjent ma
w tabeli po jednym wierszu na układ. Kolumna `fold_oceny` mówi, który to układ.

Zamiast patient_id jest kolejny numer pacjenta, a pacjentów z foldu testowego nie ma wcale. To nadal dane
medyczne, więc plik zostaje poza gitem.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DANE_DO_MODELI, KOL_PACJENT, ZIARNA_UKRYWANIA
from .podzial import tabela_pacjentow, uklady
from .profil import wczytaj_profil
from .ukrywanie import wczytaj_ukrytych

WIEK_I_PLEC = ["patient_age", "patient_sex"]


def zapisz_dane_do_modeli(rekordy: pd.DataFrame, przydzial: pd.Series, plik: Path = DANE_DO_MODELI) -> pd.DataFrame:
    """Zapisuje i zwraca tabelę pacjentów foldów roboczych: opis pacjenta i jego 38 cech."""
    pacjenci = tabela_pacjentow(rekordy).set_index(KOL_PACJENT)
    ukryci = wczytaj_ukrytych()
    # Wieku i płci nigdy nie brakuje, więc bierzemy je wprost z rekordów, a nie z danych po imputacji.
    wiek_i_plec = rekordy.groupby(KOL_PACJENT)[WIEK_I_PLEC].median()

    czesci = []
    for uklad in uklady(rekordy, przydzial):
        cechy = pd.concat(wczytaj_profil(uklad.nazwa)).sort_index()
        cechy[WIEK_I_PLEC] = wiek_i_plec.loc[cechy.index]
        opis = pd.DataFrame({
            "pacjent": range(len(cechy)),
            "fold_oceny": uklad.fold_oceny,
            "fold": przydzial.loc[cechy.index].astype(int),
            "chory": pacjenci.loc[cechy.index, "label"] == 1,
            "w_oknie": pacjenci.loc[cechy.index, "w_oknie"],
        }, index=cechy.index)
        for ziarno in ZIARNA_UKRYWANIA:
            opis[f"ukryty_{ziarno}"] = cechy.index.isin(ukryci.loc[ukryci["seed"] == ziarno, KOL_PACJENT])
        czesci.append(pd.concat([opis, cechy], axis=1))

    dane = pd.concat(czesci, ignore_index=True)
    dane.to_parquet(plik, index=False)
    return dane
