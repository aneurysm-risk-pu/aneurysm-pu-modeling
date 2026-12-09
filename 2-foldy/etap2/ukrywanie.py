"""
Stałe listy ukrytych chorych (#39).

Dla każdego ziarna w każdym foldzie ukrywamy ten sam odsetek chorych: round(udział × liczba chorych
w foldzie), losowanych bez zwracania. Losowanie foldu zależy tylko od pary (ziarno, fold), więc listy
foldów roboczych nie zależą od foldu testowego. Dlatego zamrażamy od razu listy wszystkich foldów,
a fold testowy wydaje dopiero test_koncowy=True (decyzja z 02.12.2026).

Imputacja nie korzysta z etykiety, więc ukrywanie na nią nie wpływa.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import KOL_PACJENT, UDZIAL_UKRYTYCH, WYNIKI, ZIARNA_UKRYWANIA, polecenie_zamrozenia
from .podzial import fold_testowy, odcisk_pliku, wczytaj_tabele_przydzialu, zapisz_json

PLIK_LISTY = "ukryci_pacjenci.csv"
PLIK_META = "ukryci_pacjenci_meta.json"
KOLUMNY = ["seed", KOL_PACJENT, "fold"]


def zbuduj_listy_ukrytych(przydzial: pd.Series, etykiety: pd.Series, udzial: float = UDZIAL_UKRYTYCH,
                          ziarna: tuple = ZIARNA_UKRYWANIA) -> pd.DataFrame:
    """Tabela (seed, patient_id, fold) dla wszystkich ziaren i foldów; `etykiety`: patient_id → 0/1."""
    if not 0 < udzial < 1:
        raise ValueError("udział ukrytych musi być z przedziału (0, 1)")
    if not ziarna or len(set(ziarna)) != len(ziarna):
        raise ValueError("ziarna muszą być niepustą listą bez powtórzeń")
    fold_pacjenta = przydzial.reindex(etykiety.index)
    if fold_pacjenta.isna().any():
        raise ValueError("przydział nie obejmuje wszystkich pacjentów")
    chorzy = etykiety.index[etykiety.to_numpy() == 1]
    wynik = []
    for ziarno in ziarna:
        for fold in sorted(int(f) for f in przydzial.unique()):
            ids = np.sort(chorzy[fold_pacjenta.loc[chorzy].to_numpy() == fold].to_numpy())
            rng = np.random.default_rng(np.random.SeedSequence([int(ziarno), fold]))
            wybrani = np.sort(rng.choice(ids, size=int(round(udzial * len(ids))), replace=False))
            wynik.extend((int(ziarno), pid, fold) for pid in wybrani)
    return (pd.DataFrame(wynik, columns=KOLUMNY)
            .sort_values(["seed", "fold", KOL_PACJENT], kind="stable").reset_index(drop=True))


def zapisz_listy(listy: pd.DataFrame, meta_przydzialu: dict, katalog: Path = WYNIKI,
                 udzial: float = UDZIAL_UKRYTYCH, ziarna: tuple = ZIARNA_UKRYWANIA) -> dict:
    """Zamraża listy wszystkich foldów razem z odciskiem przydziału, z którego powstały."""
    katalog = Path(katalog)
    listy.to_csv(katalog / PLIK_LISTY, index=False)
    meta = {
        "udzial_ukrytych": udzial,
        "ziarna": list(ziarna),
        "regula_zaokraglenia": "round(udzial * liczba chorych w foldzie)",
        "losowanie": "numpy.random.default_rng(SeedSequence([ziarno, fold])), bez zwracania",
        "foldy": sorted(int(f) for f in listy["fold"].unique()),
        "fold_testowy": meta_przydzialu["ustawienia"]["fold_testowy"],
        "odcisk_danych_sha256": meta_przydzialu["odcisk_danych_sha256"],
        "odcisk_przydzialu_sha256": meta_przydzialu["odcisk_przydzialu_sha256"],
        "odcisk_listy_sha256": odcisk_pliku(katalog / PLIK_LISTY),
        "wersje": {"numpy": np.__version__},
    }
    zapisz_json(meta, katalog / PLIK_META)
    return meta


def wczytaj_ukrytych(test_koncowy: bool = False, katalog: Path = WYNIKI) -> pd.DataFrame:
    """Zamrożone listy (seed, patient_id, fold). Domyślnie tylko foldy robocze; fold testowy
    dopiero po jawnym test_koncowy=True (do układu końcowego potrzebne są wtedy listy wszystkich foldów).

    Sprawdza, że listy powstały z obecnego przydziału, że plik się nie zmienił i że każdy ukryty jest
    chorym ze swojego foldu, a liczba ukrytych zgadza się z regułą."""
    katalog = Path(katalog)
    tabela, meta_przydzialu = wczytaj_tabele_przydzialu(katalog)
    meta = json.loads((katalog / PLIK_META).read_text(encoding="utf-8"))
    if katalog.resolve() == Path(WYNIKI).resolve() and meta["udzial_ukrytych"] != UDZIAL_UKRYTYCH:
        raise RuntimeError(f"zamrożone listy w {katalog} mają {meta['udzial_ukrytych']:.0%} ukrytych, a ustawienia "
                           f"{UDZIAL_UKRYTYCH:.0%}; uruchom {polecenie_zamrozenia()}")
    if meta["odcisk_przydzialu_sha256"] != meta_przydzialu["odcisk_przydzialu_sha256"]:
        raise RuntimeError(f"listy ukrytych powstały z innego przydziału; uruchom {polecenie_zamrozenia()}")
    if odcisk_pliku(katalog / PLIK_LISTY) != meta["odcisk_listy_sha256"]:
        raise RuntimeError(f"{PLIK_LISTY} zmienił się od zamrożenia")
    listy = pd.read_csv(katalog / PLIK_LISTY)
    if list(listy.columns) != KOLUMNY or listy.duplicated(["seed", KOL_PACJENT]).any():
        raise RuntimeError(f"{PLIK_LISTY}: nieoczekiwane kolumny albo powtórzony pacjent w ziarnie")
    pacjenci = tabela.loc[listy[KOL_PACJENT]]
    if not (pacjenci["label"].to_numpy() == 1).all() or not (pacjenci["fold"].to_numpy() == listy["fold"].to_numpy()).all():
        raise RuntimeError(f"{PLIK_LISTY}: ukryty spoza chorych swojego foldu")
    chorzy_w_foldzie = tabela.loc[tabela["label"] == 1, "fold"].value_counts()
    liczby = listy.groupby(["seed", "fold"]).size()
    oczekiwane = [int(round(meta["udzial_ukrytych"] * chorzy_w_foldzie[f])) for _, f in liczby.index]
    if set(listy["seed"]) != set(meta["ziarna"]) or liczby.tolist() != oczekiwane:
        raise RuntimeError(f"{PLIK_LISTY}: liczba ukrytych nie zgadza się z regułą")
    if not test_koncowy:
        listy = listy[listy["fold"] != fold_testowy(tabela["fold"])]
    return listy.reset_index(drop=True)
