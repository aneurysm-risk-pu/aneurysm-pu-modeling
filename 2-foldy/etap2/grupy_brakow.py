"""
Grupy pacjentów o podobnych brakach (#50).

Model może odróżniać KOR od NEURO po tym, jakie badania komuś zlecono, a nie po ich wartościach.
W grupie, w której wszyscy mają wykonane te same bloki badań, tego skrótu nie ma, więc wynik modelu
w takiej grupie mówi więcej.

Reguła (bez etykiety, taka sama dla każdego pacjenta):
  - 36 badań dzielimy na 8 bloków zlecanych razem (BLOKI w config.py),
  - blok jest „wykonany”, jeśli co najmniej jedna jego cecha była zmierzona w którymkolwiek rekordzie
    pacjenta; ta część reguły zależy od #30 (jak łączymy rekordy pacjenta) i może się zmienić,
  - grupa pacjenta to ciąg 0/1 dla 8 bloków, np. 11111101 (wszystko bez CRP).

Reguła nie korzysta z etykiety, więc przypisuje wszystkich pacjentów, także z foldu testowego.
Liczebności KOR i NEURO w grupach liczymy tylko na foldach roboczych.

Wynik: results/grupy_brakow_pacjenci.csv (patient_id → grupa) i results/grupy_brakow.csv (grupy w foldach
roboczych: KOR, NEURO, wykonane bloki, czy grupa jest mieszana, mediany liczby rekordów).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import BLOKI, DEMOGRAFIA, KOL_ETYKIETA, KOL_PACJENT, MIN_W_GRUPIE, WYNIKI
from .podzial import fold_testowy, kolumny_cech, wczytaj_przydzial

PLIK_PACJENCI = "grupy_brakow_pacjenci.csv"
PLIK_GRUPY = "grupy_brakow.csv"


def przypisz_grupy(rekordy: pd.DataFrame, bloki: dict = BLOKI) -> pd.Series:
    """patient_id → wzorzec bloków (1 = blok wykonany choć raz). Nie używa etykiety."""
    badania = sorted(c for c in kolumny_cech(rekordy) if c not in DEMOGRAFIA)
    if sorted(c for kolumny in bloki.values() for c in kolumny) != badania:
        raise ValueError("bloki nie pokrywają dokładnie badań z rekordy.csv; popraw BLOKI w config.py")
    wykonane = pd.DataFrame({b: rekordy[kolumny].notna().any(axis=1) for b, kolumny in bloki.items()})
    return wykonane.groupby(rekordy[KOL_PACJENT]).max().astype(int).astype(str).agg("".join, axis=1).rename("grupa")


def opis_wzorca(wzorzec: str, bloki: dict = BLOKI) -> str:
    wykonane = [b for b, z in zip(bloki, wzorzec) if z == "1"]
    return ", ".join(wykonane) if wykonane else "(brak badań)"


def tabela_grup(grupa: pd.Series, etykieta: pd.Series, n_rek: pd.Series,
                min_w_grupie: int = MIN_W_GRUPIE) -> pd.DataFrame:
    """Grupy podanych pacjentów: liczba KOR i NEURO, wykonane bloki, czy grupa jest mieszana
    (co najmniej `min_w_grupie` KOR i tyle samo NEURO) i mediana liczby rekordów w obu grupach."""
    t = pd.crosstab(grupa, etykieta).reindex(columns=[0, 1], fill_value=0)
    t.columns = ["KOR", "NEURO"]
    t["bloki_wykonane"] = [opis_wzorca(w) for w in t.index]
    t["mieszana"] = (t["KOR"] >= min_w_grupie) & (t["NEURO"] >= min_w_grupie)
    t["udzial_NEURO_w_grupie"] = (t["NEURO"] / (t["KOR"] + t["NEURO"])).round(4)
    mediana = n_rek.groupby([grupa, etykieta]).median().unstack().reindex(columns=[0, 1])
    t["mediana_rekordow_KOR"] = mediana[0].reindex(t.index)
    t["mediana_rekordow_NEURO"] = mediana[1].reindex(t.index)
    t.index.name = "grupa"
    return t.reset_index().sort_values(["NEURO", "grupa"], ascending=[False, True]).set_index("grupa")


def zapisz_grupy(rekordy: pd.DataFrame, przydzial: pd.Series, katalog: Path = WYNIKI) -> pd.DataFrame:
    """Zapisuje przypisanie wszystkich pacjentów i tabelę grup w foldach roboczych; zwraca tabelę."""
    katalog = Path(katalog)
    grupa = przypisz_grupy(rekordy)
    if set(grupa.index) != set(przydzial.index):
        raise ValueError("grupy braków i przydział obejmują różnych pacjentów")
    grupa.sort_index().to_frame().to_csv(katalog / PLIK_PACJENCI)
    robocze = przydzial.index[przydzial != fold_testowy(przydzial)]
    etykieta = rekordy.groupby(KOL_PACJENT)[KOL_ETYKIETA].max().loc[robocze]
    n_rek = rekordy.groupby(KOL_PACJENT).size().loc[robocze]
    tabela = tabela_grup(grupa.loc[robocze], etykieta, n_rek)
    tabela.to_csv(katalog / PLIK_GRUPY)
    return tabela


def czytaj_grupy(plik: Path) -> pd.Series:
    """patient_id → grupa; wzorzec czytany jako tekst, żeby nie zgubić zer na początku."""
    return pd.read_csv(plik, dtype={"grupa": str}).set_index(KOL_PACJENT)["grupa"]


def wczytaj_grupy_brakow(test_koncowy: bool = False, katalog: Path = WYNIKI) -> pd.Series:
    """patient_id → grupa. Domyślnie pacjenci foldów roboczych; fold testowy po jawnym test_koncowy=True."""
    przydzial, _ = wczytaj_przydzial(katalog)
    grupa = czytaj_grupy(Path(katalog) / PLIK_PACJENCI)
    if set(grupa.index) != set(przydzial.index):
        raise RuntimeError("grupy braków nie pasują do przydziału; uruchom python 2-foldy/uruchom.py")
    if not test_koncowy:
        grupa = grupa[przydzial.reindex(grupa.index).to_numpy() != fold_testowy(przydzial)]
    return grupa
