"""
Etykiety PU i pula oceny (#29) oraz tabela pacjentów foldów roboczych.

W układzie (trening = foldy robocze bez jednego, ocena = ten jeden fold) i dla ziarna ukrywania:
  - etykieta treningu (observed_label): 1 = widoczny chory, 0 = KOR i ukryci chorzy z foldów treningu.
    KOR jako 0 to etykieta robocza, a nie „zdrowy”;
  - pula oceny: KOR i ukryci chorzy z foldu oceny. Widoczni chorzy foldu oceny są poza pulą, bo model
    widziałby ich jako oznaczonych.
"""

import pandas as pd

import etap2
from etap2.config import KOL_PACJENT
from etap2.podzial import tabela_pacjentow


def pacjenci_robocze(rekordy: pd.DataFrame, przydzial: pd.Series) -> pd.DataFrame:
    """Pacjenci foldów roboczych (indeks patient_id): label, n_rek, w_oknie (definicje etapu 2), fold i grupa
    braków. Fold testowy zostaje poza tabelą."""
    pac = tabela_pacjentow(rekordy).set_index(KOL_PACJENT)
    pac["fold"] = przydzial.reindex(pac.index)
    pac["grupa_brakow"] = etap2.wczytaj_grupy_brakow().reindex(pac.index)
    return pac[pac["fold"] < int(przydzial.max())]


def etykieta_treningu(pacjenci: pd.Index, etykieta: pd.Series, ukryci: set) -> pd.Series:
    """observed_label pacjentów treningu: 1 = widoczny chory, 0 = KOR i ukryci chorzy."""
    chory = etykieta.loc[pacjenci].to_numpy() == 1
    return pd.Series((chory & ~pacjenci.isin(list(ukryci))).astype(int), index=pacjenci, name="observed_label")


def pula_oceny(pacjenci: pd.Index, etykieta: pd.Series, ukryci: set) -> pd.Index:
    """Pacjenci części oceny, których model widzi jako nieoznaczonych: KOR i ukryci chorzy."""
    kor = etykieta.loc[pacjenci].to_numpy() == 0
    return pacjenci[kor | pacjenci.isin(list(ukryci))]
