"""
Cechy skrótów dla modeli kontrolnych (#31). Przeniesione z aneurysm-data (5-modelowanie/kontrolne.py, 50af72c,
i „wszystkie skróty” z 6-modelowanie-etap3/etap3/porownanie.py).

Cechy liczymy z rekordów przed imputacją (rekordy.csv), jeden wiersz na pacjenta, bez etykiety. Żadna nie
zawiera wyniku badania, tylko informację o tym, kiedy, ile i jakie badania zrobiono, oraz demografię:

  - wiek i płeć      mediana wieku i płeć
  - liczba badań     ile rekordów ma pacjent (KOR: 1–3, NEURO: 1–7)
  - okres badań      data pierwszego i ostatniego badania (KOR tylko 29.12.2019–26.12.2021)
  - wzorzec braków   które badania wykonano: udział rekordów pacjenta z pomiarem każdej cechy
  - wszystkie skróty cztery powyższe zestawy razem
  - nazwy badań      jeszcze nie ma: czeka na słownik nazw badań (#41)
"""

import pandas as pd

from etap2.config import DEMOGRAFIA, KOL_DATA, KOL_PACJENT
from etap2.podzial import kolumny_cech

ZESTAWY = ("wiek i płeć", "liczba badań", "okres badań", "wzorzec braków", "wszystkie skróty")


def _rok(d: pd.Series) -> pd.Series:
    return d.dt.year + (d.dt.dayofyear - 1) / 365.25


def zestawy_cech(rekordy: pd.DataFrame) -> dict:
    """nazwa zestawu -> cechy na pacjenta (indeks: patient_id, posortowany)."""
    cechy = kolumny_cech(rekordy)
    g = rekordy.groupby(KOL_PACJENT)
    z = {
        "wiek i płeć": g[DEMOGRAFIA].median(),
        "liczba badań": g.size().to_frame("n_rek"),
        "okres badań": pd.DataFrame({"pierwsze": _rok(g[KOL_DATA].min()), "ostatnie": _rok(g[KOL_DATA].max())}),
        "wzorzec braków": rekordy[cechy].notna().groupby(rekordy[KOL_PACJENT]).mean(),
    }
    # Kolumny wzorca braków dostają przedrostek, bo nazywają się tak samo jak badania i demografia.
    z["wszystkie skróty"] = pd.concat([z["wiek i płeć"], z["liczba badań"], z["okres badań"],
                                       z["wzorzec braków"].add_prefix("braki: ")], axis=1)
    return z
