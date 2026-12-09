"""
Modele kontrolne (#31): poprzeczka, którą musi pobić każdy model etapu 3. Przeniesione z aneurysm-data
(5-modelowanie/kontrolne.py, 50af72c, i kontrola „wszystkie skróty” z 6-modelowanie-etap3/etap3/porownanie.py).

Model kontrolny dostaje tylko informację, która nie jest chorobą (np. ile badań miał pacjent). Jeśli już
on dobrze „znajduje” ukrytych chorych, to taki wynik da się osiągnąć skrótem. Właściwy model musi być od
kontroli wyraźnie lepszy.

Cechy kontroli liczymy z rekordów przed imputacją (rekordy.csv), jeden wiersz na pacjenta. Nie używają
etykiety. Każdy zestaw dostaje regresję logistyczną, a wzorzec braków i wszystkie skróty dodatkowo
HistGradientBoosting (HGB), bo drzewa wyciągają ze skrótów dużo więcej.

  - losowy ranking   oczekiwany wynik = q (dół skali)
  - wiek i płeć      sama demografia
  - liczba badań     ile rekordów ma pacjent (KOR: 1–3, NEURO: 1–7)
  - okres badań      data pierwszego i ostatniego badania (KOR tylko 29.12.2019–26.12.2021)
  - wzorzec braków   które badania wykonano: udział rekordów pacjenta z pomiarem każdej cechy
  - wszystkie skróty cztery powyższe zestawy razem
  - nazwy badań      jeszcze nie ma: czeka na słownik nazw badań (#41)
"""

from typing import Callable, NamedTuple, Optional

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from etap2 import z_standaryzacja
from etap2.config import DEMOGRAFIA, KOL_DATA, KOL_PACJENT
from etap2.podzial import kolumny_cech

from .config import HGB, REGRESJA

ZESTAWY = ("wiek i płeć", "liczba badań", "okres badań", "wzorzec braków", "wszystkie skróty")


def regresja():
    """Regresja logistyczna z karą L2, poprzedzona standaryzacją dopasowywaną tylko na danych z fit() (#51)."""
    return z_standaryzacja(LogisticRegression(**REGRESJA))


def hgb():
    """HistGradientBoosting z ustawieniami kontroli Sprintu 6."""
    return HistGradientBoostingClassifier(**HGB)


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


class Model(NamedTuple):
    """Model w przebiegu: nazwa, skąd bierze cechy i jak go zbudować.

    cechy: "profil" (profil pacjenta z etapu 2), nazwa zestawu kontroli albo None (losowy ranking).
    budowa: funkcja (ziarno) -> estymator z fit i predict_proba; ziarno to [ziarno modelu, ziarno ukrywania,
    fold oceny], więc modele losowe różnią się między układami, a drugie uruchomienie daje to samo."""
    nazwa: str
    cechy: Optional[str]
    budowa: Optional[Callable]


LOSOWY = Model("losowy ranking", None, None)
KONTROLE = [LOSOWY] + [Model(f"kontrola: {z}", z, lambda ziarno: regresja()) for z in ZESTAWY] + [
    Model("kontrola: wzorzec braków (HGB)", "wzorzec braków", lambda ziarno: hgb()),
    Model("kontrola: wszystkie skróty (HGB)", "wszystkie skróty", lambda ziarno: hgb()),
]
