"""
Lista modeli kontrolnych (#31).

Kontrola to metoda uczenia, która dostaje tylko skróty (cechy.py), a nie wyniki badań. Jej wynik mówi,
ile ukrytych chorych da się „znaleźć” bez wiedzy o chorobie. Model właściwy musi być od niej wyraźnie
lepszy, zwłaszcza w ocenach bez skrótów.

Każdy zestaw skrótów liczymy dwiema metodami:
  - regresja logistyczna: łączy cechy liniowo, więc nie wyciąga wszystkiego ze skrótu, np. „badania tylko
    w latach 2020–2021” to przedział, a nie kierunek;
  - HistGradientBoosting (HGB): drzewa wyciągają ze skrótu prawie wszystko, więc to górne oszacowanie
    tego, ile daje sam skrót.
Ustawienia są stałe, bez strojenia. Dla modelu właściwego z inną metodą kontrolę tą samą metodą daje
dla_metody(): wtedy model i jego kontrola różnią się tylko tym, czy widzą wyniki badań.
"""

from typing import Callable

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from etap2 import z_standaryzacja
from ocena.przebieg import LOSOWY, Model

from .cechy import ZESTAWY

REGRESJA = {"C": 1.0, "max_iter": 1000}                               # kara L2, solver lbfgs, bez wag klas
HGB = {"max_iter": 300, "learning_rate": 0.05, "random_state": 0}     # jak w kontrolach Sprintu 6


def regresja(ziarno=None):
    """Regresja logistyczna z karą L2, poprzedzona standaryzacją dopasowywaną tylko na danych z fit() (#51)."""
    return z_standaryzacja(LogisticRegression(**REGRESJA))


def hgb(ziarno=None):
    """HistGradientBoosting z ustawieniami kontroli Sprintu 6 (stałe ziarno, więc wynik powtarzalny)."""
    return HistGradientBoostingClassifier(**HGB)


def dla_metody(metoda: str, budowa: Callable) -> list:
    """Kontrole jedną metodą: każdy zestaw skrótów jako Model(„kontrola: <zestaw> (<metoda>)”)."""
    return [Model(f"kontrola: {z} ({metoda})", z, budowa) for z in ZESTAWY]


KONTROLE = [LOSOWY] + dla_metody("regresja", regresja) + dla_metody("HGB", hgb)
USTAWIENIA = {"regresja": REGRESJA, "HGB": HGB}
