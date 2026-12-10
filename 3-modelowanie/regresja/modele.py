"""
Lista modeli regresji: wynik główny i warianty analizy wrażliwości z config.py jako wpisy Model(...) wspólnej
oceny (3-modelowanie/ocena). Każdy model to standaryzacja dopasowana tylko na treningu i regresja logistyczna.
"""

from sklearn.linear_model import LogisticRegression

from etap2 import z_standaryzacja
from ocena.przebieg import PROFIL, Model

from . import config


def parametry(zmiany: dict = None) -> dict:
    """Parametry LogisticRegression: ustawienia wyniku głównego z ewentualnymi zmianami wariantu."""
    return {**config.REGRESJA, **(zmiany or {})}


class Budowa:
    """budowa(ziarno) dla przebieg(): nowa standaryzacja z regresją o podanych parametrach.

    Zapamiętuje każdy zbudowany model razem z ziarnem [ziarno modeli, ziarno ukrywania, fold oceny], bo
    przebieg() dopasowuje model w miejscu i go nie zwraca, a współczynniki czytamy po przebiegu."""

    def __init__(self, zmiany: dict = None):
        self.parametry = parametry(zmiany)
        self.zbudowane = []

    def __call__(self, ziarno=None):
        model = z_standaryzacja(LogisticRegression(**self.parametry))
        self.zbudowane.append((None if ziarno is None else tuple(int(z) for z in ziarno), model))
        return model


def nazwa_profilu(ustawienia: dict) -> str:
    """Nazwa cech wariantu profilu w przebiegu, np. "profil regula=pierwszy_rekord"."""
    return PROFIL + " " + " ".join(f"{k}={v}" for k, v in sorted(ustawienia.items()))


def modele() -> tuple:
    """(lista Model: wynik główny i warianty z config.WARIANTY; warianty profilu dla przebieg(profile=...))."""
    lista, profile = [Model(config.WYNIK_GLOWNY, PROFIL, Budowa())], {}
    for nazwa, zmiana in config.WARIANTY.items():
        cechy = PROFIL
        if "profil" in zmiana:
            cechy = nazwa_profilu(zmiana["profil"])
            profile[cechy] = dict(zmiana["profil"])
        lista.append(Model(nazwa, cechy, Budowa(zmiana.get("regresja"))))
    return lista, profile
