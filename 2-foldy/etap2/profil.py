"""
Profil pacjenta (#30): jeden wiersz na pacjenta z jego rekordów po imputacji.

Model ocenia pacjenta, a pacjent ma od 1 do 7 rekordów. Reguła domyślna: mediana każdej cechy z rekordów
pacjenta (uzasadnienie: docs/sprints/sprint6/zadania/30_profil_pacjenta.md w aneurysm-data). Każdy pacjent
ma w treningu jeden wiersz, więc częściej badani nie ważą więcej. Pozostałe reguły służą do analizy
wrażliwości. Przeniesione z aneurysm-data (5-modelowanie/profil.py, 50af72c).

Profil liczymy przy odczycie, osobno dla treningu i oceny każdego układu, z zamrożonych foldów po
imputacji. Rekordy jednego pacjenta są zawsze w jednej części układu, więc profil nie łączy treningu z oceną.
"""

from __future__ import annotations

import pandas as pd

from .config import KOL_DATA, KOL_PACJENT, META, REGULA_PROFILU, ZESTAW_CECH
from .imputacja import wczytaj_uklad

REGULY = ("mediana", "srednia", "ostatni", "pierwszy_rekord")


def profil(rekordy: pd.DataFrame, cechy: list | None = None, regula: str = REGULA_PROFILU) -> pd.DataFrame:
    """Jeden wiersz na pacjenta (indeks: patient_id, posortowany). Braki zostają brakami.

    cechy: domyślnie wszystkie kolumny poza META. regula: mediana | srednia | ostatni (ostatnia zmierzona
    wartość każdej cechy) | pierwszy_rekord (tylko pierwsze badanie)."""
    if cechy is None:
        cechy = [c for c in rekordy.columns if c not in META]
    g = rekordy.sort_values([KOL_PACJENT, KOL_DATA]).groupby(KOL_PACJENT)
    if regula == "mediana":
        return g[cechy].median()
    if regula == "srednia":
        return g[cechy].mean()
    if regula == "ostatni":
        return g[cechy].last()
    if regula == "pierwszy_rekord":
        return g.head(1).set_index(KOL_PACJENT)[cechy].sort_index()
    raise ValueError(f"nieznana reguła profilu: {regula} (dostępne: {', '.join(REGULY)})")


def wczytaj_profil(nazwa: str, zestaw: str = ZESTAW_CECH, regula: str = REGULA_PROFILU,
                   test_koncowy: bool = False) -> tuple:
    """(profil treningu, profil oceny) układu `nazwa` po imputacji: jeden wiersz na pacjenta.

    Czyta zamrożone foldy przez wczytaj_uklad (te same kontrole odcisków). Układ końcowy tylko po jawnym
    test_koncowy=True."""
    trening, ocena = wczytaj_uklad(nazwa, zestaw, test_koncowy=test_koncowy)
    cechy = [c for c in trening.columns if c not in META]
    X_tr, X_oc = profil(trening, cechy, regula), profil(ocena, cechy, regula)
    if set(X_tr.index) & set(X_oc.index):
        raise RuntimeError(f"{nazwa}: pacjent w profilu treningu i oceny")
    return X_tr, X_oc
