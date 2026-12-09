"""
Etap 2 dla modelowania: jedno miejsce, z którego etap 3 czyta przydział do foldów, układy, foldy
wewnętrzne, listy ukrytych chorych, foldy po imputacji, profil pacjenta, uzupełnione wartości,
standaryzację i grupy braków. Fold testowy jest dostępny tylko po jawnym test_koncowy=True.

    import sys
    sys.path.insert(0, "2-foldy")                         # uruchamiane z katalogu głównego repo
    import etap2

    rekordy = etap2.wczytaj_rekordy()                     # rekordy.csv przed imputacją
    ukryci = etap2.wczytaj_ukrytych()                     # seed, patient_id, fold (foldy robocze)
    for uklad in etap2.uklady(rekordy):                   # układy robocze (domyślnie 4)
        trening, ocena = etap2.wczytaj_uklad(uklad.nazwa)            # po imputacji, 38 cech
        X_tr, X_oc = etap2.wczytaj_profil(uklad.nazwa)               # profil: mediana na pacjenta (#30)
        wpisane = etap2.uzupelnione(rekordy, ocena)                  # które wartości wpisało MICE
        for pacjenci_tr, pacjenci_wal in etap2.foldy_wewnetrzne(rekordy, trening["patient_id"].unique()):
            ...                                                      # strojenie wewnątrz treningu

Wariant (inna liczba foldów albo odsetek ukrytych) wybierają zmienne środowiskowe ETAP2_FOLDY
i ETAP2_UDZIAL_UKRYTYCH ustawione przed importem; zob. etap2/config.py.

Szczegóły: 2-foldy/README.md.
"""

from .config import BLOKI, KOL_DATA, KOL_ETYKIETA, KOL_PACJENT, KOL_REKORD, META, ZESTAW_CECH
from .grupy_brakow import wczytaj_grupy_brakow
from .imputacja import imputuj_uklady, uzupelnione, wczytaj_uklad
from .profil import profil, wczytaj_profil
from .podzial import Uklad, foldy_wewnetrzne, kolumny_cech, uklady, wczytaj_przydzial, wczytaj_rekordy
from .standaryzacja import standaryzuj_fold, z_standaryzacja
from .ukrywanie import wczytaj_ukrytych


def imputuj_zestaw(cechy: list, zestaw: str, test_koncowy: bool = False) -> dict:
    """Imputacja innego zestawu cech (np. z #49) w zamrożonych układach. Pliki trafiają do
    data/processed/foldy_imputowane/<zestaw>/, a czyta się je przez wczytaj_uklad(nazwa, zestaw)."""
    przydzial, meta = wczytaj_przydzial()
    return imputuj_uklady(wczytaj_rekordy(), przydzial, meta, cechy=cechy, zestaw=zestaw,
                          test_koncowy=test_koncowy)


__all__ = [
    "BLOKI", "KOL_DATA", "KOL_ETYKIETA", "KOL_PACJENT", "KOL_REKORD", "META", "ZESTAW_CECH",
    "Uklad", "wczytaj_rekordy", "kolumny_cech", "wczytaj_przydzial", "uklady", "foldy_wewnetrzne",
    "wczytaj_ukrytych", "wczytaj_uklad", "uzupelnione", "imputuj_zestaw",
    "standaryzuj_fold", "z_standaryzacja", "wczytaj_grupy_brakow", "profil", "wczytaj_profil",
]
