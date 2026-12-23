"""
Etap 2 w jednym miejscu: przydział do foldów, układy, listy ukrytych chorych, foldy po imputacji i profil
pacjenta. Fold testowy jest dostępny tylko po jawnym test_koncowy=True.

Notatniki etapu 3 nie używają tego pakietu. Czytają gotowy plik data/processed/dane_do_modeli.parquet
(etap2/dane_do_modeli.py). Funkcje poniżej są dla tych, którzy chcą zajrzeć do danych pośrednich.

    import sys
    sys.path.insert(0, "2-foldy")                         # uruchamiane z katalogu głównego repo
    import etap2

    rekordy = etap2.wczytaj_rekordy()                     # rekordy.csv przed imputacją
    ukryci = etap2.wczytaj_ukrytych()                     # seed, patient_id, fold (foldy robocze)
    for uklad in etap2.uklady(rekordy):                   # układy robocze (domyślnie 4)
        trening, ocena = etap2.wczytaj_uklad(uklad.nazwa)            # po imputacji, 38 cech
        X_tr, X_oc = etap2.wczytaj_profil(uklad.nazwa)               # profil: mediana na pacjenta (#30)
        wpisane = etap2.uzupelnione(rekordy, ocena)                  # które wartości wpisało MICE

Wariant (inna liczba foldów albo odsetek ukrytych) wybierają zmienne środowiskowe ETAP2_FOLDY
i ETAP2_UDZIAL_UKRYTYCH ustawione przed importem; zob. etap2/config.py.

Szczegóły: 2-foldy/README.md.
"""

from .config import KOL_DATA, KOL_ETYKIETA, KOL_PACJENT, KOL_REKORD, META, ZESTAW_CECH
from .imputacja import uzupelnione, wczytaj_uklad
from .profil import profil, wczytaj_profil
from .podzial import Uklad, kolumny_cech, uklady, wczytaj_przydzial, wczytaj_rekordy
from .ukrywanie import wczytaj_ukrytych

__all__ = [
    "KOL_DATA", "KOL_ETYKIETA", "KOL_PACJENT", "KOL_REKORD", "META", "ZESTAW_CECH",
    "Uklad", "wczytaj_rekordy", "kolumny_cech", "wczytaj_przydzial", "uklady",
    "wczytaj_ukrytych", "wczytaj_uklad", "uzupelnione", "profil", "wczytaj_profil",
]
