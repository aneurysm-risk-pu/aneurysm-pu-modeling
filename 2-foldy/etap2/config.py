"""
Ustawienia etapu 2 w jednym miejscu: ścieżki, podział na foldy, ukrywanie chorych, imputacja i bloki
badań do grup braków.

Zmiana ustawień podziału albo ukrywania unieważnia zamrożone pliki: python 2-foldy/uruchom.py
to wykryje, a nowe pliki zapisuje dopiero python 2-foldy/uruchom.py --zamroz.
"""

from pathlib import Path

import numpy as np

KATALOG_GLOWNY = Path(__file__).resolve().parents[2]
ETAP = Path(__file__).resolve().parents[1]

# Wejście: wynik etapu 1.
REKORDY = KATALOG_GLOWNY / "data" / "interim" / "rekordy.csv"
PODSUMOWANIE_ETAPU_1 = KATALOG_GLOWNY / "1-preprocessing" / "results" / "podsumowanie.json"
NAZWY_BADAN = KATALOG_GLOWNY / "data" / "interim" / "nazwy_badan.csv"   # z #41; etap 2 go nie używa

# Wyjście.
WYNIKI = ETAP / "results"                                                  # w gicie
FOLDY_IMPUTOWANE = KATALOG_GLOWNY / "data" / "processed" / "foldy_imputowane"   # poza gitem

KOL_PACJENT = "patient_id"
KOL_REKORD = "custom_id"
KOL_DATA = "examination_date"
KOL_ETYKIETA = "label"
META = [KOL_PACJENT, KOL_REKORD, KOL_DATA, KOL_ETYKIETA]
DEMOGRAFIA = ["patient_age", "patient_sex"]

# Podział (#36–#38). Fold testowy to ostatni fold, pozostałe są robocze.
LICZBA_FOLDOW = 6
ZIARNO_PODZIALU = 42
WARSTWY = ("etykieta", "okno", "n_rek")    # etykieta × wspólne okno dat × klasa liczby rekordów
MIN_WARSTWA = 20                           # mniejsza warstwa trafia do "<etykieta>_inne"
GRANICE_N_REK = [0, 1, 2, 4, np.inf]       # klasy liczby rekordów pacjenta: 1 | 2 | 3-4 | 5+
ETYKIETY_N_REK = ["1", "2", "3-4", "5+"]

# Ukrywanie chorych (#39). Udział i ziarna może jeszcze zmienić #29.
UDZIAL_UKRYTYCH = 0.50
ZIARNA_UKRYWANIA = (0, 1, 2, 3, 4)

# Imputacja MICE (#47): parametry z etapu imputacji w aneurysm-data (2-imputation/RAPORT_IMPUTACJA.md).
ZIARNO_MICE = 42
MICE = {"max_iter": 7, "n_estimators": 78, "max_depth": 10}
ZESTAW_CECH = "38"                         # domyślny zestaw: wszystkie cechy z rekordy.csv

# Grupy braków (#50): bloki badań zlecanych razem (4-pu-setup/opcje_fakty.py w aneurysm-data).
# Reguła „blok wykonany choć raz w którymkolwiek rekordzie pacjenta” zależy od #30.
BLOKI = {
    "morfologia": ["HGB", "RBC", "HCT", "MCV", "MCH", "MCHC", "RDW", "PLT", "WBC", "MPV"],
    "rozmaz_podstawowy": ["LYMPH", "%LYMPH", "MONO", "%MONO", "EO", "%EO", "BAZO", "%BAZO"],
    "rozmaz_rozszerzony": ["NEUT", "%NEUT", "NRBC", "%NRBC", "IG", "%IG"],
    "nerki": ["KREA", "eGFR-MDRD", "eGFRCKD"],
    "elektrolity": ["Na", "K"],
    "GLU": ["GLU"],
    "CRP": ["CRP"],
    "koagulologia": ["PT", "INR", "WPT", "APTT", "WAPTT"],
}
MIN_W_GRUPIE = 20                          # grupa mieszana: co najmniej tylu KOR i tylu NEURO
