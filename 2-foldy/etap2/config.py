"""
Ustawienia etapu 2 w jednym miejscu: ścieżki, podział na foldy, ukrywanie chorych, imputacja i bloki
badań do grup braków.

Zmiana ustawień podziału albo ukrywania unieważnia zamrożone pliki: python 2-foldy/uruchom.py
to wykryje, a nowe pliki zapisuje dopiero python 2-foldy/uruchom.py --zamroz.

Liczbę foldów i odsetek ukrytych chorych można zmienić bez edycji kodu (wariant):

    python 2-foldy/uruchom.py --foldy 4 --udzial-ukrytych 0.4 --zamroz

albo, np. w etapie 3, zmiennymi środowiskowymi ETAP2_FOLDY i ETAP2_UDZIAL_UKRYTYCH ustawionymi przed
importem etap2. Wariant inny niż domyślny zapisuje się poza gitem, w data/processed/warianty_etapu2/<nazwa>/,
więc nie nadpisuje zamrożonego wyniku głównego w 2-foldy/results/.
"""

import os
from pathlib import Path

import numpy as np

KATALOG_GLOWNY = Path(__file__).resolve().parents[2]
ETAP = Path(__file__).resolve().parents[1]

# Wejście: wynik etapu 1.
REKORDY = KATALOG_GLOWNY / "data" / "interim" / "rekordy.csv"
PODSUMOWANIE_ETAPU_1 = KATALOG_GLOWNY / "1-preprocessing" / "results" / "podsumowanie.json"
NAZWY_BADAN = KATALOG_GLOWNY / "data" / "interim" / "nazwy_badan.csv"   # z #41; etap 2 go nie używa

# Wyjście: ustalane niżej, po ustawieniach podziału i ukrywania (zależą od wariantu).
WYNIKI_GLOWNE = ETAP / "results"                                                 # w gicie
FOLDY_IMPUTOWANE_GLOWNE = KATALOG_GLOWNY / "data" / "processed" / "foldy_imputowane"   # poza gitem
WARIANTY = KATALOG_GLOWNY / "data" / "processed" / "warianty_etapu2"             # poza gitem

KOL_PACJENT = "patient_id"
KOL_REKORD = "custom_id"
KOL_DATA = "examination_date"
KOL_ETYKIETA = "label"
META = [KOL_PACJENT, KOL_REKORD, KOL_DATA, KOL_ETYKIETA]
DEMOGRAFIA = ["patient_age", "patient_sex"]

# Podział (#36–#38). Fold testowy to ostatni fold, pozostałe są robocze.
# Domyślnie 5 foldów: 4 robocze i 1 testowy (prowadzący: „do 5 foldów, liczba foldów jako parametr”).
DOMYSLNA_LICZBA_FOLDOW = 5
ZIARNO_PODZIALU = 42
WARSTWY = ("etykieta", "okno", "n_rek")    # etykieta × wspólne okno dat × klasa liczby rekordów
MIN_WARSTWA = 20                           # mniejsza warstwa trafia do "<etykieta>_inne"
GRANICE_N_REK = [0, 1, 2, 4, np.inf]       # klasy liczby rekordów pacjenta: 1 | 2 | 3-4 | 5+
ETYKIETY_N_REK = ["1", "2", "3-4", "5+"]

# Ukrywanie chorych (#39, #59).
DOMYSLNY_UDZIAL_UKRYTYCH = 0.30
ZIARNA_UKRYWANIA = (0, 1, 2, 3, 4)


def nazwa_wariantu(liczba_foldow: int, udzial_ukrytych: float) -> str:
    """Nazwa katalogu wariantu, np. "foldy4_ukryci40"."""
    return f"foldy{liczba_foldow}_ukryci{round(100 * udzial_ukrytych)}"


def sprawdz_ustawienia(liczba_foldow: int, udzial_ukrytych: float) -> None:
    """Co najmniej 3 foldy (2 robocze, czyli trening i ocena w każdym układzie) i udział z (0, 1),
    podany z dokładnością do punktu procentowego (tak jak w nazwie wariantu)."""
    if int(liczba_foldow) != liczba_foldow or liczba_foldow < 3:
        raise ValueError(f"liczba foldów musi być liczbą całkowitą co najmniej 3, jest {liczba_foldow}")
    if not 0 < udzial_ukrytych < 1:
        raise ValueError(f"udział ukrytych musi być z przedziału (0, 1), jest {udzial_ukrytych}")
    if abs(100 * udzial_ukrytych - round(100 * udzial_ukrytych)) > 1e-9:
        raise ValueError(f"udział ukrytych podaj w pełnych procentach (np. 0.45), jest {udzial_ukrytych}")


def katalogi_wariantu(liczba_foldow: int, udzial_ukrytych: float) -> tuple:
    """(WYNIKI, FOLDY_IMPUTOWANE) dla ustawień: ustawienia domyślne to wynik główny, pozostałe to wariant."""
    if (liczba_foldow, udzial_ukrytych) == (DOMYSLNA_LICZBA_FOLDOW, DOMYSLNY_UDZIAL_UKRYTYCH):
        return WYNIKI_GLOWNE, FOLDY_IMPUTOWANE_GLOWNE
    katalog = WARIANTY / nazwa_wariantu(liczba_foldow, udzial_ukrytych)
    return katalog, katalog / "foldy_imputowane"


# Ustawienia bieżącego uruchomienia (domyślne albo ze zmiennych środowiskowych).
try:
    LICZBA_FOLDOW = int(os.environ.get("ETAP2_FOLDY", DOMYSLNA_LICZBA_FOLDOW))
    UDZIAL_UKRYTYCH = float(os.environ.get("ETAP2_UDZIAL_UKRYTYCH", DOMYSLNY_UDZIAL_UKRYTYCH))
except ValueError as blad:
    raise ValueError(f"ETAP2_FOLDY / ETAP2_UDZIAL_UKRYTYCH: {blad}") from None
sprawdz_ustawienia(LICZBA_FOLDOW, UDZIAL_UKRYTYCH)
WARIANT_DOMYSLNY = (LICZBA_FOLDOW, UDZIAL_UKRYTYCH) == (DOMYSLNA_LICZBA_FOLDOW, DOMYSLNY_UDZIAL_UKRYTYCH)
WARIANT = nazwa_wariantu(LICZBA_FOLDOW, UDZIAL_UKRYTYCH)
WYNIKI, FOLDY_IMPUTOWANE = katalogi_wariantu(LICZBA_FOLDOW, UDZIAL_UKRYTYCH)

# Imputacja MICE (#47): parametry z etapu imputacji w aneurysm-data (2-imputation/RAPORT_IMPUTACJA.md).
ZIARNO_MICE = 42
MICE = {"max_iter": 7, "n_estimators": 78, "max_depth": 10}
ZESTAW_CECH = "38"                         # domyślny zestaw: wszystkie cechy z rekordy.csv

# Profil pacjenta (#30): jak łączymy rekordy pacjenta po imputacji w jeden wiersz.
REGULA_PROFILU = "mediana"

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


def polecenie_zamrozenia() -> str:
    """Polecenie, które zamraża bieżący wariant (do komunikatów o błędach)."""
    flagi = "" if WARIANT_DOMYSLNY else f" --foldy {LICZBA_FOLDOW} --udzial-ukrytych {UDZIAL_UKRYTYCH:g}"
    return f"python 2-foldy/uruchom.py{flagi} --zamroz"
