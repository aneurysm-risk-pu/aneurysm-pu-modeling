"""
Ustawienia sprawdzianu 2: wartość dodana 36 badań ponad skróty (docs/3-modelowanie.md, „Sprawdzian 2”).

Zapisane 14.12.2026 przed pierwszym uruchomieniem i niezmieniane po obejrzeniu wyników (zasada 8). Zmiana
ustawienia to nowy, osobno nazwany wariant. Sprawdzian z zasady 9 (decyzje 7 i 8 w #56) zostaje bez zmian.

Para dla każdej metody: kontrola (wiek, płeć, dzień od początku okresu, 36 znaczników „zmierzono”) i model
(te same kolumny i 36 wartości badań), oba z pierwszego rekordu tygodniowego pacjenta we wspólnym okresie
(wartosc_badan/jedna_wizyta.zestawy). Ustawienia metod są identyczne w kontroli i w modelu.
"""

DATA_ZAPISU = "2026-12-14"

# Wspólny okres KOR i NEURO (granice zamrożone w etapie 2).
OD, DO = "2019-12-29", "2021-12-26"

# Regresja odcinkowa: mediana z treningu, 100 kwantyli, osobne nachylenie logitu od rang 0,1, 0,5 i 0,9,
# kara L2, C = 1 (jak w analizie wartości badań i w kontrolach z regresją).
REGRESJA = {"C": 1.0, "max_iter": 1000}
LICZBA_KWANTYLI = 100
WEZLY = (0.1, 0.5, 0.9)

# XGBoost: ustawienia wyniku głównego z xgb/config.py (XGB), braki obsługiwane natywnie, ziarno modelu
# z xgb.modele.ziarno_modelu([ZIARNO_MODELI, lista ukrytych, fold oceny]).
ZIARNO_MODELI = 0

# Pary metod głównych: (metoda, nazwa kontroli, nazwa modelu). Wynik główny to średnia ich różnic.
PARY_GLOWNE = [
    ("regresja odcinkowa", "regresja odcinkowa: skróty tygodnia", "regresja odcinkowa: skróty i wartości tygodnia"),
    ("XGBoost", "XGBoost: skróty tygodnia", "XGBoost: skróty i wartości tygodnia"),
]

# Ocena. Pula: KOR i wszyscy chorzy NEURO foldu oceny („wszyscy chorzy”); drugorzędnie dotychczasowa pula
# (KOR i ukryci chorzy). Okno główne: co najmniej połowa rekordów w okresie (etap 2); drugorzędnie ścisłe
# okno (wszystkie rekordy pacjenta w okresie).
PULA_GLOWNA = "wszyscy chorzy"
PULE = ("wszyscy chorzy", "ukryci chorzy")
OKNO_GLOWNE = "co najmniej połowa"
OKNA = ("co najmniej połowa", "wszystkie rekordy")
# Miara (R@5%), liczba losowań (1000), poziom przedziału (95%) i ziarno bootstrapu (3000) z ocena/config.py.
