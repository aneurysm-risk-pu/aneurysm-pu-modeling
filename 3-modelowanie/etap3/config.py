"""
Ustawienia etapu 3 w jednym miejscu: ścieżki, zasady oceny i ustawienia modeli kontrolnych.

Ustawienia zapisujemy przed uruchomieniem i nie poprawiamy ich po obejrzeniu wyników (PLAN_MODELOWANIA
§14.2 w aneurysm-data). Zmiana ustawienia oznacza nowy, osobno opisany przebieg.
"""

from pathlib import Path

from etap2 import config as config2

KATALOG_GLOWNY = Path(__file__).resolve().parents[2]
ETAP = Path(__file__).resolve().parents[1]

# Wyjście. Wynik główny (domyślny wariant etapu 2): podsumowania bez identyfikatorów pacjentów w gicie,
# predykcje dla pacjentów poza gitem. Wariant etapu 2 (--foldy, --udzial-ukrytych) zapisuje się obok
# swojego wyniku etapu 2, poza gitem, i nie nadpisuje wyniku głównego.
if config2.WARIANT_DOMYSLNY:
    WYNIKI = ETAP / "results"
    PREDYKCJE = KATALOG_GLOWNY / "data" / "processed" / "modelowanie"
else:
    WYNIKI = PREDYKCJE = config2.WYNIKI / "modelowanie"

# Ocena (#29, #33).
Q = (0.01, 0.05, 0.10)            # RecallHidden@q liczymy dla tych q
Q_GLOWNE = 0.05                   # miara główna: RecallHidden@5%
MIN_UKRYTYCH_W_GRUPIE = 5         # ocena w grupach: pomijamy grupy z mniejszą liczbą ukrytych w puli
MIN_KOR_W_GRUPIE = 20             # ... i grupy, w których ukrytych nie ma z kim porównać (za mało KOR)

# Losowość: wszystko z ustalonych ziaren, więc drugie uruchomienie daje identyczne pliki.
ZIARNO_LOSOWEGO_RANKINGU = 1000

# Modele kontrolne (#31): bez strojenia, ustawienia stałe.
REGRESJA = {"C": 1.0, "max_iter": 1000}                               # kara L2, solver lbfgs, bez wag klas
HGB = {"max_iter": 300, "learning_rate": 0.05, "random_state": 0}     # jak w kontrolach Sprintu 6
