"""
Zasady oceny etapu 3 i ścieżki wyjścia.

Zasady zapisujemy przed uruchomieniem modelu i nie poprawiamy ich po obejrzeniu wyników (PLAN_MODELOWANIA
§14.2 w aneurysm-data). Zmiana zasady oznacza nowy, osobno opisany przebieg wszystkich modeli.
"""

from pathlib import Path

from etap2 import config as config2

KATALOG_GLOWNY = Path(__file__).resolve().parents[2]

# Ocena (#29, #33).
Q = (0.01, 0.05, 0.10)            # RecallHidden@q liczymy dla tych q
Q_GLOWNE = 0.05                   # miara główna: RecallHidden@5%
MIN_UKRYTYCH_W_GRUPIE = 5         # ocena w grupach: pomijamy grupy z mniejszą liczbą ukrytych w puli
MIN_KOR_W_GRUPIE = 20             # ... i grupy, w których ukrytych nie ma z kim porównać (za mało KOR)

# Losowy ranking: z ustalonego ziarna, więc drugie uruchomienie daje to samo.
ZIARNO_LOSOWEGO_RANKINGU = 1000

# Sprawdzian (decyzje 7 i 8 w #56): model musi pobić najsilniejszą kontrolę we wspólnym oknie dat.
MIARA_SPRAWDZIANU = "R@5% okno dat"
LICZBA_BOOTSTRAPOW = 1000         # losowania pacjentów z oknem dat (ze zwracaniem)
POZIOM_PRZEDZIALU = 0.95          # przedział z percentyli 2,5% i 97,5%
ZIARNO_BOOTSTRAPU = 3000


def katalogi(folder: Path) -> tuple:
    """(wyniki, predykcje) dla części etapu 3 w `folder` (np. 3-modelowanie/kontrole).

    Wynik główny (domyślny wariant etapu 2): podsumowania bez identyfikatorów pacjentów w `folder/results`
    (w gicie), predykcje w data/processed/modelowanie/<folder> (poza gitem). Wariant etapu 2 (--foldy,
    --udzial-ukrytych) zapisuje wszystko obok swojego wyniku etapu 2, poza gitem."""
    if config2.WARIANT_DOMYSLNY:
        return folder / "results", KATALOG_GLOWNY / "data" / "processed" / "modelowanie" / folder.name
    k = config2.WYNIKI / "modelowanie" / folder.name
    return k, k
