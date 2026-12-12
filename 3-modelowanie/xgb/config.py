"""
Ustawienia XGBoost na profilu pacjenta (etap 3, zadanie „XGBoost” w #62).

Zapisane 12.12.2026 przed pierwszym uruchomieniem na danych i niezmieniane po obejrzeniu wyników (zasada 8
w docs/3-modelowanie.md). Zmiana ustawienia to nowy, osobno nazwany wariant, a nie poprawka istniejącego.

Dwa kroki:
  1. uruchom.py: ustawienia domyślne bez strojenia (wynik główny), analiza wrażliwości i sprawdzian;
  2. stroj.py: strojenie Optuną na foldach wewnętrznych treningu każdego układu (walidacja zagnieżdżona
     4 × 3), potem ocena wybranych ustawień tą samą oceną i sprawdzianem. Schemat i cel strojenia to
     propozycja decyzji 10 w #61 według notatki do #32 (sekcja 4); do potwierdzenia, zanim wynik po
     strojeniu trafi do raportu.

Wynik główny ma liczbę drzew i krok uczenia jak kontrole HGB (kontrole/modele.py: 300 iteracji, krok 0,05),
a resztę parametrów domyślną dla XGBoost 2.1.4. Kontrola tą samą metodą („wszystkie skróty” z XGBoost) liczy
się w tym samym przebiegu, z tymi samymi ustawieniami, więc model i kontrola różnią się tylko cechami.
"""

from regresja.config import CECHY_CZESCI_LAT, ZESTAW_BEZ_NEUT_NRBC

DATA_ZAPISU = "2026-12-12"

# Wynik główny. Parametry są jawne, żeby nie zależały od wartości domyślnych innej wersji XGBoost.
XGB = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
    "max_bin": 256,
    "tree_method": "hist",
    "objective": "binary:logistic",
}
# random_state modelu = SeedSequence([ZIARNO_XGB, ziarno modeli, lista ukrytych, fold oceny]). Przy subsample
# i colsample_bytree równych 1 ziarno nic nie zmienia; ma znaczenie po strojeniu. Liczba wątków nie zmienia
# wyniku (sprawdza test), więc nie jest ustawieniem modelu.
ZIARNO_XGB = 2026

METODA = "XGBoost"
WYNIK_GLOWNY = "xgboost: wynik główny"
ZESTAW_KONTROLI = "wszystkie skróty"
KONTROLA_TA_SAMA_METODA = f"kontrola: {ZESTAW_KONTROLI} ({METODA})"

# Profil z rekordów przed imputacją: mediana zmierzonych wartości pacjenta, brak zostaje brakiem, a XGBoost
# uczy się, w którą stronę kierować braki. Liczy się z rekordy.csv, osobno dla każdego pacjenta.
PROFIL_BEZ_IMPUTACJI = "profil bez imputacji"

# Analiza wrażliwości, jak w regresji: każdy wariant zmienia jedno ustawienie wyniku głównego.
#   "xgb":    inne parametry XGBClassifier ("balanced" = liczba zer przez liczbę jedynek w treningu),
#   "profil": inne ustawienia etap2.wczytaj_profil (reguła łączenia rekordów albo zestaw cech),
#   "cechy":  inny zestaw cech z modele.zestawy_xgb() (tu: profil bez imputacji).
WARIANTY = {
    "xgboost: scale_pos_weight=balanced": {"xgb": {"scale_pos_weight": "balanced"}},
    "xgboost: profil pierwszy_rekord": {"profil": {"regula": "pierwszy_rekord"}},
    "xgboost: bez NEUT %NEUT NRBC %NRBC": {"profil": {"zestaw": ZESTAW_BEZ_NEUT_NRBC}},
    "xgboost: bez imputacji (braki natywnie)": {"cechy": PROFIL_BEZ_IMPUTACJI},
}

# Ważność cech, do czytania wyniku; nie zmienia modelu. Udział cechy w łącznym zysku podziałów (total_gain)
# dla każdego modelu i średnie |SHAP| na pacjentach puli (pred_contribs XGBoost) dla wyniku głównego
# i kontroli. Oznaczamy cechy niemierzone w części lat (z regresji) i cechy, w których regresja pokazała
# ślad okresu badań (regresja/README.md, „Na czym opiera się model”).
SHAP_DLA = (WYNIK_GLOWNY, KONTROLA_TA_SAMA_METODA)
CECHY_OKRESU = {
    **CECHY_CZESCI_LAT,
    "INR": "przeliczenie PT na INR zmieniało się z latami",
    "PT": "przeliczenie PT na INR zmieniało się z latami",
    "WPT": "przeliczenie PT na INR zmieniało się z latami",
    "BAZO": "rośnie z latami",
}

# ---------------------------------------------------------------------------------------------------------
# Strojenie (stroj.py): propozycja decyzji 10 w #61 według notatki do #32, sekcja 4.
# ---------------------------------------------------------------------------------------------------------
PO_STROJENIU = "xgboost: po strojeniu"
KONTROLA_PO_STROJENIU = f"kontrola: {ZESTAW_KONTROLI} ({METODA}, po strojeniu)"

STROJENIE = {
    "proby": 100,                   # na model i układ; kontrola dostaje ten sam budżet. 13.12.2026 zmiana
                                    # z 40 przed pierwszym strojeniem, po uwadze prowadzącego o czasie
                                    # strojenia: 30 prób TPE na 7 parametrów to mało (README, „Stan”)
    "foldy_wewnetrzne": 3,          # etap2.foldy_wewnetrzne: ta sama metoda i te same warstwy co podział
    "ziarno_foldow_wewnetrznych": 42,
    "ziarno_samplera": 2026,        # próba n: TPESampler(seed=SeedSequence([ziarno, fold oceny, rodzaj, n])),
                                    # więc wznowienie po przerwie daje te same próby co przebieg bez przerwy
    "proby_losowe_na_start": 10,    # n_startup_trials TPE; próba 0 to ustawienia wyniku głównego
    "sampler": "TPESampler(multivariate=True)",
    "cel": "R@5%",                  # w każdej liście ukrytych 3 walidacje wewnętrzne połączone (suma
                                    # odnalezionych przez sumę ukrytych), potem średnia z 5 list
    "przycinanie": None,            # bez przerywania prób
}
REGULA_WYBORU = ("reguła jednego odchylenia: spośród prób z celem nie niższym niż najlepszy cel minus odchylenie "
                 "standardowe (ddof=1) najlepszej próby między 5 listami ukrytych wybieramy najprostszą, czyli "
                 "z najmniejszą największą możliwą liczbą liści n_estimators × 2^max_depth; przy remisie "
                 "wcześniejszą próbę")

# Przestrzeń przeszukiwania. Pozostałe parametry jak w wyniku głównym (XGB).
PRZESTRZEN = {
    "n_estimators": {"typ": "int", "od": 100, "do": 1000, "krok": 50},
    "learning_rate": {"typ": "float", "od": 0.01, "do": 0.3, "log": True},
    "max_depth": {"typ": "int", "od": 2, "do": 8},
    "min_child_weight": {"typ": "float", "od": 1.0, "do": 100.0, "log": True},
    "reg_lambda": {"typ": "float", "od": 0.01, "do": 100.0, "log": True},
    "subsample": {"typ": "float", "od": 0.5, "do": 1.0},
    "colsample_bytree": {"typ": "float", "od": 0.5, "do": 1.0},
}

# Przyjęcie ustawień po strojeniu: przyjmujemy je, jeśli w oknie dat nie są wyraźnie gorsze od wyniku
# głównego, czyli cały 95% przedział bootstrap różnicy (po strojeniu − wynik główny) nie leży poniżej zera.
# Inaczej zostajemy przy ustawieniach domyślnych. Werdykt dla modelu po strojeniu liczymy względem
# najsilniejszej kontroli, wliczając kontrolę XGBoost przed strojeniem i po nim.
PRZYJECIE = "R@5% okno dat: przedział różnicy (po strojeniu − wynik główny) nie leży cały poniżej zera"
