"""
Ustawienia LightGBM na profilu pacjenta (etap 3, zadanie w #62).

Zapisane 16.12.2026 przed pierwszym uruchomieniem na danych. Zmiana ustawienia to nowy, osobno nazwany
wariant, a nie poprawka istniejącego.

Wynik główny ma 300 drzew i krok uczenia 0,05, jak kontrole HGB. Kontrola tą samą metodą („wszystkie
skróty” z LightGBM) liczy się w tym samym przebiegu, z tymi samymi ustawieniami.
"""

from regresja.config import CECHY_CZESCI_LAT, ZESTAW_BEZ_NEUT_NRBC

DATA_ZAPISU = "2026-12-16"

# Ustawienia jawne, żeby nie zależały od wartości domyślnych innej wersji LightGBM.
LGBM = {
    "boosting_type": "gbdt",
    "objective": "binary",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "min_child_weight": 0.001,
    "subsample": 1.0,
    "subsample_freq": 0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "max_bin": 255,
    "importance_type": "gain",
    "deterministic": True,
    "force_col_wise": True,
    "n_jobs": 1,
    "verbosity": -1,
}
ZIARNO_LGBM = 2026

METODA = "LightGBM"
WYNIK_GLOWNY = "LightGBM: wynik główny"
ZESTAW_KONTROLI = "wszystkie skróty"
KONTROLA_TA_SAMA_METODA = f"kontrola: {ZESTAW_KONTROLI} ({METODA})"
PROFIL_BEZ_IMPUTACJI = "profil bez imputacji"

# Każdy wariant zmienia jedno ustawienie albo regułę budowy profilu.
WARIANTY = {
    "LightGBM: class_weight=balanced": {"lgbm": {"class_weight": "balanced"}},
    "LightGBM: profil pierwszy_rekord": {"profil": {"regula": "pierwszy_rekord"}},
    "LightGBM: bez NEUT %NEUT NRBC %NRBC": {"profil": {"zestaw": ZESTAW_BEZ_NEUT_NRBC}},
    "LightGBM: bez imputacji (braki natywnie)": {"cechy": PROFIL_BEZ_IMPUTACJI},
}

# Ważność: udział cechy w sumie gainów podziałów dla każdego dopasowania.
CECHY_OKRESU = {
    **CECHY_CZESCI_LAT,
    "INR": "przeliczenie PT na INR zmieniało się z latami",
    "PT": "przeliczenie PT na INR zmieniało się z latami",
    "WPT": "przeliczenie PT na INR zmieniało się z latami",
    "BAZO": "rośnie z latami",
}
