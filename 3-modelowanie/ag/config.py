"""
Konfiguracja modelu AutoGluon (Etap 3, zadanie #65).

Ustawienia zapisane w repozytorium przed uruchomieniem pełnego przebiegu.
Każda zmiana poniższych parametrów powinna być traktowana jako osobny wariant
(nie nadpisujemy wyników poprzedniego przebiegu).
"""

# Nazwy modeli używane w ocena.przebieg, sprawdzianie i plikach results/*.csv
NAZWA_MODELU_GLOWNEGO = "autogluon: wynik główny"
NAZWA_KONTROLI = "kontrola: wszystkie skróty (AutoGluon)"
KROTKA_NAZWA = "ag"

# Ustawienia AutoGluon (TabularPredictor)
PRESETS = "high_quality"      # dla szybkich testów używaj flagi --szybki
TIME_LIMIT = 900              # limit czasu w sekundach na pojedynczy trening (15 min)
EVAL_METRIC = "roc_auc"       # metryka optymalizacji wewnątrz AutoGluona
RANDOM_SEED = 42              # ziarno losowości dla powtarzalności

# Ustawienia przebiegu szybkiego (--szybki)
SZYBKI_PRESETS = "medium_quality"
SZYBKI_TIME_LIMIT = 60

# Układy robocze i listy ukrytych (zgodnie z Etapem 2 — bez foldu 4!)
UKLADY = ["roboczy_0", "roboczy_1", "roboczy_2", "roboczy_3"]
ZIARNA = [0, 1, 2, 3, 4]

# Konfiguracja ważności cech (feature_importance)
FI_UKLAD = "roboczy_0"
FI_PRESETS = "medium_quality"
FI_TIME_LIMIT = 120
FI_LABEL = "target"