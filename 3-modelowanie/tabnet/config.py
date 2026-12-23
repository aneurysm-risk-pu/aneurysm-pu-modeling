"""
Ustawienia TabNet na profilu pacjenta (etap 3, zadanie w #62).

Zapisane 16.12.2026 przed pierwszym uruchomieniem na danych. Zmiana ustawienia to nowy, osobno nazwany
wariant, a nie poprawka istniejącego.

Każde dopasowanie wydziela 20% swojego treningu na wczesne zatrzymanie. Fold oceny nie trafia do fit ani
eval_set. Skalowanie dopasowuje się wyłącznie na pozostałych 80% treningu.
"""

from regresja.config import CECHY_CZESCI_LAT, ZESTAW_BEZ_NEUT_NRBC

DATA_ZAPISU = "2026-12-16"

TABNET = {
    "n_d": 8,
    "n_a": 8,
    "n_steps": 3,
    "gamma": 1.3,
    "lambda_sparse": 0.001,
    "mask_type": "sparsemax",
    "optimizer_params": {"lr": 0.02},
    "device_name": "cpu",
}
ZIARNO_TABNET = 2026
WALIDACJA = 0.2
MAX_EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 1024
VIRTUAL_BATCH_SIZE = 128
NUM_WORKERS = 0
TORCH_THREADS = 1

METODA = "TabNet"
WYNIK_GLOWNY = "TabNet: wynik główny"
ZESTAW_KONTROLI = "wszystkie skróty"
KONTROLA_TA_SAMA_METODA = f"kontrola: {ZESTAW_KONTROLI} ({METODA})"

# TabNet oczekuje danych bez braków; analizujemy te same imputowane profile co pozostałe sieciowe modele.
WARIANTY = {
    "TabNet: wagi klas zbalansowane": {"weights": 1},
    "TabNet: profil pierwszy_rekord": {"profil": {"regula": "pierwszy_rekord"}},
    "TabNet: bez NEUT %NEUT NRBC %NRBC": {"profil": {"zestaw": ZESTAW_BEZ_NEUT_NRBC}},
}

CECHY_OKRESU = {
    **CECHY_CZESCI_LAT,
    "INR": "przeliczenie PT na INR zmieniało się z latami",
    "PT": "przeliczenie PT na INR zmieniało się z latami",
    "WPT": "przeliczenie PT na INR zmieniało się z latami",
    "BAZO": "rośnie z latami",
}
