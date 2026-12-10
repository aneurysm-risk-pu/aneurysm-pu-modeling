"""
Ustawienia regresji logistycznej na profilu pacjenta: model odniesienia etapu 3.

Zapisane 10.12.2026 przed pierwszym uruchomieniem na danych i niezmieniane po obejrzeniu wyników (zasada 8
w docs/3-modelowanie.md). Zmiana ustawienia to nowy, osobno nazwany wariant, a nie poprawka istniejącego.

Wynik główny ma te same ustawienia co kontrole z regresją (kontrole/modele.py): kara L2, C = 1, solver lbfgs,
bez wag klas, standaryzacja dopasowana tylko na treningu, bez strojenia. Model i kontrola „wszystkie skróty
(regresja)” różnią się więc tylko cechami: model widzi wyniki badań (profil pacjenta, czyli mediana 38 cech
po imputacji), a kontrola tylko skróty.

Analiza wrażliwości: każdy wariant zmienia jedno ustawienie wyniku głównego. Raportujemy wszystkie warianty
i nie wybieramy najlepszego po wyniku w oknie dat. Werdykt sprawdzianu dotyczy wyniku głównego.

Regresja jest deterministyczna: rozrzut wyniku dają listy ukrytych (ziarna 0–4) i bootstrap w oknie dat,
a nie powtarzanie uruchomień. Strojenie (Optuna, foldy wewnętrzne) to osobny krok po sprawdzianie
(decyzja 10 w #61).
"""

DATA_ZAPISU = "2026-12-10"

# Wynik główny. Pozostałe parametry LogisticRegression to wartości domyślne sklearn 1.6.1: penalty="l2",
# solver="lbfgs", class_weight=None, fit_intercept=True, tol=1e-4. Test pilnuje, że to te same ustawienia
# co REGRESJA w kontrole/modele.py.
REGRESJA = {"C": 1.0, "max_iter": 1000}
WYNIK_GLOWNY = "regresja: wynik główny"

# Cechy niemierzone przed 2015–2016 (decyzja 6 w #61; docs/skroty.md, skrót 2). Wariant bez nich ma osobną
# imputację 34 cech (etap2.imputuj_zestaw), więc te cechy nie wpływają też na uzupełnianie pozostałych.
BEZ_POMIARU_PRZED_2016 = ("NEUT", "%NEUT", "NRBC", "%NRBC")
ZESTAW_BEZ_NEUT_NRBC = "34_bez_NEUT_NRBC"

# Analiza wrażliwości: nazwa -> zmiana względem wyniku głównego.
#   "regresja": inne parametry LogisticRegression,
#   "profil":   inne ustawienia etap2.wczytaj_profil (reguła łączenia rekordów albo zestaw cech).
WARIANTY = {
    "regresja: C=0.01": {"regresja": {"C": 0.01}},
    "regresja: C=0.1": {"regresja": {"C": 0.1}},
    "regresja: C=10": {"regresja": {"C": 10.0}},
    "regresja: class_weight=balanced": {"regresja": {"class_weight": "balanced"}},
    "regresja: profil pierwszy_rekord": {"profil": {"regula": "pierwszy_rekord"}},
    "regresja: bez NEUT %NEUT NRBC %NRBC": {"profil": {"zestaw": ZESTAW_BEZ_NEUT_NRBC}},
}

# Porównanie tą samą metodą (porownanie() i drugi sprawdzian, obok werdyktu).
METODA = "regresja"
KONTROLA_TA_SAMA_METODA = "kontrola: wszystkie skróty (regresja)"

# Do czytania współczynników; nie zmienia modelu. Cechy, których w części lat nie mierzono, więc ich wartość
# (zmierzona albo uzupełniona przez MICE) niesie ślad okresu badań (docs/skroty.md, skrót 2). Lata według
# odsetka rekordów NEURO z pomiarem (rekordy.csv, sprawdzone 10.12.2026 przed uruchomieniem modelu).
CECHY_CZESCI_LAT = {
    "NEUT": "niemierzone przed 2015",
    "%NEUT": "niemierzone przed 2015",
    "NRBC": "niemierzone przed 2016",
    "%NRBC": "niemierzone przed 2016",
    "IG": "niemierzone przed 2013",
    "%IG": "niemierzone przed 2013",
    "eGFR-MDRD": "niemierzone przed 2014",
    "eGFRCKD": "niemierzone przed 2014",
}
