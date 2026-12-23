# Etap 3: LightGBM na profilu pacjenta

LightGBM to boosting drzew na histogramach, porównywany ze wspólną oceną i kontrolami etapu 3
([`RAPORT.md`](../RAPORT.md)). Folder nazywa się `lgbm`, żeby nie zasłaniać biblioteki `lightgbm`.

```bash
python 3-modelowanie/lgbm/tests/test_lgbm.py
python 3-modelowanie/lgbm/uruchom.py
```

Wymaga `lightgbm==4.6.0`. Kontrole muszą być wcześniej policzone (`python 3-modelowanie/kontrole/uruchom.py`).
Przebieg liczy wynik główny, warianty wrażliwości i kontrolę tą samą metodą („wszystkie skróty” z LightGBM),
każdy w 4 układach roboczych × 5 list ukrytych (20 dopasowań). Fold testowy nie jest używany.

## Ustawienia

Zapisane w [`config.py`](config.py) 16.12.2026, przed uruchomieniem na danych (commit `dcaa93c`). Główne
ustawienia: GBDT, 300 drzew, krok 0,05, 31 liści, bez wag klas i bez losowania wierszy/cech. 300 drzew i krok
uczenia odpowiadają kontrolom HGB. Deterministyczny tryb CPU, jedna nić i stałe ziarna ułatwiają powtórzenie
wyniku. Kontrola tą samą metodą używa tych samych ustawień, a różni się wyłącznie zestawem cech.

| Model | Zmiana względem wyniku głównego |
|---|---|
| wynik główny | mediana 38 cech profilu po imputacji |
| `class_weight="balanced"` | równoważenie klas |
| profil `pierwszy_rekord` | zamiast mediany wszystkich badań |
| bez NEUT, %NEUT, NRBC i %NRBC | 34 cechy i osobna imputacja |
| bez imputacji | braki pozostają, LightGBM kieruje je w podziałach |
| kontrola LightGBM | zestaw „wszystkie skróty”, te same parametry |

Każdy wariant zmienia jedną rzecz, jest raportowany i nie jest wybierany po wyniku w oknie dat. Wariant 34
cech używa tej samej osobnej imputacji co regresja i XGBoost.

## Wyniki

`results/` zawiera zbiorcze miary, `sprawdzian.csv`, `porownanie.csv` oraz `waznosc_cech.csv`; predykcje
pacjentów puli są poza gitem, w `data/processed/modelowanie/lgbm/`. Ważność to udział cechy w sumie gainów
podziałów, uśredniony z 20 dopasowań każdego modelu, wraz z zakresem i oznaczeniem cech niosących ślad okresu
badań (m.in. INR, PT, WPT i BAZO).

Przebieg 16.12.2026 (Python 3.9.25, LightGBM 4.6.0; 447 s, w tym 4,2 min imputacji 34 cech). R@5% całości
to średnia z 5 list (zakres); w oknie dat podajemy 95% przedział bootstrap:

| Model | cała pula | okno dat |
|---|---:|---:|
| **wynik główny** | **68,6 (67,3–70,2)** | **24,2 (14,1–35,8)** |
| `class_weight="balanced"` | 67,2 (65,1–69,4) | 24,2 (14,2–35,3) |
| profil `pierwszy_rekord` | 73,2 (70,9–75,5) | 21,5 (11,0–32,2) |
| bez NEUT, %NEUT, NRBC i %NRBC | 64,5 (61,0–65,8) | 23,0 (13,0–32,4) |
| bez imputacji | 72,1 (70,9–73,2) | 22,0 (13,3–32,4) |
| kontrola: wszystkie skróty (LightGBM) | 96,9 (96,4–97,7) | 55,0 (43,7–68,3) |

**Werdykt wyniku głównego: nie pobija.** Różnica od najsilniejszej kontroli (wszystkie skróty, HGB) w oknie
dat to −33,1 p.p. (95% przedział −45,5 do −20,7); każdy wariant również nie pobija. Kontrola tą samą metodą
osiąga 55,0% w oknie.

Największy udział w gainie wyniku głównego ma NRBC (18,5%), potem INR (9,9%) i WPT (9,0%). NRBC jest
niemierzone przed 2016, a INR i WPT niosą ślad okresu badań; wysoki wynik na całej puli nie jest więc dowodem,
że LightGBM rozpoznaje samą chorobę.

## Stan

Ustawienia i zależności zapisano przed pierwszym uruchomieniem (commit `dcaa93c`). Testy: 5/5. Pełny przebieg,
sprawdzian, porównania i ważność cech zapisane w `results/`.
