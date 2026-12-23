# Etap 3: TabNet na profilu pacjenta

TabNet to sieć neuronowa do danych tabelarycznych. Model i kontrolę oceniamy tą samą wspólną funkcją etapu 3
([`RAPORT.md`](../RAPORT.md)).

```bash
python 3-modelowanie/tabnet/tests/test_tabnet.py
python 3-modelowanie/tabnet/uruchom.py
```

Wymaga `pytorch-tabnet==4.1.0` i `torch==2.5.1`. Kontrole muszą być wcześniej policzone
(`python 3-modelowanie/kontrole/uruchom.py`). Wynik główny, warianty wrażliwości i kontrola tą samą metodą
(„wszystkie skróty” z TabNet) mają po 20 dopasowań: 4 układy robocze × 5 list ukrytych. Fold testowy nie jest
używany.

## Ustawienia i walidacja

Zapisane w [`config.py`](config.py) 16.12.2026, przed uruchomieniem na danych (commit `dcaa93c`). Architektura
ma `n_d=n_a=8`, 3 kroki uwagi, `gamma=1.3` i `lambda_sparse=0.001`; CPU, stałe ziarna w Pythonie, NumPy i
PyTorch. Limit to 100 epok, a cierpliwość wczesnego zatrzymania 15 epok.

Przy każdym `fit(X, y)` 20% tego treningu jest wydzielane ze stratyfikacją na wewnętrzną walidację, ziarno
pochodzi z układu, listy ukrytych i foldu oceny. Wczesne zatrzymanie używa wyłącznie tej części treningu;
fold oceny jest przekazywany dopiero do `predict_proba`. `etap2.z_standaryzacja` dostarcza skalera, który jest
dopasowywany wyłącznie na pozostałych 80% treningu, a następnie przelicza walidację i pulę oceny.

| Model | Zmiana względem wyniku głównego |
|---|---|
| wynik główny | mediana 38 cech profilu po imputacji |
| wagi klas zbalansowane | `weights=1` w pytorch-tabnet |
| profil `pierwszy_rekord` | zamiast mediany wszystkich badań |
| bez NEUT, %NEUT, NRBC i %NRBC | 34 cechy i osobna imputacja |
| kontrola TabNet | zestaw „wszystkie skróty”, te same parametry |

Wszystkie warianty są raportowane; nie wybieramy ustawień po wyniku w oknie dat. Braki są imputowane przed
TabNet, zgodnie z kontraktem profilu etapu 2.

## Wyniki

`results/` zawiera zbiorcze miary, `sprawdzian.csv`, `porownanie.csv` i `waznosc_cech.csv`; predykcje
pacjentów puli są poza gitem, w `data/processed/modelowanie/tabnet/`. Ważność pochodzi z `feature_importances_`
TabNet, jest normalizowana w każdym dopasowaniu i raportowana jako średnia, zakres oraz ranga cech, z
oznaczeniem cech związanych z okresem badań.

Przebieg 16.12.2026 (Python 3.9.25, pytorch-tabnet 4.1.0, torch 2.5.1+cpu; 3065 s, ok. 51 min). R@5% całości
to średnia z 5 list (zakres); w oknie dat podajemy 95% przedział bootstrap:

| Model | cała pula | okno dat |
|---|---:|---:|
| **wynik główny** | **56,7 (41,3–62,0)** | **15,5 (8,5–24,6)** |
| wagi klas zbalansowane | 58,7 (56,6–61,2) | 17,3 (9,2–27,3) |
| profil `pierwszy_rekord` | 60,8 (56,1–66,1) | 17,4 (8,2–28,5) |
| bez NEUT, %NEUT, NRBC i %NRBC | 51,6 (44,6–55,6) | 13,8 (6,8–21,7) |
| kontrola: wszystkie skróty (TabNet) | 94,4 (92,9–95,4) | 36,9 (26,8–48,8) |

**Werdykt wyniku głównego: nie pobija.** Różnica od najsilniejszej kontroli (wszystkie skróty, HGB) w oknie
dat to −41,8 p.p. (95% przedział −54,4 do −28,9); żaden wariant jej nie pobija. Kontrola tą samą metodą
osiąga 36,9% w oknie.

Największe średnie ważności wyniku głównego mają `patient_age`, `%NRBC`, `NRBC`, `INR` i `WPT`. Ważność jest
zmienna między dopasowaniami (np. min dla tych cech wynosi 0), więc odczytujemy ją opisowo, a nie jako
stabilną miarę wpływu. NRBC, INR i WPT są też związane z okresem badań.

## Stan

Ustawienia i zależności zapisano przed pierwszym uruchomieniem (commit `dcaa93c`). Testy: 6/6. Pełny przebieg,
sprawdzian, porównania i ważność cech zapisane w `results/`.
