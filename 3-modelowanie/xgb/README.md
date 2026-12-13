# Etap 3: XGBoost na profilu pacjenta

Drugi model po regresji ([`regresja/`](../regresja/README.md)), wybrany na spotkaniu z prowadzącym 11.12.2026 (zadanie w [#62]). Liczy się tą samą oceną co wszystkie modele ([`RAPORT.md`](../RAPORT.md)): 4 układy robocze × 5 list ukrytych, R@5% na całej puli i bez skrótów, sprawdzian w oknie dat.

Folder nazywa się `xgb`, a nie `xgboost`, bo zasłoniłby bibliotekę `xgboost` przy imporcie.

## Jak działa XGBoost

XGBoost to **boosting drzew decyzyjnych**: wiele małych drzew, z których każde poprawia błędy poprzednich.

1. **Start.** Każdy pacjent dostaje ten sam wynik: log-szansę bycia oznaczonym chorym w treningu (ok. 2,8%).
2. **Drzewo.** Małe drzewo (do 6 poziomów pytań typu „INR > 1,05?”, „NRBC brak?”) dzieli pacjentów tak, żeby najbardziej zmniejszyć błąd obecnego wyniku (stratę logistyczną). W każdym liściu wylicza poprawkę wyniku.
3. **Krok.** Wynik pacjenta = poprzedni wynik + krok uczenia (0,05) × poprawka z jego liścia. Mały krok sprawia, że żadne drzewo nie decyduje samo.
4. **Powtórka.** Kroki 2–3 powtarzamy 300 razy. Każde kolejne drzewo skupia się na pacjentach, których poprzednie oceniły źle.
5. **Hamulce przed przeuczeniem:** kara za duże poprawki w liściach (`reg_lambda`), minimalna „waga” pacjentów w liściu (`min_child_weight`), losowanie części pacjentów i cech dla każdego drzewa (`subsample`, `colsample_bytree`).
6. **Braki.** Przy każdym podziale XGBoost uczy się, w którą stronę kierować pacjenta bez pomiaru. Dlatego może się uczyć bez imputacji (wariant niżej).
7. **Wynik.** Suma poprawek to log-szansa, z niej prawdopodobieństwo. Dla oceny liczy się tylko ranking pacjentów puli.

**Wobec regresji:** drzewa łapią progi i interakcje, których regresja nie wyrazi, np. „NRBC równe 0 (zmierzone) czy większe od 0 (uzupełnione)” albo przedział wartości INR przy danym PT. To może być sygnał choroby, ale też ślad okresu badań. Dlatego rozstrzyga sprawdzian w oknie dat, a nie wynik na całej puli.

**Wobec HGB z kontroli:** to ta sama rodzina metod (boosting na histogramach). Wynik główny ma tę samą liczbę drzew i krok co kontrole HGB, a kontrolę tą samą metodą liczymy XGBoostem w tym samym przebiegu.

**Ważność cech** czytamy na dwa sposoby:
- **udział w zysku:** jaką część łącznego spadku straty dały podziały na tej cesze;
- **średnie |SHAP|:** o ile średnio cecha przesuwa wynik pacjenta puli (w log-szansach); SHAP rozkłada wynik każdego pacjenta na wkłady cech.

## Co liczymy

Ustawienia zapisane w [`config.py`](config.py) 12.12.2026 przed pierwszym uruchomieniem (zob. „Stan” niżej). Każdy wariant zmienia jedno ustawienie wyniku głównego:

| Model | Ustawienia | Po co |
|---|---|---|
| **wynik główny** | 300 drzew, krok 0,05, głębokość 6, `min_child_weight` 1, `reg_lambda` 1, bez losowania pacjentów i cech, `tree_method="hist"`; profil pacjenta (38 cech po imputacji, mediana) | porównanie z kontrolami HGB (te same drzewa i krok) |
| `scale_pos_weight=balanced` | waga oznaczonych chorych = liczba zer / liczba jedynek (ok. 35) | czy niezrównoważenie klas zmienia ranking |
| profil `pierwszy_rekord` | profil z pierwszego badania | skrót liczby badań (jak w regresji) |
| bez NEUT, %NEUT, NRBC i %NRBC | 34 cechy, osobna imputacja (wspólna z regresją) | decyzja 6 w [#61]: cechy niemierzone przed 2015–2016 |
| bez imputacji (braki natywnie) | mediana zmierzonych wartości pacjenta, brak zostaje brakiem | decyzja 9 w [#61]: czy braki to tylko skrót; XGBoost sam kieruje braki |
| kontrola: wszystkie skróty (XGBoost) | ustawienia wyniku głównego na samych skrótach | kontrola tą samą metodą; liczy się też przy wyborze poprzeczki |

Sprawdzian: werdykt względem najsilniejszej kontroli w oknie dat (zapisane kontrole i kontrola XGBoost z tego przebiegu), obok kontrola tą samą metodą. Ważność cech: udział w zysku dla każdego modelu, |SHAP| dla wyniku głównego i kontroli, z oznaczeniem cech okresu badań (cechy niemierzone w części lat, INR, PT, WPT, BAZO).

## Strojenie

Propozycja decyzji 10 w [#61] (schemat z notatki do [#32]); do potwierdzenia, zanim wynik po strojeniu trafi do raportu. Walidacja zagnieżdżona 4 × 3, krok po kroku:

1. **Osobno w każdym układzie roboczym**, tylko na jego treningu (24 366 pacjentów). Fold oceny układu i fold testowy nie biorą udziału.
2. **3 foldy wewnętrzne** (`etap2.foldy_wewnetrzne`, ta sama metoda i warstwy co podział): model uczy się na dwóch i układa w ranking pulę trzeciego (KOR i ukryci chorzy tego foldu, ok. 8 tys. pacjentów).
3. **Cel próby:** R@5% z 3 walidacji połączonych, średnia z 5 list ukrytych. Obok zapisujemy odchylenie między listami i miary pomocnicze: okno dat, grupy, AUC, przewagę nad kontrolą. Nie wpływają na wybór.
4. **Optuna (TPE, multivariate), 100 prób:** próba 0 to ustawienia wyniku głównego, próby 1–9 losowe, potem TPE. Przestrzeń: `n_estimators` 100–1000, `learning_rate` 0,01–0,3, `max_depth` 2–8, `min_child_weight` 1–100, `reg_lambda` 0,01–100, `subsample` i `colsample_bytree` 0,5–1.
5. **Wybór: reguła jednego odchylenia.** Spośród prób nie gorszych od najlepszej o więcej niż jej odchylenie między listami wybieramy najprostszą (najmniej możliwych liści: `n_estimators × 2^max_depth`).
6. **Ten sam budżet dla kontroli:** kontrola „wszystkie skróty” z XGBoost przechodzi kroki 1–5 osobno.
7. **Ocena:** jeden przebieg wspólnej oceny, w którym każdy układ ma swoje ustawienia, razem z wynikiem głównym i kontrolą przed strojeniem.
8. **Przyjęcie:** ustawienia po strojeniu przyjmujemy, jeśli w oknie dat nie są wyraźnie gorsze od wyniku głównego (cały przedział różnicy nie leży poniżej zera). Werdykt liczymy względem najsilniejszej kontroli, wliczając obie kontrole XGBoost.

Każda skończona próba trafia do dziennika (`*.jsonl`: ustawienia i liczby zbiorcze). Przerwane strojenie wznawia to samo polecenie, z tymi samymi próbami.

## Uruchomienie

Z katalogu głównego repo, Python 3.9 i biblioteki z `requirements.txt` (`xgboost==2.1.4`, `optuna==5.0.0`), po etapach 1–2 i kontrolach:

```bash
python 3-modelowanie/xgb/tests/test_xgb.py     # ok. 10 s
python 3-modelowanie/xgb/uruchom.py            # wynik domyślny i warianty: ok. 2 min (10 rdzeni)
python 3-modelowanie/xgb/stroj.py              # strojenie i ocena po nim: ok. 1–1,5 h (10 rdzeni)
```

- **macOS:** XGBoost potrzebuje biblioteki OpenMP. Bez `brew install libomp` skrypty same uruchamiają się ponownie z `libomp` z scikit-learn (`srodowisko.py`).
- **Wątki:** `XGB_WATKI` (dla `uruchom.py`) i `--watki` (dla `stroj.py`) nie zmieniają wyniku, tylko czas.
- **Czas strojenia:** jedna próba to 15 dopasowań (3 foldy wewnętrzne × 5 list). Na 10 rdzeniach trwa 3–7 s, na jednym 8–26 s. Razem 8 badań × 100 prób, więc w Colabie na 2 rdzeniach ok. 2–4 h.
- **Podział pracy:** `--uklady roboczy_0,roboczy_1` stroi tylko wybrane układy. Ocena po strojeniu rusza, gdy w dziennikach są wszystkie układy. `--bez-oceny` kończy po wyborze ustawień.

### W Colabie

Notatnik [`colab.ipynb`](colab.ipynb), krok po kroku:

1. Otwórz w Colabie: *Plik → Otwórz notatnik → GitHub*, repo `aneurysm-risk-pu/aneurysm-pu-modeling`, gałąź `etap3-xgboost`, plik `3-modelowanie/xgb/colab.ipynb`. Gałąź musi być wypchnięta.
2. *Środowisko wykonawcze → Zmień typ*: CPU (GPU się nie przyda; więcej rdzeni skraca strojenie).
3. Uruchamiaj komórki po kolei:
   - podłączenie Dysku Google (dzienniki strojenia, żeby przetrwały rozłączenie);
   - klon repo;
   - Python 3.9 z dokładnymi wersjami przez `uv`;
   - etapy 1–2 (w Colabie na 2 rdzeniach raczej 30–60 min, głównie imputacja);
   - kontrole;
   - testy;
   - wynik domyślny;
   - strojenie.
4. **Kontrola zgodności:** po etapie 2 i kontrolach `git status` ma być pusty. Znaczy to, że Colab odtworzył te same dane, foldy, listy ukrytych, imputację i kontrole co w repo. Jeśli coś się różni, wyniki z Colaba są spójne same ze sobą, ale nie porównujemy ich wprost z lokalnymi.
5. **Po rozłączeniu** maszyna jest czyszczona: uruchom ponownie komórki od początku. Strojenie wznowi się z dziennika na Dysku.
6. **Wyniki:** ostatnia komórka pakuje `3-modelowanie/xgb/results/` (tylko liczby zbiorcze) do zipa na Dysku i do pobrania. Rozpakuj go w lokalnym repo i zrób commit. Predykcje (`data/processed/`) zostają w Colabie.

## Wyniki

W `results/` (w gicie, bez identyfikatorów pacjentów):
- z `uruchom.py`:
  - te same pliki co w regresji: `podsumowanie.csv`, `wyniki_ziaren.csv`, `miary_przebiegow.csv`, `opis.json`, `sprawdzian.csv`, `porownanie.csv`;
  - `waznosc_cech.csv`: udział w zysku i |SHAP| z 20 dopasowań każdego modelu, rangi, oznaczenie cech okresu badań;
- z `stroj.py`:
  - `strojenie_proby.csv`: każda próba z ustawieniami, celem i miarami pomocniczymi;
  - `strojenie_wybrane.json`: wybrane ustawienia każdego układu i rodzaju, z regułą;
  - `po_strojeniu/`: ocena i sprawdzian po strojeniu, z kryterium przyjęcia.

Predykcje dla pacjentów puli są poza gitem, w `data/processed/modelowanie/xgb/`, razem z dziennikami strojenia (`strojenie/`).

## Stan (13.12.2026)

- Ustawienia i kod: commit „feat(etap3): XGBoost na profilu: ustawienia, kod i strojenie”. Testy: 12/12.
- **Przebieg domyślny** (`uruchom.py`) policzył się lokalnie 12.12.2026, przypadkiem przed commitem ustawień, przy próbie na sucho. Użył dokładnie ustawień z `config.py` (zgodny `opis.json`); po nim ustawień wyniku głównego nie zmieniano. Główny werdykt tego przebiegu: nie pobija poprzeczki. Wyniki usunięto, a przebieg liczymy od nowa po commicie ustawień.
- **Budżet strojenia: 100 prób zamiast 40** (13.12.2026, przed pierwszym strojeniem). Powód: prowadzący mówił, że modelowanie może trwać nawet kilka dni, a 40 prób to tylko 30 prób TPE po 10 losowych na 7 parametrów. Zmiana zapada już po obejrzeniu werdyktu przypadkowego przebiegu domyślnego, dlatego ją tu ujawniamy. Pozostałe zasady strojenia (przestrzeń, cel, reguła wyboru, przyjęcie) bez zmian.
- **Przebieg 13.12.2026** (lokalnie, Mac, 10 rdzeni), po commicie ze zmianą budżetu: `uruchom.py` 106 s, `stroj.py` 33,6 min (800 prób). Testy 12/12.
- **Wynik główny: nie pobija.** R@5% w oknie dat 27,0% (95% przedział 16,9–38,4%) wobec poprzeczki 57,3% (44,7–69,8%, HGB na wszystkich skrótach); różnica −30,3 p.p. (−43,6 do −16,9). Na całej puli 67,3%, ale to w dużej części skróty okresu badań: najważniejsze cechy to NRBC, INR i WPT. Kontrola XGBoost na wszystkich skrótach: 52,3% w oknie. Dla porównania regresja: 14,6% w oknie.
- **W liczbach chorych** (średnio z 5 list, na jedną pulę oceny ok. 7,9 tys. pacjentów, górne 5% to ok. 395): z 98 ukrytych chorych model wykrywa ok. 66, ale w oknie dat jest tylko ok. 6,4 ukrytych na pulę, a model wykrywa z nich ok. 1,7. Na 4 pule razem w oknie jest ok. 26 ukrytych chorych: model znajduje ok. 7, poprzeczka (57,3%) ok. 15. Jeden chory więcej lub mniej to ok. 4 p.p. R@5% w oknie, stąd szerokie przedziały i brak rozdzielczości przy strojeniu. To ograniczenie oceny w oknie dat, niezależne od modelu.
- **Warianty:** żaden nie pobija. Najlepszy w oknie jest XGBoost bez imputacji (braki natywnie): 29,3% (19,0–40,4%).
- **Strojenie: ustawienia odrzucone, zostaje wynik główny.** Po strojeniu 20,3% w oknie (10,4–30,7%), różnica wobec wyniku głównego −6,7 p.p. (−14,3 do −0,7), czyli cały przedział poniżej zera. Na całej puli strojenie dało tylko 67,8% wobec 67,3%. Reguła jednego odchylenia miała 83–100 kandydatów na 100 prób w każdym badaniu: różnice między ustawieniami są mniejsze niż rozrzut między listami ukrytych, więc strojenie nie ma tu z czego wybierać.

[#32]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/32
[#61]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/61
[#62]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/62
