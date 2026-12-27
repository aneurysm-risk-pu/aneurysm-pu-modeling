# Etap 2, dodatek: skąd się wzięła imputacja i podział (prace wcześniejsze)

Stan na 13.12.2026. Dodatek do [`RAPORT.md`](RAPORT.md). Zbiera prace z repo [`aneurysm-data`](https://github.com/aneurysm-risk-pu/aneurysm-data) (czerwiec–grudzień 2026), które nie są częścią obecnego pipeline'u, ale zdecydowały o nim: wybór metody imputacji, jej parametry, imputacja wewnątrz foldów, ocena jej jakości i wybór sposobu podziału na foldy. Raport etapu 2 opisuje, **co** pipeline robi. Ten dodatek mówi, **dlaczego** tak, i co przy tym wyszło.

> **Ważne zastrzeżenie.** Wszystkie liczby w tym dodatku pochodzą z **wcześniejszych wersji danych**, sprzed obecnego etapu 1:
> - benchmark imputacji (czerwiec): 71 546 rekordów KOR i 6 651 NEURO, z czego do oceny wzięto tylko kompletne wiersze;
> - podział i ocena w foldach (październik–grudzień): 40 924 pacjentów, w tym 1 823 chorych.
>
> Obecny pipeline ma 40 610 pacjentów, w tym 1 632 chorych, po innym przygotowaniu danych (zestaw 38 cech jest ten sam). Te liczby uzasadniają **wybór metody**, ale nie są wynikami obecnego pipeline'u i nie wolno ich z nimi mieszać. Jakość imputacji na obecnych foldach sprawdza [`ocena_imputacji.ipynb`](ocena_imputacji.ipynb).

## W skrócie

- **Metoda:** porównaliśmy trzy metody: KNN, MICE i MissForest. KNN wyraźnie odpadł. MissForest był najlepszy w KOR (RMSE 0,078 wobec 0,087 MICE), a MICE w NEURO (0,098 wobec 0,102). Wybraliśmy **MICE z ExtraTrees**: dobre w obu kohortach i szybsze.
- **Parametry:** 7 iteracji, 78 drzew, głębokość 10. Dobrane Optuną na KOR i sprawdzone na NEURO: ten sam błąd przy 7 razy krótszym czasie. Stabilne na 10 ziarnach (odchylenie RMSE 0,0007 w KOR).
- **Imputacja wewnątrz foldów:** w czerwcu imputowaliśmy cały zbiór przed podziałem, co jest przeciekiem. Od października skaler i imputer uczą się tylko na treningu foldu. Tak działa obecny pipeline.
- **Najważniejszy wynik oceny:** przy brakach całymi panelami badań, czyli takich jak w prawdziwych danych, MICE jest **prawie tak samo dobre jak wpisanie średniej** (błąd 0,98 błędu średniej w KOR i 0,88–0,89 w NEURO). Benchmark z losowo ukrytymi komórkami (0,61–0,66) przeszacował więc przydatność imputacji dla tych danych.
- **Imputacja nie usuwa skrótu braków:** po uzupełnieniu NRBC odróżnia kohorty tak samo jak sam znacznik braku tego badania (AUC 0,728 wobec 0,726).
- **Podział:** StratifiedGroupKFold z warstwami (etykieta × okno dat × liczba rekordów). Sama etykieta zostawiała różnicę 4 pp w chorych z okna dat między foldami.

## 1. Oś czasu

| Kiedy | Co | Co z tego zostało w pipeline'ie |
|---|---|---|
| czerwiec 2026 | benchmark KNN, MICE, MissForest na kompletnych wierszach; 4 przebiegi Optuny | wybór MICE z ExtraTrees i parametry 7 / 78 / 10 |
| czerwiec 2026 | imputacja całego zbioru, wariant 35 cech po analizie korelacji | nic: oba podejścia cofnięte w październiku (przeciek) |
| 04.10–31.10.2026 | podział SGKF, imputacja wewnątrz foldów, ocena poza foldem, porównanie 38 i 35 cech, diagnostyka skrótów | procedura imputacji, warstwy podziału, jeden zestaw cech |
| 02.12.2026 | zadania #47–#51: fold 4 poza imputacją, powtórzona ocena na foldach 0–3, braki KOR i NEURO, grupy braków, skalowanie | kontrola układu foldów, grupy braków, standaryzacja w modelu |
| 09.12.2026 | przeniesienie etapu 2 do tego repo (PR #3) | obecny kod `2-foldy/` |

## 2. Porównanie metod imputacji

Źródło: [`2-imputation/RAPORT_IMPUTACJA.md`](https://github.com/aneurysm-risk-pu/aneurysm-data/blob/master/2-imputation/RAPORT_IMPUTACJA.md).

**Jak mierzyliśmy.** Prawdziwych brakujących wartości nie znamy, więc błąd da się zmierzyć tylko na wartościach znanych:
1. bierzemy kompletne wiersze (KOR 20 663, czyli 28,9% rekordów; NEURO 780, czyli 11,7%);
2. skalujemy cechy do [0, 1] (`MinMaxScaler`);
3. ukrywamy losowo 10% komórek (ta sama maska dla wszystkich metod);
4. każda metoda uzupełnia, a my liczymy błąd na ukrytych komórkach.

Miary: RMSE (główna), MAE, średnia dywergencja KL rozkładów po kolumnach i liczba wartości ujemnych.

**Strojenie bez przecieku.** Każdą metodę stroiła Optuna (TPE), ale na **innej masce** (ziarno 43) niż maska oceny (ziarno 42). Pierwszy przebieg używał tej samej maski do strojenia i oceny, więc jego wyniki odrzuciliśmy (sekcja 3).

**Wyniki (przebieg 3, maska oceny z ziarnem 42), RMSE w skali [0, 1]:**

| Metoda | KOR: RMSE | KOR: MAE | KOR: czas | NEURO: RMSE | NEURO: MAE | NEURO: czas |
|---|---:|---:|---:|---:|---:|---:|
| MissForest | **0,0783** | 0,0308 | 108 min | 0,1017 | 0,0540 | 17 min |
| MICE (ExtraTrees) | 0,0865 | 0,0315 | 70 min | **0,0978** | **0,0432** | 30 min |
| KNN | 0,1022 | 0,0494 | 23 min | 0,1291 | 0,0752 | < 1 min |

Żadna metoda nie dała wartości ujemnych. Na drugiej masce (ziarno 7) kolejność metod była taka sama w obu kohortach, a RMSE zmieniało się o 0,0003–0,0085.

**Wnioski z porównania:**
- **KNN odpada:** jest najgorszy w każdej mierze i w obu kohortach.
- **MissForest wygrywa w KOR, MICE w NEURO.** NEURO ma tylko 780 kompletnych wierszy, a las z wieloma drzewami łatwiej się na tym przeucza.
- **Wybraliśmy MICE:** jest najlepsze w NEURO, w KOR niewiele gorsze od MissForest (różnica RMSE 0,008, MAE prawie równe), a liczy się szybciej.
- **ExtraTrees zamiast regresji bayesowskiej:** Optuna mogła wybrać w MICE `BayesianRidge` albo `ExtraTrees` i w każdym przebiegu, w obu kohortach, wybierała ExtraTrees.

**Osobny test MissForest** ([`2-imputation/missforest-dm/`](https://github.com/aneurysm-risk-pu/aneurysm-data/blob/master/2-imputation/missforest-dm/raport_missforest.md)), z innym protokołem: model uczony na całym zbiorze, błąd liczony na losowo ukrytych wartościach w pełnych wierszach. Wynik: RMSE 0,085 w KOR (30 drzew) i 0,105 w NEURO (70 drzew). Obraz jest ten sam: MissForest radzi sobie w KOR, a w NEURO wyraźnie gorzej.

## 3. Jak dochodziliśmy do ustawień: przebiegi i poprawki

| Przebieg | Co zmieniliśmy | Dlaczego |
|---|---|---|
| 1 | wersja bazowa | **odrzucony:** Optuna stroiła na tej samej masce, na której potem oceniano (przeciek) |
| 2 | osobna maska do strojenia; głębokość drzew w MICE stała, 10; szersze zakresy MissForest | naprawa przecieku; parametry trafiały w górne granice zakresów |
| 3 | ten sam protokół | wyniki z sekcji 2 |
| 4 | szersze zakresy MICE (do 200 drzew i 80 iteracji), 40 prób zamiast 20 | w NEURO liczba drzew trafiła w górną granicę 100 |

Wynik przebiegu 4: KOR **7 iteracji, 78 drzew** (RMSE 0,0861); NEURO 28 iteracji, 110 drzew (RMSE 0,0984). Żaden parametr nie trafił już w granicę zakresu. Różnice względem przebiegu 3 mieszczą się w szumie (±0,001).

## 4. Wybór parametrów: jeden zestaw dla obu kohort

- **Stabilność:** te same parametry na 10 różnych maskach. KOR: RMSE 0,0865, odchylenie 0,0007. NEURO: 0,0950, odchylenie 0,0025, bo kompletnych wierszy jest mało.
- **Parametry KOR na NEURO:** RMSE 0,09837 wobec 0,09836 z parametrami dobranymi na NEURO, czyli tyle samo, a liczy się 7 razy szybciej (33 s wobec 242 s).
- **Decyzja:** jeden zestaw dla obu kohort, `max_iter = 7`, `n_estimators = 78`, `max_depth = 10`. W pipeline'ie: `2-foldy/etap2/config.py`, słownik `MICE`.

Imputer i tak nie wie, z której kohorty jest rekord, bo uczy się bez etykiet na wspólnym treningu. Wspólny zestaw parametrów jest więc też jedynym spójnym wyborem.

## 5. Od imputacji całego zbioru do imputacji w foldach

**Co było nie tak w czerwcu.** Imputer uczył się na całym zbiorze przed podziałem, więc uzupełnienia w części oceny zależały od danych treningu i na odwrót. Do tego wybór 35 cech (bez CRP, MONO i %MONO) zrobiono analizą korelacji na całych danych. Oba kroki cofnęliśmy 04.10.2026.

**Procedura od października**, ta sama w obecnym pipeline'ie (`2-foldy/etap2/imputacja.py`):
1. `MinMaxScaler` uczy się zakresów tylko na kompletnych wierszach treningu;
2. `IterativeImputer` z ExtraTrees uczy się tylko na treningu, bez etykiety;
3. trening i ocena są tylko przeliczane (`transform`);
4. skalowanie jest odwracane, więc wartości wracają w jednostkach badań;
5. kontrole: żadnych wspólnych pacjentów, żadnych braków ani wartości ujemnych, każdy pacjent raz w ocenie.

Szczegóły, które przeszły bez zmian:
- uzupełniane wartości są ograniczone do zakresu treningu (`min_value = 0`, `max_value = 1` w skali [0, 1]); wartości zmierzone zostają nietknięte;
- imputacja jest pojedyncza i deterministyczna (`sample_posterior = False`), a nie wielokrotna: niepewność uzupełnienia nie przechodzi dalej;
- każdy rekord jest uzupełniany niezależnie od innych rekordów tego samego pacjenta.

**Fold 4 poza imputacją (#47, 02.12.2026).** W układach roboczych imputer nie widzi foldu 4 ani w treningu, ani w ocenie. Test na danych syntetycznych pokazał, że dowolna zmiana danych foldu 4 nie zmienia zaimputowanych układów roboczych. Obecny pipeline ma tę samą kontrolę.

**Determinizm.** Przy `n_jobs = -1` ExtraTrees dodawał drzewa w zmiennej kolejności, więc dwa przebiegi różniły się o ok. 1e-14. W obecnym pipeline'ie predykcja drzew idzie w stałej kolejności (`ExtraTreesStalaKolejnosc`) i przebiegi są identyczne co do bitu.

**38 czy 35 cech (31.10.2026).** MONO i %MONO prawie w całości wynikają z innych cech (suma rozmazu daje 100%, a MONO to ok. %MONO × WBC / 100). Nową informację wnosi tylko CRP. Wpływ na imputację jest znikomy:
- w teście kontrolowanym RMSE 0,0834 przy 38 cechach i 0,0846 przy 35;
- w faktycznych foldach uzupełnienia różnią się średnio o 0,11 SD cechy, a ponad 0,5 SD tylko w 3,1% komórek.

Zostaliśmy przy jednym zestawie wszystkich cech. O wyborze zdecydowało to, że selekcji nie wolno robić na całych danych, a nie jakość imputacji.

## 6. Ocena jakości imputacji poza foldem: najważniejszy wynik

Źródła: [`3-sgkf-split/RAPORT_SGKF_MICE.md`](https://github.com/aneurysm-risk-pu/aneurysm-data/blob/master/3-sgkf-split/RAPORT_SGKF_MICE.md), sekcja 4.3; [`docs/sprints/sprint6/48_testy_ks_kl.md`](https://github.com/aneurysm-risk-pu/aneurysm-data/blob/sprint6-dm-lk/docs/sprints/sprint6/48_testy_ks_kl.md) (gałąź `sprint6-dm-lk`).

Benchmark z sekcji 2 ma dwie słabości. Uczy się i ocenia na tych samych danych. Ukrywa też losowe komórki, a w prawdziwych danych braki idą całymi panelami badań (np. brak całego koagulogramu). Dlatego ocenę powtórzyliśmy **poza foldem**:
- skaler i MICE dopasowane na treningu foldu dokładnie jak w pipeline'ie;
- oceniane są kompletne wiersze części oceny, czyli pacjenci niewidziani przy dopasowaniu.

Użyliśmy dwóch masek:
- **losowe 10% komórek**, jak w benchmarku;
- **braki całymi panelami:** każdy kompletny wiersz dostaje wzorzec braków losowego niekompletnego wiersza tej samej kohorty. Ukrytych jest wtedy średnio 17% komórek w KOR i 25–32% w NEURO.

Obok RMSE podajemy **stosunek do uzupełniania średnią z treningu** na tych samych maskach. 1,0 oznacza, że MICE nie jest lepsze od wpisania średniej.

| Maska | Kohorta | RMSE, 5 foldów (31.10) | względem średniej (31.10) | RMSE, foldy 0–3 (02.12) | względem średniej (02.12) |
|---|---|---:|---:|---:|---:|
| losowe 10% | KOR | 0,083 | 0,62 | 0,083 | 0,61 |
| losowe 10% | NEURO | 0,083 | 0,66 | 0,081 | 0,64 |
| całe panele | KOR | 0,107 | **0,98** | 0,109 | **0,98** |
| całe panele | NEURO | 0,083 | **0,89** | 0,079 | **0,88** |

**Wnioski:**
1. **W ustawieniu z pipeline'u MICE działa co najmniej tak dobrze jak w benchmarku** przy losowych brakach (KOR 0,083 wobec 0,086).
2. **Przy brakach całymi panelami imputacja prawie nic nie wnosi:** w KOR jest o 2% lepsza od średniej, w NEURO o 11–12%. Gdy brakuje całego panelu, pozostałe badania mówią o nim mało. Uzupełnienia skupiają się wokół średniej z treningu: mają tylko 34% (KOR) i 52–53% (NEURO) rozrzutu prawdziwych wartości. Dotyczy to zwłaszcza koagulogramu (PT, INR, APTT, WAPTT) i glukozy, których brakuje w ok. połowie rekordów obu kohort.
3. **Benchmark przeszacował przydatność imputacji.** Do tego losowa maska ukrywała też wiek i płeć, których w prawdziwych danych nigdy nie brakuje. Dawały one ok. 75% sumy kwadratów błędu. Bez nich przewaga MICE przy losowych brakach jest jeszcze większa (0,41–0,45 błędu średniej), co tylko pogłębia różnicę względem braków panelami.
4. **Przy skośnych rozkładach uzupełnienia są wyższe niż typowa zmierzona wartość.** Na przykład CRP: mediana uzupełnień 26,9 wobec mediany zmierzonych 10,8. GLU: 120,9 wobec 107. To skutek skupiania się wokół średniej, a nie zmierzony błąd, bo prawdziwych wartości nie znamy.
5. W NEURO wyniki są bardziej zmienne między foldami, bo opierają się na 134–170 kompletnych wierszach na fold.

## 7. Imputacja a skróty w danych

Źródło: `RAPORT_SGKF_MICE.md`, sekcje 4.4 i 5.

- **Asymetria braków:** MICE uzupełniało ok. 12% komórek w KOR i ok. 26% w NEURO, a imputer uczył się na treningu w ok. 91% złożonym z rekordów KOR. Decyzja z 04.10.2026: bez korekty, z odsetkiem uzupełnionych komórek raportowanym w każdym foldzie. W obecnym pipeline'ie to 10,6–10,8% w KOR i 16,0–16,9% w NEURO ([`RAPORT.md`](RAPORT.md), sekcja 5).
- **Podpis imputacji NRBC:** zmierzone NRBC wynosi dokładnie 0 w 77,6% rekordów, a uzupełnione prawie nigdy nie jest zerem (99,6% uzupełnień w przedziale od 0 do 0,05). NRBC brakowało w 47,7% rekordów NEURO i 2,6% KOR. Model na samym NRBC po imputacji odróżniał kohorty z AUC 0,728, czyli tak samo jak sam znacznik braku badania (0,726). **Uzupełnienie przenosi całą informację o braku.**
- **Sam wzorzec braków** (które badania zlecono) odróżniał kohorty z AUC 0,82 na pacjentach. Imputacja tej informacji nie usuwa.
- **Ślad okresu badań:** wśród samych chorych NEURO z okna dat i z innych lat dało się rozróżnić z AUC 0,83. Najsilniejszym pojedynczym śladem jest to, które badania zlecano w danym okresie (AUC 0,76–0,78), a nie same zmierzone wartości (0,57–0,65).

**Związek z wynikami etapu 3.** Wariant XGBoost bez imputacji (braki liczone natywnie przez model) jest w oknie dat najlepszy spośród wariantów XGBoost: 29,3% wobec 27,0% wyniku głównego. Różnica mieści się w przedziałach niepewności, ale kierunek zgadza się z sekcją 6: imputacja tych danych niewiele dodaje, a może zamazywać informację o brakach. Pełny opis: [`3-modelowanie/xgb/README.md`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/blob/archiwum/3-modelowanie/xgb/README.md) na gałęzi `archiwum`.

## 8. Testy KS i KL: do czego służyły

Odpowiedź na pytanie prowadzącego (#48, 02.12.2026): testy KS i KL **nie służyły do wyboru cech**.
- **KL** była miarą kontrolną w benchmarku, obok RMSE i MAE. Optuna minimalizowała tylko RMSE.
- **KS** porównywał kompletne wiersze z całym zbiorem po imputacji i wyszedł istotny w 38 z 38 kolumn. Niewiele to mówi: kompletne wiersze to wybiórcza część danych (ok. 21 z 78 tys. rekordów), a przy takich liczebnościach KS wykrywa każdą różnicę.
- Cechy CRP, MONO i %MONO usunięto w czerwcu na podstawie analizy korelacji, a nie KS ani KL. Tę selekcję cofnięto (sekcja 5).

Ustalenie: KS na całym zbiorze nie wraca, a jakość imputacji raportujemy z oceny poza foldem (sekcja 6).

## 9. Poza imputacją: jak wybraliśmy sposób podziału

Źródło: `RAPORT_SGKF_MICE.md`, sekcje 3.2–3.3.

Porównaliśmy strategie na 5 foldach. Miarą był rozstęp między najbardziej i najmniej obciążonym foldem, a przy strategiach losowych najgorszy wynik z 5 ziaren:

| Strategia | udział chorych | udział rekordów NEURO | chorzy z okna dat KOR | chorzy z 5+ rekordami |
|---|---:|---:|---:|---:|
| SGKF, `y` = etykieta, bez tasowania | 0,02 pp | 0,01 pp | **4,06 pp** | 0,27 pp |
| SGKF, `y` = etykieta, `shuffle=True` (sklearn 1.6.1) | 0,66 pp | 2,82 pp | 5,01 pp | 5,64 pp |
| `StratifiedKFold` na tabeli pacjentów | 0,01 pp | 1,15 pp | 0,55 pp | 0,22 pp |
| **SGKF, `y` = warstwy, losowa kolejność pacjentów** | **0,04 pp** | **0,05 pp** | **0,75 pp** | **0,39 pp** |

Wnioski:
- **Sama etykieta nie wystarcza:** foldy różniły się o 4 pp udziałem chorych z okna dat, a to ta część oceny, w której okres badań najmniej zdradza chorych. Dlatego okno dat weszło do warstwy.
- Wynik `shuffle=True` to skutek błędu w sklearn 1.6.1, a nie cecha metody.
- Na pacjentach `StratifiedKFold` i SGKF z warstwami wychodzą prawie tak samo. SGKF zostało, bo lepiej wyrównuje rekordy, a prowadzący je zalecił.

W obecnym pipeline'ie warstwa to etykieta × okno dat × liczba rekordów (11 warstw), a rozstęp udziału chorych z okna dat to 0,6 pp ([`RAPORT.md`](RAPORT.md), sekcje 2–3).

## 10. Co z tego trafiło do pipeline'u

| Decyzja | Skąd | Gdzie w kodzie |
|---|---|---|
| MICE z ExtraTrees | benchmark metod (sekcja 2) | `etap2/imputacja.py` |
| 7 iteracji, 78 drzew, głębokość 10, jeden zestaw dla obu kohort | przebiegi Optuny i test parametrów (sekcje 3–4) | `etap2/config.py`, `MICE` |
| skaler na kompletnych wierszach treningu, odwracany po imputacji | benchmark i procedura z października (sekcja 5) | `etap2/imputacja.py` |
| imputacja tylko na treningu układu, bez etykiet, bez foldu 4 | poprawka przecieku i #47 (sekcja 5) | `etap2/imputacja.py`, kontrole w `uruchom.py` |
| stała kolejność drzew przy predykcji | test powtarzalności (sekcja 5) | `ExtraTreesStalaKolejnosc` |
| jeden zestaw cech, bez selekcji na całych danych | cofnięcie 35 cech (sekcje 5 i 8) | etap 1 |
| maska `uzupelnione()` i raport udziału uzupełnień | asymetria braków i podpis NRBC (sekcja 7) | `etap2/imputacja.py` |
| warianty bez imputacji i bez cech z dużymi brakami w etapie 3 | sekcje 6–7 | [gałąź `archiwum`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/blob/archiwum/3-modelowanie/xgb/config.py) |
| warstwy podziału z oknem dat | porównanie strategii (sekcja 9) | `etap2/podzial.py` |

## 11. Ograniczenia i co zostało otwarte

- **Liczby pochodzą ze starszych danych** (zastrzeżenie na górze). Od 23.12.2026 to samo sprawdzamy na obecnych danych i foldach 0–3 w notatniku [`ocena_imputacji.ipynb`](ocena_imputacji.ipynb). Porównuje on średnią, KNN, MICE i MissForest, a jego liczby idą do raportu. W jednym miejscu wynik jest inny niż tutaj: przy brakach całych badań KNN jest w KOR trochę lepszy od MICE.
- **MissForest w KOR trafił w górną granicę głębokości** (15) i ten wątek nie był dalej rozwijany. Przy tak małej przewadze imputacji nad średnią przy brakach panelami nie ma to dużego znaczenia.
- **Imputacja pojedyncza:** niepewność uzupełnień nie przechodzi do modeli, a w NEURO uzupełniamy ok. 16–17% komórek oceny.
- **Benchmark mierzył dokładność uzupełnień, a nie wpływ na wykrywanie chorych.** Ten drugi pokazują dopiero warianty modeli w etapie 3.
