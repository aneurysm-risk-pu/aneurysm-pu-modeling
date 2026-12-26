# Etap 2: foldy, listy ukrytych i imputacja

Z wyniku etapu 1 robi zamrożony przydział pacjentów do foldów, stałe listy ukrytych chorych, foldy po imputacji MICE i profil pacjenta (jeden wiersz na pacjenta). Na koniec zbiera to wszystko w jednym pliku, który czytają notatniki etapu 3. Kod przeniesiony z `aneurysm-data` w zadaniu [#54], z gałęzi `sprint6-dm-lk` ([f45008c][zrodlo]): podział i listy ukrytych z zadań [#36]–[#40] (Adrian, gałąź `26_11_Meredyk4`), imputacja z [#47] i [#51] (opis wyników: [`47_51_wyniki.md`][wyniki4751]).

Opis funkcji i zasad korzystania z wyników etapu: [`docs/2-foldy.md`](../docs/2-foldy.md). Podsumowanie etapu do raportu końcowego: [`RAPORT.md`](RAPORT.md), a prace wcześniejsze, z których wzięła się imputacja i podział: [`DODATEK_IMPUTACJA.md`](DODATEK_IMPUTACJA.md).

## Uruchomienie

Z katalogu głównego, Python 3.9 i biblioteki z `requirements.txt`:

```bash
python 2-foldy/uruchom.py --zamroz
python 2-foldy/uruchom.py
python 2-foldy/tests/test_podzial.py
python 2-foldy/tests/test_imputacja.py
python 2-foldy/tests/test_parametry.py
python 2-foldy/tests/test_profil.py
python 2-foldy/tests/test_dane_do_modeli.py
python 2-foldy/rozklad_foldow.py
python 2-foldy/rozklad_roboczych.py
```

Jakość imputacji liczy osobny notatnik, [`ocena_imputacji.ipynb`](ocena_imputacji.ipynb) ([otwórz w Colabie](https://colab.research.google.com/github/aneurysm-risk-pu/aneurysm-pu-modeling/blob/main/2-foldy/ocena_imputacji.ipynb)). Dane robi sobie sam, z plików w repo.

- `--zamroz` zapisuje przydział i listy ukrytych od nowa. Potrzebny przy pierwszym uruchomieniu i po każdej zmianie `rekordy.csv`.
- Bez `--zamroz` polecenie przelicza przydział i listy, porównuje je z zamrożonymi i przerywa przy różnicy, np. po zmianie danych, ustawień albo wersji bibliotek. Potem liczy imputację układów roboczych i zapisuje plik dla etapu 3.
- `--bez-imputacji` bierze imputację policzoną wcześniej i zapisuje sam plik dla etapu 3 (kilka sekund).
- `--test-koncowy` zamiast układów roboczych liczy układ końcowy: trening na foldach roboczych, ocenę na ostatnim foldzie. Tylko do końcowego testu.
- Drugie uruchomienie daje identyczne pliki, także foldy po imputacji.
- `--foldy N` i `--udzial-ukrytych X` zmieniają liczbę foldów (razem z testowym) i odsetek ukrytych chorych bez edycji kodu. Domyślnie jest 5 foldów (4 robocze i 1 testowy) i 30% ukrytych (decyzja 7). Wariant inny niż domyślny zapisuje się poza gitem, w `data/processed/warianty_etapu2/foldy<N>_ukryci<X>/` (przydział, listy, `foldy_imputowane/` i `dane_do_modeli.parquet`), więc nie nadpisuje wyniku głównego:

  ```bash
  python 2-foldy/uruchom.py --foldy 4 --udzial-ukrytych 0.4 --zamroz   # pierwsze uruchomienie wariantu
  python 2-foldy/uruchom.py --foldy 4 --udzial-ukrytych 0.4            # kolejne: sprawdza zamrożenie
  ```

  Żeby policzyć modele na wariancie, w notatniku etapu 3 wystarczy podać ścieżkę do pliku z folderu wariantu. Funkcje pakietu `etap2` czytają wariant przez zmienne środowiskowe `ETAP2_FOLDY` i `ETAP2_UDZIAL_UKRYTYCH`, ustawione przed importem, np. `ETAP2_FOLDY=4 ETAP2_UDZIAL_UKRYTYCH=0.4 python …`. Odczyt przerywa, jeśli zamrożony wynik ma inne ustawienia niż bieżące.

## Wejście i wyjście

- **Wejście:** `data/interim/rekordy.csv` z etapu 1 (wersja 053456b), czytany z `float_precision="round_trip"` jak w etapie 1. To 64 538 rekordów, 40 610 pacjentów, w tym 1 632 chorych, i 38 cech. Etap sprawdza, że każdy pacjent ma jedną etykietę, a `custom_id` jest unikalny.
- **`results/`** (w gicie):
  - `pacjent_fold.csv` (`patient_id`, `fold`, `label`, `warstwa`) i `podzial_meta.json`. Meta zawiera odciski `rekordy.csv` i przydziału, odwołanie do `1-preprocessing/results/podsumowanie.json` z jego odciskiem, ustawienia, wspólne okno dat, liczebności warstw, rozstępy między foldami i wersje bibliotek.
  - `podzial_diagnostyka.csv`: porównanie foldów ([#40]).
  - `rozklad_foldow.csv` (z `rozklad_foldow.py`): płeć, wiek, liczba rekordów, okno dat i lata badań w każdym foldzie i w teście, z SMD wobec testu oraz testami chi-kwadrat i Kruskala–Wallisa (uwaga prowadzącego z 11.12.2026). Fold testowy jest tu tylko w demografii i zmiennych podziału.
  - `rozklad_roboczych.csv` (z `rozklad_roboczych.py`): płeć, wiek i liczba rekordów między foldami roboczymi 0–3 (pary foldów oraz trening wobec oceny w każdym układzie), osobno dla wszystkich, KOR, chorych i chorych w oknie dat, z odniesieniem do losowego przydziału w obrębie warstw (1000 losowań). Bez foldu testowego.
  - `ukryci_pacjenci.csv` (`seed`, `patient_id`, `fold`) i `ukryci_pacjenci_meta.json` (reguła, ziarna, odciski).
  - `imputacja_38.json`: opis imputacji układów roboczych, czyli dane, przydział, parametry, wersje i odcisk każdego układu.
  - `ocena_imputacji.csv` (z notatnika `ocena_imputacji.ipynb`): błąd każdej metody imputacji w każdym foldzie 0–3, osobno dla KOR i NEURO.
- **`data/processed/foldy_imputowane/38/`** (poza gitem): `roboczy_{0..3}_{trening,ocena}.parquet` z kolumnami `patient_id`, `custom_id`, `examination_date`, `label` i 38 cechami po imputacji oraz `opis_robocze.json` (ta sama treść co `imputacja_38.json`). Inny zestaw cech trafia do własnego podfolderu.
- **`data/processed/dane_do_modeli.parquet`** (poza gitem, 13 MB): jedna tabela dla etapu 3. Każdy pacjent foldów 0–3 ma w niej po jednym wierszu na układ, razem 129 952 wiersze:
  - `pacjent` (kolejny numer zamiast `patient_id`), `fold_oceny` (który to układ), `fold`, `chory`, `w_oknie` (w etapie 3 pod nazwą `z_lat_2020_2021`);
  - `ukryty_0`–`ukryty_4`: czy chory jest ukryty na danej liście;
  - 38 cech: mediana rekordów pacjenta po imputacji.

Pliki opisów nie mają znaczników czasu ani czasów obliczeń, żeby drugie uruchomienie dawało identyczne pliki. Czasy są tylko w wydruku.

## Kroki

**1. Pacjenci i warstwy.** Każdy pacjent dostaje warstwę: etykieta × wspólne okno dat (co najmniej połowa rekordów z okresu 29.12.2019–26.12.2021, bo tylko wtedy pokrywają się badania KOR i NEURO; w etapie 3 to „lata 2020–2021”) × liczba rekordów (1, 2, 3–4, 5+). Warstwa mniejsza niż 20 osób trafia do „1_inne”. Wychodzi 11 warstw:

| Warstwa | KOR | NEURO |
|---|---:|---:|
| w oknie, 1 rekord | 23 936 | 40 |
| w oknie, 2 rekordy | 8 619 | 25 |
| w oknie, 3–4 rekordy | 6 423 | 17 → „1_inne” |
| w oknie, 5+ rekordów | — | 22 |
| poza oknem, 1 / 2 / 3–4 / 5+ rekordów | — | 580 / 436 / 266 / 246 |

KOR ma najwyżej 3 rekordy, a NEURO 7 (limit historii z etapu 1), więc warstwy z 5+ rekordami są tylko u chorych. Chorych z co najmniej połową rekordów w oknie jest 104.

**2. Podział.** StratifiedGroupKFold na rekordach: y to warstwa pacjenta, groups to pacjent, a kolejność pacjentów jest losowa (ziarno 42). Pięć foldów. Fold 4 jest odłożony do końcowego testu, a poniżej ma tylko zmienne podziału (decyzja 3):

| Fold | pacjenci | rekordy | chorzy | chorzy w oknie | chorzy z 1 rekordem | chorzy z 5+ | KOR z 1 rekordem | rekordy NEURO w oknie |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 122 | 12 909 | 327 | 6,4% | 37,9% | 16,5% | 61,4% | 7,7% |
| 1 | 8 122 | 12 907 | 326 | 6,1% | 38,0% | 16,3% | 61,4% | 5,4% |
| 2 | 8 122 | 12 906 | 325 | 6,2% | 38,2% | 16,3% | 61,4% | 8,0% |
| 3 | 8 122 | 12 908 | 327 | 6,4% | 37,9% | 16,5% | 61,4% | 6,8% |
| 4 (test) | 8 122 | 12 908 | 327 | 6,7% | 37,9% | 16,5% | 61,4% | 8,3% |

Rozstęp między foldami wynosi 0,03 pp dla udziału chorych, 0,6 pp dla chorych w oknie, 0,25 pp dla chorych z 5+ rekordami i 0,02% dla liczby rekordów. Pełna tabela jest w `results/podzial_diagnostyka.csv`.

**3. Listy ukrytych chorych.** Dla każdego ziarna 0–4 w każdym foldzie ukrywamy round(30% × liczba chorych w foldzie), czyli 98 osób na fold roboczy i ziarno (392 na ziarno). We wspólnym oknie dat jest od 3 do 11 z nich (21–30 na ziarno). W treningu każdego układu zostaje 684–686 widocznych chorych. Losowanie foldu zależy tylko od pary (ziarno, fold): `numpy.random.default_rng(SeedSequence([ziarno, fold]))`, bez zwracania.

**4. Imputacja.** Cztery układy robocze: każdy fold 0–3 po kolei jest oceną, a pozostałe trzy treningiem. W treningu jest około 11 tys. kompletnych wierszy, na których uczy się skaler.

| Układ | rekordy treningu / oceny | uzupełnione komórki w ocenie: KOR / NEURO | odcisk |
|---|---:|---:|---|
| roboczy_0 (ocena: fold 0) | 38 721 / 12 909 | 10,7% / 16,0% | `e75bef9e7185b267` |
| roboczy_1 (ocena: fold 1) | 38 723 / 12 907 | 10,6% / 16,9% | `bb689f0e2b5e4750` |
| roboczy_2 (ocena: fold 2) | 38 724 / 12 906 | 10,8% / 16,6% | `d4a50eac2f9d2dc1` |
| roboczy_3 (ocena: fold 3) | 38 722 / 12 908 | 10,6% / 16,3% | `fca6697293d6812d` |

Na starym wejściu MICE uzupełniało w ocenie 12% komórek KOR i 24–27% komórek NEURO. Po imputacji nie ma braków ani wartości ujemnych, a każdy pacjent foldów 0–3 jest w ocenie dokładnie raz.

**5. Profil pacjenta.** Model ocenia pacjenta, a pacjent ma od 1 do 7 rekordów, więc rekordy po imputacji łączymy w jeden wiersz: mediana każdej z 38 cech ([#30], decyzja 11). `wczytaj_profil(nazwa)` liczy profil przy odczycie, osobno dla treningu i oceny układu, z zamrożonych foldów po imputacji. W każdym układzie roboczym to 24 366 pacjentów treningu i 8 122 pacjentów oceny, bez braków. Pozostałe reguły (`srednia`, `ostatni`, `pierwszy_rekord`) służą do analizy wrażliwości.

**6. Plik dla etapu 3.** `etap2/dane_do_modeli.py` łączy profil, fold, etykietę i listy ukrytych w `data/processed/dane_do_modeli.parquet`. Wiek i płeć bierze wprost z rekordów, bo nigdy ich nie brakuje. Foldu testowego w tym pliku nie ma, więc nie da się go użyć przez pomyłkę.

## Funkcje pakietu `etap2`

Notatniki etapu 3 czytają gotowy plik i nie potrzebują tych funkcji. Przydają się, gdy ktoś chce zajrzeć do danych pośrednich, np. do rekordów przed imputacją:

```python
import sys
sys.path.insert(0, "2-foldy")
import etap2
```

| Funkcja | Co zwraca |
|---|---|
| `wczytaj_rekordy()` | `rekordy.csv` przed imputacją (`round_trip`, daty), po sprawdzeniu jednej etykiety i unikalnego `custom_id` |
| `wczytaj_przydzial()` | `patient_id → fold` i meta, po sprawdzeniu odcisków danych i przydziału, kompletności i etykiet |
| `uklady(rekordy, test_koncowy=False)` | układy robocze `Uklad(nazwa, fold_oceny, trening, ocena)` z pozycjami rekordów; układ końcowy tylko z flagą. Każdy układ sprawdza rozłączność pacjentów i `custom_id` oraz pochodzenie foldów |
| `wczytaj_ukrytych(test_koncowy=False)` | `seed`, `patient_id`, `fold`; ostatni fold tylko z flagą |
| `wczytaj_profil(nazwa, zestaw="38", regula="mediana")` | (trening, ocena) układu jako profil pacjenta: jeden wiersz na pacjenta, mediana jego rekordów po imputacji ([#30]); `profil(rekordy)` liczy to samo dla dowolnych rekordów |
| `wczytaj_uklad(nazwa, zestaw="38")` | (trening, ocena) po imputacji, po sprawdzeniu przydziału i odcisku plików; `"koncowy"` tylko z `test_koncowy=True` |
| `uzupelnione(rekordy, czesc)` | maska: które wartości w części po imputacji wpisało MICE |

## Decyzje

1. **Przenosimy kod, nie pliki** (02.12.2026, [#54]). Przydział, listy ukrytych i imputację liczymy od nowa z `rekordy.csv` po decyzjach etapu 1 ([#53]).
2. **Przepis podziału bez zmian** (02.12.2026, [#54]): ziarno 42, warstwy etykieta × okno × liczba rekordów, min. 20 osób w warstwie. Nie dopasowujemy podziału do danych.
   - Foldy są wyrównane: w obecnym podziale rozstęp wynosi 0,03 pp dla udziału chorych, 0,74 pp dla chorych w oknie i 0,43 pp dla chorych z 5+ rekordami.
   - We wspólnym oknie dat zostało 104 chorych, a nie 159 jak na starym wejściu. Ocena we wspólnym oknie ([#45]) pozostaje warunkową analizą o ograniczonej liczebności.
3. **Ostatni fold jest w tabeli porównania foldów ([#40]), ale tylko w zmiennych podziału** (02.12.2026, [#54]): liczebności, liczba rekordów i udział okna, bez wartości badań, braków i uzupełnień.
   - To zmienne warstw, więc tabela sprawdza wykonanie podziału, a nie dane testowe. Fold, etykieta i warstwa każdego pacjenta i tak są w `pacjent_fold.csv`.
   - To odstępstwo od [`PLAN_MODELOWANIA.md`][plan] (w. 213). Liczb ukrytych w ostatnim foldzie nie pokazujemy.
4. **Listy ukrytych zamrażamy od razu dla wszystkich foldów**, a ostatni fold wydaje dopiero `test_koncowy=True` (02.12.2026, [#54]).
   - Losowanie foldu zależy tylko od pary (ziarno, fold), więc listy foldów roboczych są takie same jak przy zamrożeniu samych foldów roboczych. Sprawdza to test.
   - Nie trzeba kodu do dopisywania ostatniego foldu ani migracji starej listy.
   - Lista ostatniego foldu powstaje w tym samym środowisku co reszta, bo `default_rng` nie gwarantuje tego samego losowania w innych wersjach numpy.
5. **Imputacja: drzewa dopasowują się równolegle, a predykcja idzie w jednym wątku** (02.12.2026, [#54]). Przy `n_jobs=-1` także w predykcji drzewa sumowały się w zmiennej kolejności i dwa przebiegi różniły się o ok. 1e-13 ([#47]). Pomiar na układzie roboczym 0 starego wejścia:

   | Wariant | czas | dwa przebiegi | odcisk jak w źródle |
   |---|---:|---|---|
   | `n_jobs=-1` (źródło) | 2,07 i 2,15 min | różnice do 1,7e-13 | tak |
   | dopasowanie równoległe, predykcja w jednym wątku | 2,08 i 2,07 min | identyczne co do bitu | tak |
   | wszystko `n_jobs=1` | 10,6 min | identyczne z wariantem wyżej | tak |

   Odcisk wyniku (wartości zaokrąglone do 6 miejsc) zostaje do porównań między komputerami i wersjami bibliotek.
6. **Imputacja przyjmuje dowolną listę cech** i każdy zestaw ma własny podfolder (ustalenie z [#54]). Definicje zestawów do porównania z [#49] to ustawienia etapu 3. Osobna funkcja `uzupelnione()` mówi, które wartości wpisało MICE, żeby dało się sprawdzić skrót „tu MICE wpisało prawie średnią”.
   - Parametry MICE zostają z etapu imputacji: ExtraTrees, 7 iteracji, 78 drzew, głębokość 10, ziarno 42.
   - MinMaxScaler uczy się na kompletnych wierszach treningu i jest po imputacji odwracany, więc foldy wychodzą w jednostkach badań ([#51]).
7. **Domyślnie 5 foldów (4 robocze i 1 testowy) i 30% ukrytych, ziarna 0–4; liczba foldów i odsetek ukrytych są parametrami** (`--foldy`, `--udzial-ukrytych`, 09.12.2026).
   - Prowadzący zalecił „do 5 foldów, liczba foldów jako parametr”, więc domyślne 5 foldów to górna granica. Porównanie z [#59] (Adrian) proponowało 6 × 50%. Wybraliśmy mniej ukrytych: 30%, żeby w treningu zostało więcej widocznych chorych (684–686 zamiast 544–546). Ceną jest grubszy krok metryki, zwłaszcza w oknie dat.
   - Inne ustawienia z tabeli można policzyć jako wariant, bez zmiany wyniku głównego.
   - Porównano 4/5/6 foldów × 30/40/50%; wszystkie liczby dotyczą wyłącznie foldów roboczych i są zbiorcze:

   | Foldy × ukryci | Ukryci / fold i ziarno | Ukryci w oknie / fold i ziarno | Ukryci / ziarno (robocze) | Ukryci w oknie / ziarno | Widoczni chorzy w treningu | Zmiana Recall@5%: cała pula / okno (pp) |
   |---|---:|---:|---:|---:|---:|---:|
   | 4 × 30% | 122–123 | 4–11 | 367 | 20–25 | 572 | 0,27 / 4,00–5,00 |
   | 4 × 40% | 163–164 | 7–15 | 490 | 28–39 | 490 | 0,20 / 2,56–3,57 |
   | 4 × 50% | 204 | 9–19 | 612 | 34–48 | 408–409 | 0,16 / 2,08–2,94 |
   | 5 × 30% | 98 | 3–11 | 392 | 21–30 | 684–686 | 0,26 / 3,33–4,76 |
   | 5 × 40% | 130–131 | 6–12 | 522 | 29–38 | 587–588 | 0,19 / 2,63–3,45 |
   | 5 × 50% | 162–164 | 6–14 | 653 | 37–47 | 489 | 0,15 / 2,13–2,70 |
   | 6 × 30% | 81–82 | 2–9 | 409 | 22–29 | 761–762 | 0,24 / 3,45–4,55 |
   | 6 × 40% | 108–109 | 3–11 | 544 | 26–41 | 653–654 | 0,18 / 2,44–3,85 |
   | 6 × 50% | 136 | 7–12 | 680 | 46–50 | 544–546 | 0,15 / 2,00–2,17 |

   Widoczni chorzy w treningu to wszyscy chorzy w foldach treningowych minus ukryci w tych foldach; zakres obejmuje układy i ziarna. Zasady #29 łączą wyniki układów roboczych w każdym ziarnie, więc „zmiana Recall@5%” to krok metryki `100 / liczba ukrytych`; dla okna używa liczby ukrytych w oknie. Względem dawnego 5 × 40% ustawienie 5 × 30% daje 97–98 więcej widocznych chorych w treningu (684–686 zamiast 587–588), ale 130 mniej ukrytych na ziarno (392 zamiast 522) i 8 mniej w oknie (21–30 zamiast 29–38). Jeden ukryty zmienia więc Recall@5% o 0,26 pp na całej puli i o 3,3–4,8 pp w oknie. Fold testowy jest zawsze ostatni (tu 4), a testy wyznaczają jego numer z przydziału.
8. **Etap 3 dostaje jeden plik** (23.12.2026). Wcześniej modele składały dane z kilku plików przez pakiet `etap2`. Jeden plik łatwiej wgrać do Colaba i łatwiej zrozumieć.
9. **Bez grup braków, foldów wewnętrznych i standaryzacji** (23.12.2026). Grupy braków służyły do oceny kontroli na skrótach, foldy wewnętrzne do strojenia, a standaryzacja do regresji. Po uproszczeniu etapu 3 nikt ich nie używa: jest jedna kontrola (wiek i płeć), a podział do strojenia i skalowanie robi scikit-learn w notatnikach. Kod i wyniki są na gałęzi `archiwum`.
10. **Diagnostyka nie jest częścią tego etapu** (03.12.2026, [#54]). Wyjątkiem jest od 23.12.2026 jakość imputacji ([`ocena_imputacji.ipynb`](ocena_imputacji.ipynb)), bo jej liczby idą do raportu. Różnice w brakach ([#49]) oraz analizy z [#41] i [#45] zostają poza etapem: nie tworzą jego wyniku, tylko pomagają czytać modele.
11. **Profil pacjenta to mediana cech z rekordów po imputacji** ([#30], 09.12.2026). Jest w etapie 2, bo to ostatni krok przygotowania danych: modele etapu 3 dostają gotowy wiersz na pacjenta. Mediana jest odporna na pojedynczy nietypowy wynik, a każdy pacjent waży w treningu tyle samo, niezależnie od liczby rekordów. Uzasadnienie i porównanie reguł: `docs/sprints/sprint6/zadania/30_profil_pacjenta.md` w `aneurysm-data`.

## Zgodność z `aneurysm-data`

Przeniesiony kod uruchomiony na starym wejściu (`aneurysm_sgkf_input.csv` z [f45008c][zrodlo], skopiowany poza repo jako `data/interim/rekordy.csv`):

- `pacjent_fold.csv` jest identyczny bajt w bajt (odcisk `2976f7b8a7b391ab`), a odcisk danych ten sam (`5b822c09ebc03011`).
- Listy ukrytych dla foldów 0–3 są identyczne bajt w bajt (źródło nie zamrażało foldu 4).
- Imputacja: odciski czterech układów roboczych (`7ec51a0acf88667b`, `e8de37bbb2e18c55`, `eccd2c3eef92dd39`, `1c08730b3a12b99d`) i układu końcowego (`36b426fecd212f03`) są identyczne z `przebieg_imputacji_38.json` i `przebieg_imputacji_final_test.json`. Zgadzają się też liczby rekordów i odsetki uzupełnionych komórek. Układy robocze liczyły się 8,5 min, a końcowy 3,2 min.

Przy czytaniu starego wejścia `float_precision="round_trip"` nie zmienia żadnej wartości. W `rekordy.csv` domyślny parser myli ostatni bit w 87 093 z 2,18 mln wartości (różnice do 2,3e-13), dlatego czytamy tak jak etap 1.

Względem źródła kod jest prostszy:

- nie ma przygotowania danych (część A `uruchom_sgkf.py`), bo robi je etap 1,
- nie ma wariantu „35 cech” ani migracji starej listy ukrytych,
- nie ma porównania strategii podziału (wynik zostaje w [`podzial_porownanie_strategii.csv`][strategie]) ani podpróbki do szybkich przebiegów,
- wspólne okno dat liczymy raz, na wszystkich danych. Diagnostyka w źródle liczyła je od nowa tylko na pokazanych foldach.

Kontrole i analizy (`kontrola_*.py`, `analiza_wynikow.py`, `porownanie_cech.py`, `etap0_*.py`, `braki_kor_neuro.py`) zostają w `aneurysm-data`.

## Otwarte

- Każda zmiana `rekordy.csv` wymaga `python 2-foldy/uruchom.py --zamroz`.
- Domyślne ustawienia (5 × 30%) czekają na potwierdzenie zespołu ([#59]). Zmiana domyślnych to edycja `DOMYSLNA_LICZBA_FOLDOW` i `DOMYSLNY_UDZIAL_UKRYTYCH` w `etap2/config.py` i ponowne zamrożenie; do prób wystarczy wariant (`--foldy`, `--udzial-ukrytych`).
- `data/interim/nazwy_badan.csv` dojdzie z [#41]. Test `test_nazwy_badan_obejmuja_tych_samych_pacjentow` sprawdzi wtedy, że przydział obejmuje tych samych pacjentów.

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#30]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/30
[#36]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/36
[#59]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/59
[#40]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/40
[#41]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/41
[#45]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/45
[#47]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/47
[#48]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/48
[#49]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/49
[#50]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/50
[#51]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/51
[#53]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/53
[#54]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/54
[zrodlo]: https://github.com/aneurysm-risk-pu/aneurysm-data/tree/f45008ca76d22ed0e0d05b77f739149068d186a3/3-sgkf-split/sgkf
[wyniki4751]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/f45008ca76d22ed0e0d05b77f739149068d186a3/docs/sprints/sprint6/47_51_wyniki.md
[plan]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/f45008ca76d22ed0e0d05b77f739149068d186a3/4-pu-setup/PLAN_MODELOWANIA.md#L213
[strategie]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/f45008ca76d22ed0e0d05b77f739149068d186a3/3-sgkf-split/sgkf/results/podzial_porownanie_strategii.csv
