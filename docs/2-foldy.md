# Etap 2: podział, ukrywanie i przygotowanie foldów

Etap 2 bierze `data/interim/rekordy.csv` z etapu 1 i tworzy przydział pacjentów do foldów, listy ukrytych chorych oraz dane gotowe do modelowania. Etap 3 czyta jeden gotowy plik, `data/processed/dane_do_modeli.parquet`, i nie liczy podziałów ani list samodzielnie.

Szczegółowe liczby, decyzje i tabela diagnostyczna są w [`2-foldy/README.md`](../2-foldy/README.md). Ustawienia są w [`2-foldy/etap2/config.py`](../2-foldy/etap2/config.py).

## Podział

Podział działa na rekordach metodą `StratifiedGroupKFold`: etykietą stratyfikującą jest warstwa pacjenta, a grupą — pacjent. Wszystkie rekordy jednego pacjenta trafiają więc do tego samego foldu. Warstwa łączy etykietę, obecność pacjenta we wspólnym oknie dat (lata 2020–2021, jedyny okres, w którym pokrywają się badania KOR i NEURO) i klasę liczby jego rekordów (`1`, `2`, `3–4`, `5+`). Małe warstwy są łączone zgodnie z `MIN_WARSTWA`.

Przydział jest deterministyczny przy tych samych danych, ustawieniach i wersjach bibliotek. Zapisany przydział i metadane zawierają odciski danych i przydziału; ich niezgodność zatrzymuje dalsze działanie. Nową wersję zapisuje się jawnie poleceniem:

```bash
python 2-foldy/uruchom.py --zamroz
```

W zwykłym uruchomieniu etap przelicza podział i sprawdza go względem zamrożonego pliku. Nie nadpisuje go po cichu.

Ostatni fold jest testowy (`fold_testowy(przydzial)`). Przy domyślnych pięciu foldach jest to fold 4. Domyślne `uklady(rekordy)` zwraca układy robocze: każdy z pozostałych foldów jest kolejno oceną, a inne foldy robocze — treningiem. Fold testowy nie trafia do tych treningów ani ocen. Układ końcowy (trening na wszystkich foldach roboczych, ocena na ostatnim) wymaga jawnego `uklady(rekordy, test_koncowy=True)`.

`results/podzial_diagnostyka.csv` porównuje wszystkie foldy wyłącznie na zmiennych podziału, takich jak liczebności, liczba rekordów i wspólne okno dat. Nie zawiera wartości badań ani diagnostyki cech z foldu testowego. Szczegóły i interpretację tabeli opisuje [`2-foldy/README.md`](../2-foldy/README.md).

## Ukrywanie

Lista ukrytych jest losowana osobno w każdym foldzie i dla każdego ziarna, bez zwracania. Domyślne ustawienie to 30% ukrytych, pięć foldów i ziarna `0–4`; liczba ukrytych jest zaokrąglana regułą `round(udział × liczba chorych w foldzie)`. Przy niezmienionym przydziale losowanie zależy od pary `(ziarno, fold)`, więc wybór pozostałych foldów do treningu lub oceny nie zmienia maski. Zmiana liczby foldów lub samego przydziału zmienia pulę pacjentów i wymaga ponownego zamrożenia.

Zamrożone listy obejmują wszystkie foldy i są powiązane odciskami z danymi oraz przydziałem. Domyślne `wczytaj_ukrytych()` udostępnia tylko foldy robocze. Lista foldu testowego jest zwracana dopiero przez `wczytaj_ukrytych(test_koncowy=True)`. Zmiana danych lub ustawień wymaga świadomego ponownego zamrożenia.

Liczba foldów i udział ukrytych są parametrami etapu 2, a nie stałą częścią algorytmu. Domyślne wartości (`DOMYSLNA_LICZBA_FOLDOW = 5`, `DOMYSLNY_UDZIAL_UKRYTYCH = 0.30`) dają wynik główny w `2-foldy/results/`. Inne ustawienia liczy się jako wariant, bez edycji kodu:

```bash
python 2-foldy/uruchom.py --foldy 4 --udzial-ukrytych 0.4 --zamroz
```

Wariant trafia poza git, do `data/processed/warianty_etapu2/foldy4_ukryci40/`, razem ze swoimi foldami po imputacji. Ma tam też własny plik `dane_do_modeli.parquet`, który można podać w notatniku etapu 3. Funkcje pakietu `etap2` czytają wariant po ustawieniu zmiennych środowiskowych `ETAP2_FOLDY` i `ETAP2_UDZIAL_UKRYTYCH` przed importem. Odczyt przerywa, jeśli zamrożony wynik ma inne ustawienia niż bieżące. Ziarna ukrywania zmienia się w `config.py`.

## Imputacja

`imputuj_uklady()` przygotowuje każdy układ roboczy osobno. `MinMaxScaler` dopasowuje się na kompletnych wierszach treningu, a imputer MICE — wyłącznie na treningu danego układu; część oceny jest tylko przeliczana. Po imputacji dane wracają do jednostek badań. Parametry MICE i ziarno znajdują się w `config.py`.

Wyniki są zapisywane jako osobne pliki treningowe i oceny w `data/processed/foldy_imputowane/<zestaw>/`. Układ końcowy powstaje wyłącznie w trybie `test_koncowy=True`. Opis przebiegu zapisuje odciski wejścia, przydziału i wyników, a `wczytaj_uklad()` sprawdza je przy odczycie.

## Profil pacjenta

Modele oceniają pacjentów, a nie rekordy. `wczytaj_profil(nazwa)` zwraca dla układu parę (trening, ocena), w której każdy pacjent ma jeden wiersz: medianę każdej cechy z jego rekordów po imputacji (#30). Profil liczy się przy odczycie z zamrożonych foldów, osobno dla treningu i oceny, więc nie łączy informacji między nimi. Reguła jest ustawieniem `REGULA_PROFILU` w `config.py`; inne reguły (`srednia`, `ostatni`, `pierwszy_rekord`) podaje się parametrem `regula`.

## Plik dla etapu 3

Na koniec etap zapisuje `data/processed/dane_do_modeli.parquet` (`etap2/dane_do_modeli.py`): w jednej tabeli są profil pacjenta, fold, etykieta i informacja, na których listach chory jest ukryty. Imputacja jest inna w każdym układzie, więc każdy pacjent ma po jednym wierszu na układ (`fold_oceny`). Foldu testowego ani numerów `patient_id` w tym pliku nie ma. Skalowanie cech, którego potrzebują niektóre modele, robią notatniki etapu 3, zawsze tylko na danych uczących.

## Uruchamianie i testy

Z katalogu głównego repozytorium:

```bash
python 2-foldy/uruchom.py --bez-imputacji
python 2-foldy/tests/test_podzial.py
python 2-foldy/tests/test_imputacja.py
python 2-foldy/tests/test_parametry.py
python 2-foldy/tests/test_profil.py
python 2-foldy/tests/test_dane_do_modeli.py
```

`python 2-foldy/uruchom.py` uruchamia pełny etap z imputacją. `--bez-imputacji` bierze imputację policzoną wcześniej. `--test-koncowy` jawnie wybiera układ końcowy; należy go użyć dopiero do końcowej oceny. Testy podziału sprawdzają między innymi rozłączność układów roboczych, blokadę foldu testowego, zamrażanie i odtwarzalność list ukrytych.
