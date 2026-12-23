# Etap 1: preprocessing

Z surowych plików KOR i NEURO robi jedną tabelę rekordów tygodniowych z etykietą. Podsumowanie etapu do raportu końcowego: [`RAPORT.md`](RAPORT.md). Kod przeniesiony z `aneurysm-data` w zadaniu [#53]: kroki z [`final_preprocessing.py`][liwia] Liwii (gałąź `fix/data-lf`) i reguły wartości niemożliwych z [`przygotuj_dane.py`][przygotuj] (`master`), z decyzjami z 02.12.2026 opisanymi niżej.

## Uruchomienie

Z katalogu głównego, Python 3.9 i biblioteki z `requirements.txt`:

```bash
python 1-preprocessing/preprocessing.py
python 1-preprocessing/tests/test_preprocessing.py
```

Drugie uruchomienie daje identyczne pliki.

## Wejście i wyjście

- **Wejście:** `data/raw/kor_merged_aggregated_1W_mean.csv`, `data/raw/neuro_merged_aggregated_1W_mean.csv`.
- **`data/interim/rekordy.csv`** (poza gitem): jeden wiersz to jeden rekord tygodniowy. Kolumny: `patient_id`, `custom_id`, `examination_date`, `label` (1 = NEURO, 0 = KOR), `patient_age`, `patient_sex` (0/1) i 36 badań; brak wartości to puste pole. Razem 64 538 rekordów i 40 610 pacjentów, 38 cech (36 badań, wiek i płeć).
- **`results/podsumowanie.json`:** rekordy i pacjenci po każdym kroku, wartości zamienione na brak lub na próg, limit historii, usunięte badania i lista kolumn.
- `data/interim/nazwy_badan.csv` i słownik synonimów nazw badań dojdą osobno, z zadaniem [#41].

## Kroki

Liczby w formacie KOR / NEURO, z `results/podsumowanie.json`.

| Krok | Co robi | Rekordy | Pacjenci |
|---|---|---:|---:|
| 0 | dane surowe | 73 679 / 7 655 | 39 893 / 2 016 |
| 1 | powtórzony `custom_id`: zostaje pierwsze wystąpienie (decyzja 6) | 0 / −1 | 0 / 0 |
| 2 | zostają identyfikatory, wiek, płeć i 40 wyników; znikają jednostki, normy, nazwy badań, `diagnosis_id` i `descriptive_result` | 0 / 0 | 0 / 0 |
| 3 | wyniki jako liczby: lista wyników z tygodnia `{'values': [...]}` → średnia; wynik poza zakresem pomiaru (`'<0.4'`, `'>120'`) → wartość progu w 1 128 / 176 komórkach; inny wpis nieliczbowy (komentarz) → brak w 2 / 28 komórkach (decyzja 4) | 0 / 0 | 0 / 0 |
| 4 | pacjenci obecni w obu grupach usunięci z obu (decyzja 1) | −778 / −1 683 | −358 / −358 |
| 5 | wiek 18–100 lat i znana płeć | −402 / −41 | −333 / −19 |
| 5b | historia pacjenta przycięta do 90. percentyla liczby rekordów w grupie: najwyżej 3 / 7 najnowszych rekordów (decyzja 2) | −10 450 / −1 386 | 0 / 0 |
| 6 | na brak: wartości ujemne (0 / 0), zera tam, gdzie zero nie jest możliwym wynikiem (15 / 1), odsetki powyżej 100% (3 / 0) | 0 / 0 | 0 / 0 |
| 7 | na brak: wartości niemożliwe (decyzja 3): KREA > 50 mg/dl (177 / 10), KREA > 10 mg/dl przy eGFR-MDRD ≥ 30 (405 / 25), K > 15 mmol/l (27 / 2), Na < 80 mmol/l (2 / 1) | 0 / 0 | 0 / 0 |
| 8 | ponad 60% braków: znikają badania ALT, AST, BUN i P-LCR, potem rekordy z ponad 60% braków wśród 36 badań (decyzja 5) | −1 606 / −449 | −224 / −7 |
| | **wynik** | **60 443 / 4 095** | **38 978 / 1 632** |

Etap usuwa 18,0% rekordów KOR i 46,5% rekordów NEURO, w tym przez limit historii 14,2% i 18,1%. Chorych ubywa o 19% (z 2 016 do 1 632), głównie w kroku 4.

## Decyzje

1. **Pacjentów obecnych w obu grupach usuwamy z obu grup** (02.12.2026, [#53]).
   - To 358 osób. U wszystkich zgadza się płeć i rok urodzenia, więc to te same osoby. 559 z ich 778 rekordów KOR to te same tygodnie co w NEURO.
   - To zmiana decyzji z 04.10.2026 (zostają jako chorzy, usuwamy tylko ich rekordy KOR; tak robił `przygotuj_dane.py`). Przyjmujemy wariant z preprocessingu Liwii.
   - Skutek: ubywa 358 z 2 016 chorych (17,8%) i 1 683 rekordów NEURO (22,0%). To głównie chorzy z okresu KOR, więc we wspólnym oknie dat (29.12.2019–26.12.2021) zostaje 104 chorych, którzy mają w nim co najmniej połowę rekordów (definicja i porównanie z wariantem A w [`docs/skroty.md`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/blob/archiwum/docs/skroty.md)), i 296 rekordów NEURO. Ma to znaczenie dla oceny we wspólnym oknie dat ([#45]). Kontrola: [#46].
2. **Limit historii: 90. percentyl liczby rekordów pacjenta w grupie; bez usuwania wartości odstających** (02.12.2026, Liwia w PR #2).
   - Każdemu pacjentowi zostaje najwyżej tyle najnowszych rekordów, ile wynosi 90. percentyl liczby rekordów na pacjenta w jego grupie: 3 w KOR, 7 w NEURO. Przycina to 3 787 pacjentów KOR i 156 NEURO; nikt nie znika. Cel: osłabić skrót „liczba badań” (do 106 rekordów na pacjenta NEURO, [`docs/skroty.md`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/blob/archiwum/docs/skroty.md), skrót 3).
   - Ograniczenie: limit jest liczony osobno w grupach, czyli zależy od etykiety (jak dawny limit 11/38, [raport 1026][raport] §9 pkt 8). Wspólny limit 7 usunąłby 3,0% rekordów KOR i 23,4% NEURO.
   - Wartości odstających nie usuwamy: błędy usuwają kroki 6 i 7, a skrajne, ale możliwe wyniki zostają (decyzja z 04.10.2026), np. K 9–15, Na 80–100, WBC > 200, KREA > 10 przy eGFR < 30. Reguła statystyczna (1,5×IQR) uznałaby za odstające ponad połowę rekordów.
3. **Wartości niemożliwe usuwamy w etapie 1** (02.12.2026, [#53]; reguły z 04.10.2026, [#43]).
   - Te same cztery reguły co w `przygotuj_dane.py`, bez zmian. Wartość zamieniamy na brak, a rekord zostaje; imputacja uzupełnia ją później w foldzie.
   - Progi są stałe i fizjologiczne, nie zależą od danych ani od etykiety, więc mogą działać przed podziałem na foldy. Kolejność względem kroku 8 nie zmienia wyniku (sprawdzone).
   - `przygotuj_dane.py` sprawdzony przed przeniesieniem: jego testy przechodzą (6/6), a niezależne przeliczenie odtwarza jego `podsumowanie.json` (752 wartości) i plik wynikowy co do komórki. Jego testy reguł są przeniesione do `tests/`.
4. **Wyniki poza zakresem pomiaru dostają wartość progu** (02.12.2026, [`docs/skroty.md`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/blob/archiwum/docs/skroty.md), decyzja 4).
   - `'<0.4'` → 0,4 i `'>120'` → 120 (także `<=`, `>=`). To w praktyce bardzo niskie albo bardzo wysokie wyniki, np. CRP `<0.4` albo APTT i INR powyżej zakresu aparatu u pacjentów na lekach przeciwkrzepliwych, więc brak by je gubił.
   - Inne wpisy nieliczbowe (np. komentarze przy PLT) stają się brakiem.
5. **Reguła 60% braków zostaje w obecnej postaci** ([#44]; potwierdzone 03.12.2026, Liwia w PR #2).
   - Badanie znika, jeśli brakuje go w ponad 60% rekordów którejkolwiek grupy: ALT (KOR 61,3%, NEURO 61,3%), AST (69,2 / 65,3), BUN (77,1 / 50,0), P-LCR (3,6 / 62,0). Zostaje 36 badań. Etykieta nie bierze udziału w wyborze cech.
   - Rekord znika, jeśli brakuje mu ponad 60% z tych 36 badań, tak samo w obu grupach (Liwia w `final_preprocessing.py` liczyła to na badaniach pozostałych w danej grupie).
   - Wariant bez NEUT, %NEUT, NRBC i %NRBC ([`docs/skroty.md`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/blob/archiwum/docs/skroty.md), decyzja 3) usuwa dokładnie te same rekordy: to tygodnie z kilkoma badaniami, w których i bez tych kolumn brakuje ponad 60%. Reguła usuwa trochę więcej starszych rekordów NEURO (12,0% sprzed 2016 wobec 8,6% od 2016).
   - ALT jest tuż nad progiem w obu grupach. Zmiana wcześniejszych kroków może ją przywrócić; test pilnuje listy kolumn.
6. **Powtórzony `custom_id`** ([raport 1026][raport], §3.1). To jeden rekord NEURO, a w rzeczywistości dwa badania tego samego pacjenta odległe o rok (klucz łączy rok kalendarzowy z tygodniem ISO). Zostaje pierwsze wystąpienie, żeby `custom_id` był unikalnym kluczem.

## Zgodność z `aneurysm-data`

- **Pliki Liwii** (`data/processed/{kor,neuro}_preprocessed_final.csv`, `fix/data-lf`): bez kroków 5b i progów z decyzji 4 (wersja 19e308b tego PR) wynik ma te same liczby rekordów i pacjentów i tę samą kolejność rekordów. Różnice wynikały wtedy tylko z kroku 7 (709 komórek KOR i 42 NEURO → brak) i reguły rekordów w kroku 8 (w KOR jeden rekord wchodzi, jeden wypada). Obecne liczby różnią się dodatkowo przez limit historii i wartości progów.
- **Kontrole** #43, #44 i #46 ([`fix/data-lk`][kontrole]) i liczby z treści #53 policzone niezależnie: zgadzają się. Wspólnych tygodni KOR i NEURO (ten sam `custom_id`) jest 559, nie 558.
- **Odczyt liczb:** pliki CSV czytamy z `float_precision="round_trip"`, bo domyślny parser pandas czasem myli ostatni bit liczby.
- **`aneurysm_sgkf_input.csv`** (`master`, poprzednie wejście etapu 3): ten sam zbiór 42 kolumn i ten sam format. Dane są inne (nowy preprocessing): 64 538 zamiast 78 052 rekordów i 40 610 zamiast 40 924 pacjentów.

[#41]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/41
[#43]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/43
[#44]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/44
[#45]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/45
[#46]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/46
[#53]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/53
[liwia]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/697f5c7ed8ca739e8fe04a5f229a6db5f6d75ca0/1-data-preparation/scripts-lf/final_preprocessing.py
[przygotuj]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/d6d9e585681cc88dd0e758b58e4ee8353a1392dd/3-sgkf-split/przygotowanie/przygotuj_dane.py
[kontrole]: https://github.com/aneurysm-risk-pu/aneurysm-data/tree/ea951b1d2f390ea32bd459f7ee5e244d45f3570f/1-data-preparation/kontrole
[raport]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/d6d9e585681cc88dd0e758b58e4ee8353a1392dd/docs/reports/1026_REALIZACJA_DO_SGKF.md
