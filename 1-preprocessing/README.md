# Etap 1: preprocessing

Z surowych plików KOR i NEURO robi jedną tabelę rekordów tygodniowych z etykietą. Kod przeniesiony z `aneurysm-data` w zadaniu [#53]: kroki z [`final_preprocessing.py`][liwia] Liwii (gałąź `fix/data-lf`) i reguły wartości niemożliwych z [`przygotuj_dane.py`][przygotuj] (`master`).

## Uruchomienie

Z katalogu głównego, Python 3.9 i biblioteki z `requirements.txt`:

```bash
python 1-preprocessing/preprocessing.py
python 1-preprocessing/tests/test_preprocessing.py
```

Drugie uruchomienie daje identyczne pliki.

## Wejście i wyjście

- **Wejście:** `data/raw/kor_merged_aggregated_1W_mean.csv`, `data/raw/neuro_merged_aggregated_1W_mean.csv`.
- **`data/interim/rekordy.csv`** (poza gitem): jeden wiersz to jeden rekord tygodniowy. Kolumny: `patient_id`, `custom_id`, `examination_date`, `label` (1 = NEURO, 0 = KOR), `patient_age`, `patient_sex` (0/1) i 36 badań; brak wartości to puste pole. Razem 75 880 rekordów i 40 611 pacjentów, 38 cech (36 badań, wiek i płeć).
- **`results/podsumowanie.json`:** rekordy i pacjenci po każdym kroku, wartości zamienione na brak, usunięte badania i lista kolumn.
- `data/interim/nazwy_badan.csv` i słownik synonimów nazw badań dojdą osobno, z zadaniem [#41].

## Kroki

Liczby w formacie KOR / NEURO, z `results/podsumowanie.json`.

| Krok | Co robi | Rekordy | Pacjenci |
|---|---|---:|---:|
| 0 | dane surowe | 73 679 / 7 655 | 39 893 / 2 016 |
| 1 | powtórzony `custom_id`: zostaje pierwsze wystąpienie (decyzja 5) | 0 / −1 | 0 / 0 |
| 2 | zostają identyfikatory, wiek, płeć i 40 wyników; znikają jednostki, normy, nazwy badań, `diagnosis_id` i `descriptive_result` | 0 / 0 | 0 / 0 |
| 3 | wyniki jako liczby: lista wyników z tygodnia `{'values': [...]}` → średnia; wpis nieliczbowy (np. `'<0.4'`, komentarz) → brak w 1 130 / 204 komórkach | 0 / 0 | 0 / 0 |
| 4 | pacjenci obecni w obu grupach usunięci z obu (decyzja 1) | −778 / −1 683 | −358 / −358 |
| 5 | wiek 18–100 lat i znana płeć | −402 / −41 | −333 / −19 |
| 6 | na brak: wartości ujemne (0 / 0), zera tam, gdzie zero nie jest możliwym wynikiem (23 / 1), odsetki powyżej 100% (5 / 0) | 0 / 0 | 0 / 0 |
| 7 | na brak: wartości niemożliwe (decyzja 3): KREA > 50 mg/dl (209 / 15), KREA > 10 mg/dl przy eGFR-MDRD ≥ 30 (485 / 34), K > 15 mmol/l (37 / 5), Na < 80 mmol/l (1 / 4) | 0 / 0 | 0 / 0 |
| 8 | ponad 60% braków: znikają badania ALT, AST, BUN i P-LCR, potem rekordy z ponad 60% braków wśród 36 badań (decyzja 4) | −1 858 / −691 | −223 / −7 |
| | **wynik** | **70 641 / 5 239** | **38 979 / 1 632** |

Etap usuwa 4,1% rekordów KOR i 31,6% rekordów NEURO. Chorych ubywa o 19% (z 2 016 do 1 632), głównie w kroku 4.

## Decyzje

1. **Pacjentów obecnych w obu grupach usuwamy z obu grup** (02.12.2026, [#53]).
   - To 358 osób. U wszystkich zgadza się płeć i rok urodzenia, więc to te same osoby. 559 z ich 778 rekordów KOR to te same tygodnie co w NEURO.
   - To zmiana decyzji z 04.10.2026 (zostają jako chorzy, usuwamy tylko ich rekordy KOR; tak robił `przygotuj_dane.py`). Przyjmujemy wariant z preprocessingu Liwii.
   - Skutek: ubywa 358 z 2 016 chorych (17,8%) i 1 683 rekordów NEURO (22,0%). To głównie chorzy z okresu KOR, więc we wspólnym oknie dat (29.12.2019–26.12.2021) zostaje 80 chorych, którzy mają w nim co najmniej połowę rekordów (definicja z [`docs/skroty.md`](../docs/skroty.md)); przy pozostawieniu ich jako chorych byłoby 340. Rekordów NEURO w oknie zostaje 327 zamiast 1 133. Ma to znaczenie dla oceny we wspólnym oknie dat ([#45]). Kontrola: [#46].
2. **Bez limitu historii i bez usuwania wartości odstających** (02.12.2026, [#53]).
   - Dawny preprocessing zostawiał najwyżej 11 rekordów na pacjenta w KOR i 38 w NEURO oraz usuwał całe rekordy poza kwantylami dobieranymi ręcznie, osobno w każdej grupie. Takie reguły zależą od etykiety ([raport 1026][raport], §9 pkt 8), a odcięć nie da się odtworzyć skryptem ([#46]).
   - Limit 11/38 usunąłby teraz 562 rekordy KOR (133 pacjentów) i 100 rekordów NEURO (6 chorych), a wspólny limit 11 aż 627 rekordów NEURO (12%, 55 chorych). Pacjentów z wieloma rekordami wyrównuje jeden profil na pacjenta w modelowaniu ([#30]). Jeśli limit okaże się potrzebny, to jeden dla obu grup, w etapie 3.
   - Reguła statystyczna (1,5×IQR) uznałaby za odstające 57% rekordów KOR i 52% NEURO, bo u chorych skrajny wynik to często prawdziwa choroba. Błędy usuwają kroki 6 i 7, a skrajne, ale możliwe wyniki zostają (decyzja z 04.10.2026): K 9–15 (57 / 4), Na 80–100 (14 / 1), WBC > 200 (19 / 0), KREA > 10 przy eGFR < 30 (300 / 5).
3. **Wartości niemożliwe usuwamy w etapie 1** (02.12.2026, [#53]; reguły z 04.10.2026, [#43]).
   - Te same cztery reguły co w `przygotuj_dane.py`, bez zmian. Wartość zamieniamy na brak, a rekord zostaje; imputacja uzupełnia ją później w foldzie.
   - Progi są stałe i fizjologiczne, nie zależą od danych ani od etykiety, więc mogą działać przed podziałem na foldy.
   - W rekordach końcowych to 709 wartości KOR i 42 NEURO. Kolejność względem kroku 8 nie zmienia wyniku (sprawdzone).
   - `przygotuj_dane.py` sprawdzony przed przeniesieniem: jego testy przechodzą (6/6), a niezależne przeliczenie odtwarza jego `podsumowanie.json` (752 wartości) i plik wynikowy co do komórki. Jego testy reguł są przeniesione do `tests/`.
4. **Reguła 60% braków** ([#44]).
   - Badanie znika, jeśli brakuje go w ponad 60% rekordów którejkolwiek grupy: ALT (KOR 59,6%, NEURO 61,5%), AST (67,3 / 65,4), BUN (75,3 / 51,9), P-LCR (3,8 / 69,0). Zostaje 36 badań. Etykieta nie bierze udziału w wyborze cech.
   - Rekord znika, jeśli brakuje mu ponad 60% z tych 36 badań, tak samo w obu grupach. Liwia liczyła to na badaniach pozostałych w danej grupie (KOR 38, NEURO 37); przez tę zmianę jeden rekord KOR wchodzi, a jeden wypada.
   - ALT w NEURO ma 61,5% braków, tuż nad progiem. Zmiana wcześniejszych kroków może ją przywrócić; test pilnuje listy kolumn.
5. **Powtórzony `custom_id`** ([raport 1026][raport], §3.1). To jeden rekord NEURO, a w rzeczywistości dwa badania tego samego pacjenta odległe o rok (klucz łączy rok kalendarzowy z tygodniem ISO). Zostaje pierwsze wystąpienie, żeby `custom_id` był unikalnym kluczem.

## Otwarte decyzje

W [`docs/skroty.md`](../docs/skroty.md) (decyzje dla zespołu przed etapem 1) otwarte są jeszcze dwie sprawy. Do czasu decyzji ten etap robi w nich to samo co skrypt Liwii:
- **reguła „ponad 60% braków w rekordzie”** (tam decyzja 3): zostaje, liczona na 36 badaniach (krok 8),
- **wyniki „poniżej progu”**, np. CRP `<0.4` albo INR `<0.8` (tam decyzja 4): stają się brakiem (krok 3, razem z innymi wpisami nieliczbowymi: 1 130 / 204 komórki). Dokument proponuje wpisywać wartość progu.

## Zgodność z `aneurysm-data`

- **Pliki Liwii** (`data/processed/{kor,neuro}_preprocessed_final.csv`, `fix/data-lf`): te same liczby rekordów i pacjentów w obu grupach i ta sama kolejność rekordów. Różnice wynikają tylko ze świadomych zmian:
  - 709 komórek KOR i 42 NEURO to u nas brak (krok 7: KREA, K, Na),
  - w KOR jeden rekord wchodzi i jeden wypada (krok 8),
  - jeden plik z `label`, kolumny w kolejności z README, bez BOM. `concatted_preprocessed.csv` nie jest potrzebny (nie ma `patient_id`, `custom_id` ani `examination_date`).
- **Kontrole** #43, #44 i #46 ([`fix/data-lk`][kontrole]) i liczby z treści #53 policzone niezależnie: zgadzają się. Wspólnych tygodni KOR i NEURO (ten sam `custom_id`) jest 559, nie 558.
- **Odczyt liczb:** pliki CSV czytamy z `float_precision="round_trip"`, bo domyślny parser pandas czasem myli ostatni bit liczby. Z tym ustawieniem wynik zgadza się z plikami Liwii co do bitu (poza różnicami wyżej).
- **`aneurysm_sgkf_input.csv`** (`master`, poprzednie wejście etapu 3): ten sam zbiór 42 kolumn i ten sam format. Dane są inne (nowy preprocessing): 75 880 zamiast 78 052 rekordów i 40 611 zamiast 40 924 pacjentów.

[#30]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/30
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
