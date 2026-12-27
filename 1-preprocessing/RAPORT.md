# Etap 1: przygotowanie danych (raport)

Stan na 12.12.2026, kod etapu jak na `main` (6ae4075). Podsumowanie do raportu końcowego: co dostaliśmy, co zmieniliśmy i dlaczego, jaki zbiór wychodzi i czego trzeba pilnować w dalszych etapach. Każdy krok, decyzja i zgodność z `aneurysm-data` są opisane w [`README.md`](README.md). Różnice między grupami, które nie wynikają z choroby, opisuje [`docs/skroty.md`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/blob/archiwum/docs/skroty.md).

## W skrócie

- **Wejście:** dwa pliki z wynikami badań laboratoryjnych:
  - KOR: pacjenci bez rozpoznania tętniaka, czyli nieoznaczeni, a nie „zdrowi”; 73 679 rekordów, 39 893 pacjentów;
  - NEURO: chorzy z tętniakiem; 7 655 rekordów, 2 016 pacjentów.
- **Wyjście:** jedna tabela `data/interim/rekordy.csv`:
  - **64 538 rekordów i 40 610 pacjentów** (38 978 KOR i 1 632 chorych);
  - **38 cech** (36 badań, wiek i płeć) oraz etykieta.
- **Główne zmiany:**
  - usunięcie 358 osób, które były w obu grupach;
  - limit historii: najwyżej 3 najnowsze rekordy w KOR i 7 w NEURO;
  - wartości błędne i niemożliwe zamienione na brak;
  - usunięte 4 badania i 2 055 rekordów, w których brakowało ponad 60% wyników.
- **Koszt:** etap usuwa 18,0% rekordów KOR i 46,5% rekordów NEURO. Chorych ubywa o 19% (z 2 016 do 1 632).
- **Czego pilnować dalej:** grupy różnią się okresem badań (KOR 2019–2021, NEURO 2010–2024), liczbą rekordów i brakami. Etap 1 tych skrótów nie usuwa. Mierzą je kontrole w etapie 3.

## 1. Dane wejściowe

- **Rekord** to wyniki jednego pacjenta z jednego tygodnia ISO. `custom_id` łączy pacjenta, rok i tydzień. W komórce badania jest średnia z tego tygodnia, a w kilku badaniach (np. K, INR, CRP) lista wyników.
- **Kolumny:**
  - identyfikatory, data, wiek i płeć;
  - wyniki 40 badań;
  - kolumny opisowe: jednostki, normy, nazwy zleconych badań, `diagnosis_id` i `descriptive_result`.
- **Grupy:** w uczeniu PU (*positive–unlabeled*) NEURO to oznaczeni chorzy, a KOR to nieoznaczeni. Wśród KOR mogą być osoby z nierozpoznanym tętniakiem.

## 2. Kroki

Liczby rekordów i pacjentów po każdym kroku podajemy w formacie KOR / NEURO. Pochodzą z [`results/podsumowanie.json`](results/podsumowanie.json).

| Krok | Co robi | Rekordy | Pacjenci |
|---|---|---:|---:|
| 0 | dane surowe | 73 679 / 7 655 | 39 893 / 2 016 |
| 1–3 | porządkuje format:<br>• usuwa powtórzony `custom_id` (1 rekord NEURO);<br>• zostawia tylko potrzebne kolumny;<br>• zamienia wyniki na liczby: średnia z tygodnia; wynik poza zakresem pomiaru (`'<0.4'`) → wartość progu (1 128 / 176 komórek); komentarz → brak (2 / 28) | 73 679 / 7 654 | 39 893 / 2 016 |
| 4 | usuwa z obu grup osoby obecne w obu (358) | 72 901 / 5 971 | 39 535 / 1 658 |
| 5 | zostawia wiek 18–100 lat i znaną płeć | 72 499 / 5 930 | 39 202 / 1 639 |
| 5b | limit historii: najwyżej 3 / 7 najnowszych rekordów pacjenta (90. percentyl w grupie) | 62 049 / 4 544 | 39 202 / 1 639 |
| 6–7 | zamienia na brak:<br>• wartości błędne: zera tam, gdzie zero jest niemożliwe, i odsetki ponad 100% (18 / 1 komórek);<br>• wartości niemożliwe według 4 reguł fizjologicznych (611 / 38 komórek) | 62 049 / 4 544 | 39 202 / 1 639 |
| 8 | usuwa badania ALT, AST, BUN i P-LCR, a potem rekordy z ponad 60% braków | **60 443 / 4 095** | **38 978 / 1 632** |

Gdzie znikają dane:
- **KOR** traci rekordy głównie przez limit historii: 10 450, czyli 14,2% danych surowych.
- **NEURO** traci najwięcej w kroku 4: 1 683 rekordy i 358 z 2 016 chorych (17,8%). Kolejne straty to limit historii (1 386 rekordów) i reguła 60% (449).

## 3. Wynik: zbiór dla etapu 2

| | KOR | NEURO |
|---|---:|---:|
| rekordy / pacjenci | 60 443 / 38 978 | 4 095 / 1 632 |
| lata badań | 2019–2021: wszystkie rekordy we wspólnym oknie 29.12.2019–26.12.2021 | 2010–2024: 36,4% rekordów przed 2016, 25,0% w 2016–2019, 7,2% w 2020–2021, 31,4% od 2022 |
| pacjenci z co najmniej połową rekordów w oknie dat | 38 978 (wszyscy) | 104 |
| rekordy na pacjenta: średnio / mediana / najwięcej | 1,55 / 1 / 3 | 2,51 / 2 / 7 |
| pacjenci z 1 / 2 / 3–4 / 5+ rekordami | 61,4 / 22,1 / 16,5 / 0% | 38,0 / 28,2 / 17,3 / 16,4% |
| wiek pacjenta: mediana (IQR) | 58 (36–72) lat | 60 (48–69) lat |
| płeć = 1 | 54,9% | 63,5% |
| braki: komórki 36 badań / rekordy kompletne | 11,2% / 29,4% | 17,3% / 15,9% |
| najczęstsze braki | APTT i WAPTT 51%, GLU 49%, INR, PT i WPT 48% | GLU 50%, APTT i WAPTT 45%, PT i WPT 44%, INR 43%, CRP 40% |

Wiek pacjenta to mediana z jego rekordów. Kodowania płci (0/1) nie mamy w opisie danych, więc podajemy udział `płeć = 1`.

**36 badań:**
- **morfologia z rozmazem** (24): HGB, HCT, RBC, MCV, MCH, MCHC, RDW, PLT, MPV, WBC, NEUT, LYMPH, MONO, EO, BAZO, IG, NRBC (liczby) oraz %NEUT, %LYMPH, %MONO, %EO, %BAZO, %IG, %NRBC (odsetki);
- **biochemia** (7): KREA, eGFR-MDRD, eGFRCKD, Na, K, GLU, CRP;
- **krzepnięcie** (5): PT, WPT, INR, APTT, WAPTT.

Morfologii prawie nigdy nie brakuje. Braki dotyczą głównie badań zlecanych osobno: krzepnięcia, glukozy i CRP. Brak wyniku to więc zwykle ślad tego, czego nie zlecono, a nie nieudany pomiar.

## 4. Decyzje i uzasadnienie

Pełne opisy są w [`README.md`](README.md), w sekcji „Decyzje”.

1. **Osoby obecne w obu grupach usuwamy z obu grup** (02.12.2026).
   - To 358 tych samych osób: u wszystkich zgadza się płeć i rok urodzenia. 559 z ich 778 rekordów KOR to te same tygodnie co w NEURO.
   - Pacjent nie może być jednocześnie oznaczonym chorym i nieoznaczonym. Przyjęliśmy wariant z preprocessingu Liwii.
   - Koszt: to głównie chorzy z lat 2020–2021, więc we wspólnym oknie dat zostaje tylko 104 chorych.
2. **Limit historii to 90. percentyl liczby rekordów pacjenta w jego grupie; zostają najnowsze rekordy.**
   - Przed limitem pacjent miał do 34 rekordów w KOR i do 111 w NEURO. Limit osłabia skrót liczby badań.
   - Nikt nie znika. Przycięci są 3 787 pacjenci KOR i 156 NEURO.
3. **Wartości niemożliwe zamieniamy na brak, a rekord zostaje.**
   - Cztery reguły ze stałymi progami: KREA > 50 mg/dl, KREA > 10 mg/dl przy eGFR ≥ 30, K > 15 mmol/l, Na < 80 mmol/l.
   - Progi nie zależą od danych ani od etykiety, więc mogą działać przed podziałem na foldy.
   - Wartości skrajne, ale możliwe zostają. Reguła statystyczna (1,5 × IQR) uznałaby za odstające ponad połowę rekordów.
4. **Wynik poza zakresem pomiaru dostaje wartość progu** (`'<0.4'` → 0,4, `'>160'` → 160).
   - To prawdziwe skrajne wyniki, np. bardzo niskie CRP albo INR powyżej zakresu aparatu u leczonych przeciwkrzepliwie. Zamiana na brak by je zgubiła.
5. **Reguła 60% braków.**
   - Badanie znika, jeśli brakuje go w ponad 60% rekordów którejkolwiek grupy. ALT jest tuż nad progiem w obu grupach (61,3%).
   - Rekord znika, jeśli brakuje mu ponad 60% z pozostałych 36 badań. Reguła jest taka sama w obu grupach.
6. **Powtórzony `custom_id`.**
   - To dwa badania tego samego pacjenta odległe o rok, ze wspólnym kluczem rok + tydzień.
   - Zostaje pierwsze wystąpienie, żeby klucz był unikalny.

## 5. Ograniczenia i skutki dla dalszych etapów

- **Skróty zostają w danych.** Chorych od KOR odróżniają też:
  - okres badań: KOR to wyłącznie lata 2019–2021, a dwie trzecie rekordów NEURO jest sprzed 2016 albo od 2022;
  - liczba rekordów: KOR ma najwyżej 3, a NEURO do 7;
  - braki: w NEURO 17,3% komórek, w KOR 11,2%.

  Okresu badań nie da się usunąć w preprocessingu. Etap 2 wyrównuje te zmienne w foldach, a etap 3 ocenia modele osobno na chorych z lat 2020–2021, czyli ze wspólnego okna dat. Tylko w tym okresie pokrywają się badania KOR i NEURO, a takich chorych jest 104.
- **Czyszczenie mocniej dotyka NEURO** (46,5% rekordów wobec 18,0% w KOR). Reguła 60% usuwa częściej starsze rekordy NEURO: 12,0% sprzed 2016 wobec 8,6% od 2016. Lekko wzmacnia to skrót okresu badań.
- **Limit historii zależy od etykiety:** wynosi 3 w KOR i 7 w NEURO.
  - Wspólny limit 7 usunąłby w tym kroku 3,0% rekordów KOR zamiast 14,4%.
  - Liczba rekordów pozostaje więc skrótem. Do 23.12.2026 etap 3 sprawdzał ją osobną kontrolą (gałąź `archiwum`).
- **Kolejność kroków 5b i 8.** Limit historii działa przed usunięciem rekordów z brakami, więc część pacjentów kończy z mniej niż 3 / 7 rekordami, choć miała starsze rekordy, które przeszłyby regułę 60%. Sprawdziliśmy to 12.12.2026:
  - odwrotna kolejność dałaby 60 810 / 4 089 rekordów (limit NEURO 6 zamiast 7);
  - pacjentów byłoby prawie tyle samo (o 1 KOR więcej).

  Różnica jest mała: 0,6% rekordów KOR i 0,1% NEURO.
- **Średnia z tygodnia** zastępuje kilka wyników z tego samego tygodnia, więc zmienność w obrębie tygodnia ginie.
- **Kodowanie płci** (0/1) jest nieznane. Na wnioski to nie wpływa, ale opis wyników musi mówić o `płeć = 1`.

## 6. Odtwarzalność

```bash
python 1-preprocessing/preprocessing.py
python 1-preprocessing/tests/test_preprocessing.py
```

- Etap trwa kilka sekund. Drugie uruchomienie daje identyczne pliki.
- Wersje: Python 3.9.6, pandas 2.3.3, numpy 2.0.2 (`requirements.txt`).
- Liczby z CSV czytamy z `float_precision="round_trip"`, bo domyślny parser pandas czasem myli ostatni bit liczby.
- Odciski, które sprawdza etap 2:
  - `rekordy.csv`: `5533b2a275e4a82a`;
  - `results/podsumowanie.json`: `61e45a9661e105b7`.

  Każda zmiana etapu 1 wymaga ponownego zamrożenia etapu 2, a etap 2 bez `--zamroz` przerywa przy niezgodności.
- Zgodność z `aneurysm-data`: pliki Liwii, kontrole #43, #44 i #46 oraz liczby z #53 policzone niezależnie zgadzają się (szczegóły w [`README.md`](README.md)).
