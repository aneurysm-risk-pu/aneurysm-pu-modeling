# Etap 2: foldy, ukryci chorzy i imputacja (raport)

Stan na 16.12.2026, kod etapu jak na `main` (f11ab3d), uzupełniony o analizę rozkładu w foldach i porównanie foldów roboczych między sobą. Podsumowanie do raportu końcowego: jak dzielimy pacjentów, jak symulujemy nieoznaczonych chorych, jak uzupełniamy braki i jak sprawdzamy, że foldy są porównywalne.

Gdzie są szczegóły:
- kroki, funkcje i decyzje: [`README.md`](README.md);
- zasady korzystania z wyników: [`docs/2-foldy.md`](../docs/2-foldy.md).
- skąd wzięła się imputacja i podział (prace wcześniejsze z `aneurysm-data`: porównanie metod, parametry, ocena jakości poza foldem): [`DODATEK_IMPUTACJA.md`](DODATEK_IMPUTACJA.md).

## W skrócie

- **Dzielimy pacjentów, nie rekordy:** 5 foldów po 8 122 pacjentów, w każdym 325–327 chorych. Wszystkie rekordy pacjenta są w jednym foldzie.
  - **Fold 4 jest odłożony do testu końcowego.**
  - Foldy 0–3 tworzą 4 układy robocze: trzy foldy uczą, czwarty jest oceną.
- **Warstwy:** etykieta × wspólne okno dat × liczba rekordów (11 warstw), StratifiedGroupKFold z ziarnem 42.
  - Rozstęp między foldami: 0,03 pp dla udziału chorych, 0,6 pp dla chorych w oknie.
  - Płeć i wiek są wyrównane, choć podział ich wprost nie pilnował. Wśród wszystkich pacjentów i KOR foldy różnią się najwyżej o 0,03 SD, a wśród chorych o 0,10 SD między foldami roboczymi i o 0,08 SD wobec testu. Tyle daje sam losowy przydział przy ok. 325 chorych w foldzie.
- **Scenariusz PU:** w każdym foldzie ukrywamy 30% chorych, w 5 stałych listach (ziarna 0–4).
  - W treningu ukryci są nieoznaczeni. W ocenie sprawdzamy, czy model znajdzie ich wśród KOR.
  - Lista obejmuje 98 chorych na fold roboczy, czyli 392 na ziarno.
- **Imputacja:** MICE z ExtraTrees, uczona osobno na treningu każdego układu, bez etykiet. W ocenie uzupełnia 10,6–10,8% komórek KOR i 16,0–16,9% komórek NEURO.
- **Profil pacjenta:** mediana cech z rekordów po imputacji, czyli jeden wiersz na pacjenta. To wejście modeli i kontroli w etapie 3.
- **Wszystko jest zamrożone i deterministyczne:** drugie uruchomienie daje identyczne pliki.

## 1. Po co ten etap

Model ma ułożyć pacjentów w ranking, więc jednostką podziału jest pacjent. Rekordy jednej osoby w treningu i w ocenie zawyżałyby wynik. Etap przygotowuje cztery rzeczy, zanim zobaczymy pierwszy model:

1. **foldy**, w których ocena jest uczciwa i porównywalna;
2. **protokół PU** (*positive–unlabeled*): chorych, których model ma znaleźć wśród nieoznaczonych;
3. **cechy bez braków**, uzupełnione wyłącznie na podstawie treningu;
4. **zbiór testowy**, nietknięty do końca projektu.

## 2. Warstwy i podział

Pacjent jest „w oknie dat”, jeśli co najmniej połowa jego rekordów wypada we wspólnym okresie obu grup (29.12.2019–26.12.2021). Warstwy łączą etykietę, okno i liczbę rekordów. Warstwa mniejsza niż 20 osób trafia do „1_inne”.

| Warstwa | KOR | NEURO |
|---|---:|---:|
| w oknie dat, 1 rekord | 23 936 | 40 |
| w oknie dat, 2 rekordy | 8 619 | 25 |
| w oknie dat, 3–4 rekordy | 6 423 | 17 (do „1_inne”) |
| w oknie dat, 5+ rekordów | — | 22 |
| poza oknem: 1 / 2 / 3–4 / 5+ rekordów | — | 580 / 436 / 266 / 246 |

Podział:
- StratifiedGroupKFold na rekordach: grupą jest pacjent, a klasą jego warstwa. Kolejność pacjentów jest losowa (ziarno 42).
- Przepis przejęliśmy z `aneurysm-data` bez zmian i nie dopasowywaliśmy go do wyniku.

| Fold | pacjenci | rekordy | chorzy | chorzy w oknie | chorzy z 1 rekordem | chorzy z 5+ rekordami |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8 122 | 12 909 | 327 | 6,4% | 37,9% | 16,5% |
| 1 | 8 122 | 12 907 | 326 | 6,1% | 38,0% | 16,3% |
| 2 | 8 122 | 12 906 | 325 | 6,2% | 38,2% | 16,3% |
| 3 | 8 122 | 12 908 | 327 | 6,4% | 37,9% | 16,5% |
| 4 (test) | 8 122 | 12 908 | 327 | 6,7% | 37,9% | 16,5% |

Rozstęp między foldami (`results/podzial_meta.json`):
- udział chorych: 0,03 pp;
- liczba rekordów: 0,02%;
- chorzy w oknie: 0,6 pp;
- chorzy z 5+ rekordami: 0,25 pp.

## 3. Czy foldy są porównywalne, także test

Uwaga prowadzącego ze spotkania 11.12.2026 brzmiała: sprawdzić rozkład w zbiorach treningowych i testowym. Robią to dwa skrypty:
- [`rozklad_foldow.py`](rozklad_foldow.py) porównuje każdy fold z testem, osobno dla wszystkich pacjentów, KOR i chorych (`results/rozklad_foldow.csv`);
- [`rozklad_roboczych.py`](rozklad_roboczych.py) porównuje foldy robocze 0–3 między sobą: każdą parę foldów oraz trening z oceną w każdym układzie, także dla chorych w oknie dat. Fold testowy nie bierze w nim udziału. Każdą różnicę zestawia z tym, co daje los: ten sam rachunek po 1000 losowych przydziałach do foldów w obrębie tych samych warstw (`results/rozklad_roboczych.csv`).

Fold testowy pokazujemy tylko w demografii i zmiennych podziału. Nie ma tam wartości badań, braków, uzupełnień ani list ukrytych.

| Grupa | płeć = 1: foldy 0–3 / test | wiek średnio: foldy 0–3 / test | pierwsze badanie przed 2016: foldy 0–3 / test | największe \|SMD\| wobec testu | p: płeć × fold / wiek × fold |
|---|---|---|---|---:|---|
| wszyscy | 54,3–55,6% / 55,0% | 55,2–55,5 / 55,9 lat | 1,5–1,6% / 1,6% | 0,034 | 0,42 / 0,24 |
| KOR | 54,0–55,2% / 54,7% | 55,1–55,4 / 55,8 lat | 0% / 0% | 0,033 | 0,48 / 0,25 |
| chorzy | 62,0–65,4% / 63,0% | 57,4–59,0 / 58,5 lat | 38,0–40,4% / 40,7% | 0,076 | 0,92 / 0,78 |

Jak czytać tabelę:
- **SMD** (standaryzowana różnica średnich) wieku, płci i liczby rekordów. Największe wobec testu (0,076) to wiek chorych w foldzie 2.
- **Testy jednorodności** między 5 foldami (chi-kwadrat dla płci, Kruskal–Wallis dla wieku) nie pokazują różnic.

Foldy robocze między sobą (największe |SMD| z 6 par foldów; obok to samo po losowym przydziale w obrębie warstw):

| Grupa | pacjenci (na fold) | płeć | wiek | losowo: mediana / 95. percentyl (płeć, wiek) | p: płeć × fold / wiek × fold (foldy 0–3) |
|---|---:|---:|---:|---|---|
| wszyscy | 32 488 (8 122) | 0,025 | 0,015 | 0,02 / 0,04 | 0,29 / 0,84 |
| KOR | 31 183 (ok. 7 795) | 0,025 | 0,015 | 0,02 / 0,04 | 0,34 / 0,82 |
| chorzy | 1 305 (325–327) | 0,072 | 0,104 | 0,11 / 0,20 | 0,83 / 0,64 |
| chorzy w oknie dat | 82 (20–21) | 0,384 | 0,342 | 0,45 / 0,86 | 0,68 / 0,77 |

- **Trening wobec oceny** w każdym układzie różni się jeszcze mniej: najwyżej 0,025 SD wśród wszystkich, 0,082 wśród chorych i 0,30 wśród chorych w oknie dat.
- **Liczba rekordów** jest wyrównana prawie dokładnie (najwyżej 0,05 SD, w oknie dat), bo jest warstwą podziału.
- **Próg |SMD| < 0,1** pasuje do dużych grup, ale nie do chorych: przy ok. 325 chorych w foldzie sam przypadek daje średnio ok. 0,11 SD, a przy ok. 20 chorych w oknie dat ok. 0,45 SD. Dlatego miarą wyrównania jest porównanie z losowym przydziałem: we wszystkich grupach obserwowane różnice są mniejsze albo podobne do mediany losowej.
- **Chorzy w oknie dat** różnią się między foldami o ok. 0,35–0,4 SD. To nie więcej niż przypadek, ale przy tak małej grupie składy foldów w oknie są po prostu różne. To jeden z powodów dużych przedziałów wyniku w oknie dat (etap 3).
- **Wniosek:** foldy i test są porównywalne, a różnice nie są większe niż przy losowym podziale. Niczego nie poprawiamy i nie zamrażamy podziału od nowa.

## 4. Ukryci chorzy: jak symulujemy PU

W danych nie wiemy, kto wśród KOR jest chory. Dlatego część znanych chorych udaje nieoznaczonych:

- **Ile ukrywamy:** w każdym foldzie round(30% × liczba chorych), czyli 98 w foldzie roboczym. W foldzie testowym listy też powstają.
- **Jak losujemy:**
  - losowanie foldu zależy tylko od pary (ziarno, fold): `default_rng(SeedSequence([ziarno, fold]))`, bez zwracania;
  - 5 ziaren (0–4) to 5 niezależnych list, a wynik modelu jest średnią z nich.
- **W treningu** ukryci dostają etykietę 0, jak KOR. Model widzi 684–686 oznaczonych chorych na ok. 24,4 tys. pacjentów (2,8%).
- **W ocenie** pula to KOR foldu oceny i jego ukryci (7 893–7 895 pacjentów). Widocznych chorych foldu oceny nie ma w puli.
  - Miara główna: ilu ukrytych model stawia w górnych 5% rankingu puli (RecallHidden@5%, [`3-modelowanie/RAPORT.md`](../3-modelowanie/RAPORT.md)).
  - Na ziarno przypada 392 ukrytych w foldach roboczych, z czego 21–30 jest w oknie dat.
- **Fold testowy:** jego listy są zamrożone razem z resztą i w tym samym środowisku. Etap 3 dostaje je dopiero z `test_koncowy=True`.

**Dlaczego 5 foldów i 30% ukrytych** (09.12.2026; decyzja 7 w README):
- Prowadzący zalecił „do 5 foldów, liczba foldów jako parametr”.
- 30% zostawia w treningu więcej widocznych chorych: 684–686, wobec 587–588 przy 40% i 489 przy 50%.
- Ceną jest grubszy krok miary. Jeden ukryty to 0,26 pp na całej puli, ale 3,3–4,8 pp w oknie dat.
- Inne ustawienia (`--foldy`, `--udzial-ukrytych`) liczą się jako osobne warianty, poza wynikiem głównym.

## 5. Grupy braków

Braki są śladem tego, co zlecano, a nie choroby. Dlatego grupujemy pacjentów według wzorca zleceń. Reguła nie używa etykiety:
- 36 badań tworzy 8 bloków zlecanych razem;
- blok jest wykonany, jeśli choć jedna jego cecha była zmierzona w którymkolwiek rekordzie pacjenta;
- wzorzec 8 bloków to grupa.

W foldach 0–3 powstaje 56 grup:
- 5 z nich jest mieszanych (co najmniej 20 KOR i 20 NEURO) i obejmuje 77,3% chorych (1 009 z 1 305) oraz 76,1% KOR (23 729 z 31 183);
- 175 chorych jest w grupach bez żadnego KOR.

W etapie 3 grupy mieszane służą do oceny, w której wzorzec braków przestaje odróżniać chorych od KOR.

## 6. Imputacja

Skąd ta metoda i te parametry, i jak dobrze imputacja działa przy brakach całymi panelami badań: [`DODATEK_IMPUTACJA.md`](DODATEK_IMPUTACJA.md).

- **Metoda:** MICE (`IterativeImputer`) z ExtraTrees: 7 iteracji, 78 drzew, głębokość 10, ziarno 42.
  - Skaler MinMax uczy się na kompletnych wierszach treningu, ok. 11 tys.
  - Po imputacji skalowanie jest odwracane, więc wartości wracają w jednostkach badań.
- **Bez przecieku:** imputacja uczy się tylko na treningu układu (3 foldy), potem uzupełnia trening i ocenę. Etykiety nie biorą udziału.
- **Deterministycznie:** drzewa dopasowują się równolegle, a predykcja idzie w jednym wątku.
  - Przy `n_jobs=-1` drzewa sumowały się w zmiennej kolejności, więc dwa przebiegi różniły się o ok. 1e-13.
  - Teraz przebiegi są identyczne co do bitu, a czas się nie zmienił.

| Układ | rekordy treningu / oceny | uzupełnione komórki w ocenie: KOR / NEURO | odcisk |
|---|---:|---:|---|
| roboczy_0 (ocena: fold 0) | 38 721 / 12 909 | 10,7% / 16,0% | `e75bef9e7185b267` |
| roboczy_1 (ocena: fold 1) | 38 723 / 12 907 | 10,6% / 16,9% | `bb689f0e2b5e4750` |
| roboczy_2 (ocena: fold 2) | 38 724 / 12 906 | 10,8% / 16,6% | `d4a50eac2f9d2dc1` |
| roboczy_3 (ocena: fold 3) | 38 722 / 12 908 | 10,6% / 16,3% | `fca6697293d6812d` |

Po imputacji:
- nie ma braków ani wartości ujemnych;
- każdy pacjent foldów 0–3 jest w ocenie dokładnie raz;
- funkcja `uzupelnione()` mówi, które wartości wpisało MICE.

Inne zestawy cech (np. 34 cechy bez NEUT, %NEUT, NRBC i %NRBC) mają własne podfoldery i używają tych samych zamrożonych układów.

## 7. Profil pacjenta

Pacjent ma od 1 do 7 rekordów, a model ocenia pacjenta. Rekordy po imputacji łączymy więc w jeden wiersz: medianę każdej z 38 cech (09.12.2026).
- Mediana jest odporna na pojedynczy nietypowy wynik.
- Każdy pacjent waży w treningu tyle samo, niezależnie od liczby rekordów.

W każdym układzie roboczym jest 24 366 pacjentów treningu i 8 122 oceny, bez braków. Reguły `srednia`, `ostatni` i `pierwszy_rekord` służą do analizy wrażliwości.

## 8. Ograniczenia

- **Mało chorych w oknie dat:** 104, czyli 21–30 ukrytych na ziarno.
  - Okno dat to jedyny podzbiór bez skrótu okresu badań, a każdy ukryty zmienia tam miarę o 3,3–4,8 pp.
  - Przedziały ufności w oknie są więc szerokie. Etap 3 ocenia w nim modele bootstrapem.
- **Warstwy wyrównują skróty między foldami, ale ich nie usuwają.** Okres badań, liczba rekordów i braki dalej odróżniają NEURO od KOR. Mierzą to kontrole w etapie 3.
- **Imputacja może przenosić skrót braków.** W ocenie MICE uzupełnia w NEURO ok. 16–17% komórek, a w KOR ok. 11%. Uzupełniona wartość bywa bliska typowej, co model może wykorzystać. Do sprawdzenia służy maska `uzupelnione()`.
- **Reguła grup braków** łączy rekordy pacjenta po swojemu (blok wykonany w którymkolwiek rekordzie). Zostaje jak w źródle.
- **Wynik zależy od wersji bibliotek.** `default_rng` i scikit-learn mogą losować inaczej w innych wersjach.
  - Dlatego wersje są przypięte w `requirements.txt`.
  - Ponowne uruchomienie bez `--zamroz` porównuje przydział i listy z zamrożonymi i przerywa przy różnicy.

## 9. Odtwarzalność

```bash
python 2-foldy/uruchom.py                 # sprawdza zamrożony podział i listy, liczy grupy braków i imputację
python 2-foldy/rozklad_foldow.py          # rozkład płci, wieku i zmiennych podziału w foldach
python 2-foldy/rozklad_roboczych.py       # foldy robocze między sobą, z odniesieniem losowym
python 2-foldy/tests/test_podzial.py      # oraz pozostałe testy z 2-foldy/tests/
```

- **Czas:** imputacja 4 układów trwa ok. 9 min na 10 rdzeniach.
- **`--zamroz`** zapisuje podział i listy od nowa. Używamy go tylko po zmianie danych z etapu 1.
- **Odciski:**
  - dane `5533b2a275e4a82a`;
  - przydział `8b1e6b58b3c73ea2`;
  - listy ukrytych `ccc68114872a0bfe`;
  - układy jak w tabeli w sekcji 6.
- **Wersje:** Python 3.9.6, scikit-learn 1.6.1, pandas 2.3.3, numpy 2.0.2.
- **Zgodność ze źródłem.** Na starym wejściu z `aneurysm-data` przeniesiony kod odtwarza bajt w bajt:
  - przydział;
  - listy ukrytych foldów 0–3;
  - grupy braków;
  - odciski imputacji wszystkich układów.

  Szczegóły: [`README.md`](README.md), sekcja „Zgodność z `aneurysm-data`”.
