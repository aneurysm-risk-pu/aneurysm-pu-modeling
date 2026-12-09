# Etap 3: modele kontrolne (poprzeczka)

Model kontrolny dostaje tylko skrót, a nie wyniki badań ([#31]). Jeśli już on dobrze „znajduje” ukrytych chorych, to taki wynik da się osiągnąć bez wiedzy o chorobie. Model właściwy musi być od kontroli wyraźnie lepszy, zwłaszcza w ocenach bez skrótów.

Kontrole liczymy **raz dla danego etapu 2** i zapisujemy w `results/`. Nowy model porównujemy z tymi wynikami w tym samym ziarnie (te same pule i ukryci). Od nowa liczymy je tylko po zmianie danych, foldów, udziału ukrytych albo zasad oceny.

```bash
python 3-modelowanie/kontrole/uruchom.py           # ok. 40 s, z przedziałami bootstrap
python 3-modelowanie/kontrole/tests/test_kontrole.py
```

| Plik | Co robi |
|---|---|
| `cechy.py` | cechy skrótów na pacjenta, z rekordów przed imputacją, bez etykiety |
| `modele.py` | lista kontroli: losowy ranking i każdy zestaw z regresją i z HGB; `dla_metody()` daje kontrolę dowolną metodą |
| `uruchom.py` | liczy kontrole wspólną oceną (`../ocena`), przedziały bootstrap w oknie dat i zapisuje `results/` |

## Zestawy skrótów

| Zestaw | Cechy | Dlaczego to skrót |
|---|---|---|
| wiek i płeć | mediana wieku, płeć | demografia, nie choroba |
| liczba badań | liczba rekordów pacjenta | KOR ma 1–3 rekordy, NEURO 1–7 |
| okres badań | data pierwszego i ostatniego badania | KOR ma badania tylko z 29.12.2019–26.12.2021, NEURO z 2010–2024 |
| wzorzec braków | udział rekordów z pomiarem każdej z 38 cech | jakie badania zlecono, a nie jaki był wynik |
| wszystkie skróty | cztery powyższe razem | |
| nazwy badań | — | czeka na słownik nazw badań ([#41]) |

## Dlaczego regresja i HGB

Kontrola ma pokazać, ile daje sam skrót. Słaba metoda zaniża ten wynik, a wtedy poprzeczka jest za niska:
- **regresja logistyczna** łączy cechy liniowo. Nie wyrazi np. „badania tylko w latach 2020–2021”, bo to przedział, a nie kierunek. Jest porównaniem „ta sama metoda” dla pierwszego modelu (regresji na profilu);
- **HGB** (HistGradientBoosting) wyciąga ze skrótu prawie wszystko, więc to górne oszacowanie siły skrótu.

Ustawienia są stałe, bez strojenia: regresja z karą L2 (C = 1) i standaryzacją dopasowaną na treningu, HGB z 300 iteracjami i krokiem 0,05, jak w Sprincie 6. Dla modelu właściwego inną metodą (np. PU Bagging) kontrolę tą samą metodą daje `dla_metody(nazwa, budowa)`.

## Wynik

5 foldów (4 robocze), 30% ukrytych, ziarna 0–4. RecallHidden@5% w %, średnia z ziaren (w nawiasie zakres):

| Kontrola | cała pula | okno dat | grupy braków | grupy liczby rekordów | AUC |
|---|---:|---:|---:|---:|---:|
| losowy ranking | 4,1 (2,3–5,6) | 3,3 | 4,1 | 4,5 | 0,500 |
| wiek i płeć, regresja | 2,2 (1,5–2,8) | 1,7 | 2,1 | 2,7 | 0,578 |
| wiek i płeć, HGB | 13,7 (12,3–15,6) | 10,8 | 10,7 | 13,6 | 0,670 |
| liczba badań, regresja | 26,6 (24,9–28,0) | 27,2 | 31,1 | 5,0 | 0,645 |
| liczba badań, HGB | 29,2 (27,6–30,7) | 29,0 | 32,0 | 5,0 | 0,667 |
| okres badań, regresja | 58,7 (56,6–63,0) | 36,8 | 47,0 | 53,4 | 0,606 |
| **okres badań, HGB** | **96,2 (94,9–97,4)** | **43,8** | **90,8** | **95,2** | **0,983** |
| wzorzec braków, regresja | 50,4 (48,2–53,3) | 30,6 | 39,4 | 49,5 | 0,792 |
| wzorzec braków, HGB | 58,9 (56,1–64,4) | 38,5 | 48,8 | 49,8 | 0,852 |
| wszystkie skróty, regresja | 76,6 (74,5–79,1) | 41,2 | 73,5 | 77,0 | 0,874 |
| **wszystkie skróty, HGB** | **97,0 (96,4–97,7)** | **57,3** | **91,3** | **96,1** | **0,989** |

Pokrycie ocen bez skrótów: okno dat 6,5% ukrytych (ok. 25 na ziarno), grupy braków 74,5%, grupy liczby rekordów 76,4%.

**Poprzeczka w oknie dat** (decyzje 7 i 8 w [#56]), z 95% przedziałem bootstrap po pacjentach (`results/okno_dat_przedzialy.csv`):

| Kontrola | R@5% okno dat | przedział |
|---|---:|---:|
| losowy ranking | 3,3% | 0,6–6,4% |
| okres badań, HGB | 43,8% | 31,7–57,3% |
| wszystkie skróty, regresja | 41,2% | 28,5–53,6% |
| **wszystkie skróty, HGB (poprzeczka)** | **57,3%** | **44,7–69,8%** |

Model musi pobić najsilniejszą kontrolę tak, żeby cały przedział różnicy był powyżej zera. Przedziały mają ok. ±12 pkt proc., bo w oknie jest ok. 25 ukrytych na ziarno.

## Wnioski

- **Sam okres badań wystarcza, żeby znaleźć 96% ukrytych chorych.** Regresja pokazywała 59%, bo nie umie wyrazić przedziału dat. To nowy wynik: w Sprincie 6 okres badań liczyliśmy tylko regresją.
- **Oceny w grupach braków i liczby rekordów nie usuwają skrótu okresu** (91% i 95%). Skrót osłabia tylko ocena we wspólnym oknie dat (44%), ale obejmuje ona ok. 25 ukrytych na ziarno, więc ma duży rozrzut. Dlatego sprawdzian liczymy w oknie dat z przedziałem bootstrap po pacjentach (decyzja 7 w [#56]).
- **Wynik modelu na całej puli sam w sobie nic nie mówi:** wszystkie skróty z HGB dają 97%, bez patrzenia na wyniki badań.
- **Wiek i płeć z HGB dają 14%**, czyli więcej niż losowo. Regresja tego nie widzi (2%), bo zależność od wieku nie jest liniowa.
- Liczby z regresją i wzorzec braków z HGB są bardzo bliskie wyników z 40% ukrytych ([`31_modele_kontrolne.md`][kontrole31] w `aneurysm-data`).

[#31]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/31
[#41]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/41
[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
[kontrole31]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/etap3-modelowanie-lk/docs/sprints/sprint6/zadania/31_modele_kontrolne.md
