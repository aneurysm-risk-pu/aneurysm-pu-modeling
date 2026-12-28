# Etap 3: modelowanie krok po kroku

Stan na 16.12.2026. Przewodnik dla zespołu: czym jest etap 3, jak liczymy i czytamy wynik, co już wiemy i jak dodać własny model. Jest też podsumowaniem etapu do raportu końcowego. Szczegóły techniczne są w README folderów (linki w tekście), a zasady oceny w [`docs/3-modelowanie.md`](../docs/3-modelowanie.md).

## W skrócie

- **Zadanie.** Mamy chorych z tętniakiem (NEURO, oznaczeni) i pacjentów bez rozpoznania (KOR, nieoznaczeni, a nie „zdrowi”). Model ma ułożyć pacjentów w ranking od najbardziej do najmniej podobnych do chorych. To uczenie PU (*positive–unlabeled*).
- **Ocena.** Część chorych ukrywamy: w treningu udajemy, że to zwykli nieoznaczeni. Sprawdzamy, ilu ukrytych model postawi w górnych 5% rankingu. To miara RecallHidden@5% (R@5%). Losowy ranking daje ok. 5%.
- **Problem.** Chorych od KOR odróżniają nie tylko wyniki badań, ale i skróty: KOR ma badania tylko z lat 2020–2021, a NEURO z lat 2010–2024. Model, który nauczy się samego okresu badań, znajdzie prawie wszystkich ukrytych i nic nie powie o chorobie.
- **Poprzeczka.** Model kontrolny, który widzi tylko skróty (HGB na „wszystkich skrótach”), ma we wspólnym oknie dat R@5% 57,3% (95% przedział 44,7–69,8%). Projekt ocenia przewagę modelu właśnie w tym oknie. Reguła „co najmniej połowa rekordów” nadal dopuszcza badania spoza wspólnego okresu u 33 z 82 chorych i u 0 z 31 183 KOR.
- **Pierwszy model.** Regresja logistyczna na profilu pacjenta (model odniesienia) ma w oknie dat 14,6% (5,6–24,4%): **nie pobija**.
- **XGBoost** osiągnął w oknie 27,0%, a po strojeniu 20,3%: **nie pobija**.
- **LightGBM** osiągnął w oknie dat 24,2% (14,1–35,8%): **nie pobija**.
- **TabNet** osiągnął w oknie dat 15,5% (8,5–24,6%): **nie pobija**.
- **AutoGluon** (`high_quality`, limit 900 s na trening) osiągnął w oknie dat 27,7% (16,2–39,7%): **nie pobija**. W analizie wrażliwości: bez NEUT, %NEUT, NRBC i %NRBC 28,5% (17,6–39,6%), profil z pierwszego rekordu 23,3% (12,6–35,0%) — żaden wariant nie pobija kontroli.
- **Analiza eksploracyjna** ([wartość badań](wartosc_badan/README.md), bez ustawień zapisanych przed uruchomieniem):
  - gdy wszystkie rekordy chorego muszą leżeć we wspólnym okresie, HGB na samych datach spada z 43,8% do 1,1%, a na wszystkich skrótach z 57,3% do 25,0%. Część przewagi poprzeczki wynika więc z badań spoza okresu KOR u 33 z 82 chorych;
  - na pierwszym tygodniu we wspólnym okresie dodanie wartości badań do skrótów podnosi wynik w obu metodach: regresja odcinkowa +8,0 p.p. (od −1,2 do +19,0), XGBoost +13,3 p.p. (od +0,6 do +23,6). To przesłanka, a nie werdykt.
- **Sprawdzian 2** ([wartość dodana badań](sprawdzian2/README.md), zapisany przed uruchomieniem): na puli wszystkich chorych foldu oceny (82 w oknie) średnia różnic par wynosi +7,2 p.p. (od +1,8 do +12,7), więc według reguły **wartości pomagają**. Wynik jest eksploracyjny, bo pary znaliśmy wcześniej. Przewagę daje XGBoost (+11,5 p.p.); w regresji wartości dodają tylko +2,9 p.p. (od −2,4 do +9,3), a kontrola XGBoost jest słaba.

## 1. Wejście: co dostajemy z etapów 1 i 2

Etap 3 niczego nie liczy od nowa. Czyta zamrożone wyniki etapu 2 wyłącznie przez pakiet `etap2` ([`2-foldy/README.md`](../2-foldy/README.md)).

| Co | Liczby | Skąd |
|---|---|---|
| Rekordy tygodniowe | 64 538 rekordów, 40 610 pacjentów, w tym 1 632 chorych; 38 cech (36 badań, wiek, płeć) | etap 1, `data/interim/rekordy.csv` |
| Foldy | 5 foldów po 8 122 pacjentów (ok. 326 chorych w każdym); **fold 4 to test, odłożony do końca** | etap 2, `pacjent_fold.csv` |
| Układy robocze | 4 układy: 3 foldy robocze uczą, czwarty jest oceną (każdy fold 0–3 raz) | `etap2.uklady()` |
| Listy ukrytych | w każdym foldzie 30% chorych (98 na fold roboczy), 5 list (ziarna 0–4) | `etap2.wczytaj_ukrytych()` |
| Imputacja | MICE osobno w każdym układzie, uczone na treningu, bez etykiet | `etap2.wczytaj_uklad()` |
| Profil pacjenta | jeden wiersz na pacjenta: mediana każdej cechy z jego rekordów po imputacji | `etap2.wczytaj_profil()` |

Foldy są wyrównane także w płci i wieku, których podział wprost nie pilnował. Wśród wszystkich pacjentów i KOR foldy różnią się najwyżej o 0,03 odchylenia standardowego. Wśród chorych różnica wynosi najwyżej 0,10 SD między foldami roboczymi i 0,08 SD wobec testu, czyli tyle, ile daje sam losowy przydział przy ok. 325 chorych w foldzie (mediana 0,11 SD). Testy jednorodności nie pokazują różnic (p ≥ 0,24). Wśród 82 chorych w oknie dat (ok. 20 na fold) różnice sięgają 0,38 SD, co przy tak małej grupie też mieści się w zakresie losowym, ale dokłada się do szerokich przedziałów w oknie ([`2-foldy/RAPORT.md`](../2-foldy/RAPORT.md), rozdział 3). Fold testowy ma już zamrożone własne listy ukrytych (30%, ziarna 0–4), więc test końcowy też będzie liczony na ukrytych chorych.

## 2. Jeden przebieg krok po kroku

Przykład: układ `roboczy_0` i lista ukrytych nr 0.

1. **Podział.** Trening to foldy 1, 2 i 3 (24 366 pacjentów), ocena to fold 0 (8 122 pacjentów). Foldu 4 nie ma nigdzie.
2. **Etykiety treningu.** Widoczni chorzy dostają 1. KOR i ukryci chorzy z foldów 1–3 dostają 0. W treningu jest 978 chorych, z czego 294 ukrytych, więc model widzi 684 oznaczonych (2,8% treningu).
3. **Trening.** Model uczy się na profilach 24 366 pacjentów treningu.
4. **Pula oceny.** KOR z foldu 0 (7 795) i ukryci chorzy z foldu 0 (98), razem 7 893 pacjentów. Widocznych chorych z foldu 0 nie ma w puli, bo w praktyce byliby oznaczeni.
5. **Ranking.** Model daje każdemu pacjentowi puli jeden wynik. Sortujemy od najwyższego.
6. **Miara.** Górne 5% puli to 395 pacjentów. Liczymy, ilu z 98 ukrytych jest wśród nich.

Kroki 1–6 powtarzamy w 4 układach i dla 5 list ukrytych, czyli 20 razy na model. **Wynik listy** (ziarna) łączy 4 układy: suma odnalezionych ukrytych przez sumę ukrytych (4 × 98 = 392). Podajemy średnią z 5 list oraz najmniejszą i największą wartość. Wszystko robi funkcja `przebieg()` z [`ocena/`](ocena/README.md).

## 3. Jak czytać R@5%

**R@5% = jaka część ukrytych chorych trafiła do górnych 5% rankingu.** Przykład: regresja ma na całej puli 38,3%. Znaczy to, że w każdej liście ukrytych średnio ok. 150 z 392 ukrytych chorych było w górnych 5% rankingu swojej puli (ok. 395 z ok. 7 894 pacjentów).

- Losowy ranking daje średnio 5%. W puli jest tyle miejsc w górnych 5% (395), że model idealny mógłby osiągnąć 100%.
- Remis na granicy 5% liczymy jako wartość oczekiwaną przy losowym rozstrzygnięciu, bo kontrole (np. liczba badań) mają bardzo dużo remisów.
- Obok podajemy R@1%, R@10% i AUC. Miarą główną jest R@5% i progu nie dobieramy do wyniku.
- Ukryci to chorzy z NEURO, więc miara mówi, jak dobrze model rozpoznaje pacjentów „typu NEURO”. Na wszystkich chorych z tętniakiem przenosi się tylko wtedy, gdy kohorta NEURO jest dla nich reprezentatywna.

## 4. Skróty: dlaczego wynik na całej puli nic nie mówi

Skrót to cecha, która odróżnia chorych od KOR, a nie wynika z choroby ([`docs/skroty.md`](../docs/skroty.md)):

- **okres badań:** KOR ma badania tylko z 29.12.2019–26.12.2021, NEURO z lat 2010–2024. Okres widać też pośrednio w wynikach badań: części badań nie mierzono przed 2013–2016 (NEUT, NRBC, IG, eGFR), a przeliczenie PT na INR i poziom BAZO zmieniały się z latami;
- **liczba badań:** KOR ma najwyżej 3 rekordy, NEURO do 7;
- **wzorzec braków:** jakie badania zlecono, a nie jaki był wynik;
- **wiek i płeć:** demografia, a nie choroba.

Dlatego każdy model oceniamy też w trzech podzbiorach, w których część skrótów przestaje działać:

| Podzbiór oceny | Jaki skrót ogranicza | Ilu ukrytych obejmuje |
|---|---|---|
| **wspólne okno dat** (co najmniej połowa rekordów pacjenta w 29.12.2019–26.12.2021) | okres badań | 6,5%, ok. 25 na listę (21–30) |
| grupy o tym samym wzorcu braków | wzorzec braków | 74,5% |
| grupy o tej samej liczbie rekordów | liczbę badań | 76,4% |

Tylko okno dat osłabia najsilniejszy skrót, czyli okres badań. Ma jednak mało ukrytych, więc jego wynik ma duży rozrzut. Dlatego w oknie liczymy przedział bootstrap (rozdział 6).

## 5. Kontrole: ile da się „znaleźć” bez wiedzy o chorobie

Model kontrolny dostaje tylko skróty, bez wyników badań ([`kontrole/`](kontrole/README.md)). Każdy zestaw skrótów liczymy dwiema metodami:
- **regresją logistyczną**, która łączy cechy liniowo. To porównanie „ta sama metoda” dla regresji na profilu;
- **HGB** (HistGradientBoosting), który wyciąga ze skrótu prawie wszystko. To górne oszacowanie siły skrótu.

Kontrole liczymy raz dla danego etapu 2 (11 modeli × 20 przebiegów, ok. 40 s). Każdy nowy model porównujemy z zapisanymi wynikami w tych samych pulach i listach ukrytych.

R@5% w %, średnia z 5 list ukrytych; w oknie dat z 95% przedziałem bootstrap:

| Kontrola | cała pula | okno dat (przedział) | grupy braków | grupy liczby rekordów |
|---|---:|---:|---:|---:|
| losowy ranking | 4,1 | 3,3 (0,6–6,4) | 4,1 | 4,5 |
| wiek i płeć, regresja | 2,2 | 1,7 (0,0–5,6) | 2,1 | 2,7 |
| wiek i płeć, HGB | 13,7 | 10,8 (5,1–17,8) | 10,7 | 13,6 |
| liczba badań, regresja | 26,6 | 27,2 (16,3–37,2) | 31,1 | 5,0 |
| liczba badań, HGB | 29,2 | 29,0 (19,2–39,0) | 32,0 | 5,0 |
| okres badań, regresja | 58,7 | 36,8 (25,6–49,7) | 47,0 | 53,4 |
| okres badań, HGB | **96,2** | 43,8 (31,7–57,3) | 90,8 | 95,2 |
| wzorzec braków, regresja | 50,4 | 30,6 (19,1–42,9) | 39,4 | 49,5 |
| wzorzec braków, HGB | 58,9 | 38,5 (27,6–50,7) | 48,8 | 49,8 |
| wszystkie skróty, regresja | 76,6 | 41,2 (28,5–53,6) | 73,5 | 77,0 |
| **wszystkie skróty, HGB (poprzeczka)** | **97,0** | **57,3 (44,7–69,8)** | **91,3** | **96,1** |

Co z tego wynika:
- sam okres badań z HGB znajduje 96% ukrytych, a wszystkie skróty 97%. Wysoki wynik modelu na całej puli nie jest więc żadnym dowodem;
- grupy braków i liczby rekordów nie usuwają skrótu okresu (91% i 95%). Osłabia go tylko okno dat (44%);
- regresja zaniża siłę skrótów (okres badań: 59% zamiast 96%), bo nie wyrazi przedziału dat. Dlatego poprzeczką jest najsilniejsza kontrola w danej ocenie, a nie kontrola tą samą metodą.

## 6. Sprawdzian: kiedy model „pobija”

Ustalone przed pierwszym modelem (decyzje 7 i 8 w [#56], [`ocena/sprawdzian.py`](ocena/sprawdzian.py)):

1. **Poprzeczka** to najsilniejsza kontrola w oknie dat, dziś „wszystkie skróty” z HGB (57,3%).
2. **Bootstrap.** 1000 razy losujemy ze zwracaniem pacjentów z oknem dat, w każdym foldzie osobno KOR i chorych. W foldach roboczych to 82 chorych i 31 183 KOR.
3. **Para.** Model i kontrola dostają to samo losowanie, więc ich różnica jest sparowana. Wynik losowania to średnia z 5 list ukrytych, tak jak wynik główny.
4. **Przedział** różnicy model − kontrola to 2,5. i 97,5. percentyl z 1000 losowań.
5. **Werdykt:** **pobija**, gdy cały przedział jest powyżej zera; **nie pobija**, gdy cały jest poniżej; inaczej **nierozstrzygnięte**.

Przedziały w oknie mają ok. ±12 pkt proc., bo jest tam ok. 25 ukrytych na listę. O przewadze decyduje przedział sparowanej różnicy, który zależy także od tego, czy oba modele znajdują tych samych pacjentów. Obok werdyktu podajemy kontrolę tą samą metodą co model oraz wynik na całej puli i w grupach bez skrótów (`porownanie()`).

## 7. Model odniesienia: regresja logistyczna

Pierwszy model, który widzi wyniki badań ([`regresja/`](regresja/README.md), zadanie [#63]). Wynik główny ma te same ustawienia co kontrola „wszystkie skróty” z regresją: kara L2, C = 1, standaryzacja uczona tylko na treningu. Model i ta kontrola różnią się więc tylko cechami. Ustawienia i 6 wariantów analizy wrażliwości zapisaliśmy przed uruchomieniem (commit 33e7dc0).

| Wariant | cała pula | okno dat (przedział) | różnica z poprzeczką w oknie |
|---|---:|---:|---:|
| **wynik główny** | **38,3** | **14,6 (5,6–24,4)** | **−42,7 (−57,0 do −27,9)** |
| C = 0,01 / 0,1 / 10 | 33,5 / 36,2 / 38,5 | 11,3 / 10,0 / 15,4 | od −47,2 do −41,9 |
| `class_weight="balanced"` | 37,8 | 12,3 | −45,0 |
| profil z pierwszego rekordu | 44,4 | 13,0 | −44,3 |
| bez NEUT, %NEUT, NRBC i %NRBC | 36,8 | 11,7 | −45,6 |

- **Werdykt: nie pobija**, ani poprzeczki, ani kontroli tą samą metodą (−26,6 pkt proc., od −39,1 do −13,4), w żadnym wariancie.
- **W oknie dat model coś widzi, ale mało:** 14,6% wobec 3,3% losowo (różnica +11,3, od 2,1 do 22,4). Nie wiemy, ile z tego to choroba, a ile skróty działające też w oknie.
- **Najmocniej ważone cechy niosą okres badań:** różnica INR i PT (przeliczenie zmieniało się z latami), %NEUT (niemierzone przed 2015) i BAZO (rośnie z latami).
- **Kara i wagi klas.** W sprawdzonych wariantach regresji liniowej w logicie wynik w oknie mieści się w zakresie 10–15%.

## 8. Plan modeli

Uzgodnione na spotkaniu z prowadzącym 11.12.2026. Każdy model liczymy tą samą oceną i porównujemy z poprzeczką oraz z kontrolą tą samą metodą.

| Model | Osoba | Folder | Kontrola tą samą metodą | Uwagi |
|---|---|---|---|---|
| regresja logistyczna | Łukasz | `regresja/` | wszystkie skróty, regresja (w `kontrole/`) | gotowe: nie pobija |
| XGBoost | Łukasz | `xgb/` | wszystkie skróty, XGBoost (liczona w tym samym przebiegu) | oceniony lokalnie, ustawienia po strojeniu odrzucone |
| AutoGluon | Liwia | `ag/` | AutoGluon na wszystkich skrótach, te same ustawienia | sam łączy wiele modeli; limit czasu i preset zapisane z góry |
| LightGBM | Adrian | `lgbm/` | wszystkie skróty, LightGBM | oceniony: 68,6% całości, 24,2% w oknie; nie pobija |
| TabNet | Adrian | `tabnet/` | wszystkie skróty, TabNet | oceniony: 56,7% całości, 15,5% w oknie; nie pobija |
| AutoGluon | Liwia | `ag/` | AutoGluon na wszystkich skrótach, te same ustawienia | oceniony (`high_quality`, limit 900 s na trening): 27,7% w oknie; nie pobija; analiza wrażliwości w `ag/results_wrazliwosc/` |
Nazwa folderu nie może być nazwą biblioteki (`xgboost`, `lightgbm`, `autogluon`), bo zasłoniłaby ją przy imporcie.
Szczegóły wariantów i ważności: [`LightGBM`](lgbm/README.md), [`TabNet`](tabnet/README.md) i [`AutoGluon`](ag/README.md).

Wyniki główne (R@5% całości: średnia z 5 list, w nawiasie zakres; okno dat: 95% CI; różnica względem najsilniejszej
kontroli w oknie):

| Model | cała pula | okno dat | różnica od poprzeczki | werdykt |
|---|---:|---:|---:|---|
| regresja | 38,3 (37,8–39,5) | 14,6 (5,6–24,4) | −42,7 (−57,0 do −27,9) | nie pobija |
| XGBoost | 67,3 (66,6–68,6) | 27,0 (16,9–38,4) | −30,3 (−43,6 do −16,9) | nie pobija |
| LightGBM | 68,6 (67,3–70,2) | 24,2 (14,1–35,8) | −33,1 (−45,5 do −20,7) | nie pobija |
| TabNet | 56,7 (41,3–62,0) | 15,5 (8,5–24,6) | −41,8 (−54,4 do −28,9) | nie pobija |
| AutoGluon | 71,1 (69,9–73,0) | 27,7 (16,2–39,7) | −29,6 (−42,8 do −15,7) | nie pobija |

W obu nowych metodach ważność cech wskazuje m.in. NRBC, INR i WPT, które niosą ślady okresu badań; wyniki
na całej puli są więc dużo wyższe od wyników w oknie i same w sobie nie świadczą o rozpoznawaniu choroby.
Szczegóły wariantów i ważności: [`LightGBM`](lgbm/README.md) i [`TabNet`](tabnet/README.md).

**Strojenie** (propozycja decyzji 10 w [#61], do potwierdzenia):
- osobno w każdym układzie, na 3 foldach wewnętrznych jego treningu (`etap2.foldy_wewnetrzne`), więc fold oceny i fold testowy nie biorą w nim udziału;
- cel: R@5% na połączonych walidacjach wewnętrznych, średnia z 5 list ukrytych;
- Optuna (TPE), 100 prób na model i układ; kontrola tą samą metodą dostaje ten sam budżet;
- ustawienia po strojeniu przyjmujemy tylko wtedy, gdy w oknie dat nie są wyraźnie gorsze od ustawień domyślnych.

## 9. Jak dodać własny model

Wzorem jest [`regresja/`](regresja/README.md). Kolejność ma znaczenie: ustawienia zapisujemy, **zanim** zobaczymy jakikolwiek wynik.

1. **Przeczytaj** ten plik, [`ocena/README.md`](ocena/README.md) i [`docs/3-modelowanie.md`](../docs/3-modelowanie.md). Uruchom u siebie kontrole i regresję (polecenia w rozdziale 11) i prześledź jeden przebieg.
2. **Gałąź i folder.** Gałąź od `main`, np. `etap3-lgbm`, folder `3-modelowanie/<model>/` z plikami jak w regresji: `config.py`, `modele.py`, `uruchom.py`, `tests/`, `README.md`.
3. **Ustawienia w `config.py`:** data zapisu, wynik główny i warianty analizy wrażliwości (każdy zmienia jedno ustawienie), ziarna. Nową bibliotekę dopisz do `requirements.txt` z dokładną wersją, zgodną z Pythonem 3.9.
4. **Commit ustawień przed pierwszym uruchomieniem na danych.** Ten commit jest dowodem, że ustawień nie dobrano do wyniku.
5. **Model jako wpis listy.** `budowa(ziarno)` zwraca nowy obiekt z `fit(X, y)` i `predict_proba(X)`. `ziarno` to `[ziarno modeli, lista ukrytych, fold oceny]`, więc każdy przebieg jest powtarzalny:

   ```python
   from ocena.przebieg import PROFIL, Model, przebieg
   from kontrole.cechy import zestawy_cech

   modele = [
       Model("lgbm: wynik główny", PROFIL, budowa),                          # profil pacjenta (38 cech)
       Model("kontrola: wszystkie skróty (LightGBM)", "wszystkie skróty", budowa),   # same skróty
   ]
   m, predykcje, opis = przebieg(modele, zestawy=zestawy_cech, postep=print)
   ```

6. **Zapis, sprawdzian i porównanie.** `zapisz()` zapisuje miary do `results/` (w gicie) i predykcje do `data/processed/modelowanie/` (poza gitem). Kontroli tą samą metodą nie ma w `kontrole/`, więc dołączasz ją z własnego przebiegu. Liczy się wtedy także przy wyborze najsilniejszej kontroli, tak jak kontrola z regresją przy regresji:

   ```python
   from pathlib import Path
   import pandas as pd
   from ocena import config
   from ocena.przebieg import wyniki_ziaren, zapisz
   from ocena.sprawdzian import porownanie, sprawdzian, wczytaj_kontrole

   FOLDER = Path(__file__).resolve().parent                              # folder modelu, np. 3-modelowanie/lgbm
   zapisz(m, predykcje, opis, *config.katalogi(FOLDER), "lgbm")
   z, k = wyniki_ziaren(m), "kontrola: wszystkie skróty (LightGBM)"
   wlasne = (z[z["model"] == k], predykcje[predykcje["model"] == k])
   print(sprawdzian(predykcje, "lgbm: wynik główny", kontrole_przebiegu=wlasne))               # werdykt
   print(sprawdzian(predykcje, "lgbm: wynik główny", kontrola=k, kontrole_przebiegu=wlasne))   # ta sama metoda
   z_kontroli = pd.concat([wczytaj_kontrole()[0], wlasne[0]])
   print(porownanie(z, "lgbm: wynik główny", z_kontroli, metoda="LightGBM"))   # wszystkie oceny
   ```
7. **Testy** na danych syntetycznych (ustawienia, lista modeli, analizy) i test, że w `results/` nie ma identyfikatorów pacjentów.
8. **README** z ustawieniami, wynikiem, sprawdzianem i wnioskami, potem PR do `main`. Przegląda osoba z innym modelem.

## 10. Zasady, których pilnujemy

1. **Fold testowy (4) jest nietykalny** do jednego, końcowego przebiegu (`test_koncowy=True`): ani trening, ani ocena, ani podgląd.
2. **Ustawienia przed wynikiem.** Zmiana po obejrzeniu wyniku to nowy, osobno nazwany wariant, a nie poprawka.
3. **Raportujemy wszystkie warianty** i nie wybieramy najlepszego po wyniku w oknie dat. Werdykt dotyczy wyniku głównego.
4. **Wynik z 5 list ukrytych**, nigdy z jednego przebiegu; porównania w tej samej liście i na tych samych pulach.
5. **Strojenie tylko na foldach wewnętrznych treningu**, nigdy na foldzie oceny ani w oknie dat.
6. **Dane są prawdziwe:** w gicie, logach i komentarzach tylko liczby zbiorcze, bez identyfikatorów pacjentów. Predykcje (`*.parquet`) zostają poza gitem.
7. **Powtarzalność:** stałe ziarna, Python 3.9, wersje z `requirements.txt`; drugie uruchomienie daje identyczne pliki (albo różnicę opisujemy w README).

## 11. Pliki i polecenia

| Folder | Co robi |
|---|---|
| [`ocena/`](ocena/README.md) | wspólna ocena: etykiety PU, pula, R@q, oceny bez skrótów, `przebieg()`, sprawdzian |
| [`kontrole/`](kontrole/README.md) | modele kontrolne na skrótach: poprzeczka |
| [`regresja/`](regresja/README.md) | model odniesienia z analizą wrażliwości |
| [`xgb/`](xgb/README.md) | XGBoost: ustawienia domyślne, warianty, ważność cech i strojenie Optuną (także w Colabie) |
| [`ag/`](ag/README.md) | AutoGluon na profilu pacjenta: preset `high_quality`, kontrola AutoGluon na skrótach, ważność cech |

Z katalogu głównego repo, Python 3.9 i biblioteki z `requirements.txt`. Etapy 1 i 2 raz, potem kontrole, potem modele:

```bash
python 1-preprocessing/preprocessing.py
python 2-foldy/uruchom.py                         # sprawdza zamrożony podział i liczy imputację (MICE, ok. 9 min)
python 3-modelowanie/kontrole/uruchom.py          # ok. 40 s
python 3-modelowanie/regresja/uruchom.py          # ok. 70 s (pierwszy raz dodatkowo ok. 5,5 min imputacji 34 cech)
```

Nigdy `python 2-foldy/uruchom.py --zamroz`: zamroziłoby nowy podział na foldy.

## 12. Otwarte decyzje

Z [#61] (kontynuacja [#56]):
- **6:** co z cechami niemierzonymi przed 2015–2016 (NEUT, %NEUT, NRBC, %NRBC). Regresja bez nich traci niewiele, bo okres badań widać też w innych cechach;
- **9:** czy wzorzec braków to tylko skrót, czy częściowo sygnał (np. lekarz zleca badanie, bo coś podejrzewa);
- **10:** strojenie (propozycja w rozdziale 8);
- **12:** czy liczymy uzupełniający test w proporcjach 50/50.

## Słowniczek

- **PU** (*positive–unlabeled*): uczenie, w którym znamy tylko część pozytywnych (chorzy NEURO), a reszta jest nieoznaczona (KOR).
- **Układ:** jeden podział na trening (3 foldy robocze) i ocenę (czwarty fold roboczy).
- **Lista ukrytych (ziarno 0–4):** które 30% chorych w każdym foldzie udaje nieoznaczonych.
- **Pula oceny:** KOR i ukryci chorzy z foldu oceny; to ich model układa w ranking.
- **Profil pacjenta:** jeden wiersz na pacjenta, mediana jego rekordów po imputacji.
- **Skrót:** cecha odróżniająca chorych od KOR, która nie wynika z choroby (okres, liczba badań, braki).
- **Kontrola:** model, który widzi tylko skróty. Jej wynik pokazuje, ile da się osiągnąć bez wiedzy o chorobie.
- **Poprzeczka:** najsilniejsza kontrola w oknie dat (57,3%).
- **Sprawdzian:** porównanie modelu z poprzeczką w oknie dat, z przedziałem bootstrap i werdyktem.

[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
[#61]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/61
[#63]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/63
