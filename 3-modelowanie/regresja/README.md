# Etap 3: regresja logistyczna na profilu pacjenta (model odniesienia)

Pierwszy model, który widzi wyniki badań. Regresja logistyczna jest najprostsza i deterministyczna, a jej współczynniki po standaryzacji pokazują, na czym opiera się ranking. Każdy kolejny model porównujemy z nią i z kontrolami ([`kontrole/`](../kontrole/README.md)).

Wynik główny ma te same ustawienia co kontrola „wszystkie skróty” z regresją. Model i ta kontrola różnią się więc tylko cechami: model widzi profil pacjenta (mediana 38 cech z rekordów po imputacji), a kontrola tylko skróty (okres, liczba badań, wzorzec braków, wiek i płeć).

```bash
python 3-modelowanie/regresja/uruchom.py            # ok. 70 s; za pierwszym razem dodatkowo ok. 5,5 min imputacji 34 cech
python 3-modelowanie/regresja/tests/test_regresja.py
```

Kontrole muszą być policzone wcześniej (`python 3-modelowanie/kontrole/uruchom.py`). Drugie uruchomienie daje identyczne pliki, także po skasowaniu imputacji 34 cech i policzeniu jej od nowa. Szczyt pamięci: 3,3 GB z imputacją, 2,4 GB bez niej.

| Plik | Co robi |
|---|---|
| `config.py` | ustawienia wyniku głównego i wariantów analizy wrażliwości, zapisane 10.12.2026 przed pierwszym uruchomieniem |
| `modele.py` | lista modeli dla `przebieg()`: wynik główny i warianty; zapamiętuje dopasowane modele, żeby po przebiegu odczytać współczynniki |
| `analiza.py` | imputacja zestawu bez NEUT, %NEUT, NRBC i %NRBC, współczynniki, sprawdziany, porównania z kontrolami, kontrola numeryczna ostrzeżeń `matmul` |
| `uruchom.py` | liczy wszystko wspólną oceną (`../ocena`) i zapisuje `results/` |

W `results/` (w gicie, bez identyfikatorów pacjentów) są te same pliki co w kontrolach (`podsumowanie.csv`, `wyniki_ziaren.csv`, `miary_przebiegow.csv`, `opis.json`), a do tego:
- `sprawdzian.csv`: R@5% w oknie dat z 95% przedziałem bootstrap, każdy wariant z najsilniejszą kontrolą (werdykt) i z kontrolą tą samą metodą;
- `porownanie.csv`: każdy wariant we wszystkich ocenach z najsilniejszą kontrolą, przewagą w tym samym ziarnie i kontrolą tą samą metodą;
- `wspolczynniki.csv`: współczynniki po standaryzacji z 20 dopasowań każdego wariantu (4 układy × 5 list ukrytych): średnia, najmniejsza i największa wartość, czy znak jest stały, ranga.

Predykcje dla pacjentów puli są poza gitem, w `data/processed/modelowanie/regresja/`.

## Ustawienia

Zapisane w [`config.py`](config.py) 10.12.2026 przed pierwszym uruchomieniem na danych (commit 33e7dc0) i niezmieniane po obejrzeniu wyniku (zasada 8 w [`docs/3-modelowanie.md`](../../docs/3-modelowanie.md)).

| Wariant | Ustawienia |
|---|---|
| **wynik główny** | kara L2, C = 1, solver lbfgs, `max_iter` 1000, bez wag klas, standaryzacja dopasowana tylko na treningu, bez strojenia; jak w kontrolach z regresją |
| C = 0,01 / 0,1 / 10 | silniejsza albo słabsza kara |
| `class_weight="balanced"` | wagi klas odwrotne do liczebności (widoczni chorzy to ok. 2,8% treningu) |
| profil `pierwszy_rekord` | profil z pierwszego badania pacjenta zamiast mediany wszystkich (skrót 3: liczba badań) |
| bez NEUT, %NEUT, NRBC i %NRBC | 34 cechy, osobna imputacja przez `etap2.imputuj_zestaw` (decyzja 6 w [#61]; skrót 2: okres badań) |

Każdy wariant zmienia jedno ustawienie wyniku głównego. Raportujemy wszystkie i nie wybieramy najlepszego po wyniku w oknie dat; werdykt sprawdzianu dotyczy wyniku głównego. Regresja jest deterministyczna: rozrzut wyniku dają listy ukrytych (ziarna 0–4) i bootstrap, a nie powtarzanie uruchomień. Strojenie (Optuna, foldy wewnętrzne) to osobny krok po sprawdzianie (decyzja 10 w [#61]).

## Wynik

5 foldów (4 robocze), 30% ukrytych, ziarna 0–4. RecallHidden@5% w %, średnia z ziaren (w nawiasie zakres); pod spodem kontrole dla porównania:

| Wariant | cała pula | okno dat | grupy braków | grupy liczby rekordów | AUC |
|---|---:|---:|---:|---:|---:|
| **wynik główny** | **38,3 (37,8–39,5)** | **14,6** | **34,1** | **42,3** | **0,811** |
| C = 0,01 | 33,5 (31,1–35,7) | 11,3 | 30,2 | 34,6 | 0,783 |
| C = 0,1 | 36,2 (34,9–38,3) | 10,0 | 32,3 | 39,5 | 0,801 |
| C = 10 | 38,5 (37,8–39,0) | 15,4 | 34,4 | 43,1 | 0,812 |
| `class_weight="balanced"` | 37,8 (37,0–38,8) | 12,3 | 34,9 | 42,7 | 0,821 |
| profil `pierwszy_rekord` | 44,4 (41,6–45,7) | 13,0 | 40,0 | 46,6 | 0,821 |
| bez NEUT, %NEUT, NRBC i %NRBC | 36,8 (36,0–38,0) | 11,7 | 33,3 | 40,7 | 0,803 |
| kontrola: losowy ranking | 4,1 (2,3–5,6) | 3,3 | 4,1 | 4,5 | 0,500 |
| kontrola: wszystkie skróty, regresja | 76,6 (74,5–79,1) | 41,2 | 73,5 | 77,0 | 0,874 |
| kontrola: wszystkie skróty, HGB | 97,0 (96,4–97,7) | 57,3 | 91,3 | 96,1 | 0,989 |

Pokrycie ocen bez skrótów jest takie samo jak w kontrolach: okno dat 6,5% ukrytych (ok. 25 na ziarno), grupy braków 74,5%, grupy liczby rekordów 76,4%. Wynik główny ma R@1% 15,5% i R@10% 52,7%.

## Sprawdzian

Poprzeczka to najsilniejsza kontrola w oknie dat: „wszystkie skróty” z HGB, 57,3% (44,7–69,8%). Obok kontrola tą samą metodą: „wszystkie skróty” z regresją, 41,2% (28,5–53,6%). R@5% w oknie dat w % z 95% przedziałem bootstrap (1000 losowań pacjentów z oknem dat) i różnica model − kontrola w pkt proc. (`results/sprawdzian.csv`):

| Wariant | R@5% okno dat | różnica z najsilniejszą kontrolą | różnica z kontrolą tą samą metodą |
|---|---:|---:|---:|
| **wynik główny** | **14,6 (5,6–24,4)** | **−42,7 (−57,0 do −27,9)** | **−26,6 (−39,1 do −13,4)** |
| C = 0,01 | 11,3 (4,0–20,6) | −46,0 (−61,2 do −30,5) | −29,9 (−44,7 do −14,3) |
| C = 0,1 | 10,0 (3,2–17,2) | −47,2 (−61,6 do −33,0) | −31,1 (−45,3 do −17,5) |
| C = 10 | 15,4 (5,7–25,6) | −41,9 (−56,2 do −27,8) | −25,8 (−38,5 do −13,2) |
| `class_weight="balanced"` | 12,3 (3,5–22,5) | −45,0 (−58,7 do −31,9) | −28,9 (−39,9 do −17,4) |
| profil `pierwszy_rekord` | 13,0 (4,1–22,5) | −44,3 (−59,0 do −29,7) | −28,2 (−41,9 do −14,8) |
| bez NEUT, %NEUT, NRBC i %NRBC | 11,7 (4,5–19,4) | −45,6 (−59,8 do −31,1) | −29,5 (−41,6 do −16,0) |

**Werdykt wyniku głównego: nie pobija.** Cały przedział różnicy z najsilniejszą kontrolą jest poniżej zera. Tak samo wypada porównanie tą samą metodą i każdy wariant analizy wrażliwości. Na całej puli i w grupach bez skrótów regresja też zostaje daleko za kontrolami: w tym samym ziarnie traci do najsilniejszej kontroli od 54 do 59 pkt proc. (`results/porownanie.csv`).

Opisowo, po obejrzeniu wyniku (nie zmienia werdyktu): w oknie dat wynik główny jest lepszy od losowego rankingu o 11,3 pkt proc. (2,1–22,4); policzone tą samą funkcją: `sprawdzian(predykcje, "regresja: wynik główny", kontrola="losowy ranking")`.

## Na czym opiera się model

Współczynniki po standaryzacji, czyli zmiana logitu na jedno odchylenie standardowe cechy w treningu. Wynik główny, średnia i zakres z 20 dopasowań; znak plus znaczy, że wyższa wartość przesuwa pacjenta w górę rankingu (`results/wspolczynniki.csv`):

| # | Cecha | współczynnik | zakres | uwaga |
|---:|---|---:|---:|---|
| 1 | INR | 3,16 | 2,79 do 3,57 | INR liczy się z PT (korelacja 0,98) |
| 2 | PT | −2,84 | −3,34 do −2,44 | |
| 3 | %NEUT | −1,68 | −2,41 do −1,28 | niemierzone przed 2015 |
| 4 | BAZO | −1,46 | −2,16 do −0,80 | rośnie z latami (skrót 2) |
| 5 | %LYMPH | −1,26 | −1,84 do −0,91 | |
| 6 | RBC | −1,01 | −1,51 do −0,66 | |
| 7 | WPT | 0,76 | 0,71 do 0,81 | |
| 8 | HCT | 0,46 | 0,19 do 0,73 | |
| 9 | APTT | −0,45 | −0,75 do −0,19 | |
| 10 | K | −0,45 | −0,54 do −0,39 | |

- Znak jest stały we wszystkich 20 dopasowaniach u 21 z 38 cech, w tym u pierwszych 11.
- **Cechy niemierzone w części lat:** %NEUT jest na 3. miejscu, NEUT na 13., %IG na 14., eGFRCKD na 17. NRBC i %NRBC są daleko (30. i 37.). Ślad „zmierzone NRBC to zwykle dokładnie 0, uzupełnione nigdy” ([`docs/skroty.md`](../../docs/skroty.md), decyzja 6) to próg, a regresja łączy cechy liniowo, więc prawie go nie wykorzystuje.
- **INR i PT to dwa zapisy jednego pomiaru,** a ich wagi mają przeciwne znaki. Model korzysta więc z różnicy między nimi, czyli z tego, jak przeliczano PT na INR. Przeliczenie zależy od odczynnika i zmieniało się z latami. Opisowo, po wyniku, w rekordach przed imputacją: przy PT ok. 12 s INR wynosi ok. 1,05–1,06 u NEURO z lat 2010–2015 i 1,07–1,08 z lat 2022–2024, a ok. 0,98–1,02 w KOR i u NEURO z lat 2016–2021. To najpewniej kolejny ślad okresu badań, tak jak BAZO (mediana ok. 0,02 u NEURO z lat 2010–2015, ok. 0,035–0,04 w KOR i u NEURO od 2020).
- **Bez NEUT, %NEUT, NRBC i %NRBC** wynik spada niewiele: o 1,5 pkt proc. na całej puli i o 2,9 w oknie dat (w granicach rozrzutu). Okres badań widać też w innych cechach (INR i PT, BAZO, IG, eGFR), więc usunięcie czterech cech go nie usuwa.
- Wagi silnie skorelowanych cech (INR i PT, %NEUT i %LYMPH, RBC i HCT) czytamy razem, a nie każdą osobno (zob. niżej).

## Ostrzeżenia `matmul`

Na macOS z numpy 2.0.2 i BLAS Accelerate dopasowanie i predykcja regresji dają ostrzeżenia `RuntimeWarning: … encountered in matmul` (`divide by zero`, `overflow` i `invalid value` po równo; w tym przebiegu razem 40 830). To fałszywy alarm: Accelerate zgłasza flagi wyjątków zmiennoprzecinkowych także przy poprawnym wyniku. Zdarza się to nawet na losowych danych z rozkładu normalnego. Krok [6] `uruchom.py` sprawdza to na pierwszym układzie roboczym i pierwszej liście ukrytych:
- wszystkie współczynniki i prawdopodobieństwa są skończone;
- iloczyn cech i współczynników przez BLAS i bez BLAS (`numpy.einsum`) różni się najwyżej o 1,4e-14;
- inny solver (newton-cholesky) daje ten sam R@5% (40,8%), a górne 5% rankingu ma z lbfgs 98,7% wspólnych pacjentów.

Współczynniki obu solverów różnią się najwyżej o 0,12, a prawdopodobieństwa o 0,06. To nie błąd numeryczny, tylko tolerancja lbfgs (`tol=1e-4`) przy silnie skorelowanych cechach. Sprawdzone jednorazowo: wartość funkcji celu różni się o 6e-5 (względnie), a współczynniki najbardziej w cechach skorelowanych (%NEUT i %LYMPH, korelacja −0,95; INR i PT, 0,98). `uruchom.py` zlicza ostrzeżenia `matmul` i ich nie wypisuje. Pozostałe ostrzeżenia wypisuje normalnie (braku zbieżności nie było: najwięcej 98 iteracji przy limicie 1000).

## Wnioski

- **Wyniki badań w regresji przegrywają ze skrótami we wszystkich ocenach.** Wynik główny znajduje 38% ukrytych na całej puli i 15% w oknie dat. Kontrola „wszystkie skróty” z tą samą regresją: 77% i 41%. Sprawdzian: nie pobija, ani najsilniejszej kontroli, ani kontroli tą samą metodą, w żadnym wariancie.
- **W oknie dat model coś widzi, ale mało:** 14,6% wobec 3,3% losowo. Nie da się rozdzielić, ile z tego to choroba, a ile skróty, które działają też w oknie (liczba badań, wzorzec braków, ślad imputacji).
- **Najmocniej ważone cechy niosą okres badań:** różnica INR i PT, %NEUT, BAZO. Regresja nie wyrazi przedziału dat, a mimo to opiera się na jego śladach w wynikach badań.
- **Profil z pierwszego badania** daje najwięcej na całej puli (44,4%), ale nie w oknie dat (13,0%). Pierwsze badanie chorego jest jego najstarszym, więc zapewne niesie więcej śladu okresu badań, a nie więcej choroby.
- **Siła kary i wagi klas** przesuwają wynik w oknie w zakresie 10,0–15,4%, przy przedziałach szerokich na ±10 pkt proc. Samo strojenie regresji nie zbliży jej do poprzeczki.
- **Dla LightGBM** (porównanie z kontrolami HGB, ta sama rodzina metod): drzewa wyłapią progi, których regresja nie widzi, np. NRBC równe 0 (zmierzone) i większe od 0 (uzupełnione) albo przeliczenie PT na INR z danego okresu. Wynik na całej puli prawie na pewno wzrośnie, ale nie będzie to dowód, że model widzi chorobę. Rozstrzyga okno dat, a w nim przy obecnej szerokości przedziałów model musiałby mieć co najmniej ok. 70%, żeby pobić 57,3%. Warto zapisać przed uruchomieniem te same warianty co tutaj i ważność cech z oznaczeniem cech okresu badań (także INR, PT, WPT i BAZO).
- **Dla PU Bagging:** zmienia sposób traktowania KOR (nieoznaczonych), a nie cechy. Problemem tej regresji nie jest to, że KOR ma etykietę 0, tylko to, że cechy niosą okres badań. PU Bagging z regresją jako modelem bazowym da więc zapewne podobny wynik; ma sens z modelem drzewiastym i z tymi samymi wariantami cech, czytany w oknie dat.

[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
[#61]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/61
