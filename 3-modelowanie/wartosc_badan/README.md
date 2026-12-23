# Ile do rankingu wnoszą wartości badań?

Analiza eksploracyjna z 13.12.2026 na czterech foldach roboczych. Pytanie dotyczy tego, czy stężenia i wyniki pomiarów poprawiają ranking pacjentów po uwzględnieniu informacji o sposobie zebrania danych. Etykieta dodatnia oznacza pacjenta NEURO z rozpoznaniem tętniaka, a status choroby w KOR pozostaje nieznany. RecallHidden@5% to odsetek ukrytych pacjentów NEURO w pierwszych 5% rankingu.

**Status: analiza eksploracyjna.** Ustawień tej analizy nie zapisano w commicie przed uruchomieniem. Wariant jednego tygodnia dodaliśmy po obejrzeniu wyników na pełnej historii. Plik `roznice.csv` ma 32 przedziały bez korekty na wielokrotne porównania. Wyniki są przesłanką do osobnego, z góry zapisanego sprawdzianu, a nie werdyktem. Sprawdzian z decyzji 7 i 8 ([`docs/3-modelowanie.md`](../../docs/3-modelowanie.md)) obowiązuje bez zmian.

## Wyniki

| RecallHidden@5% | Co najmniej połowa rekordów w okresie | Wszystkie rekordy w okresie |
|---|---:|---:|
| Kontrola HGB, same daty pierwszego i ostatniego badania | 43,8% | 1,1% |
| Kontrola HGB, wszystkie skróty z całej historii | 57,3% | 25,0% |
| Regresja logistyczna, dotychczasowy profil | 14,6% | 8,8% |
| XGBoost, dotychczasowy profil | 27,0% | 20,0% |
| Regresja odcinkowa, profil z jednego tygodnia | 24,3% | 27,9% |
| XGBoost, profil z jednego tygodnia | 32,6% | 32,6% |
| Regresja odcinkowa, skróty z jednego tygodnia | 30,1% | 30,3% |
| Regresja odcinkowa, te same skróty i wartości badań | 38,1% | 35,4% |
| XGBoost, skróty z jednego tygodnia | 21,2% | 18,0% |
| XGBoost, te same skróty i wartości badań | 34,5% | 32,6% |

**Kontrole.** W całej puli wystarczą daty pierwszego i ostatniego badania, aby HGB znalazł 96,2% ukrytych. W historycznym oknie duże znaczenie ma możliwość rozpoznania osób mających także rekord poza okresem KOR. Po zaostrzeniu okna największy wynik spośród 11 pierwotnych kontroli ma regresja na wzorcu braków (27,8%). Sam skład panelu badań nadal odróżnia grupy. [Wyniki wszystkich modeli i przedziały 95%](results/okna.csv)

**Regresja.** Na pełnej historii zmiana postaci regresji i imputacji podnosi wynik całej puli z 38,3% do 62,4%, ale w historycznym oknie jedynie z 14,6% do 14,8%. Po ograniczeniu wejścia i treningu do pierwszego tygodnia we wspólnym okresie model na profilu uzyskuje tam 24,3% (różnica +9,7 p.p., przedział −0,7 do +21,6). W ścisłym oknie wzrost z 8,8% do 27,9% daje +19,1 p.p. (+4,2 do +36,3). Po dodaniu pomiarów do kontroli z jednego tygodnia regresja zyskuje +8,0 p.p. (−1,2 do +19,0) w dotychczasowym oknie i +5,1 p.p. (−7,1 do +21,0) w ścisłym. Przewaga samych wartości w regresji pozostaje niepewna. [Różnice sparowane](results/roznice.csv)

**XGBoost.** Na pełnej historii dodanie wartości do skrótów zmienia wynik w dotychczasowym oknie z 52,3% do 55,0% (+2,7 p.p., −4,8 do +10,0). Przy jednym tygodniu analogiczna różnica wynosi +13,3 p.p. (+0,6 do +23,6), a w ścisłym oknie +14,6 p.p. (+0,9 do +28,1). To przesłanka, że w tym wariancie wartości pomagają rozpoznawać ukrytych pacjentów NEURO ponad informację o zleceniu badań. Dolna granica +0,6 p.p. to mniej niż jeden chory (jeden ukryty to ok. 4 p.p. na listę). Kontrola XGBoost z jednego tygodnia (21,2%) jest przy tym słabsza od regresji odcinkowej na tych samych skrótach (30,1%), a w treningu jest tylko 51–66 widocznych chorych. Część różnicy może więc wynikać ze słabej kontroli, a nie z wartości badań. W pierwotnym sprawdzianie jednotygodniowy XGBoost z wartościami i skrótami uzyskuje 34,5% wobec 57,3% kontrolnego HGB na całej historii. [Różnice sparowane](results/roznice.csv)

**Strojenie.** W zapisanym eksperymencie Optuna wybiera ustawienia na podstawie R@5% dla całej puli. W czterech badaniach modelu korelacja rang Spearmana między tym celem a R@5% w oknie wynosi 0,20–0,37 (100 prób na układ, wyłącznie walidacje wewnętrzne). Po strojeniu wynik zewnętrznych foldów roboczych rośnie z 67,3% do 67,8% w całej puli, ale w historycznym oknie spada z 27,0% do 20,3% (−6,7 p.p., −14,3 do −0,7). Dodatkowo MICE dopasowano do całego treningu zewnętrznego przed podziałem wewnętrznym, więc rozkład cech wewnętrznej walidacji współtworzy imputację. Przy następnym strojeniu na danych imputowanych warto dopasować imputer w każdym wewnętrznym treningu. Zewnętrzny fold oceny pozostawał odłożony. [Wyniki prób Optuny](../xgb/results/strojenie_proby.csv) · [Sprawdzian po strojeniu](../xgb/results/po_strojeniu/sprawdzian.csv)

**Interpretacja i decyzja.** Obie metody wskazują ten sam kierunek: po dodaniu wartości do skrótów z jednego tygodnia regresja odcinkowa zyskuje w dotychczasowym oknie +8,0 p.p., a XGBoost +13,3 p.p. Wielkość efektu jest jednak niepewna. Parę XGBoostów wyróżniliśmy dopiero po obejrzeniu wyników, więc do potwierdzenia nie wybieramy jednej pary. Osobny sprawdzian powinien łączyć obie metody, a jego ustawienia trzeba zapisać przed uruchomieniem nowych modeli i przed foldem testowym. Priorytetem są dodatkowi chorzy z okresu KOR oraz informacja, które badania wykonano przed rozpoznaniem lub leczeniem. Profil obejmuje też demografię, a postępowanie kliniczne i procedury laboratoryjne mogą wpływać zarówno na zlecenia, jak i zmierzone wartości. Projekt mierzy rozpoznawanie kohorty NEURO. Oszacowanie ryzyka rozwoju tętniaka wymagałoby udokumentowania kolejności zdarzeń i niezależnej weryfikacji rozpoznań.

## Dlaczego dotychczasowe okno dat ma znaczenie

Etap 1 zachowuje do 3 najnowszych rekordów tygodniowych w KOR i do 7 w NEURO. Etap 2 zalicza pacjenta do wspólnego okresu 29.12.2019–26.12.2021, gdy leży w nim co najmniej połowa jego rekordów. Na foldach roboczych warunek spełnia 82 chorych. U 33 z nich data pierwszego lub ostatniego badania wciąż wskazuje okres niedostępny w KOR. Wszyscy 31 183 pacjenci KOR mają całą zachowaną historię we wspólnym okresie.

W ocenie dodatkowej wymagamy, aby **każdy rekord pacjenta** mieścił się w tym okresie. Zostaje 49 chorych, w tym 10–18 ukrytych na listę i 37 różnych osób ukrytych przynajmniej raz. Historyczne okno obejmuje 21–30 ukrytych na listę i 62 różne osoby. Przy zmianie kryterium ranking powstaje od nowa wewnątrz podzbioru każdego foldu. Zmienia się również skład grupy NEURO, więc różnica między kolumnami jest analizą wrażliwości. [Liczebności dla każdej listy](results/liczebnosci.csv)

## Doświadczenia i porównania

- **Cała zachowana historia.** Odtwarzamy istniejące kontrole oraz główne modele regresji i XGBoost na 38 cechach po MICE. W nowych wariantach bierzemy mediany zmierzonych wartości dla pacjenta. Porównujemy ten sam algorytm na skrótach i po dodaniu do nich 36 badań. Skróty obejmują wiek, płeć, pierwszą i ostatnią datę, liczbę rekordów i udział rekordów z pomiarem. Oba warianty mają dokładnie te same kolumny skrótów.
- **Regresja odcinkowa.** Braki uzupełniamy medianą treningową. Przekształcamy każdą cechę do skali rang za pomocą 100 kwantyli i pozwalamy logitowi zmieniać nachylenie przy rangach 0,1, 0,5 i 0,9. Pozwala to odmiennie ważyć niskie i wysokie wyniki. Imputer, kwantyle i regresję L2 z C=1 dopasowujemy w danym treningu. W porównaniu z pierwotną regresją na profilu zmienia się także sposób imputacji. W parach „skróty” i „skróty + wartości” sposób przetwarzania pozostaje wspólny.
- **XGBoost.** Stosujemy zamrożone ustawienia wyniku głównego, 300 drzew o głębokości do 6 i krok 0,05. Nowe warianty obsługują braki natywnie. Wartość dodana badań może nadal częściowo odzwierciedlać praktykę pomiarową. W dotychczasowym modelu trzy pierwsze cechy według zysku z podziałów to NRBC, INR i WPT. NRBC nie oznaczano w części starszych lat, a relacja INR i PT zmieniała się z okresem. To konkretne drogi pośredniego rozpoznawania czasu. [Ważność cech](../xgb/results/waznosc_cech.csv)
- **Jeden tydzień.** Po sprawdzeniu modeli na całej historii przetestowaliśmy drugi wariant. Do treningu kwalifikuje się każdy pacjent z co najmniej jednym rekordem we wspólnym okresie. Obie grupy reprezentuje pierwszy dostępny tydzień w tym okresie po preprocessingu. Profil obejmuje demografię i wyniki z tego tygodnia, a kontrola widzi demografię, datę i informację o zleceniu każdego z 36 pomiarów. Porównujemy też kontrolę z dodanymi wartościami. Pule oceny są identyczne jak w odpowiedniej kolumnie pozostałych modeli. W treningu zostaje od 51 do 66 widocznych pacjentów NEURO. Ten wariant jednocześnie zmienia informacje wejściowe i populację treningową. Zachowany pierwszy tydzień może przypadać po rozpoznaniu. [Liczebności treningów](results/trening_wizyty.csv)

W każdym doświadczeniu stosujemy te same foldy i pięć zamrożonych list ukrytych. W treningu jedynkę mają wyłącznie widoczni chorzy. Wynik ziarna łączy liczbę trafień z czterech foldów, a tabela podaje średnią z ziaren. Przedziały 95% pochodzą z 1000 sparowanych losowań pacjentów w obrębie foldu i grupy. Losowanie danego pacjenta jest wspólne dla modeli i list. Przedziały dotyczą gotowych predykcji, bez ponownego uczenia w bootstrapie i bez korekty za liczbę eksploracyjnych porównań. Model HGB na wszystkich skrótach jest zamrożonym punktem odniesienia z pierwotnego okna.

## Odtworzenie

Z katalogu głównego po etapach 1 i 2, z pakietami z `requirements.txt`:

```bash
python 3-modelowanie/wartosc_badan/test_wizyty.py
python 3-modelowanie/wartosc_badan/uruchom.py
```

Pliki zbiorcze trafiają do `results/`. Predykcje pacjentów trafiają do ignorowanego przez Git katalogu `data/processed/modelowanie/wartosc_badan/`. Domyślny eksperyment ocenia foldy 0–3.
