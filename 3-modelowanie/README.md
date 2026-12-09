# Etap 3: modelowanie

Etap 3 uczy modele PU i ocenia je na zamrożonych wynikach etapów 1 i 2. Pierwsza część to **ocena**: wszystko, co trzeba ustalić przed pierwszym modelem, żeby wynik modelu dało się uczciwie przeczytać. Kod przeniesiony z `aneurysm-data` w zadaniu [#55], z prac nad [#29]–[#33] (gałęzie `pu-modeling-sprint6-lk` i `etap3-modelowanie-lk`).

Zasady oceny i sposób dodawania modeli: [`docs/3-modelowanie.md`](../docs/3-modelowanie.md).

## Uruchomienie

Z katalogu głównego, Python 3.9 i biblioteki z `requirements.txt`, po etapie 2:

```bash
python 3-modelowanie/uruchom.py
python 3-modelowanie/tests/test_ocena.py
python 3-modelowanie/tests/test_przebieg.py
```

`uruchom.py` liczy modele kontrolne we wszystkich układach roboczych i dla wszystkich list ukrytych (ok. 20 s). Drugie uruchomienie daje identyczne pliki. Wariant etapu 2 (`ETAP2_FOLDY`, `ETAP2_UDZIAL_UKRYTYCH`, zob. [`docs/2-foldy.md`](../docs/2-foldy.md)) zapisuje się poza gitem, obok wyniku etapu 2, i nie nadpisuje wyniku głównego.

## Wejście i wyjście

- **Wejście:** wyłącznie przez pakiet `etap2`: rekordy przed imputacją (cechy kontroli), przydział, układy robocze, listy ukrytych, grupy braków, flagi pacjentów (`w_oknie`, `n_rek`) i profil pacjenta (`etap2.wczytaj_profil`). Etap nie liczy własnych foldów, list ukrytych ani profilu. Fold testowy nie jest używany.
- **`results/`** (w gicie, bez identyfikatorów pacjentów):
  - `kontrole_podsumowanie.csv`: średnia z 5 ziaren dla każdej kontroli, dla R@5% także zakres; obok oceny bez skrótów i ich pokrycie,
  - `kontrole_wyniki_ziaren.csv`: wynik każdego ziarna (foldy robocze połączone),
  - `kontrole_miary_przebiegow.csv`: miary każdego układu i ziarna z liczbą ukrytych,
  - `kontrole_opis.json`: lista modeli, ustawienia, odciski wejścia z etapu 2, liczebności i wersje bibliotek.
- **`data/processed/modelowanie/kontrole_predykcje.parquet`** (poza gitem): wynik każdej kontroli dla każdego pacjenta puli.

## Kroki części „ocena”

Przygotowanie danych (profil pacjenta, foldy, listy ukrytych, grupy braków) robi etap 2. Etap 3 dokłada:

**1. Etykiety PU i pula oceny** (`etap3/dane.py`, [#29]). W każdym układzie (3 foldy robocze uczą, czwarty jest oceną) i dla każdej z 5 list ukrytych:
- etykieta treningu: 1 = widoczny chory, 0 = KOR i ukryci chorzy z foldów treningu. KOR jako 0 to etykieta robocza, a nie „zdrowy”;
- pula oceny: KOR i ukryci chorzy z foldu oceny. W każdym układzie to ok. 7 894 pacjentów, w tym 98 ukrytych; w treningu jest 24 366 pacjentów, w tym 684–686 widocznych chorych.

**2. Miara** (`etap3/ocena.py`, [#33]). RecallHidden@5%: jaka część ukrytych chorych trafia do górnych 5% rankingu puli. Losowy ranking daje średnio 5%. Obok R@1%, R@10% i AUC. Remis na granicy liczymy jako wartość oczekiwaną. Wynik ziarna łączy 4 układy robocze (suma odnalezionych ukrytych przez sumę ukrytych), a podajemy średnią oraz najmniejszą i największą wartość z 5 ziaren.

**3. Oceny bez skrótów** (`etap3/ocena.py`, [#29], [#45], [#50]). Ta sama miara w podzbiorach, w których skrót przestaje działać:
- we wspólnym oknie dat (co najmniej połowa rekordów pacjenta w 29.12.2019–26.12.2021). Obejmuje tylko 6,5% ukrytych, ok. 25 na ziarno;
- średnio w grupach z tym samym wzorcem braków (8 bloków badań, z etapu 2). Obejmuje 74,5% ukrytych;
- średnio w grupach z tą samą liczbą rekordów. Obejmuje 76,4% ukrytych (pacjenci z 4–7 rekordami to sami chorzy, więc nie ma ich z kim porównać).

**4. Modele kontrolne, czyli poprzeczka** (`etap3/kontrole.py`, [#31]). Małe modele, które widzą tylko skrót, a nie wyniki badań. Cechy liczymy z rekordów przed imputacją, bez etykiety. Regresja logistyczna dla każdego zestawu, HGB dla wzorca braków i wszystkich skrótów.

## Wynik: poprzeczka

5 foldów (4 robocze), 30% ukrytych, ziarna 0–4. RecallHidden@5%, średnia z ziaren:

| Kontrola | cała pula (zakres) | okno dat | grupy braków | grupy liczby rekordów | AUC |
|---|---:|---:|---:|---:|---:|
| losowy ranking | 4,1% (2,3–5,6) | 3,3% | 4,1% | 4,5% | 0,500 |
| wiek i płeć | 2,2% (1,5–2,8) | 1,7% | 2,1% | 2,7% | 0,578 |
| liczba badań | 26,6% (24,9–28,0) | 27,2% | 31,1% | 5,0% | 0,645 |
| okres badań | 58,7% (56,6–63,0) | 36,8% | 47,0% | 53,4% | 0,606 |
| wzorzec braków | 50,4% (48,2–53,3) | 30,6% | 39,4% | 49,5% | 0,792 |
| wszystkie skróty | 76,6% (74,5–79,1) | 41,2% | 73,5% | 77,0% | 0,874 |
| wzorzec braków (HGB) | 58,9% (56,1–64,4) | 38,5% | 48,8% | 49,8% | 0,852 |
| **wszystkie skróty (HGB)** | **97,0% (96,4–97,7)** | **57,3%** | **91,3%** | **96,1%** | **0,989** |

Co z tego wynika:
- **Same skróty prawie idealnie znajdują ukrytych chorych.** Wszystkie skróty z HGB dają 97% na całej puli, bez patrzenia na wyniki badań. Wynik modelu na całej puli sam w sobie nic więc nie mówi.
- **Najsilniejszy pojedynczy skrót to okres badań** (KOR ma badania tylko z lat 2020–2021). Oceny w grupach nie usuwają go: w grupach braków i liczby rekordów kontrola okresu ma nadal 47–53%.
- **Najsłabiej skróty działają we wspólnym oknie dat** (37–57%), ale ta ocena obejmuje tylko ok. 25 ukrytych na ziarno, więc ma duży rozrzut.
- Liczby są bardzo bliskie wyników z 40% ukrytych ([`31_modele_kontrolne.md`][kontrole31] w `aneurysm-data`), więc wnioski ze Sprintu 6 i z #56 się nie zmieniają.

## Decyzje

1. **Etap 3 ocenia każdy model w ten sam sposób:** ta sama pula, te same listy ukrytych, ta sama miara i te same oceny bez skrótów co kontrole (09.12.2026, [#55]). Model dodaje się jako jeden wpis do listy modeli przebiegu (`docs/3-modelowanie.md`).
2. **Profil pacjenta jest w etapie 2** (`etap2.wczytaj_profil`, mediana rekordów po imputacji, [#30]), bo to ostatni krok przygotowania danych (09.12.2026).
3. **Kontrola „wszystkie skróty” jest w zestawie kontroli**, z regresją i z HGB (decyzja 8 w [#56]). Która z nich jest poprzeczką, ustali zespół.
4. **Nazwy badań ([#41]) nie ma jeszcze wśród kontroli:** czeka na poprawiony słownik nazw badań.
5. **Ustawienia kontroli są stałe, bez strojenia:** regresja z karą L2 (C = 1) i standaryzacją dopasowaną na treningu, HGB z 300 iteracjami i krokiem 0,05, jak w Sprincie 6.

## Otwarte

- **Gdzie liczymy poprzeczkę** (decyzja 7 w [#56]): na całej puli nie da się jej przejść, a w oknie dat jest mało ukrytych. Propozycja: okno dat z przedziałem bootstrap po pacjentach.
- **Która kontrola jest poprzeczką** (decyzja 8): wszystkie skróty z regresją (76,6%) czy z HGB (97,0%).
- **Wzorzec braków: skrót czy częściowo sygnał** (decyzja 9).
- **Następny krok: pierwszy model** — regresja logistyczna na profilu pacjenta (38 cech), oceniana tak samo jak kontrole.

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#30]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/30
[#31]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/31
[#33]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/33
[#41]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/41
[#45]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/45
[#50]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/50
[#55]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/55
[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
[kontrole31]: https://github.com/aneurysm-risk-pu/aneurysm-data/blob/etap3-modelowanie-lk/docs/sprints/sprint6/zadania/31_modele_kontrolne.md
