# Etap 3: modelowanie

Etap 3 uczy modele PU na zamrożonych wynikach etapów 1 i 2 i ocenia je wszystkie w ten sam sposób. **Od czego zacząć:** [`RAPORT.md`](RAPORT.md) opisuje etap krok po kroku (wejście, przebieg, miara, kontrole, sprawdzian, wyniki, plan modeli i jak dodać model). Kod przeniesiony z `aneurysm-data` w zadaniu [#55], z prac nad [#29]–[#33] (gałęzie `pu-modeling-sprint6-lk` i `etap3-modelowanie-lk`).

| Folder | Co robi | Liczy się z | Kiedy liczymy od nowa |
|---|---|---|---|
| [`ocena/`](ocena/README.md) | wspólna ocena: etykiety PU, pula oceny, miara RecallHidden@5%, oceny bez skrótów, przebieg dowolnej listy modeli, sprawdzian (najsilniejsza kontrola w oknie dat z przedziałem bootstrap) | danych z etapu 2 (bez modelu) | nie liczy niczego sama; zasady zmieniamy tylko świadomie, nowym przebiegiem wszystkich modeli |
| [`kontrole/`](kontrole/README.md) | poprzeczka: małe modele, które widzą tylko skróty (okres, liczba i rodzaj badań, demografia), a nie wyniki badań | danych z etapu 2, regresja i HGB | raz dla danego etapu 2; od nowa tylko po zmianie danych, foldów, udziału ukrytych albo zasad oceny |
| [`regresja/`](regresja/README.md) | pierwszy model: regresja logistyczna na profilu pacjenta (38 cech), model odniesienia z analizą wrażliwości; sprawdzian: nie pobija | profilu z etapu 2 (wariant bez NEUT, %NEUT, NRBC i %NRBC z osobnej imputacji 34 cech) | po zmianie etapu 2 albo zasad oceny; nowe ustawienia to nowy, osobno zapisany wariant |
| [`xgb/`](xgb/README.md) | XGBoost na profilu pacjenta: ustawienia domyślne z 4 wariantami i kontrolą XGBoost na skrótach, ważność cech (zysk, SHAP), strojenie Optuną na foldach wewnętrznych (notatnik Colab) | profilu z etapu 2 (także bez imputacji i bez NEUT, %NEUT, NRBC i %NRBC) | jak regresja; strojenie wznawia się z dziennika |
| [`lgbm/`](lgbm/README.md) | LightGBM na profilu pacjenta; wynik główny 68,6% całości / 24,2% w oknie, nie pobija; warianty i ważność cech | profilu z etapu 2 (także bez imputacji i bez NEUT, %NEUT, NRBC i %NRBC) | jak regresja |
| [`tabnet/`](tabnet/README.md) | TabNet na profilu pacjenta; wynik główny 56,7% całości / 15,5% w oknie, nie pobija; wewnętrzna walidacja i ważność cech | profilu z etapu 2, standaryzowanego tylko na treningu | jak regresja |
| [`ag/`](ag/README.md) | AutoGluon na profilu pacjenta (`high_quality`, limit 900 s); wynik główny 27,7% w oknie dat, nie pobija; analiza wrażliwości (34 cechy: 28,5%, pierwszy rekord: 23,3%) i ważność cech | profilu z etapu 2 (także bez NEUT, %NEUT, NRBC i %NRBC) | jak regresja |
| [Wartość badań](wartosc_badan/README.md) | porównanie skrótów z tymi samymi skrótami po dodaniu 36 badań, profil z jednego tygodnia i wrażliwość na definicję okna dat | rekordów i profilu 38 cech z etapu 2 | osobna analiza eksploracyjna |
| [`sprawdzian2/`](sprawdzian2/README.md) | sprawdzian 2 zapisany przed uruchomieniem: pary skróty / skróty i wartości z pierwszego tygodnia (regresja odcinkowa, XGBoost), pula wszystkich chorych foldu oceny; wynik główny +7,2 p.p. (+1,8 do +12,7) | rekordów z etapu 2 | po zmianie etapu 2 albo zasad oceny; nowe modele dopisują własną parę |

Każdy model daje tylko ranking pacjentów puli. Pula, ukryci, miara i podzbiory bez skrótów są wspólne, więc wynik modelu porównujemy z zapisanymi wynikami kontroli w tym samym ziarnie, bez liczenia kontroli od nowa.

Zasady oceny i sposób dodawania modelu: [`docs/3-modelowanie.md`](../docs/3-modelowanie.md).

## Uruchomienie

Z katalogu głównego, Python 3.9 i biblioteki z `requirements.txt`, po etapie 2:

```bash
python 3-modelowanie/kontrole/uruchom.py
python 3-modelowanie/regresja/uruchom.py
python 3-modelowanie/xgb/uruchom.py              # XGBoost: xgboost i optuna z requirements.txt
python 3-modelowanie/xgb/stroj.py                # strojenie, ok. 35 min na 10 rdzeniach
python 3-modelowanie/lgbm/tests/test_lgbm.py
python 3-modelowanie/lgbm/uruchom.py             # ok. 7,5 min, pierwszy raz liczy też imputację 34 cech
python 3-modelowanie/tabnet/tests/test_tabnet.py
python 3-modelowanie/tabnet/uruchom.py           # ok. 51 min
python 3-modelowanie/ocena/tests/test_miary.py
python 3-modelowanie/ocena/tests/test_przebieg.py
python 3-modelowanie/ocena/tests/test_sprawdzian.py
python 3-modelowanie/kontrole/tests/test_kontrole.py
python 3-modelowanie/regresja/tests/test_regresja.py
python 3-modelowanie/xgb/tests/test_xgb.py
python 3-modelowanie/ag/uruchom.py --presets high_quality --time-limit 900 --eval-metric roc_auc    # autogluon -> najlepiej z gpu (deklarujemy ilość czasu)
```

Model liczymy po kontrolach, bo jego sprawdzian czyta ich zapisane wyniki. Regresja liczy się ok. 70 s (za pierwszym razem dodatkowo ok. 5,5 min imputacji zestawu 34 cech).

Kontrole razem z przedziałami bootstrap liczą się ok. 40 s, a drugie uruchomienie daje identyczne pliki. Wariant etapu 2 (`ETAP2_FOLDY`, `ETAP2_UDZIAL_UKRYTYCH`, zob. [`docs/2-foldy.md`](../docs/2-foldy.md)) zapisuje się poza gitem, obok wyniku etapu 2, i nie nadpisuje wyniku głównego.

## Wejście i wyjście

- **Wejście:** wyłącznie przez pakiet `etap2`: rekordy przed imputacją (cechy skrótów), przydział, układy robocze, listy ukrytych, grupy braków, flagi pacjentów (`w_oknie`, `n_rek`) i profil pacjenta (`etap2.wczytaj_profil`). Etap nie liczy własnych foldów, list ukrytych ani profilu. Fold testowy nie jest używany.
- **`<folder>/results/`** (w gicie, bez identyfikatorów pacjentów): `podsumowanie.csv` (średnia z 5 ziaren i zakres R@5%), `wyniki_ziaren.csv`, `miary_przebiegow.csv` (każdy układ i ziarno z liczbą ukrytych) i `opis.json` (modele, ustawienia, odciski wejścia z etapu 2, liczebności, wersje bibliotek).
- **`data/processed/modelowanie/<folder>/`** (poza gitem): predykcje dla pacjentów puli (`*_predykcje.parquet`).

## Decyzje

1. **Etap 3 ocenia każdy model w ten sam sposób:** ta sama pula, te same listy ukrytych, ta sama miara i te same oceny bez skrótów co kontrole (09.12.2026, [#55]). Model dodaje się jako jeden wpis do listy modeli przebiegu.
2. **Profil pacjenta jest w etapie 2** (`etap2.wczytaj_profil`, mediana rekordów po imputacji, [#30]), bo to ostatni krok przygotowania danych (09.12.2026).
3. **Ocena i kontrole w osobnych folderach** (09.12.2026). Ocena nie zna żadnego modelu; kontrole to zwykła lista modeli oceniana tak samo jak każdy inny.
4. **Każdy zestaw skrótów liczymy regresją i HGB** (09.12.2026). Regresja to porównanie „ta sama metoda” dla pierwszego modelu, a HGB pokazuje, ile naprawdę daje sam skrót. Przykład: okres badań z regresją 58,7%, z HGB 96,2%. Wcześniej HGB było tylko dla wzorca braków i wszystkich skrótów.
5. **Nazwy badań ([#41]) nie ma jeszcze wśród kontroli:** czeka na poprawiony słownik nazw badań.

6. **Sprawdzian „model musi pobić kontrole” liczymy we wspólnym oknie dat, z przedziałem bootstrap po pacjentach** (decyzja 7 w [#56], 09.12.2026). Tylko tam słabnie skrót okresu badań. Cała pula i grupy są podawane obok. Werdykt „pobija” tylko wtedy, gdy cały 95% przedział różnicy jest powyżej zera (`ocena/sprawdzian.py`).
7. **Poprzeczką jest najsilniejsza kontrola w danej ocenie**, zwykle „wszystkie skróty” z HGB (decyzja 8 w [#56], 09.12.2026). Kontrola tą samą metodą co model jest podawana obok.

## Otwarte

- **Dalsze decyzje przy modelowaniu** ([#61]): cechy niemierzone przed 2016 (6), wzorzec braków jako skrót czy sygnał (9), strojenie (10), test 50/50 (12).

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#30]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/30
[#31]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/31
[#33]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/33
[#41]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/41
[#45]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/45
[#50]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/50
[#55]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/55
[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
[#61]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/61
