
# Etap 3: AutoGluon na profilu pacjenta

AutoGluon (`TabularPredictor`) to narzędzie AutoML, które automatycznie uczy i łączy wiele modeli
tabelarycznych (boosting, lasy losowe, sieci neuronowe). Model i kontrolę oceniamy tą samą wspólną
funkcją etapu 3 ([`RAPORT.md`](../RAPORT.md)).

```bash
python 3-modelowanie/ag/tests/test_ag.py
python 3-modelowanie/ag/uruchom.py --presets high_quality --time-limit 900 --eval-metric roc_auc

```

Wymaga `autogluon.tabular==1.6.4` (oraz podpakietów `autogluon.common`, `autogluon.core`,
`autogluon.features` w środowisku `venv_ag` na Pythonie 3.10). Kontrole muszą być wcześniej policzone
(`python 3-modelowanie/kontrole/uruchom.py`). Wynik główny i kontrola tą samą metodą („wszystkie skróty”
z AutoGluon) mają po 20 dopasowań: 4 układy robocze × 5 list ukrytych. Fold testowy (fold 4) nie jest
używany.

## Ustawienia i walidacja

Docelowe ustawienia zapisane w [`config.py`](config.py): preset `high_quality`, limit czasu
`time_limit=900` s (15 min) na pojedynczy trening, metryka optymalizacji `eval_metric="roc_auc"`,
`num_bag_folds=5`, ziarno bazowe `42`. Dla szybkiej weryfikacji potoku dostępna jest flaga `--szybki`
(`medium_quality`, `time_limit=30` s, wykluczenie `NN_TORCH`, `FASTAI`, `CAT`).

AutoGluon dostaje wyłącznie trening układu (nigdy foldu oceny ani foldu 4) i wykonuje własną
walidację krzyżową wewnątrz treningu (`num_bag_folds=5`). Klasa `AutoGluonPUAdapter` w
[`model.py`](model.py) opakowuje `TabularPredictor` w interfejs `fit(X, y)` / `predict_proba(X)`
zgodny ze scikit-learn i usuwa katalog tymczasowy (`ag_pu_*`) po zakończeniu każdego dopasowania
(`cleanup()` / `__del__`).

| Model | Zmiana względem wyniku głównego |
| --- | --- |
| **wynik główny** | mediana 38 cech profilu po imputacji (`high_quality`, `time_limit=900`) |
| kontrola: wszystkie skróty (AutoGluon) | zestaw „wszystkie skróty”, te same parametry |

## Środowisko i czas obliczeń

Ponieważ wynik AutoGluona z limitem czasu zależy od szybkości maszyny, poniżej podano specyfikację
użytego klastra:

* **Serwer:** `deep.eti.pg.gda.pl` (`172.20.97.104`, PG KASK, Ubuntu 20.04.6 LTS)
* **GPU:** 1× NVIDIA A40 (46 GB VRAM, `CUDA_VISIBLE_DEVICES=1`)
* **Środowisko:** Python 3.10 (`venv_ag`), `autogluon.tabular==1.6.4`, `TMPDIR=~/raid/tmp_ag`
* **Czas wykonania:** ok. 10 h (pełny przebieg nocny: 4 układy × 5 list × 2 modele, `time_limit=900` s na trening)

## Wyniki

`results/` zawiera zbiorcze miary (`podsumowanie.csv`, `wyniki_ziaren.csv`, `miary_przebiegow.csv`,
`opis.json`), `sprawdzian.csv`, `porownanie.csv` oraz `waznosc_cech.csv`; predykcje pacjentów puli są
poza gitem, w `data/processed/modelowanie/ag/`.

Pełny przebieg `high_quality` (1000 losowań bootstrap, poziom ufności 95%). R@5% całości to średnia
z 5 list (zakres); w oknie dat podajemy 95% przedział bootstrap:

| Model | cała pula | okno dat (95% CI) | grupy braków | grupy liczby rekordów | AUC |
| --- | --- | --- | --- | --- | --- |
| **wynik główny** | **71,1 (69,9–73,0)** | **27,7 (16,2–39,7)** | 63,6 | 72,4 | 0,922 |
| kontrola: wszystkie skróty (AutoGluon) | 96,8 (95,9–97,7) | 53,5 (42,3–67,4) | 91,1 | 95,9 | 0,989 |

*(Dla porównania: przebieg testowy `--szybki` osiągnął w oknie dat 23,0% (13,3–33,0%), więc przejście
na `high_quality` poprawiło wynik o +4,6 p.p.)*

**Werdykt wyniku głównego: nie pobija.**

* **vs najsilniejsza kontrola w oknie dat (HGB, wszystkie skróty, 57,3%):** różnica **−29,6 p.p.**
(95% przedział −42,8 do −15,7 p.p.) — **nie pobija**.
* **vs ta sama metoda (AutoGluon na wszystkich skrótach, 53,5%):** różnica **−25,8 p.p.**
(95% przedział −41,1 do −11,9 p.p.) — **nie pobija**.

Ważność cech (`waznosc_cech.csv`) wyznaczono metodą permutacyjną (`feature_importance`) na układzie
`roboczy_0` (`medium_quality`, `time_limit=120` s). Ranking opisuje, na których cechach opiera się
AutoGluon (należy zwrócić uwagę na cechy niosące okres badań, takie jak `NRBC`, `NEUT`, `INR` czy
`BAZO`).

## Stan

Pełny przebieg `high_quality`, sprawdzian bootstrap, porównanie z kontrolami oraz ważność cech zostały
zapisane w `3-modelowanie/ag/results/`.
