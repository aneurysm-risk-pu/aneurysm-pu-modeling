# Pipeline modelowania PU

Czysta wersja całej ścieżki: od surowych danych, przez preprocessing i podział na foldy z imputacją, do modelowania. Trafiają tu tylko **ostateczne** wersje kodu. Prace robocze, analizy i kontrole zostają w repo zespołu [`aneurysm-data`](https://github.com/aneurysm-risk-pu/aneurysm-data). Każdy etap przenosi tu jego autor w osobnym zadaniu.

## Etapy

| Etap | Folder | Wejście | Wyjście |
|---|---|---|---|
| 0. Surowe dane | `data/raw/` | — | `kor_merged_aggregated_1W_mean.csv`, `neuro_merged_aggregated_1W_mean.csv` |
| 1. Preprocessing | `1-preprocessing/` | `data/raw/` | `data/interim/` |
| 2. Foldy i imputacja | `2-foldy/` | `data/interim/` | `2-foldy/results/`, `data/processed/` |
| 3. Modelowanie | `3-modelowanie/` | `data/processed/dane_do_modeli.parquet` z etapu 2 | notatniki z wynikami i `3-modelowanie/results/` |

Każdy etap ma w swoim folderze `README.md` z wejściem, wyjściem i podjętymi decyzjami (z linkami do zadań w `aneurysm-data`). Raporty dwóch pierwszych etapów (co zrobiliśmy, liczby, decyzje i ograniczenia): [`1-preprocessing/RAPORT.md`](1-preprocessing/RAPORT.md) i [`2-foldy/RAPORT.md`](2-foldy/RAPORT.md). Etap 3 jest opisany w samych notatnikach; warto zacząć od [`3-modelowanie/1_kontrola.ipynb`](3-modelowanie/1_kontrola.ipynb).

Kod i wyniki sprzed uproszczenia z 23.12.2026 (kontrole na skrótach, warianty modeli, wcześniejsze strojenie) są na gałęzi [`archiwum`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/tree/archiwum).

## Zasady przenoszenia etapu

1. **Tylko kod, który tworzy wynik etapu.** Analizy robocze i warianty zostają w `aneurysm-data` albo na gałęzi `archiwum`. Etap 3 jest w notatnikach, żeby dało się go czytać krok po kroku i uruchamiać w Colabie. Jeśli analiza jest potrzebna w modelowaniu, przenosimy jej **wynik** jako zamrożony plik (np. słownik nazw badań, lista cech) z linkiem do analizy.
2. **Etap czyta tylko wyniki wcześniejszych etapów z tego repo.** Ścieżki są w jednym miejscu, na górze skryptu albo w `config.py` etapu.
3. **Jedno polecenie na etap**, uruchamiane z katalogu głównego, np. `python 2-foldy/uruchom.py`. W etapie 3 zastępuje je jeden notatnik na metodę. Ziarna są stałe: drugie uruchomienie daje identyczne pliki.
4. **Zgodność z `aneurysm-data`.** Te same liczby rekordów i pacjentów, najlepiej identyczny plik. Każdą różnicę opisujemy w `README.md` etapu.
5. **Opis etapu** w `README.md` w folderze etapu (np. `1-preprocessing/README.md`): wejście, wyjście (kolumny), kolejne kroki z liczbą usuniętych rekordów i pacjentów oraz decyzje z datą i linkiem do zadania.
6. **Testy**, które kod ma w `aneurysm-data`, przenosimy razem z nim i muszą przechodzić.
7. **Środowisko:** Python 3.9 i biblioteki z `requirements.txt` (te same wersje, na których zamrożono podział). Nową bibliotekę dopisujemy tam z dokładną wersją. Wyjątkiem jest AutoGluon: potrzebuje nowszego Pythona, więc ma osobne środowisko z `requirements-autogluon.txt`.
8. **PR do `main`.** Przegląda osoba z następnego etapu, bo to ona będzie czytać ten wynik.

## Pliki między etapami

| Plik | Tworzy | Zawartość | W gicie |
|---|---|---|---|
| `data/interim/rekordy.csv` | etap 1 | jeden wiersz = jeden rekord tygodniowy: `patient_id`, `custom_id`, `examination_date`, `label` (1 = NEURO, 0 = KOR), `patient_age`, `patient_sex`, 36 badań; brak wartości = puste pole. Ten sam układ co `aneurysm_sgkf_input.csv` w `aneurysm-data` | nie |
| `data/interim/nazwy_badan.csv` | etap 1 | te same rekordy co `rekordy.csv`: `patient_id`, `custom_id`, `examination_date`, `label` i kolumny 0/1 dla nazw zleconych badań | nie |
| `1-preprocessing/results/` | etap 1 | słownik synonimów nazw badań, podsumowanie kroków (liczby rekordów i pacjentów) | tak |
| `2-foldy/results/` | etap 2 | zamrożony przydział pacjent → fold z meta (odcisk `rekordy.csv`, ustawienia, wersje), porównanie foldów, listy ukrytych chorych z meta, opis imputacji z odciskami układów, jakość imputacji | tak |
| `data/processed/foldy_imputowane/<zestaw>/` | etap 2 | foldy po imputacji, osobno dla każdego zestawu cech (domyślnie `38/`): `roboczy_{0..3}_{trening,ocena}.parquet` (układ końcowy tylko po jawnym włączeniu) z kolumnami `patient_id`, `custom_id`, `examination_date`, `label` i cechami zestawu, oraz `opis_*.json` | nie |
| `data/processed/dane_do_modeli.parquet` | etap 2 | jedna tabela dla etapu 3: profil pacjenta (38 cech), fold, etykieta i listy ukrytych; bez `patient_id` i bez foldu testowego. Ten plik wgrywamy do Colaba | nie |
| `3-modelowanie/results/` | etap 3 | tabela wyników każdego modelu: R@1/5/10%, AUC, R@5% osobno dla chorych z innych lat i z lat 2020–2021 (z przedziałem) i różnica od kontroli | tak |
