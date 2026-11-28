# Pipeline modelowania PU

Czysta wersja całej ścieżki: od surowych danych, przez preprocessing i podział na foldy z imputacją, do modelowania. Trafiają tu tylko **ostateczne** wersje kodu. Prace robocze, analizy i kontrole zostają w repo zespołu [`aneurysm-data`](https://github.com/aneurysm-risk-pu/aneurysm-data). Każdy etap przenosi tu jego autor w osobnym zadaniu.

## Etapy

| Etap | Folder | Wejście | Wyjście |
|---|---|---|---|
| 0. Surowe dane | `data/raw/` | — | `kor_merged_aggregated_1W_mean.csv`, `neuro_merged_aggregated_1W_mean.csv` |
| 1. Preprocessing | `1-preprocessing/` | `data/raw/` | `data/interim/` |
| 2. Foldy i imputacja | `2-foldy/` | `data/interim/` | `data/processed/` |
| 3. Modelowanie | `3-modelowanie/` | `data/processed/` | `results/` |

`docs/`: po jednym pliku na etap, z wejściem, wyjściem i podjętymi decyzjami (z linkami do zadań w `aneurysm-data`).

## Zasady

- Każdy etap czyta tylko wynik poprzedniego etapu z tego repo.
- W gicie są tylko surowe dane (`data/raw/`). `data/interim/`, `data/processed/` i `results/` są odtwarzane z kodu.
