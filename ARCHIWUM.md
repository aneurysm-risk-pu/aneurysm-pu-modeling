# Archiwum kodu z 23.12.2026

Ta gałąź to stan projektu sprzed uproszczenia etapu 3. Bieżący kod jest na `main`. Od tego czasu doszły tu tylko dwie rzeczy (27.12.2026): AutoGluon Liwii i jego powtórka na laptopie. 28.12.2026 doszły jeszcze dwa warianty AutoGluona Liwii (`3-modelowanie/ag/results_wrazliwosc/`).

Są tu rzeczy, których na `main` już nie ma, a z których pochodzi część liczb w raporcie:

| Co | Gdzie | Liczby w raporcie |
|---|---|---|
| Kontrole na skrótach (liczba badań, okres badań, wzorzec braków, wszystkie skróty) | `3-modelowanie/kontrole/` | okres badań: 96,2% i 43,8% w oknie dat; wszystkie skróty: 97,0% i 57,3% |
| Warianty modeli (wagi klas, pierwsze badanie, bez NEUT i NRBC, bez imputacji) | `regresja/`, `xgb/`, `lgbm/`, `tabnet/` w `3-modelowanie/` | punkt 7.4 |
| Pierwsza próba z Optuną dla XGBoost (100 prób) | `3-modelowanie/xgb/`, `results/po_strojeniu/` | 20,3% w oknie dat |
| Dwie dodatkowe analizy: ile wnoszą wartości badań | `3-modelowanie/wartosc_badan/`, `3-modelowanie/sprawdzian2/` | nie ma ich w raporcie |
| AutoGluon Liwii: przebieg na serwerze, ok. 10 godzin, razem z kontrolą na skrótach | `3-modelowanie/ag/` | 71,1% i 27,7% dla lat 2020–2021 |
| Powtórka AutoGluona na laptopie, 4 godziny i 20 minut | `3-modelowanie/autogluon_laptop/` | 72,2% i 27,4% dla lat 2020–2021 |
| Opis skrótów w danych i przewodnik po etapie 3 | `docs/skroty.md`, `3-modelowanie/RAPORT.md` | – |

Kod LightGBM i TabNet pochodzi z gałęzi Adriana, a AutoGluon z gałęzi Liwii (`etap3_autogluon`). Commity zachowały autorstwo.
