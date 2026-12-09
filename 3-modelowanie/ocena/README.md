# Etap 3: wspólna ocena modeli

Wszystko, co trzeba ustalić przed pierwszym modelem, żeby jego wynik dało się uczciwie przeczytać ([#29], [#33]). Liczy się wyłącznie z danych etapu 2, bez żadnego modelu. Każdy model (kontrolny czy właściwy) daje tylko ranking pacjentów puli, a ocena robi z niego liczby.

| Plik | Co robi |
|---|---|
| `dane.py` | etykiety PU w treningu i pula oceny; tabela pacjentów foldów roboczych (`w_oknie`, `n_rek`, grupa braków) |
| `miary.py` | RecallHidden@q, AUC, oceny bez skrótów, łączenie foldów w wynik ziarna |
| `przebieg.py` | `Model(nazwa, cechy, budowa)`, `przebieg()` listy modeli po układach × listach ukrytych, `podsumuj()`, `przewaga()`, `zapisz()` |
| `config.py` | zasady oceny (q, progi grup) i katalogi wyjścia |

## Kroki

**1. Etykiety PU i pula oceny** (`dane.py`, [#29]). W każdym układzie (3 foldy robocze uczą, czwarty jest oceną) i dla każdej z 5 list ukrytych:
- etykieta treningu: 1 = widoczny chory, 0 = KOR i ukryci chorzy z foldów treningu. KOR jako 0 to etykieta robocza, a nie „zdrowy”;
- pula oceny: KOR i ukryci chorzy z foldu oceny. W każdym układzie to ok. 7 894 pacjentów, w tym 98 ukrytych; w treningu jest 24 366 pacjentów, w tym 684–686 widocznych chorych.

**2. Miara** (`miary.py`, [#33]). RecallHidden@5%: jaka część ukrytych chorych trafia do górnych 5% rankingu puli. Losowy ranking daje średnio 5%. Obok R@1%, R@10% i AUC. Remis na granicy liczymy jako wartość oczekiwaną. Wynik ziarna łączy 4 układy robocze (suma odnalezionych ukrytych przez sumę ukrytych), a podajemy średnią oraz najmniejszą i największą wartość z 5 ziaren.

**3. Oceny bez skrótów** (`miary.py`, [#29], [#45], [#50]). Ta sama miara w podzbiorach, w których skrót przestaje działać:
- we wspólnym oknie dat (co najmniej połowa rekordów pacjenta w 29.12.2019–26.12.2021). Obejmuje tylko 6,5% ukrytych, ok. 25 na ziarno;
- średnio w grupach z tym samym wzorcem braków (8 bloków badań, z etapu 2). Obejmuje 74,5% ukrytych;
- średnio w grupach z tą samą liczbą rekordów. Obejmuje 76,4% ukrytych (pacjenci z 4–7 rekordami to sami chorzy, więc nie ma ich z kim porównać).

**4. Przebieg** (`przebieg.py`). Uczy każdy model z listy w każdym układzie i ziarnie, ocenia go krokami 1–3 i pilnuje, że pula zawiera wszystkich ukrytych foldu oceny, fold testowy nie jest używany, a wynik nie ma braków. `przewaga(model, kontrola)` liczy różnicę w tym samym ziarnie, na tych samych pulach.

Jak dodać model: [`docs/3-modelowanie.md`](../../docs/3-modelowanie.md#jak-dodać-model).

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#33]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/33
[#45]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/45
[#50]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/50
