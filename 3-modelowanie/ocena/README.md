# Etap 3: wspólna ocena modeli

Wszystko, co trzeba ustalić przed pierwszym modelem, żeby jego wynik dało się uczciwie przeczytać ([#29], [#33]). Liczy się wyłącznie z danych etapu 2, bez żadnego modelu. Każdy model (kontrolny czy właściwy) daje tylko ranking pacjentów puli, a ocena robi z niego liczby.

| Plik | Co robi |
|---|---|
| `dane.py` | etykiety PU w treningu i pula oceny; tabela pacjentów foldów roboczych (`w_oknie`, `n_rek`, grupa braków) |
| `miary.py` | RecallHidden@q, AUC, oceny bez skrótów, łączenie foldów w wynik ziarna |
| `przebieg.py` | `Model(nazwa, cechy, budowa)`, `przebieg()` listy modeli po układach × listach ukrytych (także z wariantami profilu, `profile=`), `podsumuj()`, `przewaga()`, `zapisz()` |
| `sprawdzian.py` | sprawdzian z decyzji 7 i 8: najsilniejsza kontrola, przedział bootstrap w oknie dat, werdykt; `porownanie()` dla wszystkich ocen; kontrolę tą samą metodą policzoną w przebiegu modelu dołącza `sprawdzian(..., kontrole_przebiegu=(wyniki ziaren, predykcje))` |
| `config.py` | zasady oceny (q, progi grup, bootstrap) i katalogi wyjścia |

## Kroki

**1. Etykiety PU i pula oceny** (`dane.py`, [#29]). W każdym układzie (3 foldy robocze uczą, czwarty jest oceną) i dla każdej z 5 list ukrytych:
- etykieta treningu: 1 = widoczny chory, 0 = KOR i ukryci chorzy z foldów treningu. KOR jako 0 to etykieta robocza, a nie „zdrowy”;
- pula oceny: KOR i ukryci chorzy z foldu oceny. W każdym układzie to ok. 7 894 pacjentów, w tym 98 ukrytych; w treningu jest 24 366 pacjentów, w tym 684–686 widocznych chorych.

**2. Miara** (`miary.py`, [#33]). RecallHidden@5%: jaka część ukrytych chorych trafia do górnych 5% rankingu puli. Losowy ranking daje średnio 5%. Obok R@1%, R@10% i AUC. Remis na granicy liczymy jako wartość oczekiwaną. Wynik ziarna łączy 4 układy robocze (suma odnalezionych ukrytych przez sumę ukrytych), a podajemy średnią oraz najmniejszą i największą wartość z 5 ziaren.

**3. Oceny w podzbiorach** (`miary.py`, [#29], [#45], [#50]). Każdy podzbiór ogranicza wpływ wybranego skrótu.
- we wspólnym oknie dat (co najmniej połowa rekordów pacjenta w 29.12.2019–26.12.2021). Obejmuje tylko 6,5% ukrytych, ok. 25 na ziarno;
- średnio w grupach z tym samym wzorcem braków (8 bloków badań, z etapu 2). Obejmuje 74,5% ukrytych;
- średnio w grupach z tą samą liczbą rekordów. Obejmuje 76,4% ukrytych (pacjenci z 4–7 rekordami to sami chorzy, więc nie ma ich z kim porównać).

**4. Przebieg** (`przebieg.py`). Uczy każdy model z listy w każdym układzie i ziarnie, ocenia go krokami 1–3 i pilnuje, że pula zawiera wszystkich ukrytych foldu oceny, fold testowy nie jest używany, a wynik nie ma braków. `przewaga(model, kontrola)` liczy różnicę w tym samym ziarnie, na tych samych pulach.

**5. Sprawdzian** (`sprawdzian.py`, decyzje 7 i 8 w [#56]). Model musi pobić **najsilniejszą kontrolę we wspólnym oknie dat**, bo tylko tam słabnie skrót okresu badań.
- Najsilniejsza kontrola to ta z najwyższą średnią z ziaren w danej ocenie; dziś w oknie dat to „wszystkie skróty” z HGB (57,3%). Kontrole są czytane z zapisanych wyników, a sprawdzian zatrzymuje się, jeśli policzono je na innym wyniku etapu 2.
- Przedział: 1000 losowań ze zwracaniem pacjentów z oknem dat, w każdym foldzie osobno KOR i chorych (82 chorych i 31 183 KOR w foldach roboczych). Model i kontrola dostają to samo losowanie, więc różnica jest sparowana. Wynik losowania to średnia z 5 ziaren ukrywania, tak jak wynik główny.
- Werdykt: **pobija**, gdy cały 95% przedział różnicy model − kontrola jest powyżej zera; **nie pobija**, gdy cały jest poniżej; inaczej **nierozstrzygnięte**.
- `porownanie()` podaje obok całą pulę i grupy bez skrótów: wynik modelu, najsilniejszą kontrolę w tej ocenie, przewagę w tym samym ziarnie i kontrolę tą samą metodą co model.

Przedział jest szeroki (dla najsilniejszej kontroli 44,7–69,8%), bo w oknie jest ok. 25 ukrytych na ziarno. U 33 z 82 chorych w tym oknie część historii wykracza poza wspólne daty. Wynik przy wymogu, aby mieściła się w nich cała historia, podaje [analiza wartości badań](../wartosc_badan/README.md).

Jak dodać model: [`docs/3-modelowanie.md`](../../docs/3-modelowanie.md#jak-dodać-model).

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#33]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/33
[#45]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/45
[#50]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/50
[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
