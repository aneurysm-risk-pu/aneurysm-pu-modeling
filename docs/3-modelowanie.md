# Etap 3: modelowanie i ocena modeli

Etap 3 uczy modele PU na wynikach etapów 1 i 2 i ocenia je jedną wspólną funkcją oceny. Ten dokument opisuje zasady oceny (ustalone w [#29] przed pierwszym modelem) i sposób dodawania modeli. Układ folderów i decyzje są w [`3-modelowanie/README.md`](../3-modelowanie/README.md), wyniki kontroli w [`3-modelowanie/kontrole/README.md`](../3-modelowanie/kontrole/README.md).

## Po co osobna ocena

Ocena PU jest trudna z dwóch powodów:

- **Nie mamy potwierdzonych zdrowych.** KOR to pacjenci nieoznaczeni, a nie zdrowi. Dlatego część chorych ukrywamy (etap 2) i sprawdzamy, jak wysoko model umieści ich w rankingu.
- **Dane mają skróty.** Chorych od KOR odróżnia okres badań, liczba badań i to, jakie badania zlecono, a nie tylko ich wyniki. Model, który nauczy się samego skrótu, wygląda świetnie, a o chorobie nie wie nic.

Dlatego każdy model jest oceniany obok modeli kontrolnych i także w podzbiorach, w których skrót nie działa.

## Zasady oceny

| # | Zasada | Gdzie |
|---|---|---|
| 1 | **Fold testowy (ostatni) jest odłożony do końca.** Pracujemy na układach roboczych: każdy fold roboczy po kolei jest oceną, pozostałe robocze treningiem. | `etap2.uklady()` |
| 2 | **Ukrywamy 30% chorych** w każdym foldzie, 5 list (ziarna 0–4). Ukryci w treningu mają etykietę 0, tak jak KOR. | `etap2.wczytaj_ukrytych()`, `ocena/dane.py` |
| 3 | **Jednostką jest pacjent.** Profil = mediana cech z rekordów po imputacji ([#30]). | `etap2.wczytaj_profil()` |
| 4 | **Miara główna: RecallHidden@5%**, dodatkowo @1%, @10% i AUC. Remis na granicy jako wartość oczekiwana. Progu q nie dobieramy do wyniku. | `ocena/miary.py` |
| 5 | **Każdy wynik obok modeli kontrolnych**: losowy ranking, wiek i płeć, liczba badań, okres badań, wzorzec braków i wszystkie skróty razem, każdy zestaw regresją i HGB ([#31]). Kontrole liczymy raz dla danego etapu 2; przewagę nad kontrolą liczymy w tym samym ziarnie, na tych samych pulach. | `kontrole/`, `ocena.przebieg.przewaga()` |
| 6 | **Oceny bez skrótów, zawsze z pokryciem:** we wspólnym oknie dat, w grupach podobnych braków i w grupach liczby rekordów, zawsze z pokryciem. | `ocena.miary.miary()` |
| 7 | **Wynik z 5 ziaren, nigdy z jednego przebiegu.** W ziarnie łączymy układy robocze (suma odnalezionych ukrytych przez sumę ukrytych); podajemy średnią oraz najmniejszą i największą wartość. | `ocena.miary.polacz()`, `ocena.przebieg.podsumuj()` |
| 8 | **Ustawienia modelu zapisujemy przed uruchomieniem** i nie poprawiamy ich po obejrzeniu wyników. Zmiana ustawienia to nowy, osobno opisany przebieg. | `ocena/config.py`, ustawienia modelu w jego folderze |
| 9 | **Sprawdzian: model musi pobić najsilniejszą kontrolę we wspólnym oknie dat**, z przedziałem bootstrap po pacjentach (decyzje 7 i 8 w [#56]). Werdykt: „pobija”, gdy cały 95% przedział różnicy model − kontrola jest powyżej zera; „nie pobija”, gdy cały jest poniżej; inaczej „nierozstrzygnięte”. Cała pula i grupy bez skrótów są podawane obok, tak samo jak kontrola tą samą metodą co model. | `ocena/sprawdzian.py` |

Do decyzji przy modelowaniu ([#61], kontynuacja [#56]): cechy niemierzone przed 2016 (6), czy wzorzec braków to skrót czy częściowo sygnał (9), strojenie (10) i czy test w proporcjach 50/50 robimy jako uzupełnienie (12). Strojenie (Optuna, foldy wewnętrzne z `etap2.foldy_wewnetrzne`) ma osobny schemat z [#32].

## Sprawdzian 2: wartość dodana badań

Zapisany 14.12.2026, przed pierwszym uruchomieniem (propozycja decyzji 13 w [#61]). Sprawdzian z zasady 9 zostaje bez zmian i nadal dotyczy każdego modelu. Sprawdzian 2 odpowiada na inne pytanie: **czy wartości 36 badań poprawiają ranking ponad skróty**, gdy metoda, populacja i wejście są te same. Ustawienia i kod: [`3-modelowanie/sprawdzian2/`](../3-modelowanie/sprawdzian2/).

| | Ustalenie |
|---|---|
| Wejście | pierwszy rekord tygodniowy pacjenta we wspólnym okresie 29.12.2019–26.12.2021, jak w [analizie wartości badań](../3-modelowanie/wartosc_badan/README.md). Pacjent bez rekordu w tym okresie nie bierze udziału. |
| Trening | pacjenci trzech foldów roboczych układu z rekordem w okresie. Etykieta 1 = widoczny chory, 0 = KOR i ukryci chorzy, dla każdej z 5 list ukrytych. |
| Para | dla każdej metody dwa modele z identycznymi ustawieniami. **Kontrola:** wiek, płeć, dzień od początku okresu i 36 znaczników „zmierzono”. **Model:** te same kolumny i 36 wartości badań. |
| Metody główne | regresja odcinkowa (mediana z treningu, 100 kwantyli, węzły na rangach 0,1, 0,5 i 0,9, kara L2, C = 1) i XGBoost z ustawieniami wyniku głównego ([`xgb/config.py`](../3-modelowanie/xgb/config.py), braki natywnie). Pary nowych modeli są wynikami dodatkowymi i nie zmieniają wyniku głównego. |
| Pula | **KOR i wszyscy chorzy NEURO foldu oceny** z oknem dat. Model nie widzi foldu oceny, więc podział chorych tego foldu na ukrytych i widocznych nie wpływa na ranking. Lista ukrytych zmienia tylko etykiety treningu. |
| Miara główna | R@5% w oknie „co najmniej połowa rekordów” (definicja etapu 2). Ranking i górne 5% w obrębie okna każdego foldu; wynik listy to suma trafień przez sumę chorych z 4 foldów, a wynik to średnia z 5 list. Remis jak w `ocena.miary.trafieni`. |
| Wynik główny | średnia różnic model − kontrola dwóch metod głównych. |
| Przedział i werdykt | 1000 sparowanych losowań pacjentów okna (osobno KOR i chorzy w każdym foldzie, ziarno 3000), 95% przedział percentylowy. **Wartości pomagają**, gdy cały przedział jest powyżej zera; **nie pomagają**, gdy cały jest poniżej; inaczej **nierozstrzygnięte**. |
| Wyniki drugorzędne, bez werdyktu | różnica każdej pary osobno; ścisłe okno (wszystkie rekordy pacjenta w okresie); dotychczasowa pula (KOR i ukryci chorzy). |

**Status.** Wyniki par z regresją odcinkową i XGBoostem na foldach roboczych znamy już z analizy wartości badań (na dotychczasowej puli), więc ich wynik na foldach roboczych jest eksploracyjny. Prospektywne są pary nowych modeli i fold testowy.

**Fold testowy.** Sprawdzian 2 liczymy na foldzie 4 jeden raz, na końcu, z tymi samymi ustawieniami (trening na 4 foldach roboczych). W oknie dat foldu 4 spodziewamy się ok. 20 chorych (szacunek z foldów roboczych), więc wynik sprawdza zgodność kierunku (ten sam znak wyniku głównego), a nie potwierdza wielkości efektu. Raportujemy go bez względu na wynik.

**Ograniczenie.** Zachowany tydzień chorego może przypadać po rozpoznaniu. Wtedy różnica może opisywać stan w czasie leczenia, a nie ryzyko. Dopóki nie wyjaśni tego decyzja 9, wynik mówi tylko o rozpoznawaniu kohorty NEURO.

## Jak dodać model

Model to jeden wpis `Model(nazwa, cechy, budowa)` w liście przekazanej do `przebieg()`. Kontroli nie liczymy od nowa: wynik modelu porównujemy z `3-modelowanie/kontrole/results/wyniki_ziaren.csv` w tym samym ziarnie.

```python
import sys
sys.path.insert(0, "3-modelowanie")
from pathlib import Path
from ocena import config
from ocena.przebieg import Model, podsumuj, przebieg, wyniki_ziaren, zapisz
from kontrole.modele import regresja

modele = [Model("regresja logistyczna (38 cech)", "profil", regresja)]
m, predykcje, opis = przebieg(modele)
zapisz(m, predykcje, opis, *config.katalogi(Path("3-modelowanie/pierwszy_model")), "pierwszy_model")
print(podsumuj(wyniki_ziaren(m)))

# Sprawdzian: najsilniejsza kontrola w oknie dat, przedział bootstrap, werdykt (kontroli nie liczymy od nowa).
from ocena.sprawdzian import porownanie, sprawdzian, wczytaj_kontrole
print(sprawdzian(predykcje, "regresja logistyczna (38 cech)"))
print(porownanie(wyniki_ziaren(m), "regresja logistyczna (38 cech)", wczytaj_kontrole()[0], metoda="regresja"))
```

- `cechy="profil"`: model dostaje profil pacjenta z etapu 2 (38 cech po imputacji, mediana). Inna nazwa to wariant profilu z `przebieg(profile=...)` albo zestaw z `przebieg(zestawy=...)` (tak dostają cechy kontrole), a `None` to losowy ranking.
- Wariant profilu do analizy wrażliwości to `{nazwa: ustawienia etap2.wczytaj_profil}`, np. `profile={"profil pierwszy": {"regula": "pierwszy_rekord"}}` albo `{"zestaw": "34_bez_NEUT_NRBC"}` dla zestawu z `etap2.imputuj_zestaw`. Liczy się w każdym układzie osobno, tak jak profil domyślny, a nazwa wariantu trafia do `opis.json`. Pełny przykład z wariantami, sprawdzianem i współczynnikami: [`3-modelowanie/regresja/`](../3-modelowanie/regresja/README.md).
- `budowa(ziarno)` zwraca nowy estymator z `fit` i `predict_proba`. `ziarno` to `[ziarno modeli, ziarno ukrywania, fold oceny]`, więc model losowy jest powtarzalny i różny w każdym układzie.
- Modele wymagające standaryzacji opakowujemy w `etap2.z_standaryzacja(model)`: skaler uczy się tylko na treningu.
- Przebieg sam pilnuje, że pula zawiera wszystkich ukrytych foldu oceny, że fold testowy nie jest używany i że wynik nie ma braków.
- Kontrolę tą samą metodą co model (np. „kontrola: wszystkie skróty (XGBoost)”) liczymy w tym samym przebiegu: `Model(nazwa, "wszystkie skróty", budowa)` i `przebieg(..., zestawy=kontrole.cechy.zestawy_cech)`. Do sprawdzianu dołącza ją `sprawdzian(..., kontrole_przebiegu=(wyniki ziaren, predykcje))`, więc liczy się też przy wyborze najsilniejszej kontroli. Przykład: [`3-modelowanie/RAPORT.md`](../3-modelowanie/RAPORT.md#9-jak-dodać-własny-model).

## Ograniczenie

Ukryci to chorzy z NEURO, więc RecallHidden mierzy rozpoznawanie pacjentów „typu NEURO”. Na wszystkich chorych z tętniakiem wynik przenosi się tylko wtedy, gdy kohorta NEURO jest dla nich reprezentatywna ([#29]).

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#30]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/30
[#31]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/31
[#32]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/32
[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
[#61]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/61
