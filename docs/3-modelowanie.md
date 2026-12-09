# Etap 3: modelowanie i ocena modeli

Etap 3 uczy modele PU na wynikach etapów 1 i 2 i ocenia je jedną wspólną funkcją oceny. Ten dokument opisuje zasady oceny (ustalone w [#29] przed pierwszym modelem) i sposób dodawania modeli. Liczby, wyniki kontroli i decyzje są w [`3-modelowanie/README.md`](../3-modelowanie/README.md).

## Po co osobna ocena

Ocena PU jest trudna z dwóch powodów:

- **Nie mamy potwierdzonych zdrowych.** KOR to pacjenci nieoznaczeni, a nie zdrowi. Dlatego część chorych ukrywamy (etap 2) i sprawdzamy, jak wysoko model umieści ich w rankingu.
- **Dane mają skróty.** Chorych od KOR odróżnia okres badań, liczba badań i to, jakie badania zlecono, a nie tylko ich wyniki. Model, który nauczy się samego skrótu, wygląda świetnie, a o chorobie nie wie nic.

Dlatego każdy model jest oceniany obok modeli kontrolnych i także w podzbiorach, w których skrót nie działa.

## Zasady oceny

| # | Zasada | Gdzie |
|---|---|---|
| 1 | **Fold testowy (ostatni) jest odłożony do końca.** Pracujemy na układach roboczych: każdy fold roboczy po kolei jest oceną, pozostałe robocze treningiem. | `etap2.uklady()` |
| 2 | **Ukrywamy 30% chorych** w każdym foldzie, 5 list (ziarna 0–4). Ukryci w treningu mają etykietę 0, tak jak KOR. | `etap2.wczytaj_ukrytych()`, `etap3/dane.py` |
| 3 | **Jednostką jest pacjent.** Profil = mediana cech z rekordów po imputacji ([#30]). | `etap2.wczytaj_profil()` |
| 4 | **Miara główna: RecallHidden@5%**, dodatkowo @1%, @10% i AUC. Remis na granicy jako wartość oczekiwana. Progu q nie dobieramy do wyniku. | `etap3/ocena.py` |
| 5 | **Każdy wynik obok modeli kontrolnych**: losowy ranking, wiek i płeć, liczba badań, okres badań, wzorzec braków i wszystkie skróty razem ([#31]). Przewagę nad kontrolą liczymy w tym samym ziarnie, na tych samych pulach. | `etap3/kontrole.py`, `przebieg.przewaga()` |
| 6 | **Ocena bez skrótów obok wyniku głównego:** we wspólnym oknie dat, w grupach podobnych braków i w grupach liczby rekordów, zawsze z pokryciem. | `ocena.miary()` |
| 7 | **Wynik z 5 ziaren, nigdy z jednego przebiegu.** W ziarnie łączymy układy robocze (suma odnalezionych ukrytych przez sumę ukrytych); podajemy średnią oraz najmniejszą i największą wartość. | `ocena.polacz()`, `przebieg.podsumuj()` |
| 8 | **Ustawienia modelu zapisujemy przed uruchomieniem** i nie poprawiamy ich po obejrzeniu wyników. Zmiana ustawienia to nowy, osobno opisany przebieg. | `etap3/config.py` |

Do decyzji zespołu ([#56], decyzje 7–9 i 12): w którym podzbiorze liczymy poprzeczkę, która kontrola nią jest, czy wzorzec braków to skrót czy częściowo sygnał, i czy test w proporcjach 50/50 robimy jako uzupełnienie. Strojenie (Optuna, foldy wewnętrzne z `etap2.foldy_wewnetrzne`) ma osobny schemat z [#32].

## Jak dodać model

Model to jeden wpis `Model(nazwa, cechy, budowa)` w liście przekazanej do `przebieg()`:

```python
import sys
sys.path.insert(0, "3-modelowanie")
from etap3.kontrole import KONTROLE, Model, regresja
from etap3.przebieg import podsumuj, przebieg, wyniki_ziaren, zapisz

modele = KONTROLE + [Model("regresja logistyczna (38 cech)", "profil", lambda ziarno: regresja())]
m, predykcje, opis = przebieg(modele)
zapisz(m, predykcje, opis, "pierwszy_model")
print(podsumuj(wyniki_ziaren(m)))
```

- `cechy="profil"`: model dostaje profil pacjenta z etapu 2 (38 cech po imputacji, mediana). Nazwa zestawu kontroli daje cechy kontroli, a `None` to losowy ranking.
- `budowa(ziarno)` zwraca nowy estymator z `fit` i `predict_proba`. `ziarno` to `[ziarno modeli, ziarno ukrywania, fold oceny]`, więc model losowy jest powtarzalny i różny w każdym układzie.
- Modele wymagające standaryzacji opakowujemy w `etap2.z_standaryzacja(model)`: skaler uczy się tylko na treningu.
- Przebieg sam pilnuje, że pula zawiera wszystkich ukrytych foldu oceny, że fold testowy nie jest używany i że wynik nie ma braków.

## Ograniczenie

Ukryci to chorzy z NEURO, więc RecallHidden mierzy rozpoznawanie pacjentów „typu NEURO”. Na wszystkich chorych z tętniakiem wynik przenosi się tylko wtedy, gdy kohorta NEURO jest dla nich reprezentatywna ([#29]).

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#30]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/30
[#31]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/31
[#32]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/32
[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
