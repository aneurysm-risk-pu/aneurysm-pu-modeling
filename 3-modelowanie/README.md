# Etap 3: modelowanie

W tym etapie uczymy modele rozpoznawać chorych z tętniakiem na podstawie wyników badań i sprawdzamy, czy robią to lepiej niż sam wiek i płeć. Każda metoda ma własny notatnik, który można uruchomić na swoim komputerze albo w Colabie.

**Od czego zacząć:** od notatnika [`1_kontrola.ipynb`](1_kontrola.ipynb). Krok po kroku tłumaczy, jak oceniamy modele i jak czytać wyniki. Pozostałe notatniki mają ten sam układ, więc po jednym łatwo zrozumieć resztę.

## Co tu jest

| Plik | Co robi | Colab |
|---|---|---|
| [`1_kontrola.ipynb`](1_kontrola.ipynb) | model kontrolny (tylko wiek i płeć) i objaśnienie oceny | [otwórz](https://colab.research.google.com/github/aneurysm-risk-pu/aneurysm-pu-modeling/blob/main/3-modelowanie/1_kontrola.ipynb) |
| [`2_regresja.ipynb`](2_regresja.ipynb) | regresja logistyczna | [otwórz](https://colab.research.google.com/github/aneurysm-risk-pu/aneurysm-pu-modeling/blob/main/3-modelowanie/2_regresja.ipynb) |
| [`3_xgboost.ipynb`](3_xgboost.ipynb) | XGBoost | [otwórz](https://colab.research.google.com/github/aneurysm-risk-pu/aneurysm-pu-modeling/blob/main/3-modelowanie/3_xgboost.ipynb) |
| [`4_lightgbm.ipynb`](4_lightgbm.ipynb) | LightGBM | [otwórz](https://colab.research.google.com/github/aneurysm-risk-pu/aneurysm-pu-modeling/blob/main/3-modelowanie/4_lightgbm.ipynb) |
| [`5_tabnet.ipynb`](5_tabnet.ipynb) | TabNet, czyli sieć neuronowa do tabel | [otwórz](https://colab.research.google.com/github/aneurysm-risk-pu/aneurysm-pu-modeling/blob/main/3-modelowanie/5_tabnet.ipynb) |
| [`porownanie.ipynb`](porownanie.ipynb) | jedna tabela z wynikami wszystkich modeli; niczego nie uczy | – |
| [`ocena.py`](ocena.py) | funkcje wspólne dla wszystkich notatników: uczenie, R@5%, przedziały, tabele | – |
| [`test_ocena.py`](test_ocena.py) | sprawdza, czy `ocena.py` liczy poprawnie | – |
| `results/` | tabele z wynikami, które zapisują notatniki | – |

W każdym notatniku metody są te same części: ustawienia domyślne, porównanie z kontrolą, grid search, Optuna, porównanie wersji i najważniejsze badania.

## Jak oceniamy

- **Dane.** Wszystko jest w jednym pliku, `data/processed/dane_do_modeli.parquet`, który robi etap 2. Jeden wiersz to jeden pacjent: wiek, płeć i 36 badań.
- **Ukryci chorzy.** W każdym foldzie ukrywamy 30% chorych, czyli mówimy modelowi, że nic o nich nie wiemy. Potem sprawdzamy, czy model ich znajdzie.
- **20 uczeń.** Model uczy się na trzech foldach, a oceniamy go na czwartym. Robimy to dla każdego z czterech foldów i dla każdej z pięciu list ukrytych chorych.
- **R@5%** to główna miara: jaki procent ukrytych chorych model umieścił w górnych 5% rankingu. Przypadkowa kolejność daje ok. 5%.
- **Kontrola** jest jedna dla wszystkich metod: model, który zna tylko wiek i płeć. Jeśli model z badaniami nie jest od niej lepszy, to badania nic nie wniosły.
- **Fold testowy (4)** czeka na sam koniec. Nie ma go w pliku z danymi, więc nie da się go użyć przez pomyłkę.

### Dlaczego osobno liczymy wynik w oknie dat

Pacjenci KOR byli badani tylko w latach 2020–2021, a chorzy w latach 2010–2024. Model może więc rozpoznać chorego po śladach innych lat, a nie po chorobie. Na przykład NRBC zaczęto mierzyć dopiero w 2016 roku. U chorych badanych wcześniej ten wynik jest uzupełniony, a takie wartości wyglądają inaczej niż zmierzone.

Dlatego R@5% liczymy dwa razy: dla wszystkich pacjentów i tylko dla tych, których co najmniej połowa rekordów pochodzi z okresu wspólnego dla obu grup (29.12.2019–26.12.2021). To nasz najważniejszy wynik, bo w oknie dat rok badania zdradza znacznie mniej. Model, który zna wyłącznie daty badań, znajduje wśród wszystkich pacjentów 96% ukrytych chorych, a w oknie 44%. To nadal więcej niż przypadkowe 5%, bo część badań takiego chorego może być z innych lat.

Ten wynik ma jedną wadę: na każdej liście jest w oknie tylko ok. 26 ukrytych chorych. Jeden chory to ok. 4 punkty procentowe, więc przedziały są szerokie.

## Grid search i Optuna

Obie metody szukają najlepszych ustawień modelu i obie dostają to samo: te same dane uczące podzielone na trzy części, tę samą miarę (R@5%) i ten sam fold oceny. Różnią się sposobem szukania. Grid search (`GridSearchCV`) sprawdza wszystkie kombinacje z krótkiej listy, a Optuna (`OptunaSearchCV`) próbuje wartości z zakresu i częściej sprawdza okolice, w których wcześniej wychodziło dobrze.

Listy i zakresy zapisaliśmy w repo, zanim zobaczyliśmy jakikolwiek wynik strojenia (commit `04ceec9`). Nie zmieniamy ich potem, bo wtedy dopasowywalibyśmy je do foldów, na których oceniamy.

**Kiedy przyjmujemy ustawienia po strojeniu.** Zawsze, chyba że w oknie dat są wyraźnie gorsze od domyślnych, czyli cały przedział różnicy leży poniżej zera. Tę zasadę zapisaliśmy 12.12.2026, zanim pierwszy raz stroiliśmy XGBoosta.

### Co wyszło (23.12.2026)

| R@5% w oknie dat | Domyślne | Grid search | Optuna |
|---|---:|---:|---:|
| Regresja | 14,6% | 13,7% | 13,7% |
| XGBoost | **27,0%** | 20,0% | 21,4% |
| LightGBM | 22,6% | 25,1% | 27,1% |
| TabNet | 15,4% | do policzenia | do policzenia |

- **Grid search i Optuna dają praktycznie to samo.** W żadnym modelu nie widać między nimi rozstrzygniętej różnicy.
- **XGBoost po strojeniu jest w oknie dat wyraźnie gorszy**, więc według zasady wyżej zostają ustawienia domyślne. Strojenie wybierało płytsze drzewa. Na wszystkich pacjentach dają one trochę lepszy wynik (68,2% zamiast 67,3%), a w oknie znajdują ok. 5 ukrytych chorych zamiast 7. Strojenie ocenia ustawienia na wszystkich pacjentach, a nie w oknie dat, więc może wybrać takie, które w oknie działają gorzej. Samo okno do strojenia się nie nadaje: w danych uczących jest w nim tylko ok. 40 oznaczonych chorych.
- **LightGBM po strojeniu jest trochę lepszy, ale to ok. jeden chory więcej na liście.** Przy Optunie przedział różnicy leży tuż powyżej zera (od 0,1 do 11,9 punktu), a przy grid search obejmuje zero. Sama wersja domyślna waha się jednak od 21 do 25%, gdy zmienimy coś bez znaczenia, np. kolejność kolumn albo wiek na 14. miejscu po przecinku. Dlatego nie traktujemy tej różnicy jako pewnej poprawy.
- **Regresja** prawie się nie zmieniła.

## Jak uruchomić

### W Colabie

1. Plik `data/processed/dane_do_modeli.parquet` wgraj na Dysk Google do folderu `aneurysm`, który leży bezpośrednio w „Mój dysk”. Jeśli folder udostępnił Ci ktoś inny, dodaj do „Mój dysk” jego skrót.
2. Otwórz notatnik linkiem z tabeli i wybierz *Środowisko wykonawcze → Uruchom wszystko*. Pierwsza komórka sama pobierze kod i biblioteki i zapyta o dostęp do Dysku.
3. Tabela z wynikami zapisze się w tym samym folderze na Dysku. Skopiuj ją do `3-modelowanie/results/`, a notatnik z wynikami zapisz w repo (*Plik → Zapisz kopię w GitHubie*).

### Na własnym komputerze

Potrzebny jest Python 3.9 i biblioteki z `requirements.txt`. Notatniki otwiera się np. w VS Code. Liczą na wszystkich rdzeniach procesora; żeby zostawić część wolnych, dopisz na początku pierwszej komórki `import os; os.environ["LOKY_MAX_CPU_COUNT"] = "5"`.

Plik z danymi tworzy etap 2:

```bash
python 2-foldy/uruchom.py
```

Na Macu XGBoost i LightGBM potrzebują dodatkowo biblioteki `libomp`:

```bash
brew install libomp
```

Testy wspólnych funkcji:

```bash
python 3-modelowanie/test_ocena.py
```

## Zasady

1. **W notatnikach są tylko liczby zbiorcze.** Repo jest publiczne, więc nie zapisujemy w nim wierszy pacjentów ani ich numerów, nawet na próbę.
2. **Przed zapisaniem uruchamiamy cały notatnik od początku**, żeby wyniki pasowały do kodu.
3. **Jeden notatnik liczymy w całości na jednym komputerze.** Inny procesor albo inna wersja biblioteki potrafi trochę zmienić wynik, więc nie porównujemy ustawień domyślnych z laptopa ze strojeniem z Colaba.
4. **Foldu testowego używamy raz**, gdy wszystkie modele i ustawienia będą wybrane.

## Stan na 23.12.2026

| Metoda | Ustawienia domyślne | Grid search | Optuna |
|---|---|---|---|
| Kontrola (wiek i płeć) | policzone | – | – |
| Regresja | policzone | policzone | policzone |
| XGBoost | policzone | policzone | policzone |
| LightGBM | policzone | policzone | policzone |
| TabNet | policzone | **do policzenia w Colabie** | **do policzenia w Colabie** |

Wyniki wszystkich metod są w [`porownanie.ipynb`](porownanie.ipynb).

Co zostało:
1. Policzyć w Colabie strojenie TabNet.
2. Wybrać dla każdej metody jedną wersję: domyślną, po grid search albo po Optunie.
3. Dodać AutoGluon.
4. Na koniec raz ocenić wybrane wersje na foldzie testowym.

## Wcześniejsza wersja

Do 23.12.2026 modele porównywaliśmy z kontrolami na „skrótach” (daty badań, liczba rekordów, układ braków). Było to trudne do zrozumienia, więc zgodnie z sugestią prowadzącego została jedna kontrola: wiek i płeć. Dawny kod, wyniki i raport są na gałęzi [`archiwum`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/tree/archiwum/3-modelowanie).
