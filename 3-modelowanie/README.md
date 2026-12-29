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
| [`6_autogluon.ipynb`](6_autogluon.ipynb) | analiza wyników AutoGluona z folderu `ag`; nie uczy go | – |
| [`ag/`](ag/README.md) | AutoGluon Liwii: kod, wyniki i opis; sam uczy wiele modeli i łączy je w jeden | – |
| [`porownanie.ipynb`](porownanie.ipynb) | jedna tabela z wynikami wszystkich modeli; niczego nie uczy | – |
| [`ocena.py`](ocena.py) | funkcje wspólne dla wszystkich notatników: uczenie, R@5%, przedziały, tabele | – |
| [`test_ocena.py`](test_ocena.py) | sprawdza, czy `ocena.py` liczy poprawnie | – |
| `results/` | tabele z wynikami, które zapisują notatniki | – |

W notatnikach 2–5 są te same części: ustawienia domyślne, porównanie z kontrolą, grid search, Optuna, porównanie wersji i najważniejsze badania. AutoGluon sam dobiera modele i ustawienia, więc notatnik 6 tylko sprawdza jego wyniki.

## Jak oceniamy

- **Dane.** Wszystko jest w jednym pliku, `data/processed/dane_do_modeli.parquet`, który robi etap 2. Jeden wiersz to jeden pacjent: wiek, płeć i 36 badań.
- **Ukryci chorzy.** W każdym foldzie ukrywamy 30% chorych, czyli mówimy modelowi, że nic o nich nie wiemy. Potem sprawdzamy, czy model ich znajdzie.
- **20 uczeń.** Model uczy się na trzech foldach, a oceniamy go na czwartym. Robimy to dla każdego z czterech foldów i dla każdej z pięciu list ukrytych chorych.
- **R@5%** to główna miara: jaki procent ukrytych chorych model umieścił w górnych 5% rankingu. Przypadkowa kolejność daje ok. 5%.
- **Kontrola** jest jedna dla wszystkich metod: model, który zna tylko wiek i płeć. Jeśli model z badaniami nie jest od niej lepszy, to badania nic nie wniosły.
- **Fold testowy (4)** czeka na sam koniec. Nie ma go w pliku z danymi, więc nie da się go użyć przez pomyłkę.

### Dlaczego osobno patrzymy na lata 2020–2021

Obie grupy badano w różnych okresach: KOR od 29.12.2019 do 26.12.2021, a chorych (NEURO) od 3.10.2010 do 29.09.2024. Te okresy pokrywają się tylko w latach 2020–2021:

```
        2010  2012  2014  2016  2018  2020  2022  2024
NEURO     ==========================================
KOR                                   ======
```

Przez te wszystkie lata zmieniał się sposób wykonywania badań. Model może więc rozpoznać chorego po tym, **kiedy** robiono mu badania, a nie po chorobie. Dlatego R@5% liczymy też osobno dla chorych z lat 2020–2021, czyli takich, u których co najmniej połowa badań jest z okresu wspólnego dla obu grup. W foldach 0–3 to 82 z 1305 chorych. W etapie 2 ten sam okres nazywa się „wspólnym oknem dat”.

Model uczy się przy tym tylko raz, na pacjentach ze wszystkich lat. Dopiero w ocenie dzielimy ukrytych chorych na dwie grupy: z lat 2020–2021 (ok. 6% z nich) i z innych lat (pozostałe 94%). Dla każdej grupy układamy osobny ranking i liczymy R@5%. Pacjenci KOR są w obu rankingach ci sami.

Tyle ukrytych chorych znajdują modele z ustawieniami domyślnymi (R@5%). AutoGluon dobiera ustawienia sam. To przebieg Liwii z serwera.

| Model | Wszyscy chorzy | Z innych lat | Z lat 2020–2021 |
|---|---:|---:|---:|
| Kontrola (wiek i płeć) | 13,7% | 13,9% | 10,8% |
| Regresja | 38,3% | 40,1% | 14,6% |
| XGBoost | 67,3% | 70,2% | 27,0% |
| LightGBM | 67,8% | 71,2% | 22,6% |
| TabNet | 55,5% | 58,3% | 15,4% |
| AutoGluon | 71,1% | 74,4% | 27,7% |

Kontrola nie zna wyników badań i w obu grupach działa podobnie. Każdy model, który je zna, dużo lepiej znajduje chorych z innych lat. Dlatego modele porównujemy na chorych z lat 2020–2021.

Ten wynik też nie jest idealny. Część tych chorych ma również badania z innych lat, a samych chorych jest mało: na jednej liście ok. 26 ukrytych. Jeden chory to ok. 4 punkty procentowe, więc zawsze podajemy też przedział.

## Grid search i Optuna

Obie metody szukają najlepszych ustawień modelu i obie dostają to samo: te same dane uczące podzielone na trzy części, tę samą miarę (R@5%) i ten sam fold oceny. Różnią się sposobem szukania. Grid search (`GridSearchCV`) sprawdza wszystkie kombinacje z krótkiej listy, a Optuna (`OptunaSearchCV`) próbuje wartości z zakresu i częściej sprawdza okolice, w których wcześniej wychodziło dobrze.

Listy i zakresy zapisaliśmy w repo, zanim zobaczyliśmy jakikolwiek wynik strojenia (commit `04ceec9`). Nie zmieniamy ich potem, bo wtedy dopasowywalibyśmy je do foldów, na których oceniamy.

**Kiedy przyjmujemy ustawienia po strojeniu.** Zawsze, chyba że dla chorych z lat 2020–2021 są wyraźnie gorsze od domyślnych, czyli cały przedział różnicy leży poniżej zera. Tę zasadę zapisaliśmy 12.12.2026, zanim pierwszy raz stroiliśmy XGBoosta.

### Co wyszło (27.12.2026)

| R@5% dla lat 2020–2021 | Domyślne | Grid search | Optuna |
|---|---:|---:|---:|
| Regresja | 14,6% | 13,7% | 13,7% |
| XGBoost | **27,0%** | 20,0% | 21,4% |
| LightGBM | 22,6% | 25,1% | 27,1% |
| TabNet | 15,4% | 16,3% | 15,9% |

- **W żadnym modelu nie widać rozstrzygniętej różnicy między grid search a Optuną.**
- **XGBoost po strojeniu jest dla lat 2020–2021 wyraźnie gorszy**, więc według zasady wyżej zostają ustawienia domyślne. Strojenie wybierało płytsze drzewa. Chorych z innych lat znajdują one trochę więcej (71,9% zamiast 70,2%), a z lat 2020–2021 mniej: ok. 5 ukrytych na liście zamiast 7. Strojenie ocenia ustawienia na wszystkich pacjentach, więc może wybrać takie, które dla lat 2020–2021 działają gorzej. Na samych latach 2020–2021 stroić się nie da, bo w danych uczących jest z nich tylko ok. 40 oznaczonych chorych.
- **LightGBM po strojeniu jest trochę lepszy, ale to ok. jeden chory więcej na liście.** Przy Optunie przedział różnicy leży tuż powyżej zera (od 0,1 do 11,9 punktu), a przy grid search obejmuje zero. Sama wersja domyślna waha się jednak od 21 do 25%, gdy zmienimy coś bez znaczenia, np. kolejność kolumn albo wiek na 14. miejscu po przecinku. Dlatego nie traktujemy tej różnicy jako pewnej poprawy.
- **Regresja i TabNet prawie się nie zmieniły.** TabNet po Optunie znajduje więcej chorych wśród wszystkich (59,5% zamiast 55,5%), ale dla lat 2020–2021 różnica to pół punktu (przedział od −6,4 do 5,7).

## AutoGluon

AutoGluona przygotowała i policzyła Liwia. Jej kod, wyniki i opis są w folderze [`ag`](ag/README.md). Nie potrzebuje on osobnego strojenia: sam uczy wiele modeli w różnych ustawieniach i łączy ich oceny w jedną. My ustalamy głównie to, ile ma na to czasu.

Liwia policzyła go na serwerze uczelni z kartą graficzną, po 15 minut na jedno uczenie. Cały przebieg trwał ok. 10 godzin, bo połowę uczeń zajęła dawna kontrola na skrótach. Wyszło:

| Wersja | Wszyscy chorzy | Z lat 2020–2021 (95% przedział) | Różnica od kontroli (95% przedział) |
|---|---:|---:|---:|
| **główna** | 71,1% | 27,7% (16,2–39,7) | +16,9 (4,4–29,8) |
| bez NEUT, %NEUT, NRBC i %NRBC | 66,6% | 28,5% (17,6–39,6) | +17,7 (5,1–29,8) |
| pierwszy rekord pacjenta zamiast mediany | 75,4% | 23,3% (12,6–35,0) | +12,5 (1,1–25,1) |

- **Wśród wszystkich chorych AutoGluon znajduje najwięcej ze wszystkich modeli** (XGBoost z ustawieniami domyślnymi: 67,3%). Dla lat 2020–2021 wypada prawie tak samo jak XGBoost (27,0%; różnica 0,7 punktu, przedział od −7,8 do 8,2), więc ta przewaga może wynikać z lepszego rozpoznawania okresu badań.
- **AutoGluon pobija kontrolę**, także w obu wariantach, bo cały przedział różnicy leży powyżej zera.

Różnice od kontroli liczy notatnik [`6_autogluon.ipynb`](6_autogluon.ipynb) z ocen, które model Liwii wystawił pacjentom (`data/processed/modelowanie/ag` i `ag_wrazliwosc`).

**Dlaczego w `ag/README.md` jest „nie pobija”?** Liwia pracowała na wersji repo sprzed zmiany kontroli i porównała AutoGluona z dawną kontrolą na skrótach (57,3%). Tamtej nie pobija żaden z naszych modeli. Tabela wyżej pokazuje porównanie z obecną kontrolą, czyli wiekiem i płcią.

**Jak uruchomić kod z `ag`.** Korzysta on z dawnych folderów `ocena` i `kontrole`, których tu już nie ma. Działa na gałęzi [`etap3_autogluon`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/tree/etap3_autogluon), na której Liwia go napisała.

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

AutoGluon potrzebuje nowszego Pythona i ma osobne środowisko (ok. 1 GB). Jest potrzebne tylko do uczenia modelu kodem z `ag`. Notatnik `6_autogluon.ipynb` działa w zwykłym środowisku:

```bash
python3.12 -m venv .venv-autogluon
```

```bash
.venv-autogluon/bin/pip install -r requirements-autogluon.txt
```

Testy wspólnych funkcji:

```bash
python 3-modelowanie/test_ocena.py
```

## Zasady

1. **W notatnikach są tylko liczby zbiorcze.** Repo jest publiczne, więc nie zapisujemy w nim wierszy pacjentów ani ich numerów, nawet na próbę. Oceny pacjentów z AutoGluona są osobno, w `data/processed/modelowanie`, bo bez nich nie da się policzyć przedziałów.
2. **Przed zapisaniem uruchamiamy cały notatnik od początku**, żeby wyniki pasowały do kodu.
3. **Jeden notatnik liczymy w całości na jednym komputerze.** Inny procesor albo inna wersja biblioteki potrafi trochę zmienić wynik, więc nie porównujemy ustawień domyślnych z laptopa ze strojeniem z Colaba.
4. **Foldu testowego używamy raz**, gdy wszystkie modele i ustawienia będą wybrane.

## Stan na 29.12.2026

| Metoda | Ustawienia domyślne | Grid search | Optuna |
|---|---|---|---|
| Kontrola (wiek i płeć) | policzone | – | – |
| Regresja | policzone | policzone | policzone |
| XGBoost | policzone | policzone | policzone |
| LightGBM | policzone | policzone | policzone |
| TabNet | policzone | policzone | policzone |

AutoGluon ma jedną wersję, bez strojenia. Policzyła ją Liwia.

Wyniki wszystkich metod są w [`porownanie.ipynb`](porownanie.ipynb).

Co zostało:
1. Jeśli będzie czas, dać AutoGluonowi ok. 20 godzin, jak zaproponował prowadzący, i sprawdzić, czy to coś zmienia.
2. Wybrać dla każdej metody jedną wersję: domyślną, po grid search albo po Optunie.
3. Na koniec raz ocenić wybrane wersje na foldzie testowym.

## Wcześniejsza wersja

Do 23.12.2026 modele porównywaliśmy z kontrolami na „skrótach” (daty badań, liczba rekordów, układ braków). Było to trudne do zrozumienia, więc zgodnie z sugestią prowadzącego została jedna kontrola: wiek i płeć. Dawny kod, wyniki i raport są na gałęzi [`archiwum`](https://github.com/aneurysm-risk-pu/aneurysm-pu-modeling/tree/archiwum/3-modelowanie).
