# Skróty w danych: co odróżnia KOR od NEURO oprócz choroby

Ten plik jest dla całego zespołu. Zbiera to, co wiemy o różnicach między grupami KOR i NEURO, które **nie wynikają z tętniaka**, oraz decyzje, które musimy wspólnie podjąć, zanim zaczniemy modelować.

## Najważniejsze w czterech zdaniach

1. KOR i NEURO różnią się nie tylko chorobą, ale też tym, **jakie badania zlecano, w których latach badano i ile badań ma pacjent**.
2. Model może nauczyć się tych różnic zamiast choroby i wyglądać na dobry. Na przykład ponad 40% chorych da się rozpoznać po samej dacie badań.
3. Tych różnic nie usuniemy z danych, ale możemy je **mierzyć** (modele kontrolne) i **omijać** (ocena w podgrupach, w których różnicy nie ma).
4. Część decyzji przed etapem 1 została już wdrożona w `1-preprocessing/preprocessing.py`, a pozostałe (dotyczące podziału na foldy i modelowania) trzeba podjąć przed uruchomieniem kolejnych etapów. Lista jest w sekcji „Decyzje dla zespołu”.

## Słowniczek

- **Skrót:** cecha danych, która odróżnia NEURO od KOR, choć nie ma nic wspólnego z tętniakiem.
- **Model kontrolny:** model, który widzi tylko jeden skrót (np. same daty badań). Działa jak placebo w badaniu leku: nasz model musi być od niego wyraźnie lepszy.
- **RecallHidden@5%:** część ukrytych chorych, którą model umieszcza w górnych 5% listy. Losowa lista daje około 5%.
- **Wspólne okno dat:** okres, z którego mamy dane obu grup, czyli 29.12.2019–26.12.2021 (dane KOR są tylko z tego okresu).
- **Fold:** jedna z pięciu części danych. Pacjent jest zawsze w jednym foldzie, a fold 4 zostawiamy do końcowego testu.

## Skąd liczby

Liczby pochodzą z analiz w repo [`aneurysm-data`](https://github.com/aneurysm-risk-pu/aneurysm-data) (zadania #41–#46). Przy każdej liczbie zaznaczamy wersję danych, bo wyniki się różnią:
- **surowe:** pliki w `data/raw/`, przed czyszczeniem,
- **stare:** dane po dotychczasowym czyszczeniu (notebooki z etapu 1), na których powstał obecny podział na foldy,
- **nowe:** dane po skrypcie Liwii `final_preprocessing.py` oraz zaktualizowanym potoku `1-preprocessing/preprocessing.py`.

## Znane skróty

### 1. Co zlecano

KOR i NEURO miały zlecane inne badania (surowe, % rekordów):

| Badanie | KOR | NEURO |
|---|---:|---:|
| CRP | 82% | 57% |
| azot mocznika | 25% | 46% |
| bilirubina | 15% | 2% |

Nazwa zleconego badania prawie dokładnie mówi, czy wynik jest w danych. Gdy morfologię, kreatyninę, elektrolity, CRP, glukozę, czas protrombinowy albo APTT zlecono, wynik jest w 97–100% rekordów, a gdy nie zlecono, w 0–8%. **Braki w danych to więc ślad tego, co zlecał szpital.** Wyjątki: eGFR, INR, wskaźnik protrombinowy i współczynnik APTT często mają wynik bez własnej nazwy, bo wychodzą z innego zlecenia (np. eGFR z kreatyniny).

Źródło: #41.

### 2. Kiedy badano

- KOR to lata 2020–2021, a NEURO 2010–2024.
- **42% chorych (surowe; w nowych danych 53%) ma wszystkie badania sprzed 2020.** Po samej dacie widać, że to NEURO.
- Część badań wprowadzono z czasem: NEUT, %NEUT, NRBC i %NRBC przed 2016 **nie były mierzone wcale**, IG mierzone są od 2013, eGFR od 2014, a CRP częściej od 2015 (nowe).
- Część wartości przesuwa się w czasie: BAZO rośnie, a MCV ma skok w 2015 (zmiana norm i aparatu). Chorzy z ostatnich lat są trochę starsi: mediana 58 lat w 2010–2014 i 62 w 2020–2024 (nowe).

Źródło: #45.

### 3. Ile badań

- Jedno badanie ma 60% pacjentów KOR i 33% NEURO (surowe i stare). W nowych danych przed limitem 61% i 38%.
- Bez limitu historii pacjent mógł mieć do 33 rekordów w KOR i do 106 w NEURO (wcześniej najwyżej 11 i 38). W obecnym `preprocessing.py` przywrócono automatyczny limit na poziomie **90. percentyla** liczby rekordów pacjenta w danej grupie (zostają najnowsze badania chronologicznie).
- Profil z jednego badania jest bardziej rozrzucony niż mediana z wielu, co model też może wyłapać.

Źródło: #30, #46.

### 4. Jak czyszczono

- Czyszczenie mocniej dotyka NEURO: stare usuwało 13% rekordów NEURO i 3% KOR, a nowe (przed limitem historii) 32% i 4%.
- Reguła „usuń rekord, w którym brakuje ponad 60% wyników” usuwa więcej starszych rekordów NEURO: 14% sprzed 2016 wobec 10% od 2016. Wzmacnia więc skrót 2.
- **358 pacjentów jest w obu grupach i to te same osoby** (zgadza się płeć i rok urodzenia). To głównie chorzy z lat 2020–2021: należy do nich 68% rekordów NEURO ze wspólnego okna dat. Ich usunięcie z obu grup (wariant B) zabiera więc większość chorych z jedynego okresu, w którym obie grupy da się porównać bez skrótu 2.

Źródło: #44, #46, #53.

### Co już zmierzyliśmy

Na starych danych (etap 3, `kontrola_skrotow.py`) RecallHidden@5% wyniósł:

| Model | Wynik |
|---|---:|
| losowy ranking | 4% |
| tylko wiek i płeć | 12% |
| **tylko wzorzec braków** | **52–56%** |
| model na 38 cechach | 66–69% |

Sam wzorzec braków daje więc większość wyniku. Kontroli „tylko daty” i „tylko liczba badań” na prawdziwych danych jeszcze nie liczyliśmy.

## Jak czytać wyniki modelu

Wysoki wynik **sam w sobie nic nie znaczy**, bo ukryci chorzy mają wszystkie skróty grupy NEURO. Pytamy, **o ile model jest lepszy od samego skrótu**, w trzech krokach:

1. **Przewaga nad modelami kontrolnymi.** Nasz model musi być wyraźnie lepszy od każdego z nich.
2. **Wynik w podgrupach, w których skrót nie działa.** Jeśli przewaga w nich znika, model uczył się skrótu.
3. **Wynik bez cech związanych ze skrótem.** Jeśli po ich usunięciu wynik mocno spada, model na nich polegał.

| Skrót | Model kontrolny (widzi tylko…) | Podgrupa bez skrótu | Wariant cech |
|---|---|---|---|
| 1. Co zlecano | wzorzec braków; nazwy zleconych badań | pacjenci o podobnych brakach (#50) | bez cech o bardzo różnych brakach w grupach (#49) |
| 2. Kiedy badano | daty badań | wspólne okno dat 2020–2021 | bez NEUT, %NEUT, NRBC, %NRBC |
| 3. Ile badań | liczba rekordów pacjenta | osobno pacjenci z 1, 2, 3–4 i 5+ rekordami | profil tylko z pierwszego badania (#30) |
| 4. Jak czyszczono | — | wynik przy różnych decyzjach czyszczenia | — |

Przy analizie wyników warto też sprawdzić:
- **na których cechach opiera się model:** jeśli na czele są NRBC, NEUT albo cechy mierzone tylko w części lat, to sygnał ostrzegawczy,
- **wynik według roku badania chorego:** jeśli model znajduje głównie chorych sprzed 2020, rozpoznaje okres, a nie chorobę,
- **wynik według liczby rekordów:** jeśli model znajduje głównie chorych z wieloma badaniami, rozpoznaje liczbę badań.

## Decyzje dla zespołu

Decyzje są w kolejności, w jakiej są potrzebne. Każda wcześniejsza zmienia dane dla kolejnych etapów.

**Przed etapem 1 (preprocessing, #53):**

1. **358 pacjentów obecnych w obu grupach — wdrożono wariant B.**
   - **A.** Zostają jako chorzy, a usuwamy tylko ich rekordy KOR (decyzja z 04.10). We wspólnym oknie dat zostaje 346 chorych.
   - **B. (wdrożone w `preprocessing.py`)** Usuwamy ich całkiem z obu grup. Ubywa 18% chorych, a we wspólnym oknie dat zostaje ich tylko 88 (ok. 7 ukrytych na fold), czyli za mało, żeby wiarygodnie ocenić model bez skrótu 2.
   Liczby chorych w oknie (surowe) to stan przed pozostałymi krokami czyszczenia; kolejne kroki jeszcze je zmniejszają. Rekordy KOR tych 358 osób pochodzą w całości z lat 2020–2021 — KOR obejmuje więc także chorych z tętniakiem, co pasuje do założenia, że KOR to grupa „nieoznaczona”, a nie „zdrowa”.
2. **Limit historii i wartości odstające — wdrożono limit 90. percentyla bez usuwania outlierów.**
   - W `preprocessing.py` (krok `5b`, `historia_pacjenta`) przywrócono automatyczny limit historii do **90. percentyla** liczby rekordów pacjenta w grupie (`np.floor(quantile(0.90))`), zachowując najnowsze rekordy chronologicznie, aby ograniczyć skrót 3 (do 106 rekordów na pacjenta NEURO).
   - Statystyczne wartości odstające (1,5×IQR) nie są usuwane — zostają skrajne, ale fizjologicznie możliwe wyniki (`K 9–15`, `Na 80–100`, `WBC > 200`, `KREA > 10` przy `eGFR < 30`).
3. **Reguła „ponad 60% braków w rekordzie” — wdrożono na wszystkich 36 badaniach (do potwierdzenia wariant bez NEUT i NRBC).**
   - Obecnie próg 60% braków w rekordzie jest liczony na wszystkich 36 pozostałych badaniach, co usuwa więcej starszych rekordów NEURO (skrót 2). Do ostatecznego potwierdzenia przez zespół, czy zostawiamy tę postać, czy liczymy ją bez `NEUT`, `%NEUT`, `NRBC`, `%NRBC`.
4. **Wyniki „poniżej progu” (np. CRP `<0.4`, INR `<0.8`) — wdrożono wpisywanie wartości progu.**
   - W `preprocessing.py` (`na_liczbe`) wyniki poza zakresem pomiaru `<X`, `<=X`, `>X` i `>=X` są zamieniane na wartość progu `X` (np. `0.4` zamiast `NaN`). Ratuje to 1 128 komórek w KOR i 176 w NEURO; brakiem zostają tylko inne wpisy nieliczbowe (2 / 28, głównie komentarze przy PLT).
5. **Gdzie usuwać wartości niemożliwe — wdrożono w etapie 1 (`preprocessing.py`, krok 7).**
   - Wartości niemożliwe (`KREA > 50`, `KREA > 10` przy `eGFR-MDRD >= 30`, `K > 15`, `Na < 80`) są zamieniane na `NaN` już w etapie 1 przed podziałem na foldy.

**Przed etapem 2 (foldy i imputacja, #54):**

6. **Cechy, których w części lat nie mierzono** (NEUT, %NEUT, NRBC, %NRBC przed 2016). Imputacja je „zgaduje”, a zgadnięte wartości zostawiają ślad: zmierzone NRBC to zwykle dokładnie 0, uzupełnione nigdy. Proponujemy **dwa warianty cech**: wszystkie 38 oraz bez tych czterech, i porównanie wyników (#49).

Podział na foldy już teraz wyrównuje okno dat i liczbę rekordów w foldach, ale trzeba go przeliczyć po zmianach z decyzji 1–4, bo zmieniają one zbiór pacjentów i rekordów.

**Przy modelowaniu (etap 3, #55):**

7. **Czy wynik we wspólnym oknie dat ma być wynikiem głównym**, czy tylko sprawdzeniem? Przy wdrożonym wariancie B chorych w oknie jest mało, więc okno dat powinno pełnić rolę sprawdzenia pomocniczego.
8. **Które modele kontrolne liczymy obowiązkowo:** proponujemy wszystkie z tabeli w sekcji „Jak czytać wyniki modelu”.

## Pliki z danymi do przeniesienia

Analizy zostają w `aneurysm-data`, a tu trafiają ich wyniki jako stałe pliki:

| Plik | Do czego | Skąd |
|---|---|---|
| słownik nazw badań (nazwa → badanie → materiał → cechy modelu) | budowa `nazwy_badan.csv` w etapie 1 i kontrola „nazwy zleconych badań” | [`slownik_nazw_badan.csv`](https://github.com/aneurysm-risk-pu/aneurysm-data/blob/477972f3515641dcf27b3a47830fb955806fb65c/1-data-preparation/kontrole/slownik_nazw_badan.csv) (#41) |
| odsetek pomiaru każdej cechy rok po roku (NEURO) | decyzja 6, interpretacja wyników | [`issue45_pomiar_wg_roku.csv`](https://github.com/aneurysm-risk-pu/aneurysm-data/blob/477972f3515641dcf27b3a47830fb955806fb65c/1-data-preparation/kontrole/results/issue45_pomiar_wg_roku.csv) (#45) |

Oba pliki są na gałęzi `fix/data-lk`, jeszcze niescalonej z `master`.

## Stan

- [x] Skróty 1–4 opisane na podstawie analiz ze Sprintu 6 (sprawdzone ponownie 02.12).
- [x] Decyzje przed etapem 1 (1–5) wdrożone w `1-preprocessing/preprocessing.py` (do potwierdzenia przez zespół punkt 3).
- [ ] Decyzje 6–8 przed etapem 2 i 3 podjęte przez zespół.
- [ ] Kontrole „daty badań”, „liczba badań” i „nazwy zleconych badań” policzone na prawdziwych danych (#55).