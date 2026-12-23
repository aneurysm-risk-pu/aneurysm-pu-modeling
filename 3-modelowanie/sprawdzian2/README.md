# Sprawdzian 2: wartość dodana badań

Czy wartości 36 badań poprawiają ranking ponad skróty, gdy metoda, populacja i wejście są te same? Zasady zapisano 14.12.2026 przed pierwszym uruchomieniem ([`docs/3-modelowanie.md`](../../docs/3-modelowanie.md#sprawdzian-2-wartość-dodana-badań), commit bc45f9a; kod 29a7d50). Sprawdzian z decyzji 7 i 8 obowiązuje bez zmian.

**Status:** wynik na foldach roboczych jest **eksploracyjny**. Pary z regresją odcinkową i XGBoostem znaliśmy już z [analizy wartości badań](../wartosc_badan/README.md). Prospektywne będą pary nowych modeli i fold testowy.

## Co porównujemy

- **Wejście:** pierwszy rekord tygodniowy pacjenta we wspólnym okresie 29.12.2019–26.12.2021.
- **Para dla każdej metody:** kontrola widzi wiek, płeć, dzień od początku okresu i 36 znaczników „zmierzono”; model widzi te same kolumny i 36 wartości badań.
- **Metody:** regresja odcinkowa i XGBoost z ustawieniami wyniku głównego. W treningu jest 51–66 widocznych chorych.
- **Pula główna:** KOR i **wszyscy chorzy** NEURO foldu oceny z oknem dat (82 chorych w czterech foldach). Dotychczasowa pula z samymi ukrytymi ma 21–30 chorych na listę.
- **Wynik główny:** średnia różnic dwóch par w oknie „co najmniej połowa”, z przedziałem z 1000 sparowanych losowań.

## Wynik

R@5% w %, średnia z 5 list ukrytych, w nawiasie 95% przedział:

| Okno, pula | Regresja: skróty | Regresja: + wartości | XGBoost: skróty | XGBoost: + wartości |
|---|---:|---:|---:|---:|
| **połowa, wszyscy chorzy (główna)** | 34,4 (24,6–43,9) | 37,3 (27,6–47,8) | 22,0 (15,1–30,2) | 33,4 (25,6–42,0) |
| połowa, ukryci chorzy | 30,1 (18,0–40,9) | 38,1 (25,8–49,7) | 21,2 (13,4–31,7) | 34,5 (22,2–46,1) |
| ścisłe okno, wszyscy chorzy | 38,8 (26,5–53,1) | 40,0 (29,4–52,7) | 21,2 (12,2–29,8) | 33,1 (24,1–42,9) |
| ścisłe okno, ukryci chorzy | 30,3 (16,1–47,2) | 35,4 (21,0–52,4) | 18,0 (7,9–29,6) | 32,6 (19,0–47,6) |

Różnica model − kontrola w p.p.:

| Okno, pula | Regresja | XGBoost | **Średnia par** | Werdykt średniej |
|---|---:|---:|---:|---|
| **połowa, wszyscy chorzy (główna)** | +2,9 (−2,4 do +9,3) | +11,5 (+4,1 do +18,5) | **+7,2 (+1,8 do +12,7)** | **wartości pomagają** |
| połowa, ukryci chorzy | +8,0 (−1,2 do +19,0) | +13,3 (+0,6 do +23,6) | +10,6 (+1,7 do +19,3) | wartości pomagają |
| ścisłe okno, wszyscy chorzy | +1,2 (−7,3 do +10,2) | +11,8 (+2,4 do +22,5) | +6,5 (−0,6 do +14,3) | nierozstrzygnięte |
| ścisłe okno, ukryci chorzy | +5,1 (−7,1 do +21,0) | +14,6 (+0,9 do +28,1) | +9,8 (−0,3 do +20,1) | nierozstrzygnięte |

[Wyniki](results/wyniki.csv) · [Różnice](results/roznice.csv) · [Liczebności](results/liczebnosci.csv)

## Jak to czytać

- **Według zapisanej reguły: „wartości pomagają”**, +7,2 p.p. (+1,8 do +12,7). Pula wszystkich chorych zwęziła przedział średniej par z ok. ±9 do ok. ±5,5 p.p.
- **Przewagę daje para XGBoost, a nie regresja.** W regresji wartości dodają +2,9 p.p. (−2,4 do +9,3). Kontrola XGBoost (22,0%) jest dużo słabsza od kontroli regresji na tych samych kolumnach (34,4%). XGBoost z wartościami (33,4%) dochodzi mniej więcej do poziomu regresji bez wartości. Część zysku XGBoosta może więc wyrównywać słabość tej metody na samych skrótach, a nie pokazywać informację niesioną przez wartości.
- **Najlepszy model w oknie** to regresja odcinkowa z wartościami (37,3%), ale ma tylko +2,9 p.p. przewagi nad własną kontrolą.
- **W ścisłym oknie** (49 chorych) średnia par jest dodatnia, ale przedział obejmuje zero.
- **Zgodność:** wyniki na dotychczasowej puli są identyczne z analizą wartości badań (8 z 8 wartości i przedziałów).
- **Ograniczenie z zapisu nadal obowiązuje:** tydzień chorego może przypadać po rozpoznaniu, więc wynik mówi o rozpoznawaniu kohorty NEURO, a nie o ryzyku.

## Odtworzenie

Z katalogu głównego, po etapach 1 i 2, z pakietami z `requirements.txt` i xgboost (lokalnie ok. 45 s):

```bash
python 3-modelowanie/sprawdzian2/tests/test_sprawdzian2.py
python 3-modelowanie/sprawdzian2/uruchom.py
```

Wyniki zbiorcze trafiają do `results/`, predykcje do `data/processed/modelowanie/sprawdzian2/` (poza gitem). Fold testowy nie bierze udziału; `jedna_wizyta.sprawdz_robocze` zatrzymuje przebieg, gdyby do niego trafił.
