# Podsumowanie: wpływ funkcji jądra i parametrów SVM na klasyfikację

Plik jest generowany przez `klasyfikacja.py` (liczby pochodzą z ostatniego uruchomienia).

**Metodyka:** podział na trening i test w proporcji 75/25 z zachowaniem proporcji klas (random_state=42), standaryzacja cech, uzupełnienie braków medianą liczoną na danych treningowych. Kolumna CV to średnia dokładność z 5-krotnej walidacji krzyżowej na zbiorze treningowym (służy do wyboru najlepszej konfiguracji, żeby nie dobierać jej pod zbiór testowy).

## Jądra i parametry w skrócie

- **linear**: granica jest prostą (hiperpłaszczyzną). Parametr **C** to kara za błędy klasyfikacji:
  małe C daje szeroki margines i dopuszcza więcej błędów (większa regularyzacja), duże C wymusza
  poprawną klasyfikację punktów treningowych kosztem wąskiego marginesu.
- **poly**: granica jest wielomianem, a **degree** (stopień) określa jej elastyczność. Wyższy stopień
  pozwala na bardziej poszarpane granice, ale zwiększa ryzyko przeuczenia i czas uczenia. Przy
  domyślnym `coef0=0` jądro jest jednorodne: dla parzystych stopni daje tę samą odpowiedź dla punktu
  x i -x, a po standaryzacji dane są wycentrowane wokół zera, więc stopnie parzyste często wypadają
  gorzej od nieparzystych.
- **rbf** (gaussowskie): **gamma** określa zasięg wpływu pojedynczego punktu. Mała gamma daje gładką,
  prawie liniową granicę (ryzyko niedouczenia), duża gamma daje "wyspy" wokół punktów
  (ryzyko przeuczenia). **C** działa jak w jądrze liniowym.
- **sigmoid**: kształtem przypomina neuron sieci neuronowej. Jest wrażliwe na gamma i często
  słabsze od rbf, bo nie zawsze spełnia warunki poprawnego jądra.
- **Skalowanie cech** jest dla SVM konieczne (cechy o dużych liczbach zdominowałyby odległości),
  dlatego w projekcie używamy StandardScaler. Drzewa decyzyjne skalowania nie potrzebują.

## Zbiór: Pima Indians Diabetes

Dane: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv

### Wyniki

| Jądro | Parametry | Trening | Test | F1 (test) | AUC (test) | CV (5-krotna) | Czas uczenia [s] |
|---|---|---|---|---|---|---|---|
| linear | C=0.01 | 78.6% | 73.4% | 0.557 | 0.818 | 77.6% | 0.004 |
| linear | C=1 | 78.8% | 71.4% | 0.538 | 0.822 | 78.1% | 0.005 |
| linear | C=100 | 79.2% | 71.4% | 0.538 | 0.820 | 78.1% | 0.076 |
| poly | C=1, degree=2 | 73.1% | 67.2% | 0.337 | 0.572 | 67.5% | 0.005 |
| poly | C=1, degree=3 | 79.5% | 71.4% | 0.466 | 0.802 | 72.9% | 0.005 |
| poly | C=1, degree=4 | 78.5% | 68.2% | 0.408 | 0.616 | 69.3% | 0.006 |
| poly | C=1, degree=5 | 80.9% | 71.4% | 0.476 | 0.786 | 71.4% | 0.005 |
| rbf | C=1, gamma=0.001 | 69.4% | 69.8% | 0.275 | 0.808 | 65.8% | 0.005 |
| rbf | C=1, gamma=0.01 | 78.6% | 72.4% | 0.547 | 0.816 | 77.6% | 0.005 |
| rbf | C=1, gamma=0.1 | 83.9% | 73.4% | 0.585 | 0.802 | 77.8% | 0.005 |
| rbf | C=1, gamma=1 | 96.9% | 70.3% | 0.400 | 0.745 | 68.2% | 0.007 |
| rbf | C=1, gamma=10 | 100.0% | 65.1% | 0.000 | 0.672 | 65.1% | 0.008 |
| rbf | C=1, gamma=100 | 100.0% | 65.1% | 0.000 | 0.516 | 65.1% | 0.009 |
| rbf | gamma=scale, C=0.1 | 78.6% | 72.4% | 0.485 | 0.797 | 74.8% | 0.005 |
| rbf | gamma=scale, C=1 | 84.9% | 74.0% | 0.590 | 0.795 | 76.7% | 0.005 |
| rbf | gamma=scale, C=10 | 90.1% | 71.4% | 0.574 | 0.765 | 73.3% | 0.006 |
| rbf | gamma=scale, C=100 | 96.5% | 70.3% | 0.565 | 0.760 | 68.1% | 0.012 |
| sigmoid | C=1, gamma=0.001 | 64.9% | 65.1% | 0.000 | 0.809 | 65.1% | 0.004 |
| sigmoid | C=1, gamma=0.01 | 78.3% | 73.4% | 0.557 | 0.818 | 77.8% | 0.004 |
| sigmoid | C=1, gamma=0.1 | 72.0% | 71.4% | 0.574 | 0.776 | 74.5% | 0.005 |
| sigmoid | C=1, gamma=1 | 62.8% | 66.7% | 0.522 | 0.670 | 64.4% | 0.005 |

### Obserwacje

- Najlepsza konfiguracja według walidacji krzyżowej: **linear** (C=1), CV 78.1%, test 71.4%. Najsłabsza na zbiorze testowym: **sigmoid** (C=1, gamma=0.001), test 65.1%.
- Zbiór testowy ma 192 próbki, więc błąd standardowy dokładności wynosi około ±3.3 p.p. Różnice mniejsze niż to nie są istotne.
- Najlepszy wynik testowy w obrębie jądra: rbf 74.0%, linear 73.4%, sigmoid 73.4%, poly 71.4%.
- Jądro liniowe i rbf dają podobne wyniki (różnica poniżej 2 p.p.), więc granica między klasami jest w tych danych w dużej mierze liniowa.
- Wpływ gamma w jądrze rbf (C=1): przy gamma=0.001 dokładność trening/test to 69.4%/69.8%, a przy gamma=100 100.0%/65.1%. Różnica trening-test wynosi 34.9 p.p., czyli przy dużej gamma model się przeucza (zapamiętuje punkty treningowe). Najlepsze gamma w tej serii: 0.1 (test 73.4%).
- Wpływ C w jądrze rbf (gamma='scale'): C=0.1: trening 78.6%, test 72.4%; C=1: trening 84.9%, test 74.0%; C=10: trening 90.1%, test 71.4%; C=100: trening 96.5%, test 70.3%. Większe C zmniejsza regularyzację i dopasowuje model mocniej do danych treningowych.
- Wpływ stopnia wielomianu (poly, C=1): stopień 2: test 67.2% (trening 73.1%); stopień 3: test 71.4% (trening 79.5%); stopień 4: test 68.2% (trening 78.5%); stopień 5: test 71.4% (trening 80.9%).
- Wpływ C w jądrze liniowym: C=0.01: test 73.4%; C=1: test 71.4%; C=100: test 71.4%.
- Jądro sigmoid osiągnęło co najwyżej 73.4% (rbf: 74.0%) i jest wrażliwe na dobór gamma: przy najgorszej gamma wynik to 65.1%.

Wykresy: `wyniki/pima_jadra.png` (porównanie konfiguracji) oraz `wyniki/pima_granice_jader.png` (granice decyzyjne na rzucie PCA).

## Zbiór: Ionosphere

Dane: https://archive.ics.uci.edu/ml/datasets/ionosphere

### Wyniki

| Jądro | Parametry | Trening | Test | F1 (test) | AUC (test) | CV (5-krotna) | Czas uczenia [s] |
|---|---|---|---|---|---|---|---|
| linear | C=0.01 | 88.6% | 90.9% | 0.933 | 0.977 | 86.3% | 0.003 |
| linear | C=1 | 94.7% | 89.8% | 0.922 | 0.900 | 88.6% | 0.003 |
| linear | C=100 | 95.1% | 80.7% | 0.850 | 0.823 | 85.2% | 0.044 |
| poly | C=1, degree=2 | 92.0% | 83.0% | 0.882 | 0.971 | 84.4% | 0.003 |
| poly | C=1, degree=3 | 87.8% | 70.5% | 0.812 | 0.970 | 72.6% | 0.003 |
| poly | C=1, degree=4 | 87.8% | 71.6% | 0.818 | 0.960 | 72.2% | 0.003 |
| poly | C=1, degree=5 | 87.1% | 63.6% | 0.778 | 0.964 | 68.4% | 0.003 |
| rbf | C=1, gamma=0.001 | 80.2% | 76.1% | 0.842 | 0.972 | 75.7% | 0.003 |
| rbf | C=1, gamma=0.01 | 94.3% | 94.3% | 0.957 | 0.949 | 91.6% | 0.003 |
| rbf | C=1, gamma=0.1 | 98.9% | 90.9% | 0.929 | 0.956 | 95.4% | 0.003 |
| rbf | C=1, gamma=1 | 100.0% | 68.2% | 0.800 | 0.970 | 66.5% | 0.004 |
| rbf | C=1, gamma=10 | 100.0% | 63.6% | 0.778 | 0.900 | 65.0% | 0.004 |
| rbf | C=1, gamma=100 | 100.0% | 63.6% | 0.778 | 0.602 | 65.0% | 0.004 |
| rbf | gamma=scale, C=0.1 | 92.4% | 90.9% | 0.933 | 0.942 | 89.4% | 0.003 |
| rbf | gamma=scale, C=1 | 97.0% | 93.2% | 0.948 | 0.945 | 93.9% | 0.002 |
| rbf | gamma=scale, C=10 | 99.6% | 92.0% | 0.939 | 0.941 | 94.7% | 0.002 |
| rbf | gamma=scale, C=100 | 100.0% | 92.0% | 0.939 | 0.932 | 93.2% | 0.003 |
| sigmoid | C=1, gamma=0.001 | 68.8% | 63.6% | 0.778 | 0.959 | 65.0% | 0.003 |
| sigmoid | C=1, gamma=0.01 | 87.8% | 90.9% | 0.933 | 0.972 | 86.7% | 0.003 |
| sigmoid | C=1, gamma=0.1 | 69.2% | 68.2% | 0.759 | 0.679 | 71.9% | 0.003 |
| sigmoid | C=1, gamma=1 | 58.9% | 60.2% | 0.696 | 0.498 | 61.2% | 0.003 |

### Obserwacje

- Najlepsza konfiguracja według walidacji krzyżowej: **rbf** (C=1, gamma=0.1), CV 95.4%, test 90.9%. Najsłabsza na zbiorze testowym: **sigmoid** (C=1, gamma=1), test 60.2%.
- Zbiór testowy ma 88 próbek, więc błąd standardowy dokładności wynosi około ±3.1 p.p. Różnice mniejsze niż to nie są istotne.
- Najlepszy wynik testowy w obrębie jądra: rbf 94.3%, linear 90.9%, sigmoid 90.9%, poly 83.0%.
- Jądro rbf przewyższa liniowe o 3.4 p.p., więc w danych są zależności nieliniowe, które prosta granica nie opisuje.
- Wpływ gamma w jądrze rbf (C=1): przy gamma=0.001 dokładność trening/test to 80.2%/76.1%, a przy gamma=100 100.0%/63.6%. Różnica trening-test wynosi 36.4 p.p., czyli przy dużej gamma model się przeucza (zapamiętuje punkty treningowe). Najlepsze gamma w tej serii: 0.01 (test 94.3%).
- Wpływ C w jądrze rbf (gamma='scale'): C=0.1: trening 92.4%, test 90.9%; C=1: trening 97.0%, test 93.2%; C=10: trening 99.6%, test 92.0%; C=100: trening 100.0%, test 92.0%. Większe C zmniejsza regularyzację i dopasowuje model mocniej do danych treningowych.
- Wpływ stopnia wielomianu (poly, C=1): stopień 2: test 83.0% (trening 92.0%); stopień 3: test 70.5% (trening 87.8%); stopień 4: test 71.6% (trening 87.8%); stopień 5: test 63.6% (trening 87.1%).
- Wpływ C w jądrze liniowym: C=0.01: test 90.9%; C=1: test 89.8%; C=100: test 80.7%.
- Jądro sigmoid osiągnęło co najwyżej 90.9% (rbf: 94.3%) i jest wrażliwe na dobór gamma: przy najgorszej gamma wynik to 60.2%.

Wykresy: `wyniki/ionosphere_jadra.png` (porównanie konfiguracji) oraz `wyniki/ionosphere_granice_jader.png` (granice decyzyjne na rzucie PCA).

## Wnioski ogólne

1. O jakości SVM decydują zarówno rodzaj jądra, jak i jego parametry: ta sama funkcja jądra może dawać wyniki od niedouczenia do przeuczenia, zależnie od gamma, C lub stopnia.
2. Dokładność na zbiorze treningowym (czarne punkty na wykresach) rośnie wraz ze złożonością modelu, ale dokładność testowa od pewnego momentu przestaje rosnąć lub spada. Do wyboru parametrów służy walidacja krzyżowa, a nie wynik treningowy.
3. Przy małych zbiorach testowych różnice rzędu 1-2 punktów procentowych mieszczą się w błędzie pomiaru, więc nie należy z nich wyciągać mocnych wniosków.
