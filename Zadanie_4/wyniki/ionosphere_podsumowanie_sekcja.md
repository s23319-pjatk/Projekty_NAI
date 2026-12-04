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
