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
