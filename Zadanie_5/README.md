# Zadanie 5: Sieci neuronowe w klasyfikacji (PyTorch)

Cztery ćwiczenia klasyfikacji z użyciem sieci neuronowych. Framework: **PyTorch** (Python).

## Autorzy
- Alicja Chełminiak (s29093)
- Marceli Gosztyła (s23319)

## Co jest w ćwiczeniu
| Punkt | Zbiór danych | Co robimy |
|---|---|---|
| 1 | **Pima Indians Diabetes** (zbiór z zadania 4) | sieć MLP kontra drzewo decyzyjne i SVM na tym samym podziale danych; sieć uczona 5 razy z różnymi ziarnami (średnia ± odchylenie) |
| 2 | **CIFAR10** (zwierzęta i pojazdy) | **dwa rozmiary sieci splotowej**: mała (około 137 tys. parametrów) i duża (około 2,2 mln); macierze pomyłek |
| 3 | **Fashion-MNIST** (ubrania) | sieć splotowa i dla porównania MLP; macierze pomyłek |
| 4 | **UCI HAR** (przypadek własny) | rozpoznawanie aktywności człowieka (chodzenie, schody w górę i w dół, siedzenie, stanie, leżenie) na podstawie czujników telefonu; test na osobach, których sieć nie widziała |

Wymagania dodatkowe z polecenia:
- **confusion matrix:** rysowana dla wszystkich punktów (`wyniki/*macierz*.png`), w dwóch wersjach: liczby próbek i procenty prawdziwej klasy,
- **dwa rozmiary sieci:** punkt 2 (mała i duża CNN), tabela `wyniki/punkt2_porownanie.md`,
- **logi:** pliki `logi/punkt*.log` (każda epoka: strata i dokładność na treningu i walidacji, czas),
- **porównanie z poprzednim podejściem:** `wyniki/punkt1_porownanie.md` (drzewo, SVM, sieć).

## Zbiory danych (źródła)
| Punkt | Źródło |
|---|---|
| 1 | https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv |
| 2 | https://www.cs.toronto.edu/~kriz/cifar.html (pobierane przez torchvision) |
| 3 | https://github.com/zalandoresearch/fashion-mnist (pobierane przez torchvision) |
| 4 | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones (10299 próbek, 561 cech, 6 klas, 30 osób) |

Dane pobierają się automatycznie do folderu `dane/` przy pierwszym uruchomieniu. CIFAR10 waży około 170 MB,
więc **nie dodajemy folderu `dane/` do repozytorium** (dopisz `Zadanie_5/dane/` do `.gitignore`). Profesora prosimy o wykorzystanie linków powyżej oraz skryptu `zbiory.py`, który je pobiera.


## Instalacja i uruchomienie
```bash
cd Zadanie_5
pip install -r requirements.txt
python cwiczenie5.py --szybko        # najpierw szybki test (mały podzbiór, 1-3 epoki)
python cwiczenie5.py                 # wszystkie punkty (pełne uczenie)
python cwiczenie5.py --punkt 2       # tylko jeden punkt (1 = Pima, 2 = CIFAR10, 3 = Fashion, 4 = HAR)
python cwiczenie5.py --punkt 2 --epoki 25
python cwiczenie5.py --urzadzenie cpu
```
Urządzenie jest wybierane automatycznie: karta NVIDIA (cuda), GPU Apple (mps) albo procesor. Pełne uczenie
CIFAR10 na samym procesorze trwa wyraźnie dłużej niż na GPU.

## Pliki
| Plik | Zawartość |
|---|---|
| `cwiczenie5.py` | program główny: cztery punkty, metryki, wykresy, macierze pomyłek, tabele |
| `sieci.py` | cała część PyTorch: budowa sieci (MLP i CNN), pętla uczenia, przewidywanie |
| `zbiory.py` | pobieranie i wczytywanie danych (z linkami) |
| `logi/` | logi z treningu |
| `wyniki/` | wykresy, macierze pomyłek, tabele (CSV i Markdown), przykładowe odpowiedzi |
| `modele/` | wagi nauczonych sieci (`.pt`) |

## Szczegóły techniczne
- **Uczenie:** funkcja straty CrossEntropy, optymalizator Adam, współczynnik uczenia malejący według kosinusa,
  wybór wag z epoki o najlepszej dokładności walidacyjnej (zbiór testowy używany jest tylko do końcowej oceny).
- **CIFAR10:** augmentacja (odbicie poziome i przesunięcie), normalizacja kanałów, 10% zbioru treningowego jako walidacja.
- **Pima:** braki (zera w kolumnach pomiarowych) uzupełniane medianą z danych treningowych, standaryzacja;
  wczesne zatrzymanie po 30 epokach bez poprawy.
- **UCI HAR:** walidacja po osobach (okna jednej osoby nie trafiają jednocześnie do treningu i walidacji),
  test na 9 osobach z oficjalnego zbioru testowego. Dla porównania uczymy też SVM.

## Przypadek własny (punkt 4): dlaczego ten
Telefon w kieszeni mierzy przyspieszenie i obroty, a sieć na tej podstawie rozpoznaje, co robi właściciel.
To użycie sieci spoza obrazów i tekstu, z realistycznym warunkiem testu (nowi ludzie). Typowym wyzwaniem są
podobne pozycje (siedzenie i stanie) oraz trzy rodzaje chodzenia, co widać na macierzy pomyłek.

## Zrzuty ekranu
W folderze `screenshots/`: konsola z uczeniem i wynikami,
macierze pomyłek (`wyniki/punkt2_macierz_*.png`, `wyniki/punkt3_macierz_*.png`, `wyniki/punkt4_macierz_pomylek.png`),
tabele porównawcze.

## Referencje
- Artificial Neural Networks for Beginners (ResearchGate)
- Artificial Neural Networks tutorial (ResearchGate)
- Dokumentacja PyTorch: https://pytorch.org/docs/stable/
