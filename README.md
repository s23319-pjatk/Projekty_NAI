# Projekty_NAI

Repozytorium z projektami realizowanymi na zajęciach NAI (Narzędzia Sztucznej Inteligencji), PJATK.

## Autorzy
- Alicja Chełminiak (s29093)
- Marceli Gosztyła (s23319)

## Spis zadań

| Nr | Temat | Folder | Technologia | Uruchomienie |
|----|-------|--------|-------------|--------------|
| 01 | Gra Gomoku z AI (Negamax, przycinanie alfa-beta) | [Zadanie_1](Zadanie_1/) | Python, easyAI | `python gra-gomoku.py` |
| 02 | Klimatyzacja z logiką rozmytą (symulacja na żywo) | [Zadanie_2](Zadanie_2/) | Python, scikit-fuzzy | `python klimatyzacja.py` |
| 03 | Silnik rekomendacji filmów i seriali | [Zadanie_3](Zadanie_3/) | Python | `python rekomendacje.py -u "Marceli G."` |
| 04 | Drzewo decyzyjne i SVM w klasyfikacji (Pima, Ionosphere) | [Zadanie_4](Zadanie_4/) | Python, scikit-learn | `python klasyfikacja.py` |
| 05 | Sieci neuronowe w klasyfikacji (Pima, CIFAR10, Fashion-MNIST, UCI HAR) | [Zadanie_5](Zadanie_5/) | Python, PyTorch | `python cwiczenie5.py --szybko` |

## Jak uruchomić

Wymagany jest Python 3.10+ (projekty testowane na 3.12).

```bash
git clone https://github.com/s23319-pjatk/Projekty_NAI.git
cd Projekty_NAI
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
cd Zadanie_4                       # wybrane zadanie
pip install -r requirements.txt
python klasyfikacja.py
```

Zadanie 5 wymaga PyTorch, którego instalacja jest duża (kilkaset MB). Zbiory danych do zadań 4 i 5 pobierają się
automatycznie przy pierwszym uruchomieniu.

## Struktura repozytorium
```
Projekty_NAI/
├── README.md
├── .gitignore
├── Zadanie_1/   gra Gomoku
├── Zadanie_2/   logika rozmyta
├── Zadanie_3/   silnik rekomendacji
├── Zadanie_4/   drzewo decyzyjne i SVM
└── Zadanie_5/   sieci neuronowe
```

## Uwagi
- Duże zbiory danych (np. CIFAR10) nie są w repozytorium. Skrypty pobierają je z podanych w kodzie linków.
- Dane z ankiety w zadaniu 3 są zapisane pod pseudonimami.