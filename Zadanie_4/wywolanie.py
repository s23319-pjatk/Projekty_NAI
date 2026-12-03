"""
Wywołanie zapisanych klasyfikatorów na własnych danych (Zadanie 4, NAI)

Opis problemu:
    Po uruchomieniu klasyfikacja.py w folderze modele/ powstają nauczone modele
    (drzewo decyzyjne i SVM) dla obu zbiorów. Ten skrypt wczytuje je i klasyfikuje
    jedną obserwację podaną w wierszu poleceń, wypisując odpowiedź obu klasyfikatorów
    wraz z prawdopodobieństwem klasy.

Autorzy:
    - Alicja Chełminiak (s29093)
    - Marceli Gosztyła (s23319)

Przygotowanie środowiska:
    1. Zainstaluj Python 3.10+
    2. cd Zadanie_4
    3. pip install -r requirements.txt
    4. Uruchom najpierw: python klasyfikacja.py   (tworzy modele)

Użycie:
    python wywolanie.py --zbior pima --cechy               # kolejność cech
    python wywolanie.py --zbior pima --wartosci 2 130 70 30 100 32 0.5 40
    python wywolanie.py --zbior ionosphere --cechy
    python wywolanie.py --zbior ionosphere --przyklad 2    # wbudowana przykładowa obserwacja nr 1-3
    python wywolanie.py --zbior ionosphere --wartosci <34 liczby w kolejności z --cechy>

    Dla zbioru Pima zero w kolumnach Glucose, BloodPressure, SkinThickness, Insulin
    i BMI oznacza brak pomiaru (zostanie uzupełnione medianą z danych treningowych).
"""

import argparse
import pickle
import sys

import pandas as pd

import zbiory

FOLDER_MODELI = zbiory.FOLDER / "modele"


def wczytaj_model(klucz, rodzaj):
    """Wczytuje zapisany model z folderu modele/.

    Parametry:
    klucz (str): Identyfikator zbioru ('pima' lub 'ionosphere')
    rodzaj (str): 'drzewo' lub 'svm'

    Zwraca:
    Pipeline: Nauczony model

    Wyjątki:
    SystemExit: Gdy pliku modelu nie ma (trzeba najpierw uruchomić klasyfikacja.py)
    """
    plik = FOLDER_MODELI / f"{klucz}_{rodzaj}.pkl"
    if not plik.exists():
        sys.exit(f"Brak modelu {plik}. Uruchom najpierw: python klasyfikacja.py --zbior {klucz}")
    with open(plik, "rb") as f:
        return pickle.load(f)


def main():
    """Klasyfikuje podaną obserwację obydwoma modelami.

    Parametry:
    brak

    Zwraca:
    None
    """
    parser = argparse.ArgumentParser(description="Wywołanie zapisanych klasyfikatorów")
    parser.add_argument("--zbior", choices=list(zbiory.ZBIORY), required=True)
    parser.add_argument("--wartosci", type=float, nargs="+",
                        help="wartości cech w kolejności z opcji --cechy")
    parser.add_argument("--przyklad", type=int, choices=[1, 2, 3],
                        help="użyj wbudowanej przykładowej obserwacji nr 1-3 zamiast --wartosci")
    parser.add_argument("--cechy", action="store_true", help="wypisz kolejność cech i zakończ")
    args = parser.parse_args()

    drzewo = wczytaj_model(args.zbior, "drzewo")
    svm = wczytaj_model(args.zbior, "svm")
    cechy = list(drzewo[0].feature_names_in_)

    if args.cechy or not (args.wartosci or args.przyklad):
        print("Kolejność cech: " + ", ".join(cechy))
        return
    if args.przyklad:
        zbior = zbiory.ZBIORY[args.zbior]()
        wartosci = zbior.przyklady.iloc[args.przyklad - 1].tolist()
        print(f"Przykład {args.przyklad}: {zbior.opisy_przykladow[args.przyklad - 1]}")
    else:
        wartosci = args.wartosci
    if len(wartosci) != len(cechy):
        sys.exit(f"Podaj {len(cechy)} wartości w kolejności: {', '.join(cechy)}")

    obserwacja = pd.DataFrame([wartosci], columns=cechy)
    obserwacja = zbiory.zera_na_braki(obserwacja, zbiory.ZERA_JAKO_BRAKI[args.zbior])
    klasy = zbiory.NAZWY_KLAS[args.zbior]

    napisy = [f"{k}={v:g}" for k, v in zip(cechy, wartosci)]
    if len(napisy) > 10:
        napisy = napisy[:8] + [f"... (+{len(napisy) - 8} cech)"]
    print("Wejście: " + ", ".join(napisy))
    for nazwa, model in (("Drzewo decyzyjne", drzewo), ("SVM", svm)):
        klasa = int(model.predict(obserwacja)[0])
        prawdopodobienstwa = model.predict_proba(obserwacja)[0]
        print(f"{nazwa}: {klasy[klasa]} "
              f"(P({klasy[0]}) = {prawdopodobienstwa[0]:.2f}, P({klasy[1]}) = {prawdopodobienstwa[1]:.2f})")


if __name__ == "__main__":
    main()
