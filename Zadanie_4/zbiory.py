"""
Wczytywanie zbiorów danych do klasyfikacji (Zadanie 4, NAI)

Opis problemu:
    Moduł pobiera i przygotowuje dwa zbiory danych, na których uczymy drzewo
    decyzyjne i SVM (klasyfikacja binarna):
      1. Pima Indians Diabetes: czy kobieta z plemienia Pima zachoruje na
         cukrzycę w ciągu 5 lat, na podstawie 8 pomiarów medycznych
         (768 próbek).
      2. Ionosphere: jakość odbić radarowych od jonosfery (dobre "g" lub złe "b")
         na podstawie 34 liczb opisujących sygnał radaru z Goose Bay w Labradorze
         (351 próbek: 225 dobrych i 126 złych).

    Pliki są pobierane z internetu przy pierwszym uruchomieniu i zapisywane
    w folderze dane/, więc kolejne uruchomienia działają bez sieci.

Linki do danych:
    - Pima Indians Diabetes (z listy standardowych zbiorów):
      https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv
      (lista zbiorów: https://machinelearningmastery.com/standard-machine-learning-datasets/)
    - Ionosphere (UCI Machine Learning Repository, Sigillito i in. 1989):
      plik CSV:      https://raw.githubusercontent.com/jbrownlee/Datasets/master/ionosphere.csv
      strona zbioru: https://archive.ics.uci.edu/ml/datasets/ionosphere

Autorzy:
    - Alicja Chełminiak (s29093)
    - Marceli Gosztyła (s23319)

Przygotowanie środowiska:
    1. Zainstaluj Python 3.10+
    2. cd Zadanie_4
    3. pip install -r requirements.txt
"""

import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
FOLDER_DANYCH = FOLDER / "dane"

PIMA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
IONOSPHERE_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/ionosphere.csv"
IONOSPHERE_STRONA = "https://archive.ics.uci.edu/ml/datasets/ionosphere"

CECHY_PIMA = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
              "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
# W tych kolumnach zero oznacza brak pomiaru (glukoza równa 0 jest niemożliwa)
KOLUMNY_Z_BRAKAMI_PIMA = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

NAZWY_KLAS = {
    "pima": ["brak cukrzycy", "cukrzyca"],
    "ionosphere": ["zła (b)", "dobra (g)"],
}
# Kolumny, w których zero należy traktować jak brak danych (też dla własnych wejść)
ZERA_JAKO_BRAKI = {"pima": KOLUMNY_Z_BRAKAMI_PIMA, "ionosphere": []}


@dataclass
class Zbior:
    """Zbiór danych gotowy do klasyfikacji.

    Atrybuty:
    klucz (str): Krótki identyfikator ('pima' lub 'ionosphere')
    nazwa (str): Nazwa zbioru do wyświetlania
    zrodlo (str): Link do danych
    X (DataFrame): Cechy (brakujące wartości to NaN)
    y (Series): Klasy zapisane jako 0 i 1
    nazwy_klas (list[str]): Nazwy klas odpowiadające 0 i 1
    przyklady (DataFrame): Kilka przykładowych obserwacji do wywołania klasyfikatorów
    opisy_przykladow (list[str]): Opisy tych obserwacji
    """

    klucz: str
    nazwa: str
    zrodlo: str
    X: pd.DataFrame
    y: pd.Series
    nazwy_klas: list
    przyklady: pd.DataFrame
    opisy_przykladow: list


def pobierz_plik(url, plik, limit_czasu=30):
    """Pobiera plik z internetu, jeśli nie ma go jeszcze na dysku.

    Parametry:
    url (str): Adres pliku
    plik (Path): Docelowa ścieżka na dysku
    limit_czasu (int): Limit czasu pobierania w sekundach

    Zwraca:
    Path: Ścieżka do pliku na dysku
    """
    if plik.exists():
        return plik
    plik.parent.mkdir(parents=True, exist_ok=True)
    zapytanie = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (projekt NAI)"})
    with urllib.request.urlopen(zapytanie, timeout=limit_czasu) as odpowiedz:
        plik.write_bytes(odpowiedz.read())
    return plik


def zera_na_braki(X, kolumny):
    """Zamienia zera w wybranych kolumnach na brakujące wartości (NaN).

    Parametry:
    X (DataFrame): Cechy
    kolumny (list[str]): Kolumny, w których zero oznacza brak pomiaru

    Zwraca:
    DataFrame: Kopia tabeli z NaN w miejscu zer
    """
    X = X.copy()
    for kolumna in kolumny:
        X[kolumna] = X[kolumna].replace(0, np.nan)
    return X


def wczytaj_pima():
    """Wczytuje zbiór Pima Indians Diabetes.

    Parametry:
    brak

    Zwraca:
    Zbior: Zbiór z 8 cechami i klasą (0 = brak cukrzycy, 1 = cukrzyca)
    """
    plik = pobierz_plik(PIMA_URL, FOLDER_DANYCH / "pima-indians-diabetes.csv")
    ramka = pd.read_csv(plik, header=None, names=CECHY_PIMA + ["Outcome"])
    if ramka.shape[1] != 9 or ramka["Outcome"].isna().any():
        raise ValueError(f"Plik {plik} ma nieoczekiwany format. Usuń go i uruchom program ponownie.")
    X = zera_na_braki(ramka[CECHY_PIMA], KOLUMNY_Z_BRAKAMI_PIMA)
    y = ramka["Outcome"].astype(int)

    # Trzy wymyślone osoby o rosnącym ryzyku (do pokazu działania klasyfikatorów)
    przyklady = pd.DataFrame(
        [[1, 90, 70, 25, 80, 24.0, 0.25, 23],
         [4, 125, 78, 30, 120, 31.5, 0.45, 38],
         [7, 170, 84, 35, 220, 38.0, 0.90, 52]],
        columns=CECHY_PIMA,
    )
    opisy = ["młoda osoba, niska glukoza, prawidłowe BMI",
             "osoba w średnim wieku, glukoza na granicy normy",
             "starsza osoba, wysoka glukoza i BMI"]
    return Zbior("pima", "Pima Indians Diabetes", PIMA_URL, X, y,
                 NAZWY_KLAS["pima"], przyklady, opisy)


def wczytaj_ionosphere():
    """Wczytuje zbiór Ionosphere (odbicia radarowe od jonosfery).

    Plik nie ma nagłówka: 34 kolumny liczbowe (17 par wartości sygnału) i klasa
    w ostatniej kolumnie ('g' = dobre odbicie, 'b' = złe). Pierwsza cecha jest
    binarna, a druga w całym zbiorze równa 0, co nie przeszkadza w uczeniu.

    Parametry:
    brak

    Zwraca:
    Zbior: Zbiór z 34 cechami (f01-f34) i klasą (0 = złe 'b', 1 = dobre 'g')
    """
    plik = pobierz_plik(IONOSPHERE_URL, FOLDER_DANYCH / "ionosphere.csv")
    ramka = pd.read_csv(plik, header=None)
    y = ramka.iloc[:, -1].astype(str).str.strip().map({"b": 0, "g": 1})
    if ramka.shape[1] != 35 or y.isna().any():
        raise ValueError(f"Plik {plik} ma nieoczekiwany format. Usuń go i uruchom program ponownie.")
    X = ramka.iloc[:, :-1].apply(pd.to_numeric)
    X.columns = [f"f{numer:02d}" for numer in range(1, X.shape[1] + 1)]

    # Przykłady wyliczone z danych: typowe odbicie każdej klasy i mediana całości
    przyklady = pd.DataFrame([X[y == 0].median(), X[y == 1].median(), X.median()])
    opisy = ["typowe złe odbicie (mediana klasy 'b')",
             "typowe dobre odbicie (mediana klasy 'g')",
             "mediana całego zbioru (przypadek graniczny)"]
    return Zbior("ionosphere", "Ionosphere", IONOSPHERE_STRONA, X, y.astype(int),
                 NAZWY_KLAS["ionosphere"], przyklady.reset_index(drop=True), opisy)


ZBIORY = {"pima": wczytaj_pima, "ionosphere": wczytaj_ionosphere}
