"""
Wczytywanie zbiorów danych do sieci neuronowych (Zadanie 5, NAI)

Opis problemu:
    Moduł pobiera i przygotowuje cztery zbiory danych używane w ćwiczeniu:
      1. Pima Indians Diabetes (z zadania 4): cukrzyca na podstawie 8 pomiarów.
      2. CIFAR10: 10 klas zwierząt i pojazdów, kolorowe obrazy 32x32.
      3. Fashion-MNIST: 10 rodzajów ubrań, obrazy w skali szarości 28x28.
      4. UCI HAR (przypadek własny): rozpoznawanie aktywności człowieka
         (chodzenie, schody, siedzenie, stanie, leżenie) na podstawie
         czujników telefonu noszonego na pasku.

    Dane pobierają się z internetu przy pierwszym uruchomieniu i zapisują
    w folderze dane/, więc kolejne uruchomienia działają bez sieci.

Linki do danych:
    - Pima Indians Diabetes:
      https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv
    - CIFAR10: https://www.cs.toronto.edu/~kriz/cifar.html
    - Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
    - UCI HAR (Human Activity Recognition Using Smartphones, 10299 próbek,
      561 cech, 6 klas, 30 osób):
      https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Autorzy:
    - Alicja Chełminiak (s29093)
    - Marceli Gosztyła (s23319)

Przygotowanie środowiska:
    1. Zainstaluj Python 3.10+
    2. cd Zadanie_5
    3. pip install -r requirements.txt
"""

import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
FOLDER_DANYCH = FOLDER / "dane"

PIMA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
HAR_STRONA = "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones"
# Adresy archiwum ZIP: pierwszy to wzorzec przycisku Download na stronie UCI, drugi to dawna ścieżka
HAR_URL_ZIP = [
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]
CIFAR_STRONA = "https://www.cs.toronto.edu/~kriz/cifar.html"
FASHION_STRONA = "https://github.com/zalandoresearch/fashion-mnist"

CECHY_PIMA = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
              "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
# W tych kolumnach zero oznacza brak pomiaru
KOLUMNY_Z_BRAKAMI_PIMA = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
KLASY_PIMA = ["brak cukrzycy", "cukrzyca"]

KLASY_CIFAR = ["samolot", "samochód", "ptak", "kot", "jeleń",
               "pies", "żaba", "koń", "statek", "ciężarówka"]
KLASY_FASHION = ["koszulka", "spodnie", "sweter", "sukienka", "płaszcz",
                 "sandał", "koszula", "sneaker", "torba", "botek"]
KLASY_HAR = ["chodzenie", "schody w górę", "schody w dół", "siedzenie", "stanie", "leżenie"]

# Średnie i odchylenia kanałów używane do normalizacji obrazów
NORM_CIFAR = ([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616])
NORM_FASHION = ([0.2860], [0.3530])


def pobierz_plik(url, plik, limit_czasu=60):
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


def wczytaj_pima():
    """Wczytuje zbiór Pima Indians Diabetes.

    Zera w kolumnach, gdzie oznaczają brak pomiaru, są zamieniane na NaN
    (uzupełnienie braków następuje później, na danych treningowych).

    Parametry:
    brak

    Zwraca:
    tuple[DataFrame, ndarray]: Cechy (8 kolumn) i klasy (0 = brak cukrzycy, 1 = cukrzyca)
    """
    plik = pobierz_plik(PIMA_URL, FOLDER_DANYCH / "pima-indians-diabetes.csv")
    ramka = pd.read_csv(plik, header=None, names=CECHY_PIMA + ["Outcome"])
    if ramka.shape[1] != 9 or ramka["Outcome"].isna().any():
        raise ValueError(f"Plik {plik} ma nieoczekiwany format. Usuń go i uruchom program ponownie.")
    X = ramka[CECHY_PIMA].copy()
    for kolumna in KOLUMNY_Z_BRAKAMI_PIMA:
        X[kolumna] = X[kolumna].replace(0, np.nan)
    return X, ramka["Outcome"].to_numpy().astype(np.int64)


def _znajdz_baze_har():
    """Szuka w folderze dane/ rozpakowanych plików zbioru HAR.

    Parametry:
    brak

    Zwraca:
    Path | None: Folder zawierający podfoldery train/ i test/ albo None, gdy nic nie znaleziono
    """
    for sciezka in FOLDER_DANYCH.rglob("X_train.txt"):
        if sciezka.parent.name == "train" and (sciezka.parent.parent / "test" / "X_test.txt").exists():
            return sciezka.parent.parent
    return None


def _pobierz_har(plik_zip):
    """Pobiera archiwum ZIP zbioru HAR, próbując kolejnych adresów.

    Parametry:
    plik_zip (Path): Docelowa ścieżka archiwum

    Zwraca:
    None

    Wyjątki:
    RuntimeError: Gdy żaden adres nie zadziałał (z instrukcją ręcznego pobrania)
    """
    for url in HAR_URL_ZIP:
        try:
            pobierz_plik(url, plik_zip)
            if zipfile.is_zipfile(plik_zip):
                return
        except (urllib.error.URLError, OSError):
            pass
        plik_zip.unlink(missing_ok=True)
    raise RuntimeError(
        "Nie udało się pobrać zbioru UCI HAR automatycznie. Pobierz go ręcznie ze strony "
        f"{HAR_STRONA} (przycisk Download), zapisz plik ZIP jako {plik_zip} i uruchom program ponownie."
    )


def _rozpakuj(plik_zip, cel):
    """Rozpakowuje archiwum, a także archiwa zagnieżdżone w środku (UCI pakuje ZIP w ZIP).

    Parametry:
    plik_zip (Path): Archiwum do rozpakowania
    cel (Path): Folder docelowy

    Zwraca:
    None
    """
    with zipfile.ZipFile(plik_zip) as archiwum:
        archiwum.extractall(cel)
    for wewnetrzny in list(cel.rglob("*.zip")):
        with zipfile.ZipFile(wewnetrzny) as archiwum:
            archiwum.extractall(wewnetrzny.parent / wewnetrzny.stem)


def wczytaj_har():
    """Wczytuje zbiór UCI HAR (rozpoznawanie aktywności ze smartfona).

    Każda próbka to 2,56-sekundowe okno sygnału z akcelerometru i żyroskopu
    opisane 561 cechami. Podział na trening (21 osób) i test (9 osób) jest
    oficjalny: osoby testowe nie występują w treningu.

    Parametry:
    brak

    Zwraca:
    dict: Klucze X_train, y_train, osoby_train, X_test, y_test, osoby_test
        (tablice numpy; klasy 0-5) oraz klasy (nazwy aktywności)
    """
    baza = _znajdz_baze_har()
    if baza is None:
        plik_zip = FOLDER_DANYCH / "UCI_HAR.zip"
        if not plik_zip.exists():
            _pobierz_har(plik_zip)
        _rozpakuj(plik_zip, FOLDER_DANYCH / "UCI_HAR")
        baza = _znajdz_baze_har()
        if baza is None:
            raise ValueError("W archiwum HAR nie znaleziono plików train/X_train.txt i test/X_test.txt")

    def cechy(sciezka):
        return pd.read_csv(sciezka, sep=r"\s+", header=None, dtype=np.float32).to_numpy()

    def liczby(sciezka):
        return np.loadtxt(sciezka, dtype=np.int64)

    return {
        "X_train": cechy(baza / "train" / "X_train.txt"),
        "y_train": liczby(baza / "train" / "y_train.txt") - 1,  # klasy 1-6 zamieniamy na 0-5
        "osoby_train": liczby(baza / "train" / "subject_train.txt"),
        "X_test": cechy(baza / "test" / "X_test.txt"),
        "y_test": liczby(baza / "test" / "y_test.txt") - 1,
        "osoby_test": liczby(baza / "test" / "subject_test.txt"),
        "klasy": KLASY_HAR,
    }


def wczytaj_cifar10():
    """Wczytuje CIFAR10 przez torchvision (przy pierwszym uruchomieniu pobiera około 170 MB).

    Parametry:
    brak

    Zwraca:
    dict: X_train, X_test (uint8, kształt N x 3 x 32 x 32), y_train, y_test (int64),
        klasy (nazwy po polsku) i norm (średnie i odchylenia kanałów)
    """
    from torchvision import datasets

    trening = datasets.CIFAR10(root=str(FOLDER_DANYCH), train=True, download=True)
    test = datasets.CIFAR10(root=str(FOLDER_DANYCH), train=False, download=True)
    return {
        "X_train": np.ascontiguousarray(trening.data.transpose(0, 3, 1, 2)),
        "y_train": np.array(trening.targets, dtype=np.int64),
        "X_test": np.ascontiguousarray(test.data.transpose(0, 3, 1, 2)),
        "y_test": np.array(test.targets, dtype=np.int64),
        "klasy": KLASY_CIFAR, "norm": NORM_CIFAR,
    }


def wczytaj_fashion_mnist():
    """Wczytuje Fashion-MNIST przez torchvision (około 30 MB).

    Parametry:
    brak

    Zwraca:
    dict: X_train, X_test (uint8, kształt N x 1 x 28 x 28), y_train, y_test (int64),
        klasy (nazwy po polsku) i norm (średnia i odchylenie)
    """
    from torchvision import datasets

    trening = datasets.FashionMNIST(root=str(FOLDER_DANYCH), train=True, download=True)
    test = datasets.FashionMNIST(root=str(FOLDER_DANYCH), train=False, download=True)
    return {
        "X_train": np.ascontiguousarray(trening.data.numpy()[:, None, :, :]),
        "y_train": trening.targets.numpy().astype(np.int64),
        "X_test": np.ascontiguousarray(test.data.numpy()[:, None, :, :]),
        "y_test": test.targets.numpy().astype(np.int64),
        "klasy": KLASY_FASHION, "norm": NORM_FASHION,
    }
