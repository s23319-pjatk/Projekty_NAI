"""
Klasyfikacja: drzewo decyzyjne i SVM (Zadanie 4, NAI)

Opis problemu:
    Uczymy dwa klasyfikatory (drzewo decyzyjne i maszynę wektorów nośnych, SVM)
    na dwóch zbiorach danych i porównujemy ich jakość:
      - Pima Indians Diabetes: przewidywanie cukrzycy (8 cech medycznych),
      - Ionosphere: rozpoznawanie jakości odbić radarowych od jonosfery (34 cechy).
    Program wykonuje kolejno:
      1. wizualizację danych (histogramy cech, korelacje, rzut na 2 wymiary),
      2. drzewo decyzyjne: porównanie kryteriów Gini i Entropy oraz głębokości
         (tak jak w materiałach z polecenia), wybór najlepszego drzewa,
      3. SVM: porównanie jąder (linear, poly, rbf, sigmoid) z różnymi
         parametrami (C, gamma, degree), wybór najlepszej konfiguracji,
      4. metryki jakości: accuracy, precision, recall, F1, ROC-AUC,
         macierz pomyłek,
      5. wywołanie obu klasyfikatorów na przykładowych danych wejściowych,
      6. zapis wyników (wykresy, tabele, modele) oraz podsumowania wpływu
         jąder na jakość klasyfikacji (PODSUMOWANIE_JADER.md).

    Dane wejściowe przed uczeniem: zera oznaczające brak pomiaru (Pima) są
    zamieniane na braki i uzupełniane medianą wewnątrz potoku (tylko na
    danych treningowych), a dla SVM cechy są standaryzowane (SVM jest
    wrażliwy na skalę cech, drzewa nie).

Autorzy:
    - Alicja Chełminiak (s29093)
    - Marceli Gosztyła (s23319)

Przygotowanie środowiska:
    1. Zainstaluj Python 3.10+
    2. cd Zadanie_4
    3. pip install -r requirements.txt
    4. Uruchom: python klasyfikacja.py

Użycie:
    python klasyfikacja.py                    # oba zbiory, wyniki do folderu wyniki/
    python klasyfikacja.py --zbior pima       # tylko Pima
    python klasyfikacja.py --zbior ionosphere # tylko Ionosphere
    python klasyfikacja.py --pokaz            # dodatkowo pokaż wykresy w oknach
    python wywolanie.py --zbior pima --wartosci 2 130 70 30 100 32 0.5 40

Linki do danych (więcej w zbiory.py):
    - Pima: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv
    - Ionosphere: https://raw.githubusercontent.com/jbrownlee/Datasets/master/ionosphere.csv

Referencje:
    - Analysis of Depth of Entropy and GINI Index Based Decision Trees for
      Predicting Diabetes (ResearchGate, 2022)
    - Ulqinaku, Ktona: artykuł o drzewach decyzyjnych
      (https://jns.edu.al/wp-content/uploads/2024/01/M.UlqinakuA.Ktona-FINAL.pdf)
    - Dokumentacja scikit-learn: DecisionTreeClassifier, SVC
"""

import argparse
import pickle
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

if "--pokaz" not in sys.argv:
    matplotlib.use("Agg")  # tryb bez okien: wykresy tylko zapisujemy do plików
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

import zbiory

FOLDER = Path(__file__).resolve().parent
FOLDER_WYNIKOW = FOLDER / "wyniki"
FOLDER_MODELI = FOLDER / "modele"

RANDOM_STATE = 42
TEST_SIZE = 0.25
MAX_ITER_SVM = 200_000
MAX_CECH_NA_WYKRESIE = 8  # przy większej liczbie cech wykresy pokazują najważniejsze

# Konfiguracje SVM: (jądro, zmieniany parametr, jego wartości, parametry stałe).
# Dane są standaryzowane, więc gamma w zakresie 0.001-100 obejmuje i niedouczenie,
# i przeuczenie. Dla wartości 'scale' libsvm przyjmuje gamma = 1 / (liczba cech * wariancja).
UKLAD_JADER = [
    ("linear", "C", [0.01, 1, 100], {}),
    ("poly", "degree", [2, 3, 4, 5], {"C": 1}),
    ("rbf", "gamma", [0.001, 0.01, 0.1, 1, 10, 100], {"C": 1}),
    ("rbf", "C", [0.1, 1, 10, 100], {"gamma": "scale"}),
    ("sigmoid", "gamma", [0.001, 0.01, 0.1, 1], {"C": 1}),
]

# Konfiguracje pokazane na wykresie granic decyzyjnych (rzut na 2 składowe PCA)
PANELE_GRANIC = [
    ("linear", {"C": 1}),
    ("poly", {"degree": 3, "C": 1}),
    ("rbf", {"gamma": 0.1, "C": 1}),
    ("rbf", {"gamma": 1, "C": 1}),
    ("rbf", {"gamma": 10, "C": 1}),
    ("sigmoid", {"gamma": 0.1, "C": 1}),
]

KOLORY_JADER = {"linear": "tab:blue", "poly": "tab:orange", "rbf": "tab:green", "sigmoid": "tab:red"}


@dataclass
class Podzial:
    """Podział danych na część treningową i testową.

    Atrybuty:
    X_train, X_test (DataFrame): Cechy treningowe i testowe
    y_train, y_test (Series): Klasy treningowe i testowe
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def podziel(zbior):
    """Dzieli zbiór na treningowy (75%) i testowy (25%) z zachowaniem proporcji klas.

    Parametry:
    zbior (Zbior): Zbiór danych

    Zwraca:
    Podzial: Dane treningowe i testowe
    """
    return Podzial(*train_test_split(zbior.X, zbior.y, test_size=TEST_SIZE,
                                     stratify=zbior.y, random_state=RANDOM_STATE))


def zbuduj_drzewo(kryterium="gini", max_depth=None):
    """Tworzy potok: uzupełnienie braków medianą i drzewo decyzyjne.

    Parametry:
    kryterium (str): Kryterium podziału ('gini' lub 'entropy')
    max_depth (int | None): Maksymalna głębokość drzewa (None = bez ograniczenia)

    Zwraca:
    Pipeline: Nieuczony potok z drzewem decyzyjnym
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(criterion=kryterium, max_depth=max_depth,
                                         random_state=RANDOM_STATE)),
    ])


def zbuduj_svm(jadro, kalibracja=False, **parametry):
    """Tworzy potok: uzupełnienie braków, standaryzacja i SVM.

    Parametry:
    jadro (str): Funkcja jądra ('linear', 'poly', 'rbf' lub 'sigmoid')
    kalibracja (bool): Czy dodać kalibrację prawdopodobieństw (CalibratedClassifierCV),
        dzięki czemu model ma predict_proba. SVM sam z siebie zwraca tylko odległość
        od granicy decyzyjnej, a wbudowane SVC(probability=True) jest przestarzałe.
    **parametry: Parametry SVC, np. C, gamma, degree

    Zwraca:
    Pipeline: Nieuczony potok z SVM
    """
    svm = SVC(kernel=jadro, max_iter=MAX_ITER_SVM, **parametry)
    if kalibracja:
        svm = CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("skaler", StandardScaler()),
        ("model", svm),
    ])


def tekst_parametrow(parametry):
    """Zamienia słownik parametrów na czytelny tekst.

    Parametry:
    parametry (dict): Np. {'C': 1, 'gamma': 0.1}

    Zwraca:
    str: Np. 'C=1, gamma=0.1' (lub 'domyślne', gdy słownik jest pusty)
    """
    return ", ".join(f"{k}={v}" for k, v in parametry.items()) or "domyślne"


def ocen_model(model, X, y):
    """Liczy metryki jakości klasyfikacji binarnej.

    Parametry:
    model (Pipeline): Nauczony model
    X (DataFrame): Cechy
    y (Series): Prawdziwe klasy

    Zwraca:
    dict: accuracy, precision, recall, f1, roc_auc oraz macierz pomyłek
    """
    y_pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        wynik = model.predict_proba(X)[:, 1]
    else:
        wynik = model.decision_function(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, wynik),
        "macierz": confusion_matrix(y, y_pred),
    }


def walidacja(model, podzial):
    """Średnia dokładność z 5-krotnej walidacji krzyżowej na danych treningowych.

    Parametry:
    model (Pipeline): Nieuczony model
    podzial (Podzial): Dane treningowe i testowe (używane tylko treningowe)

    Zwraca:
    float: Średnia dokładność
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_score(model, podzial.X_train, podzial.y_train, cv=cv,
                           scoring="accuracy").mean()


def analiza_glebokosci(podzial, max_glebokosc=15):
    """Porównuje drzewa o różnych kryteriach (Gini, Entropy) i głębokościach.

    Parametry:
    podzial (Podzial): Dane treningowe i testowe
    max_glebokosc (int): Największa sprawdzana głębokość

    Zwraca:
    DataFrame: Kolumny kryterium, glebokosc, train_acc, cv_acc, test_acc
    """
    wiersze = []
    for kryterium in ("gini", "entropy"):
        for glebokosc in range(1, max_glebokosc + 1):
            model = zbuduj_drzewo(kryterium, glebokosc)
            cv_acc = walidacja(model, podzial)
            model.fit(podzial.X_train, podzial.y_train)
            wiersze.append({
                "kryterium": kryterium, "glebokosc": glebokosc,
                "train_acc": model.score(podzial.X_train, podzial.y_train),
                "cv_acc": cv_acc,
                "test_acc": model.score(podzial.X_test, podzial.y_test),
            })
    return pd.DataFrame(wiersze)


def porownaj_jadra(podzial):
    """Uczy SVM z różnymi jądrami i parametrami oraz zbiera wyniki.

    Parametry:
    podzial (Podzial): Dane treningowe i testowe

    Zwraca:
    DataFrame: Jedna linia na konfigurację: jądro, grupa (zmieniany parametr),
        wartość, parametry, train_acc, test_acc, test_f1, test_auc, cv_acc,
        czas_s oraz słownik parametrów (kolumna 'slownik')
    """
    wiersze = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for jadro, grupa, wartosci, stale in UKLAD_JADER:
            for wartosc in wartosci:
                parametry = {**stale, grupa: wartosc}
                model = zbuduj_svm(jadro, **parametry)
                cv_acc = walidacja(model, podzial)
                start = time.perf_counter()
                model.fit(podzial.X_train, podzial.y_train)
                czas = time.perf_counter() - start
                trening = ocen_model(model, podzial.X_train, podzial.y_train)
                test = ocen_model(model, podzial.X_test, podzial.y_test)
                wiersze.append({
                    "jadro": jadro, "grupa": grupa, "wartosc": wartosc,
                    "parametry": tekst_parametrow(parametry),
                    "train_acc": trening["accuracy"], "test_acc": test["accuracy"],
                    "test_f1": test["f1"], "test_auc": test["roc_auc"],
                    "cv_acc": cv_acc, "czas_s": czas, "slownik": parametry,
                })
    return pd.DataFrame(wiersze)


def zapisz_rysunek(fig, nazwa):
    """Zapisuje wykres do folderu wyniki/ i zamyka go (chyba że podano --pokaz).

    Parametry:
    fig (Figure): Wykres matplotlib
    nazwa (str): Nazwa pliku PNG

    Zwraca:
    None
    """
    FOLDER_WYNIKOW.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FOLDER_WYNIKOW / nazwa, dpi=120)
    if "--pokaz" not in sys.argv:
        plt.close(fig)


def rysuj_dane(zbior):
    """Rysuje wizualizacje danych: histogramy cech, korelacje i rzut na 2 wymiary.

    Parametry:
    zbior (Zbior): Zbiór danych

    Zwraca:
    None (zapisuje trzy pliki PNG w folderze wyniki/)
    """
    X, y, klasy = zbior.X, zbior.y, zbior.nazwy_klas
    korelacje = pd.concat([X, y.rename("klasa")], axis=1).corr()
    sila = korelacje["klasa"].drop("klasa").abs().dropna().sort_values(ascending=False)
    # Przy wielu cechach (np. 34) pokazujemy te najsilniej związane z klasą
    cechy = list(sila.index[:MAX_CECH_NA_WYKRESIE])
    skrot = (f" ({len(cechy)} cech najsilniej związanych z klasą, z {X.shape[1]})"
             if len(cechy) < X.shape[1] else "")

    # 1) Histogramy każdej cechy z podziałem na klasy + liczność klas
    ile = len(cechy) + 1
    kolumny = 3
    wiersze = int(np.ceil(ile / kolumny))
    fig, osie = plt.subplots(wiersze, kolumny, figsize=(13, 3.6 * wiersze))
    osie = np.atleast_1d(osie).ravel()
    for ax, cecha in zip(osie, cechy):
        for numer, nazwa in enumerate(klasy):
            ax.hist(X.loc[y == numer, cecha].dropna(), bins=20, alpha=0.6, label=nazwa)
        ax.set_title(cecha)
    ax = osie[len(cechy)]
    ax.bar(klasy, [int((y == 0).sum()), int((y == 1).sum())], color=["tab:blue", "tab:orange"])
    ax.set_title("Liczność klas")
    for ax in osie[ile:]:
        ax.axis("off")
    osie[0].legend()
    fig.suptitle(f"{zbior.nazwa}: rozkłady cech w klasach{skrot}")
    zapisz_rysunek(fig, f"{zbior.klucz}_histogramy.png")

    # 2) Macierz korelacji (wybrane cechy i klasa)
    macierz = korelacje.loc[cechy + ["klasa"], cechy + ["klasa"]]
    fig, ax = plt.subplots(figsize=(8, 7))
    obraz = ax.imshow(macierz, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(macierz)), macierz.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(macierz)), macierz.columns)
    for i in range(len(macierz)):
        for j in range(len(macierz)):
            ax.text(j, i, f"{macierz.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(obraz, ax=ax)
    ax.set_title(f"{zbior.nazwa}: korelacje{skrot}")
    zapisz_rysunek(fig, f"{zbior.klucz}_korelacje.png")

    # 3) Rzut punktów: dwie cechy najsilniej skorelowane z klasą oraz PCA
    a, b = sila.index[0], sila.index[1]
    fig, osie = plt.subplots(1, 2, figsize=(12, 5))
    for numer, nazwa in enumerate(klasy):
        maska = y == numer
        osie[0].scatter(X.loc[maska, a], X.loc[maska, b], s=14, alpha=0.6, label=nazwa)
    osie[0].set_xlabel(a)
    osie[0].set_ylabel(b)
    osie[0].set_title("Dwie cechy najsilniej związane z klasą")
    osie[0].legend()
    rzut = Pipeline([("imputer", SimpleImputer(strategy="median")), ("skaler", StandardScaler()),
                     ("pca", PCA(n_components=2))]).fit_transform(X)
    for numer, nazwa in enumerate(klasy):
        maska = (y == numer).to_numpy()
        osie[1].scatter(rzut[maska, 0], rzut[maska, 1], s=14, alpha=0.6, label=nazwa)
    osie[1].set_xlabel("składowa główna 1")
    osie[1].set_ylabel("składowa główna 2")
    osie[1].set_title("Rzut na 2 składowe główne (PCA)")
    fig.suptitle(f"{zbior.nazwa}: wizualizacja danych")
    zapisz_rysunek(fig, f"{zbior.klucz}_scatter.png")


def rysuj_glebokosc(analiza, zbior):
    """Rysuje dokładność drzewa w zależności od głębokości dla obu kryteriów.

    Parametry:
    analiza (DataFrame): Wynik funkcji analiza_glebokosci
    zbior (Zbior): Zbiór danych (do tytułu i nazwy pliku)

    Zwraca:
    None (zapisuje plik PNG)
    """
    fig, osie = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, kryterium in zip(osie, ("gini", "entropy")):
        czesc = analiza[analiza["kryterium"] == kryterium]
        ax.plot(czesc["glebokosc"], czesc["train_acc"], "o-", label="trening")
        ax.plot(czesc["glebokosc"], czesc["cv_acc"], "s--", label="walidacja krzyżowa")
        ax.plot(czesc["glebokosc"], czesc["test_acc"], "^-", label="test")
        ax.set_title(f"Kryterium: {kryterium}")
        ax.set_xlabel("maksymalna głębokość drzewa")
        ax.grid(alpha=0.3)
    osie[0].set_ylabel("dokładność")
    osie[0].legend()
    fig.suptitle(f"{zbior.nazwa}: wpływ głębokości i kryterium na drzewo decyzyjne")
    zapisz_rysunek(fig, f"{zbior.klucz}_drzewo_glebokosc.png")


def rysuj_drzewo(drzewo, zbior):
    """Rysuje strukturę nauczonego drzewa (pierwsze 3 poziomy).

    Parametry:
    drzewo (Pipeline): Nauczone drzewo decyzyjne
    zbior (Zbior): Zbiór danych (nazwy cech i klas)

    Zwraca:
    None (zapisuje plik PNG)
    """
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(drzewo.named_steps["model"], max_depth=3, feature_names=list(zbior.X.columns),
              class_names=zbior.nazwy_klas, filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title(f"{zbior.nazwa}: drzewo decyzyjne (pokazano 3 pierwsze poziomy)")
    zapisz_rysunek(fig, f"{zbior.klucz}_drzewo.png")


def rysuj_jadra(wyn, zbior):
    """Rysuje dokładność SVM dla wszystkich jąder i parametrów.

    Parametry:
    wyn (DataFrame): Wynik funkcji porownaj_jadra
    zbior (Zbior): Zbiór danych (do tytułu i nazwy pliku)

    Zwraca:
    None (zapisuje plik PNG)
    """
    etykiety = [f"{w.jadro} | {w.parametry}" for w in wyn.itertuples()]
    pozycje = np.arange(len(wyn))
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(wyn) + 1.5))
    ax.barh(pozycje, wyn["test_acc"], color=[KOLORY_JADER[j] for j in wyn["jadro"]], alpha=0.85)
    ax.scatter(wyn["train_acc"], pozycje, color="black", s=18, zorder=3, label="dokładność na treningu")
    ax.set_yticks(pozycje, etykiety, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(max(0.0, wyn["test_acc"].min() - 0.1), 1.02)
    ax.set_xlabel("dokładność na zbiorze testowym (słupki)")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(f"{zbior.nazwa}: SVM, jądra i parametry")
    zapisz_rysunek(fig, f"{zbior.klucz}_jadra.png")


def rysuj_granice_jader(podzial, zbior):
    """Rysuje granice decyzyjne SVM z różnymi jądrami na rzucie PCA (2 wymiary).

    Modele na tym wykresie są uczone na 2 składowych głównych (żeby dało się
    narysować granicę), więc ich dokładność różni się od modeli na pełnych cechach.

    Parametry:
    podzial (Podzial): Dane treningowe i testowe
    zbior (Zbior): Zbiór danych

    Zwraca:
    None (zapisuje plik PNG)
    """
    rzut = Pipeline([("imputer", SimpleImputer(strategy="median")), ("skaler", StandardScaler()),
                     ("pca", PCA(n_components=2))]).fit(podzial.X_train)
    Z_train, Z_test = rzut.transform(podzial.X_train), rzut.transform(podzial.X_test)
    y_train, y_test = podzial.y_train.to_numpy(), podzial.y_test.to_numpy()

    margines = 0.5
    x_min, x_max = Z_train[:, 0].min() - margines, Z_train[:, 0].max() + margines
    y_min, y_max = Z_train[:, 1].min() - margines, Z_train[:, 1].max() + margines
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220))

    fig, osie = plt.subplots(2, 3, figsize=(15, 9))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for ax, (jadro, parametry) in zip(osie.ravel(), PANELE_GRANIC):
            model = SVC(kernel=jadro, max_iter=MAX_ITER_SVM, **parametry).fit(Z_train, y_train)
            Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            ax.contourf(xx, yy, Z, cmap="coolwarm", alpha=0.35)
            ax.scatter(Z_train[:, 0], Z_train[:, 1], c=y_train, cmap="coolwarm", s=10, alpha=0.6)
            ax.scatter(Z_test[:, 0], Z_test[:, 1], c=y_test, cmap="coolwarm", s=22,
                       edgecolors="black", linewidth=0.6)
            ax.set_title(f"{jadro}, {tekst_parametrow(parametry)}\n"
                         f"dokładność 2D: trening {model.score(Z_train, y_train):.2f}, "
                         f"test {model.score(Z_test, y_test):.2f}", fontsize=9)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
    fig.suptitle(f"{zbior.nazwa}: granice decyzyjne SVM na rzucie PCA "
                 f"(punkty z czarną obwódką to zbiór testowy)")
    zapisz_rysunek(fig, f"{zbior.klucz}_granice_jader.png")


def rysuj_macierze(modele, podzial, zbior):
    """Rysuje macierze pomyłek wybranych modeli na zbiorze testowym.

    Parametry:
    modele (dict): Nazwa modelu -> nauczony model
    podzial (Podzial): Dane treningowe i testowe
    zbior (Zbior): Zbiór danych

    Zwraca:
    None (zapisuje plik PNG)
    """
    fig, osie = plt.subplots(1, len(modele), figsize=(5.5 * len(modele), 4.8))
    osie = np.atleast_1d(osie)
    for ax, (nazwa, model) in zip(osie, modele.items()):
        ConfusionMatrixDisplay.from_predictions(
            podzial.y_test, model.predict(podzial.X_test), display_labels=zbior.nazwy_klas,
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(nazwa, fontsize=10)
    fig.suptitle(f"{zbior.nazwa}: macierze pomyłek (zbiór testowy)")
    zapisz_rysunek(fig, f"{zbior.klucz}_macierze_pomylek.png")


def sekcja_raportu(nazwa, model, podzial, zbior):
    """Buduje tekst z metrykami modelu na danych treningowych i testowych.

    Parametry:
    nazwa (str): Nazwa modelu do nagłówka
    model (Pipeline): Nauczony model
    podzial (Podzial): Dane treningowe i testowe
    zbior (Zbior): Zbiór danych

    Zwraca:
    str: Raport tekstowy
    """
    linie = ["=" * 72, nazwa, "=" * 72]
    for etykieta, X, y in (("TRENING", podzial.X_train, podzial.y_train),
                           ("TEST", podzial.X_test, podzial.y_test)):
        m = ocen_model(model, X, y)
        linie.append(f"\n[{etykieta}] accuracy={m['accuracy']:.3f}  precision={m['precision']:.3f}  "
                     f"recall={m['recall']:.3f}  F1={m['f1']:.3f}  ROC-AUC={m['roc_auc']:.3f}")
        linie.append(classification_report(y, model.predict(X), target_names=zbior.nazwy_klas,
                                           zero_division=0))
        linie.append("Macierz pomyłek (wiersze: prawdziwa klasa, kolumny: przewidziana):")
        linie.append(str(m["macierz"]))
    return "\n".join(linie) + "\n"


def przyklady_wywolan(zbior, drzewo, svm, opis_svm):
    """Wywołuje oba klasyfikatory na przykładowych danych wejściowych.

    Parametry:
    zbior (Zbior): Zbiór danych z przykładowymi obserwacjami
    drzewo (Pipeline): Nauczone drzewo decyzyjne
    svm (Pipeline): Nauczony SVM ze skalibrowanymi prawdopodobieństwami
    opis_svm (str): Opis konfiguracji SVM do wyświetlenia

    Zwraca:
    str: Tekst z wejściami i odpowiedziami klasyfikatorów
    """
    klasy = zbior.nazwy_klas
    linie = [f"Przykładowe wywołania klasyfikatorów ({zbior.nazwa}):", ""]
    for numer, (opis, wiersz) in enumerate(zip(zbior.opisy_przykladow, zbior.przyklady.index), 1):
        obserwacja = zbior.przyklady.loc[[wiersz]]
        linie.append(f"Przykład {numer}: {opis}")
        wartosci = [f"{k}={v:.4g}" for k, v in obserwacja.iloc[0].items()]
        if len(wartosci) > 10:
            wartosci = wartosci[:8] + [f"... (+{len(wartosci) - 8} cech)"]
        linie.append("  wejście: " + ", ".join(wartosci))
        for nazwa, model in (("Drzewo decyzyjne", drzewo), (f"SVM ({opis_svm}, skalibrowane prawdopodobieństwa)", svm)):
            klasa = int(model.predict(obserwacja)[0])
            p = model.predict_proba(obserwacja)[0, 1]
            linie.append(f"  {nazwa}: {klasy[klasa]} (P({klasy[1]}) = {p:.2f})")
        linie.append("")
    return "\n".join(linie)


def odmien(n, jeden, kilka, wiele):
    """Wybiera polską formę rzeczownika po liczebniku (1 próbka, 2 próbki, 5 próbek).

    Parametry:
    n (int): Liczba
    jeden (str): Forma dla 1
    kilka (str): Forma dla liczb kończących się na 2-4 (poza 12-14)
    wiele (str): Forma dla pozostałych liczb

    Zwraca:
    str: Odpowiednia forma
    """
    if n == 1:
        return jeden
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return kilka
    return wiele


def procent(x):
    """Formatuje ułamek jako procent, np. 0.7812 -> '78.1%'.

    Parametry:
    x (float): Wartość z przedziału [0, 1]

    Zwraca:
    str: Tekst z procentem
    """
    return f"{100 * x:.1f}%"


def tabela_markdown(wyn):
    """Zamienia wyniki porównania jąder na tabelę w formacie Markdown.

    Parametry:
    wyn (DataFrame): Wynik funkcji porownaj_jadra

    Zwraca:
    str: Tabela Markdown
    """
    linie = ["| Jądro | Parametry | Trening | Test | F1 (test) | AUC (test) | CV (5-krotna) | Czas uczenia [s] |",
             "|---|---|---|---|---|---|---|---|"]
    for w in wyn.itertuples():
        linie.append(f"| {w.jadro} | {w.parametry} | {procent(w.train_acc)} | {procent(w.test_acc)} | "
                     f"{w.test_f1:.3f} | {w.test_auc:.3f} | {procent(w.cv_acc)} | {w.czas_s:.3f} |")
    return "\n".join(linie)


def obserwacje(wyn, liczba_testowych):
    """Tworzy listę obserwacji o wpływie jąder i parametrów na podstawie wyników.

    Parametry:
    wyn (DataFrame): Wynik funkcji porownaj_jadra
    liczba_testowych (int): Liczba próbek w zbiorze testowym

    Zwraca:
    list[str]: Punkty Markdown z liczbami wyliczonymi z wyników
    """
    linie = []
    najlepsza = wyn.sort_values("cv_acc", ascending=False, kind="stable").iloc[0]
    najslabsza = wyn.sort_values("test_acc").iloc[0]
    blad = np.sqrt(najlepsza.test_acc * (1 - najlepsza.test_acc) / liczba_testowych)
    linie.append(f"Najlepsza konfiguracja według walidacji krzyżowej: **{najlepsza.jadro}** "
                 f"({najlepsza.parametry}), CV {procent(najlepsza.cv_acc)}, test {procent(najlepsza.test_acc)}. "
                 f"Najsłabsza na zbiorze testowym: **{najslabsza.jadro}** ({najslabsza.parametry}), "
                 f"test {procent(najslabsza.test_acc)}.")
    linie.append(f"Zbiór testowy ma {liczba_testowych} {odmien(liczba_testowych, 'próbkę', 'próbki', 'próbek')}, "
                 f"więc błąd standardowy dokładności "
                 f"wynosi około ±{100 * blad:.1f} p.p. Różnice mniejsze niż to nie są istotne.")

    najlepsze_jadra = wyn.groupby("jadro")["test_acc"].max().sort_values(ascending=False)
    linie.append("Najlepszy wynik testowy w obrębie jądra: "
                 + ", ".join(f"{j} {procent(v)}" for j, v in najlepsze_jadra.items()) + ".")
    if "linear" in najlepsze_jadra and "rbf" in najlepsze_jadra:
        roznica = najlepsze_jadra["rbf"] - najlepsze_jadra["linear"]
        if abs(roznica) < 0.02:
            linie.append("Jądro liniowe i rbf dają podobne wyniki (różnica poniżej 2 p.p.), więc granica "
                         "między klasami jest w tych danych w dużej mierze liniowa.")
        elif roznica > 0:
            linie.append(f"Jądro rbf przewyższa liniowe o {100 * roznica:.1f} p.p., więc w danych są "
                         f"zależności nieliniowe, które prosta granica nie opisuje.")
        else:
            linie.append(f"Jądro liniowe jest lepsze od rbf o {100 * -roznica:.1f} p.p., więc dodatkowa "
                         f"elastyczność rbf nie pomaga (dane są bliskie liniowo rozdzielalnym lub zaszumione).")

    g = wyn[(wyn["jadro"] == "rbf") & (wyn["grupa"] == "gamma")].sort_values("wartosc")
    if len(g) >= 2:
        niska, wysoka = g.iloc[0], g.iloc[-1]
        luka = wysoka.train_acc - wysoka.test_acc
        zdanie = (f"Wpływ gamma w jądrze rbf (C=1): przy gamma={niska.wartosc:g} dokładność trening/test to "
                  f"{procent(niska.train_acc)}/{procent(niska.test_acc)}, a przy gamma={wysoka.wartosc:g} "
                  f"{procent(wysoka.train_acc)}/{procent(wysoka.test_acc)}")
        if luka > 0.05:
            zdanie += (f". Różnica trening-test wynosi {100 * luka:.1f} p.p., czyli przy dużej gamma model "
                       f"się przeucza (zapamiętuje punkty treningowe).")
        else:
            zdanie += ". Dla największej gamma nie widać wyraźnego przeuczenia."
        najlepsze_g = g.sort_values("test_acc", ascending=False).iloc[0]
        zdanie += f" Najlepsze gamma w tej serii: {najlepsze_g.wartosc:g} (test {procent(najlepsze_g.test_acc)})."
        linie.append(zdanie)

    c = wyn[(wyn["jadro"] == "rbf") & (wyn["grupa"] == "C")].sort_values("wartosc")
    if len(c) >= 2:
        linie.append("Wpływ C w jądrze rbf (gamma='scale'): " + "; ".join(
            f"C={w.wartosc:g}: trening {procent(w.train_acc)}, test {procent(w.test_acc)}"
            for w in c.itertuples()) + ". Większe C zmniejsza regularyzację i dopasowuje model "
            "mocniej do danych treningowych.")

    p = wyn[wyn["jadro"] == "poly"].sort_values("wartosc")
    if len(p) >= 2:
        linie.append("Wpływ stopnia wielomianu (poly, C=1): " + "; ".join(
            f"stopień {int(w.wartosc)}: test {procent(w.test_acc)} (trening {procent(w.train_acc)})"
            for w in p.itertuples()) + ".")

    lin = wyn[wyn["jadro"] == "linear"].sort_values("wartosc")
    if len(lin) >= 2:
        linie.append("Wpływ C w jądrze liniowym: " + "; ".join(
            f"C={w.wartosc:g}: test {procent(w.test_acc)}" for w in lin.itertuples()) + ".")

    s = wyn[wyn["jadro"] == "sigmoid"]
    if len(s) >= 1 and "rbf" in najlepsze_jadra:
        linie.append(f"Jądro sigmoid osiągnęło co najwyżej {procent(s['test_acc'].max())} (rbf: "
                     f"{procent(najlepsze_jadra['rbf'])}) i jest wrażliwe na dobór gamma: przy "
                     f"najgorszej gamma wynik to {procent(s['test_acc'].min())}.")
    return linie


def sekcja_podsumowania(zbior, wyn, liczba_testowych):
    """Buduje sekcję Markdown z wynikami jąder dla jednego zbioru.

    Parametry:
    zbior (Zbior): Zbiór danych
    wyn (DataFrame): Wynik funkcji porownaj_jadra
    liczba_testowych (int): Liczba próbek w zbiorze testowym

    Zwraca:
    str: Tekst Markdown
    """
    punkty = "\n".join(f"- {linia}" for linia in obserwacje(wyn, liczba_testowych))
    return (f"## Zbiór: {zbior.nazwa}\n\n"
            f"Dane: {zbior.zrodlo}\n\n"
            f"### Wyniki\n\n{tabela_markdown(wyn)}\n\n"
            f"### Obserwacje\n\n{punkty}\n\n"
            f"Wykresy: `wyniki/{zbior.klucz}_jadra.png` (porównanie konfiguracji) oraz "
            f"`wyniki/{zbior.klucz}_granice_jader.png` (granice decyzyjne na rzucie PCA).\n")


TEORIA = """## Jądra i parametry w skrócie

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
"""


def zapisz_podsumowanie():
    """Składa PODSUMOWANIE_JADER.md z sekcji zapisanych dla poszczególnych zbiorów.

    Parametry:
    brak

    Zwraca:
    None
    """
    sekcje = []
    for klucz in zbiory.ZBIORY:
        plik = FOLDER_WYNIKOW / f"{klucz}_podsumowanie_sekcja.md"
        if plik.exists():
            sekcje.append(plik.read_text(encoding="utf-8"))
    naglowek = (
        "# Podsumowanie: wpływ funkcji jądra i parametrów SVM na klasyfikację\n\n"
        "Plik jest generowany przez `klasyfikacja.py` (liczby pochodzą z ostatniego uruchomienia).\n\n"
        f"**Metodyka:** podział na trening i test w proporcji {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} "
        f"z zachowaniem proporcji klas (random_state={RANDOM_STATE}), standaryzacja cech, "
        "uzupełnienie braków medianą liczoną na danych treningowych. Kolumna CV to średnia dokładność "
        "z 5-krotnej walidacji krzyżowej na zbiorze treningowym (służy do wyboru najlepszej konfiguracji, "
        "żeby nie dobierać jej pod zbiór testowy).\n\n"
    )
    wnioski = (
        "## Wnioski ogólne\n\n"
        "1. O jakości SVM decydują zarówno rodzaj jądra, jak i jego parametry: ta sama funkcja jądra "
        "może dawać wyniki od niedouczenia do przeuczenia, zależnie od gamma, C lub stopnia.\n"
        "2. Dokładność na zbiorze treningowym (czarne punkty na wykresach) rośnie wraz ze złożonością "
        "modelu, ale dokładność testowa od pewnego momentu przestaje rosnąć lub spada. Do wyboru "
        "parametrów służy walidacja krzyżowa, a nie wynik treningowy.\n"
        "3. Przy małych zbiorach testowych różnice rzędu 1-2 punktów procentowych mieszczą się w błędzie "
        "pomiaru, więc nie należy z nich wyciągać mocnych wniosków.\n"
    )
    (FOLDER / "PODSUMOWANIE_JADER.md").write_text(
        naglowek + TEORIA + "\n" + "\n".join(sekcje) + "\n" + wnioski, encoding="utf-8")


def uruchom_dla_zbioru(klucz):
    """Wykonuje cały eksperyment dla jednego zbioru danych.

    Parametry:
    klucz (str): Identyfikator zbioru ('pima' lub 'ionosphere')

    Zwraca:
    None
    """
    zbior = zbiory.ZBIORY[klucz]()
    FOLDER_WYNIKOW.mkdir(exist_ok=True)
    FOLDER_MODELI.mkdir(exist_ok=True)
    print("=" * 72)
    print(f"ZBIÓR: {zbior.nazwa}  ({len(zbior.X)} próbek, {zbior.X.shape[1]} cech)")
    print(f"Źródło: {zbior.zrodlo}")
    print(f"Klasy: {zbior.nazwy_klas[0]}: {int((zbior.y == 0).sum())}, "
          f"{zbior.nazwy_klas[1]}: {int((zbior.y == 1).sum())}")
    print("=" * 72)

    podzial = podziel(zbior)
    print(f"Podział: trening {len(podzial.X_train)}, test {len(podzial.X_test)} próbek")

    print("\n[1/5] Wizualizacja danych...")
    rysuj_dane(zbior)

    print("[2/5] Drzewo decyzyjne: porównanie kryteriów i głębokości...")
    analiza = analiza_glebokosci(podzial)
    analiza.to_csv(FOLDER_WYNIKOW / f"{klucz}_drzewo_glebokosc.csv", index=False)
    rysuj_glebokosc(analiza, zbior)
    najlepsze = analiza.sort_values(["cv_acc", "glebokosc"], ascending=[False, True]).iloc[0]
    drzewo = zbuduj_drzewo(najlepsze["kryterium"], int(najlepsze["glebokosc"]))
    drzewo.fit(podzial.X_train, podzial.y_train)
    pelne = zbuduj_drzewo("gini", None).fit(podzial.X_train, podzial.y_train)
    opis_drzewa = f"kryterium={najlepsze['kryterium']}, max_depth={int(najlepsze['glebokosc'])}"
    print(f"      najlepsze drzewo wg walidacji krzyżowej: {opis_drzewa}")
    rysuj_drzewo(drzewo, zbior)

    print("[3/5] SVM: porównanie jąder i parametrów...")
    wyn = porownaj_jadra(podzial)
    wyn.drop(columns=["slownik"]).to_csv(FOLDER_WYNIKOW / f"{klucz}_jadra.csv", index=False)
    rysuj_jadra(wyn, zbior)
    rysuj_granice_jader(podzial, zbior)
    najlepszy_svm = wyn.sort_values("cv_acc", ascending=False, kind="stable").iloc[0]
    opis_svm = f"{najlepszy_svm['jadro']}, {najlepszy_svm['parametry']}"
    print(f"      najlepsza konfiguracja wg walidacji krzyżowej: {opis_svm}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        svm = zbuduj_svm(najlepszy_svm["jadro"], **najlepszy_svm["slownik"])
        svm.fit(podzial.X_train, podzial.y_train)
        # Ta sama konfiguracja z kalibracją prawdopodobieństw: do przykładów i zapisu modelu
        svm_proba = zbuduj_svm(najlepszy_svm["jadro"], kalibracja=True, **najlepszy_svm["slownik"])
        svm_proba.fit(podzial.X_train, podzial.y_train)

    print("[4/5] Metryki jakości klasyfikacji...")
    raport = (f"Zbiór: {zbior.nazwa}\nŹródło: {zbior.zrodlo}\n"
              f"Trening: {len(podzial.X_train)}, test: {len(podzial.X_test)} próbek\n\n")
    raport += sekcja_raportu(f"DRZEWO DECYZYJNE ({opis_drzewa})", drzewo, podzial, zbior)
    raport += "\nWażność cech w drzewie:\n"
    waznosci = pd.Series(drzewo.named_steps["model"].feature_importances_, index=zbior.X.columns)
    raport += waznosci.sort_values(ascending=False).round(3).to_string() + "\n\n"
    raport += (f"Dla porównania drzewo bez ograniczenia głębokości (gini, głębokość "
               f"{pelne.named_steps['model'].get_depth()}): dokładność trening "
               f"{pelne.score(podzial.X_train, podzial.y_train):.3f}, test "
               f"{pelne.score(podzial.X_test, podzial.y_test):.3f}.\n\n")
    raport += sekcja_raportu(f"SVM ({opis_svm})", svm, podzial, zbior)
    (FOLDER_WYNIKOW / f"{klucz}_metryki.txt").write_text(raport, encoding="utf-8")
    print(raport)
    rysuj_macierze({f"Drzewo decyzyjne\n({opis_drzewa})": drzewo, f"SVM\n({opis_svm})": svm},
                   podzial, zbior)

    print("[5/5] Wywołanie klasyfikatorów na przykładowych danych...")
    przyklady = przyklady_wywolan(zbior, drzewo, svm_proba, opis_svm)
    (FOLDER_WYNIKOW / f"{klucz}_przyklady.txt").write_text(przyklady, encoding="utf-8")
    print(przyklady)

    for nazwa, model in (("drzewo", drzewo), ("svm", svm_proba)):
        with open(FOLDER_MODELI / f"{klucz}_{nazwa}.pkl", "wb") as plik:
            pickle.dump(model, plik)
    (FOLDER_WYNIKOW / f"{klucz}_podsumowanie_sekcja.md").write_text(
        sekcja_podsumowania(zbior, wyn, len(podzial.X_test)), encoding="utf-8")


def main():
    """Parsuje argumenty wiersza poleceń i uruchamia eksperyment.

    Parametry:
    brak

    Zwraca:
    None
    """
    parser = argparse.ArgumentParser(description="Drzewo decyzyjne i SVM: klasyfikacja")
    parser.add_argument("--zbior", choices=[*zbiory.ZBIORY, "oba"], default="oba",
                        help="który zbiór przetworzyć (domyślnie oba)")
    parser.add_argument("--pokaz", action="store_true",
                        help="pokaż wykresy w oknach (domyślnie tylko zapis do wyniki/)")
    args = parser.parse_args()

    klucze = list(zbiory.ZBIORY) if args.zbior == "oba" else [args.zbior]
    for klucz in klucze:
        uruchom_dla_zbioru(klucz)
    zapisz_podsumowanie()
    print(f"Gotowe. Wykresy i tabele: {FOLDER_WYNIKOW}, podsumowanie: PODSUMOWANIE_JADER.md")
    if args.pokaz:
        plt.show()


if __name__ == "__main__":
    main()
