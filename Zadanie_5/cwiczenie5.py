"""
Sieci neuronowe w klasyfikacji (Zadanie 5, NAI): PyTorch

Opis problemu:
    Uczymy sieci neuronowe do czterech zadań klasyfikacji (framework: PyTorch):
      1. Pima Indians Diabetes (zbiór z zadania 4): sieć MLP kontra drzewo
         decyzyjne i SVM, ten sam podział danych, tabela metryk.
      2. CIFAR10 (zwierzęta i pojazdy): dwie sieci splotowe (CNN) o różnych
         rozmiarach (mała i duża) oraz porównanie wyników.
      3. Fashion-MNIST (ubrania): sieć splotowa i dla porównania MLP.
      4. Przypadek własny: rozpoznawanie aktywności człowieka (chodzenie,
         schody, siedzenie, stanie, leżenie) na podstawie czujników telefonu
         (zbiór UCI HAR). Test przeprowadzamy na osobach, których sieć nie
         widziała podczas uczenia.
    Dla każdego punktu program zapisuje logi z treningu (folder logi/),
    wykresy, macierze pomyłek i tabele wyników (folder wyniki/) oraz wagi
    nauczonych sieci (folder modele/).

Autorzy:
    - Alicja Chełminiak (s29093)
    - Marceli Gosztyła (s23319)

Przygotowanie środowiska:
    1. Zainstaluj Python 3.10+
    2. cd Zadanie_5
    3. pip install -r requirements.txt
    4. Pierwszy raz uruchom szybki test: python cwiczenie5.py --szybko
       (mały podzbiór danych i 1-3 epoki, kilka minut razem z pobraniem danych)

Użycie:
    python cwiczenie5.py                      # wszystkie punkty
    python cwiczenie5.py --punkt 1            # tylko punkt 1 (Pima)
    python cwiczenie5.py --punkt 2 --epoki 20 # CIFAR10 z 20 epokami
    python cwiczenie5.py --urzadzenie cpu     # wymuszenie procesora
    punkt: 1 = Pima, 2 = CIFAR10, 3 = Fashion-MNIST, 4 = UCI HAR

Linki do danych (więcej w zbiory.py):
    - Pima: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv
    - UCI HAR: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Referencje:
    - Artificial Neural Networks for Beginners (ResearchGate)
    - Artificial Neural Networks tutorial (ResearchGate)
    - Dokumentacja PyTorch: https://pytorch.org/docs/stable/
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # wykresy zapisujemy do plików, bez okien
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import zbiory

try:
    import sieci
except ImportError as blad:
    sys.exit(f"Nie udało się wczytać PyTorch ({blad}). Zainstaluj biblioteki poleceniem: "
             f"pip install -r requirements.txt")

FOLDER = Path(__file__).resolve().parent
FOLDER_WYNIKOW = FOLDER / "wyniki"
FOLDER_LOGOW = FOLDER / "logi"
FOLDER_MODELI = FOLDER / "modele"


def zrob_logger(nazwa):
    """Tworzy logger zapisujący komunikaty do konsoli i do pliku logi/<nazwa>.log.

    Parametry:
    nazwa (str): Nazwa loggera i pliku logu

    Zwraca:
    Logger: Skonfigurowany logger
    """
    FOLDER_LOGOW.mkdir(exist_ok=True)
    logger = logging.getLogger(nazwa)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        format_logu = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
        for uchwyt in (logging.FileHandler(FOLDER_LOGOW / f"{nazwa}.log", mode="w", encoding="utf-8"),
                       logging.StreamHandler(sys.stdout)):
            uchwyt.setFormatter(format_logu)
            logger.addHandler(uchwyt)
    return logger


def policz_metryki(y_true, y_pred, proba=None):
    """Liczy metryki klasyfikacji: accuracy, precision, recall, F1 i ROC-AUC.

    Dla dwóch klas metryki dotyczą klasy pozytywnej (1), dla większej liczby klas
    są średnimi makro (każda klasa liczy się tak samo).

    Parametry:
    y_true (ndarray): Prawdziwe klasy
    y_pred (ndarray): Przewidziane klasy
    proba (ndarray | None): Prawdopodobieństwa klas (N x liczba_klas) albo wyniki
        decyzyjne w dwóch kolumnach; None pomija ROC-AUC

    Zwraca:
    dict: Klucze accuracy, precision, recall, f1, roc_auc (NaN, gdy nie da się policzyć)
    """
    binarnie = len(np.unique(y_true)) == 2
    srednia = "binary" if binarnie else "macro"
    wynik = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=srednia, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=srednia, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=srednia, zero_division=0),
        "roc_auc": float("nan"),
    }
    if proba is not None:
        try:
            if binarnie:
                wynik["roc_auc"] = roc_auc_score(y_true, proba[:, 1])
            else:
                proba = proba.astype(np.float64)
                proba = proba / proba.sum(axis=1, keepdims=True)
                wynik["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovr")
        except ValueError:
            pass  # np. w małym podzbiorze brakuje jednej z klas
    return wynik


def formatuj(x):
    """Formatuje liczbę do tabeli (3 miejsca po przecinku, NaN jako myślnik).

    Parametry:
    x (float): Liczba

    Zwraca:
    str: Tekst do tabeli
    """
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def zapisz_tabele(wiersze, nazwa, log):
    """Zapisuje tabelę wyników do plików CSV i Markdown oraz wypisuje ją w logu.

    Parametry:
    wiersze (list[dict]): Wiersze tabeli (wartości jako tekst lub liczby)
    nazwa (str): Nazwa plików (bez rozszerzenia) w folderze wyniki/
    log (Logger): Logger

    Zwraca:
    None
    """
    FOLDER_WYNIKOW.mkdir(exist_ok=True)
    ramka = pd.DataFrame(wiersze)
    ramka.to_csv(FOLDER_WYNIKOW / f"{nazwa}.csv", index=False)
    linie = ["| " + " | ".join(ramka.columns) + " |", "|" + "---|" * len(ramka.columns)]
    for wiersz in ramka.itertuples(index=False):
        linie.append("| " + " | ".join(str(v) for v in wiersz) + " |")
    tekst = "\n".join(linie)
    (FOLDER_WYNIKOW / f"{nazwa}.md").write_text(tekst + "\n", encoding="utf-8")
    log.info("\n" + tekst)


def zapisz_rysunek(fig, nazwa):
    """Zapisuje wykres do folderu wyniki/ i zamyka go.

    Parametry:
    fig (Figure): Wykres matplotlib
    nazwa (str): Nazwa pliku PNG

    Zwraca:
    None
    """
    FOLDER_WYNIKOW.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FOLDER_WYNIKOW / nazwa, dpi=120)
    plt.close(fig)


def rysuj_krzywe(historie, nazwa_pliku, tytul):
    """Rysuje krzywe uczenia (strata i dokładność w kolejnych epokach).

    Parametry:
    historie (dict): Nazwa modelu -> historia zwrócona przez sieci.trenuj
    nazwa_pliku (str): Nazwa pliku PNG
    tytul (str): Tytuł wykresu

    Zwraca:
    None
    """
    fig, osie = plt.subplots(1, 2, figsize=(12, 4.5))
    for nazwa, h in historie.items():
        linia, = osie[0].plot(h["epoka"], h["strata_train"], label=f"{nazwa} (trening)")
        osie[0].plot(h["epoka"], h["strata_val"], "--", color=linia.get_color(), label=f"{nazwa} (walidacja)")
        linia, = osie[1].plot(h["epoka"], h["acc_train"], label=f"{nazwa} (trening)")
        osie[1].plot(h["epoka"], h["acc_val"], "--", color=linia.get_color(), label=f"{nazwa} (walidacja)")
    osie[0].set_title("Funkcja straty")
    osie[1].set_title("Dokładność")
    for ax in osie:
        ax.set_xlabel("epoka")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(tytul)
    zapisz_rysunek(fig, nazwa_pliku)


def panele_macierzy(y_true, y_pred, klasy):
    """Liczy macierz pomyłek w dwóch wersjach: liczby próbek i procenty prawdziwej klasy.

    Parametry:
    y_true (ndarray): Prawdziwe klasy
    y_pred (ndarray): Przewidziane klasy
    klasy (list[str]): Nazwy klas

    Zwraca:
    list[tuple]: Dwa panele (podtytuł, macierz, format liczb) dla rysuj_macierze
    """
    liczby = confusion_matrix(y_true, y_pred, labels=list(range(len(klasy))))
    sumy = liczby.sum(axis=1, keepdims=True)
    procenty = 100.0 * np.divide(liczby, sumy, out=np.zeros(liczby.shape, dtype=float), where=sumy > 0)
    return [("liczba próbek", liczby, "d"), ("% próbek prawdziwej klasy", procenty, ".0f")]


def rysuj_macierze(panele, klasy, nazwa_pliku, tytul):
    """Rysuje macierze pomyłek (confusion matrix) obok siebie.

    Parametry:
    panele (list[tuple]): Lista (podtytuł, macierz, format liczb)
    klasy (list[str]): Nazwy klas
    nazwa_pliku (str): Nazwa pliku PNG
    tytul (str): Tytuł wykresu

    Zwraca:
    None
    """
    n = len(klasy)
    bok = max(4.0, 0.62 * n + 2.0)
    fig, osie = plt.subplots(1, len(panele), figsize=(bok * len(panele) + 1, bok))
    osie = np.atleast_1d(osie)
    for ax, (podtytul, macierz, format_liczb) in zip(osie, panele):
        ax.imshow(macierz, cmap="Blues")
        ax.set_xticks(range(n), klasy, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n), klasy, fontsize=8)
        prog = macierz.max() / 2 if macierz.max() > 0 else 1
        for i in range(n):
            for j in range(n):
                ax.text(j, i, format(macierz[i, j], format_liczb), ha="center", va="center",
                        fontsize=7 if n > 6 else 11, color="white" if macierz[i, j] > prog else "black")
        ax.set_xlabel("przewidziana klasa")
        ax.set_ylabel("prawdziwa klasa")
        ax.set_title(podtytul, fontsize=10)
    fig.suptitle(tytul)
    zapisz_rysunek(fig, nazwa_pliku)


def loguj_klasy(y_true, y_pred, klasy, log):
    """Wypisuje w logu dokładność w każdej klasie i najczęstsze pomyłki.

    Parametry:
    y_true (ndarray): Prawdziwe klasy
    y_pred (ndarray): Przewidziane klasy
    klasy (list[str]): Nazwy klas
    log (Logger): Logger

    Zwraca:
    None
    """
    macierz = confusion_matrix(y_true, y_pred, labels=list(range(len(klasy))))
    log.info("Dokładność w poszczególnych klasach:")
    for i, nazwa in enumerate(klasy):
        suma = macierz[i].sum()
        procent = 100.0 * macierz[i, i] / suma if suma else float("nan")
        log.info(f"    {nazwa:<16} {macierz[i, i]:>5} / {suma:<5} {procent:5.1f}%")
    poza = macierz.copy()
    np.fill_diagonal(poza, 0)
    kolejnosc = np.dstack(np.unravel_index(np.argsort(-poza, axis=None), poza.shape))[0][:3]
    pomylki = [f"{klasy[i]} -> {klasy[j]} ({poza[i, j]}x)" for i, j in kolejnosc if poza[i, j] > 0]
    if pomylki:
        log.info("Najczęstsze pomyłki (prawdziwa -> przewidziana): " + "; ".join(pomylki))


def rysuj_przyklady(X, y_true, y_pred, klasy, nazwa_pliku, generator, ile=12):
    """Rysuje losowe obrazy testowe z odpowiedzią sieci (zielony tytuł = poprawna, czerwony = błąd).

    Parametry:
    X (ndarray): Obrazy uint8 o kształcie N x C x H x W
    y_true (ndarray): Prawdziwe klasy
    y_pred (ndarray): Przewidziane klasy
    klasy (list[str]): Nazwy klas
    nazwa_pliku (str): Nazwa pliku PNG
    generator (Generator): Generator losowy numpy
    ile (int): Liczba obrazów

    Zwraca:
    None
    """
    indeksy = generator.choice(len(X), size=min(ile, len(X)), replace=False)
    kolumny = 6
    wiersze = int(np.ceil(len(indeksy) / kolumny))
    fig, osie = plt.subplots(wiersze, kolumny, figsize=(2.2 * kolumny, 2.6 * wiersze))
    osie = np.atleast_1d(osie).ravel()
    for ax in osie:
        ax.axis("off")
    for ax, i in zip(osie, indeksy):
        obraz = X[i]
        if obraz.shape[0] == 1:
            ax.imshow(obraz[0], cmap="gray")
        else:
            ax.imshow(np.transpose(obraz, (1, 2, 0)))
        poprawnie = y_pred[i] == y_true[i]
        ax.set_title(f"{klasy[y_pred[i]]}\n(prawda: {klasy[y_true[i]]})", fontsize=8,
                     color="green" if poprawnie else "red")
    fig.suptitle("Przykładowe odpowiedzi sieci na obrazach testowych")
    zapisz_rysunek(fig, nazwa_pliku)


def podziel_walidacyjnie(X, y, ile_walidacyjnych, generator):
    """Losowo wydziela zbiór walidacyjny ze zbioru treningowego.

    Parametry:
    X (ndarray): Dane
    y (ndarray): Klasy
    ile_walidacyjnych (int): Liczba próbek walidacyjnych
    generator (Generator): Generator losowy numpy

    Zwraca:
    tuple: (X_train, y_train, X_val, y_val)
    """
    kolejnosc = generator.permutation(len(X))
    val, trening = kolejnosc[:ile_walidacyjnych], kolejnosc[ile_walidacyjnych:]
    return X[trening], y[trening], X[val], y[val]


def uczenie_obrazow(args, log, dane, modele, epoki, augmentacja, prefiks, nazwa_zbioru):
    """Wspólna część punktów 2 i 3: uczy podane sieci na obrazach i raportuje wyniki.

    Dla każdej sieci zapisuje wagi, macierz pomyłek i klasowe statystyki w logu,
    a na koniec krzywe uczenia, tabelę porównawczą i przykładowe odpowiedzi.

    Parametry:
    args (Namespace): Argumenty programu
    log (Logger): Logger
    dane (dict): Wynik zbiory.wczytaj_cifar10 lub wczytaj_fashion_mnist
    modele (list[tuple]): Lista (nazwa, funkcja budująca sieć, identyfikator pliku, parametry uczenia)
    epoki (int): Liczba epok
    augmentacja (bool): Czy stosować augmentację
    prefiks (str): Przedrostek nazw plików wyników (np. 'punkt2')
    nazwa_zbioru (str): Nazwa zbioru do tytułów

    Zwraca:
    None
    """
    urzadzenie = sieci.wybierz_urzadzenie(args.urzadzenie)
    generator = np.random.default_rng(args.ziarno)
    X_all, y_all, X_te, y_te = dane["X_train"], dane["y_train"], dane["X_test"], dane["y_test"]
    if args.szybko:
        podzbior = generator.permutation(len(X_all))[:4000]
        X_all, y_all, X_te, y_te = X_all[podzbior], y_all[podzbior], X_te[:1000], y_te[:1000]
    X_tr, y_tr, X_val, y_val = podziel_walidacyjnie(X_all, y_all, 500 if args.szybko else len(X_all) // 10,
                                                    generator)
    klasy = dane["klasy"]
    log.info(f"Podział: trening {len(X_tr)}, walidacja {len(X_val)}, test {len(X_te)} obrazów; "
             f"epoki: {epoki}, augmentacja: {augmentacja}, urządzenie: {urzadzenie}")

    historie, wiersze, odpowiedzi = {}, [], {}
    for nazwa, budowniczy, plik, parametry in modele:
        log.info("-" * 78)
        sieci.ustaw_ziarno(args.ziarno)
        model = budowniczy()
        historia = sieci.trenuj(model, X_tr, y_tr, X_val, y_val, epoki, urzadzenie, norm=dane["norm"],
                                augmentacja=augmentacja, logger=log, nazwa=nazwa, ziarno=args.ziarno,
                                **parametry)
        proba = sieci.przewiduj(model, X_te, urzadzenie, norm=dane["norm"])
        pred = proba.argmax(1)
        metryki = policz_metryki(y_te, pred, proba)
        log.info(f"[{nazwa}] WYNIK NA ZBIORZE TESTOWYM: accuracy {metryki['accuracy']:.4f}, "
                 f"F1 (makro) {metryki['f1']:.4f}")
        loguj_klasy(y_te, pred, klasy, log)
        rysuj_macierze(panele_macierzy(y_te, pred, klasy), klasy, f"{prefiks}_macierz_{plik}.png",
                       f"{nazwa_zbioru}: macierz pomyłek, {nazwa} (zbiór testowy)")
        sieci.zapisz_model(model, FOLDER_MODELI / f"{plik}.pt")
        historie[nazwa] = historia
        odpowiedzi[nazwa] = pred
        wiersze.append({
            "model": nazwa, "parametry": sieci.liczba_parametrow(model),
            "epoki (wykonane)": len(historia["epoka"]), "najlepsza epoka": historia["najlepsza_epoka"],
            "czas uczenia [s]": f"{historia['czas_calkowity_s']:.0f}",
            "acc walidacja": formatuj(historia["najlepszy_acc_val"]),
            "acc test": formatuj(metryki["accuracy"]), "F1 makro (test)": formatuj(metryki["f1"]),
            "ROC-AUC (test)": formatuj(metryki["roc_auc"]),
        })

    log.info("=" * 78)
    log.info(f"PORÓWNANIE MODELI: {nazwa_zbioru}")
    zapisz_tabele(wiersze, f"{prefiks}_porownanie", log)
    rysuj_krzywe(historie, f"{prefiks}_krzywe_uczenia.png", f"{nazwa_zbioru}: krzywe uczenia")
    ostatnia = modele[-1][0] if prefiks == "punkt2" else modele[0][0]
    rysuj_przyklady(X_te, y_te, odpowiedzi[ostatnia], klasy, f"{prefiks}_przyklady.png", generator)


def punkt1(args):
    """Punkt 1: Pima Indians Diabetes, sieć neuronowa kontra drzewo decyzyjne i SVM.

    Wszystkie trzy podejścia uczone są na tym samym podziale danych (75% trening,
    25% test). Sieć uczymy kilka razy z różnymi ziarnami, bo przy tak małym zbiorze
    wynik zależy od losowości, i podajemy średnią oraz odchylenie standardowe.

    Parametry:
    args (Namespace): Argumenty programu

    Zwraca:
    None
    """
    log = zrob_logger("punkt1_pima")
    log.info("PUNKT 1: Pima Indians Diabetes: sieć neuronowa kontra drzewo decyzyjne i SVM")
    log.info(f"Źródło danych: {zbiory.PIMA_URL}")
    log.info(f"Biblioteka: {sieci.wersje()}")
    urzadzenie = sieci.wybierz_urzadzenie(args.urzadzenie)
    X, y = zbiory.wczytaj_pima()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    log.info(f"Zbiór: {len(X)} próbek, {X.shape[1]} cech; trening {len(X_tr)}, test {len(X_te)}")

    # --- Podejście klasyczne: drzewo i SVM (jak w zadaniu 4), parametry dobrane walidacją krzyżową ---
    imputer = SimpleImputer(strategy="median")
    drzewo = GridSearchCV(
        Pipeline([("imputer", imputer), ("model", DecisionTreeClassifier(random_state=42))]),
        {"model__criterion": ["gini", "entropy"], "model__max_depth": list(range(1, 11))},
        cv=5, scoring="accuracy").fit(X_tr, y_tr)
    svm = GridSearchCV(
        Pipeline([("imputer", imputer), ("skaler", StandardScaler()), ("model", SVC())]),
        {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
        cv=5, scoring="accuracy").fit(X_tr, y_tr)
    log.info(f"Drzewo decyzyjne, najlepsze parametry: {drzewo.best_params_}")
    log.info(f"SVM (jądro rbf), najlepsze parametry: {svm.best_params_}")
    pred_drzewo = drzewo.predict(X_te)
    pred_svm = svm.predict(X_te)
    wynik_svm = svm.decision_function(X_te)
    m_drzewo = policz_metryki(y_te, pred_drzewo, drzewo.predict_proba(X_te))
    m_svm = policz_metryki(y_te, pred_svm, np.c_[-wynik_svm, wynik_svm])

    # --- Sieć neuronowa: te same dane po uzupełnieniu braków i standaryzacji ---
    przygotowanie = Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("skaler", StandardScaler())]).fit(X_tr)
    A_tr = przygotowanie.transform(X_tr).astype(np.float32)
    A_te = przygotowanie.transform(X_te).astype(np.float32)
    A_nn, A_val, y_nn, y_val = train_test_split(A_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=42)
    uruchomienia = 2 if args.szybko else 5
    epoki = args.epoki or (30 if args.szybko else 300)
    metryki_nn, pierwszy = [], None
    for numer in range(uruchomienia):
        log.info("-" * 78)
        ziarno = args.ziarno + numer
        sieci.ustaw_ziarno(ziarno)
        model = sieci.zbuduj_mlp(A_nn.shape[1], [32, 16], 2, dropout=0.2)
        historia = sieci.trenuj(model, A_nn, y_nn, A_val, y_val, epoki, urzadzenie, rozmiar_paczki=32,
                                lr=1e-3, waga_zaniku=1e-4, cierpliwosc=30, logger=log,
                                nazwa=f"MLP #{numer + 1}", ziarno=ziarno)
        proba = sieci.przewiduj(model, A_te, urzadzenie)
        metryki = policz_metryki(y_te, proba.argmax(1), proba)
        metryki_nn.append(metryki)
        log.info(f"[MLP #{numer + 1}] WYNIK NA ZBIORZE TESTOWYM: accuracy {metryki['accuracy']:.4f}, "
                 f"F1 {metryki['f1']:.4f}, ROC-AUC {metryki['roc_auc']:.4f}")
        if pierwszy is None:
            pierwszy = (model, historia, proba.argmax(1))

    def srednia_odchylenie(klucz):
        wartosci = np.array([m[klucz] for m in metryki_nn])
        return f"{wartosci.mean():.3f} ± {wartosci.std():.3f}"

    log.info("=" * 78)
    log.info("PORÓWNANIE NA ZBIORZE TESTOWYM (Pima)")
    wiersze = [
        {"model": "Drzewo decyzyjne", **{k: formatuj(v) for k, v in m_drzewo.items()}},
        {"model": "SVM (rbf)", **{k: formatuj(v) for k, v in m_svm.items()}},
        {"model": f"Sieć neuronowa MLP (średnia z {uruchomienia} uruchomień)",
         **{k: srednia_odchylenie(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}},
    ]
    zapisz_tabele(wiersze, "punkt1_porownanie", log)
    klasy = zbiory.KLASY_PIMA
    macierz = lambda pred: confusion_matrix(y_te, pred, labels=[0, 1])
    rysuj_macierze([("Drzewo decyzyjne", macierz(pred_drzewo), "d"), ("SVM (rbf)", macierz(pred_svm), "d"),
                    ("Sieć MLP (uruchomienie 1)", macierz(pierwszy[2]), "d")],
                   klasy, "punkt1_macierze_pomylek.png", "Pima: macierze pomyłek (zbiór testowy)")
    rysuj_krzywe({"MLP": pierwszy[1]}, "punkt1_krzywe_uczenia.png", "Pima: krzywe uczenia sieci MLP")
    sieci.zapisz_model(pierwszy[0], FOLDER_MODELI / "pima_mlp.pt")


def punkt2(args):
    """Punkt 2: CIFAR10, dwie sieci splotowe o różnych rozmiarach (mała i duża).

    Parametry:
    args (Namespace): Argumenty programu

    Zwraca:
    None
    """
    log = zrob_logger("punkt2_cifar10")
    log.info("PUNKT 2: CIFAR10: rozpoznawanie zwierząt i pojazdów, dwie wielkości sieci")
    log.info(f"Źródło danych: {zbiory.CIFAR_STRONA}")
    log.info(f"Biblioteka: {sieci.wersje()}")
    dane = zbiory.wczytaj_cifar10()
    parametry = {"rozmiar_paczki": 128, "lr": 1e-3, "waga_zaniku": 1e-4}
    modele = [("Mała CNN", sieci.zbuduj_cnn_maly_cifar, "cifar10_mala", parametry),
              ("Duża CNN", sieci.zbuduj_cnn_duzy_cifar, "cifar10_duza", parametry)]
    epoki = args.epoki or (1 if args.szybko else 15)
    uczenie_obrazow(args, log, dane, modele, epoki, True, "punkt2", "CIFAR10")


def punkt3(args):
    """Punkt 3: Fashion-MNIST, sieć splotowa i dla porównania MLP.

    Parametry:
    args (Namespace): Argumenty programu

    Zwraca:
    None
    """
    log = zrob_logger("punkt3_fashion_mnist")
    log.info("PUNKT 3: Fashion-MNIST: rozpoznawanie ubrań")
    log.info(f"Źródło danych: {zbiory.FASHION_STRONA}")
    log.info(f"Biblioteka: {sieci.wersje()}")
    dane = zbiory.wczytaj_fashion_mnist()
    parametry = {"rozmiar_paczki": 128, "lr": 1e-3, "waga_zaniku": 1e-4}
    modele = [("CNN", sieci.zbuduj_cnn_fashion, "fashion_cnn", parametry),
              ("MLP", lambda: sieci.zbuduj_mlp(784, [256, 128], 10, dropout=0.2, splaszcz=True),
               "fashion_mlp", parametry)]
    epoki = args.epoki or (1 if args.szybko else 10)
    uczenie_obrazow(args, log, dane, modele, epoki, False, "punkt3", "Fashion-MNIST")


def punkt4(args):
    """Punkt 4: rozpoznawanie aktywności człowieka z czujników telefonu (UCI HAR).

    Zbiór walidacyjny to kilka osób wydzielonych z danych treningowych, a test to
    9 osób z oficjalnego zbioru testowego, więc wynik pokazuje, jak sieć radzi sobie
    z ludźmi, których nie widziała podczas uczenia. Dla porównania uczymy też SVM.

    Parametry:
    args (Namespace): Argumenty programu

    Zwraca:
    None
    """
    log = zrob_logger("punkt4_har")
    log.info("PUNKT 4: UCI HAR: rozpoznawanie aktywności człowieka na podstawie czujników telefonu")
    log.info(f"Źródło danych: {zbiory.HAR_STRONA}")
    log.info(f"Biblioteka: {sieci.wersje()}")
    urzadzenie = sieci.wybierz_urzadzenie(args.urzadzenie)
    generator = np.random.default_rng(args.ziarno)
    dane = zbiory.wczytaj_har()
    X_all, y_all, osoby = dane["X_train"], dane["y_train"], dane["osoby_train"]
    X_te, y_te, klasy = dane["X_test"], dane["y_test"], dane["klasy"]
    if args.szybko:
        podzbior = generator.permutation(len(X_all))[:2000]
        X_all, y_all, osoby = X_all[podzbior], y_all[podzbior], osoby[podzbior]

    # Walidacja po osobach: okna jednej osoby nie mogą trafić jednocześnie do treningu i walidacji
    unikalne = np.unique(osoby)
    osoby_val = generator.choice(unikalne, size=max(1, len(unikalne) // 5), replace=False)
    maska = np.isin(osoby, osoby_val)
    skaler = StandardScaler().fit(X_all[~maska])
    A_tr = skaler.transform(X_all[~maska]).astype(np.float32)
    A_val = skaler.transform(X_all[maska]).astype(np.float32)
    A_te = skaler.transform(X_te).astype(np.float32)
    y_tr, y_val = y_all[~maska], y_all[maska]
    log.info(f"Podział: trening {len(A_tr)} okien ({len(unikalne) - len(osoby_val)} osób), walidacja "
             f"{len(A_val)} okien ({len(osoby_val)} osób), test {len(A_te)} okien "
             f"({len(np.unique(dane['osoby_test']))} osób); cech: {A_tr.shape[1]}, klas: {len(klasy)}")

    sieci.ustaw_ziarno(args.ziarno)
    model = sieci.zbuduj_mlp(A_tr.shape[1], [256, 128], len(klasy), dropout=0.3)
    epoki = args.epoki or (3 if args.szybko else 60)
    historia = sieci.trenuj(model, A_tr, y_tr, A_val, y_val, epoki, urzadzenie, rozmiar_paczki=64,
                            lr=1e-3, waga_zaniku=1e-4, cierpliwosc=10, logger=log, nazwa="MLP HAR",
                            ziarno=args.ziarno)
    proba = sieci.przewiduj(model, A_te, urzadzenie)
    pred = proba.argmax(1)
    metryki = policz_metryki(y_te, pred, proba)
    log.info(f"[MLP HAR] WYNIK NA ZBIORZE TESTOWYM (nowe osoby): accuracy {metryki['accuracy']:.4f}, "
             f"F1 (makro) {metryki['f1']:.4f}")
    loguj_klasy(y_te, pred, klasy, log)

    log.info("-" * 78)
    svm = SVC(kernel="rbf", C=10, gamma="scale").fit(A_tr, y_tr)
    pred_svm = svm.predict(A_te)
    m_svm = policz_metryki(y_te, pred_svm)
    log.info(f"[SVM rbf, punkt odniesienia] accuracy {m_svm['accuracy']:.4f}, F1 (makro) {m_svm['f1']:.4f}")

    wiersze = [
        {"model": "Sieć MLP (256-128)", "parametry": sieci.liczba_parametrow(model),
         "czas uczenia [s]": f"{historia['czas_calkowity_s']:.0f}", "accuracy": formatuj(metryki["accuracy"]),
         "precision (makro)": formatuj(metryki["precision"]), "recall (makro)": formatuj(metryki["recall"]),
         "F1 (makro)": formatuj(metryki["f1"])},
        {"model": "SVM (rbf, C=10)", "parametry": "-", "czas uczenia [s]": "-",
         "accuracy": formatuj(m_svm["accuracy"]), "precision (makro)": formatuj(m_svm["precision"]),
         "recall (makro)": formatuj(m_svm["recall"]), "F1 (makro)": formatuj(m_svm["f1"])},
    ]
    zapisz_tabele(wiersze, "punkt4_porownanie", log)
    rysuj_macierze(panele_macierzy(y_te, pred, klasy), klasy, "punkt4_macierz_pomylek.png",
                   "UCI HAR: macierz pomyłek sieci MLP (zbiór testowy, nowe osoby)")
    rysuj_krzywe({"MLP HAR": historia}, "punkt4_krzywe_uczenia.png", "UCI HAR: krzywe uczenia")
    sieci.zapisz_model(model, FOLDER_MODELI / "har_mlp.pt")

    # Wywołanie sieci na przykładowych oknach pomiarowych
    linie = ["Przykładowe wywołania sieci na losowych oknach testowych (2,56 s pomiarów z telefonu):", ""]
    for numer, i in enumerate(generator.choice(len(A_te), size=8, replace=False), 1):
        przewidziana = int(proba[i].argmax())
        linie.append(f"{numer}. prawdziwa aktywność: {klasy[y_te[i]]:<14} | sieć: {klasy[przewidziana]:<14} "
                     f"(pewność {proba[i, przewidziana]:.2f}) {'OK' if przewidziana == y_te[i] else 'BŁĄD'}")
    (FOLDER_WYNIKOW / "punkt4_przyklady.txt").write_text("\n".join(linie) + "\n", encoding="utf-8")
    log.info("\n" + "\n".join(linie))


def main():
    """Parsuje argumenty wiersza poleceń i uruchamia wybrane punkty ćwiczenia.

    Parametry:
    brak

    Zwraca:
    None
    """
    parser = argparse.ArgumentParser(description="Sieci neuronowe w klasyfikacji (PyTorch)")
    parser.add_argument("--punkt", choices=["1", "2", "3", "4", "wszystko"], default="wszystko",
                        help="1 = Pima, 2 = CIFAR10, 3 = Fashion-MNIST, 4 = UCI HAR")
    parser.add_argument("--szybko", action="store_true",
                        help="szybki test: mały podzbiór danych i 1-3 epoki")
    parser.add_argument("--epoki", type=int, help="liczba epok (zastępuje wartość domyślną punktu)")
    parser.add_argument("--urzadzenie", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="urządzenie obliczeniowe (domyślnie wybierane automatycznie)")
    parser.add_argument("--ziarno", type=int, default=42, help="ziarno generatora losowego")
    args = parser.parse_args()

    punkty = {"1": punkt1, "2": punkt2, "3": punkt3, "4": punkt4}
    wybrane = list(punkty) if args.punkt == "wszystko" else [args.punkt]
    start = time.perf_counter()
    for numer in wybrane:
        punkty[numer](args)
    print(f"\nGotowe w {time.perf_counter() - start:.0f} s. Logi: {FOLDER_LOGOW}, wyniki: {FOLDER_WYNIKOW}")


if __name__ == "__main__":
    main()
