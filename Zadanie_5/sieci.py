"""
Sieci neuronowe w PyTorch: budowa, trening, przewidywanie (Zadanie 5, NAI)

Opis problemu:
    Moduł zawiera całą część ćwiczenia, która korzysta z PyTorch (framework
    wybrany do wszystkich punktów zadania):
      - budowę sieci: wielowarstwowy perceptron (MLP) dla danych tabelarycznych
        oraz sieci splotowe (CNN) dla obrazów w kilku rozmiarach,
      - pętlę uczenia z walidacją, harmonogramem współczynnika uczenia,
        wczesnym zatrzymaniem i przywracaniem najlepszych wag,
      - przewidywanie z prawdopodobieństwami klas.

    Dane przekazujemy jako tablice numpy: obrazy jako uint8 (N x C x H x W),
    a dane tabelaryczne jako float32. Do karty graficznej trafiają dopiero
    pojedyncze paczki (batch), więc nawet CIFAR10 nie zajmuje dużo pamięci.

Autorzy:
    - Alicja Chełminiak (s29093)
    - Marceli Gosztyła (s23319)

Przygotowanie środowiska:
    1. Zainstaluj Python 3.10+
    2. cd Zadanie_5
    3. pip install -r requirements.txt   (torch, torchvision, numpy, pandas, scikit-learn, matplotlib)

Użycie:
    Moduł jest importowany przez cwiczenie5.py i nie uruchamia się samodzielnie.

Referencje:
    - Dokumentacja PyTorch: https://pytorch.org/docs/stable/
    - Artificial Neural Networks for Beginners (ResearchGate)
    - Artificial Neural Networks tutorial (ResearchGate)
"""

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def wersje():
    """Zwraca opis wersji PyTorch do zapisania w logach.

    Parametry:
    brak

    Zwraca:
    str: Np. 'PyTorch 2.5.1'
    """
    return f"PyTorch {torch.__version__}"


def ustaw_ziarno(ziarno):
    """Ustawia ziarno generatorów losowych (powtarzalność wyników).

    Parametry:
    ziarno (int): Wartość ziarna

    Zwraca:
    None
    """
    random.seed(ziarno)
    np.random.seed(ziarno)
    torch.manual_seed(ziarno)


def wybierz_urzadzenie(nazwa="auto"):
    """Wybiera urządzenie obliczeniowe: kartę NVIDIA (cuda), GPU Apple (mps) lub procesor.

    Parametry:
    nazwa (str): 'auto', 'cpu', 'cuda' lub 'mps'

    Zwraca:
    torch.device: Wybrane urządzenie
    """
    if nazwa != "auto":
        return torch.device(nazwa)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def zbuduj_mlp(wejscie, ukryte, wyjscie, dropout=0.0, splaszcz=False):
    """Buduje wielowarstwowy perceptron (MLP).

    Parametry:
    wejscie (int): Liczba cech wejściowych (dla obrazów: liczba pikseli)
    ukryte (list[int]): Liczby neuronów w kolejnych warstwach ukrytych
    wyjscie (int): Liczba klas
    dropout (float): Prawdopodobieństwo wyłączenia neuronu (0 = bez dropoutu)
    splaszcz (bool): Czy na początku spłaszczyć obraz do wektora

    Zwraca:
    nn.Sequential: Nieuczona sieć
    """
    warstwy = [nn.Flatten()] if splaszcz else []
    poprzednia = wejscie
    for liczba in ukryte:
        warstwy += [nn.Linear(poprzednia, liczba), nn.ReLU()]
        if dropout > 0:
            warstwy.append(nn.Dropout(dropout))
        poprzednia = liczba
    warstwy.append(nn.Linear(poprzednia, wyjscie))
    return nn.Sequential(*warstwy)


def _blok_cnn(wejscie, wyjscie, dropout):
    """Blok sieci splotowej: dwa splotki z normalizacją, pooling i dropout.

    Parametry:
    wejscie (int): Liczba kanałów wejściowych
    wyjscie (int): Liczba kanałów wyjściowych
    dropout (float): Prawdopodobieństwo dropoutu po bloku

    Zwraca:
    list[nn.Module]: Warstwy bloku (zmniejszają obraz dwukrotnie)
    """
    return [
        nn.Conv2d(wejscie, wyjscie, 3, padding=1, bias=False), nn.BatchNorm2d(wyjscie), nn.ReLU(),
        nn.Conv2d(wyjscie, wyjscie, 3, padding=1, bias=False), nn.BatchNorm2d(wyjscie), nn.ReLU(),
        nn.MaxPool2d(2), nn.Dropout(dropout),
    ]


def zbuduj_cnn_maly_cifar():
    """Mała sieć splotowa dla CIFAR10 (około 137 tysięcy parametrów).

    Dwa splotki z poolingiem i niewielka część w pełni połączona.

    Parametry:
    brak

    Zwraca:
    nn.Sequential: Nieuczona sieć (wejście 3 x 32 x 32, 10 klas)
    """
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 16 x 16 x 16
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32 x 8 x 8
        nn.Flatten(), nn.Linear(32 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, 10),
    )


def zbuduj_cnn_duzy_cifar():
    """Duża sieć splotowa dla CIFAR10 (około 2,2 miliona parametrów).

    Trzy bloki po dwa splotki (64, 128 i 256 filtrów) z normalizacją wsadową
    i dropoutem, a na końcu warstwa w pełni połączona.

    Parametry:
    brak

    Zwraca:
    nn.Sequential: Nieuczona sieć (wejście 3 x 32 x 32, 10 klas)
    """
    return nn.Sequential(
        *_blok_cnn(3, 64, 0.1),      # 64 x 16 x 16
        *_blok_cnn(64, 128, 0.2),    # 128 x 8 x 8
        *_blok_cnn(128, 256, 0.3),   # 256 x 4 x 4
        nn.Flatten(), nn.Linear(256 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 10),
    )


def zbuduj_cnn_fashion():
    """Sieć splotowa dla Fashion-MNIST (dwa bloki splotowe i warstwa ukryta).

    Parametry:
    brak

    Zwraca:
    nn.Sequential: Nieuczona sieć (wejście 1 x 28 x 28, 10 klas)
    """
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),   # 32 x 14 x 14
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # 64 x 7 x 7
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
    )


def liczba_parametrow(model):
    """Zlicza uczone parametry sieci.

    Parametry:
    model (nn.Module): Sieć

    Zwraca:
    int: Liczba parametrów
    """
    return sum(p.numel() for p in model.parameters())


def zapisz_model(model, sciezka):
    """Zapisuje wagi sieci do pliku.

    Parametry:
    model (nn.Module): Sieć
    sciezka (Path | str): Ścieżka pliku (np. modele/cifar_duza.pt)

    Zwraca:
    None
    """
    sciezka = Path(sciezka)
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), sciezka)


def _przygotuj_norm(norm, urzadzenie):
    """Zamienia średnie i odchylenia kanałów na tensory gotowe do normalizacji paczki.

    Parametry:
    norm (tuple | None): (lista średnich, lista odchyleń) albo None
    urzadzenie (torch.device): Urządzenie obliczeniowe

    Zwraca:
    tuple | None: Dwa tensory o kształcie 1 x C x 1 x 1 albo None
    """
    if norm is None:
        return None
    srednia, odchylenie = norm
    ksztalt = (1, len(srednia), 1, 1)
    return (torch.tensor(srednia, dtype=torch.float32, device=urzadzenie).view(ksztalt),
            torch.tensor(odchylenie, dtype=torch.float32, device=urzadzenie).view(ksztalt))


def _paczka(X, indeksy, urzadzenie, norm_t):
    """Przygotowuje paczkę danych: kopiuje na urządzenie, skaluje obrazy do [0, 1] i normalizuje.

    Parametry:
    X (ndarray): Dane (uint8 dla obrazów, float32 dla tabel)
    indeksy (ndarray): Numery wybranych próbek
    urzadzenie (torch.device): Urządzenie obliczeniowe
    norm_t (tuple | None): Wynik funkcji _przygotuj_norm

    Zwraca:
    Tensor: Paczka float32
    """
    paczka = torch.from_numpy(X[indeksy]).to(urzadzenie)
    if paczka.dtype == torch.uint8:
        paczka = paczka.float() / 255.0
    else:
        paczka = paczka.float()
    if norm_t is not None:
        paczka = (paczka - norm_t[0]) / norm_t[1]
    return paczka


def _augmentuj(paczka):
    """Prosta augmentacja obrazów: losowe odbicie poziome i przesunięcie do 4 pikseli.

    Parametry:
    paczka (Tensor): Paczka obrazów N x C x H x W

    Zwraca:
    Tensor: Paczka o tym samym kształcie
    """
    maska = torch.rand(paczka.shape[0], device=paczka.device) < 0.5
    paczka = torch.where(maska[:, None, None, None], paczka.flip(3), paczka)
    wysokosc, szerokosc = paczka.shape[2], paczka.shape[3]
    paczka = F.pad(paczka, (4, 4, 4, 4))
    i = int(torch.randint(0, 9, (1,)).item())
    j = int(torch.randint(0, 9, (1,)).item())
    return paczka[:, :, i:i + wysokosc, j:j + szerokosc]


def _ocen(model, X, y, urzadzenie, norm_t, kryterium, rozmiar_paczki=1024):
    """Liczy stratę i dokładność modelu na zbiorze (bez uczenia).

    Parametry:
    model (nn.Module): Sieć
    X (ndarray): Dane
    y (ndarray): Prawdziwe klasy
    urzadzenie (torch.device): Urządzenie obliczeniowe
    norm_t (tuple | None): Wynik funkcji _przygotuj_norm
    kryterium (nn.Module): Funkcja straty
    rozmiar_paczki (int): Rozmiar paczki podczas oceny

    Zwraca:
    tuple[float, float]: (średnia strata, dokładność)
    """
    model.eval()
    suma_strat, trafienia = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(X), rozmiar_paczki):
            indeksy = np.arange(start, min(start + rozmiar_paczki, len(X)))
            wejscie = _paczka(X, indeksy, urzadzenie, norm_t)
            etykiety = torch.from_numpy(y[indeksy]).long().to(urzadzenie)
            wyjscie = model(wejscie)
            suma_strat += kryterium(wyjscie, etykiety).item() * len(indeksy)
            trafienia += (wyjscie.argmax(1) == etykiety).sum().item()
    return suma_strat / len(X), trafienia / len(X)


def trenuj(model, X_train, y_train, X_val, y_val, epoki, urzadzenie, rozmiar_paczki=128,
           lr=1e-3, waga_zaniku=0.0, norm=None, augmentacja=False, cierpliwosc=None,
           logger=None, nazwa="model", ziarno=0):
    """Uczy sieć (Adam, funkcja straty CrossEntropy) i wybiera najlepsze wagi według walidacji.

    Po każdej epoce liczy stratę i dokładność na treningu i walidacji, a na końcu
    przywraca wagi z epoki o najwyższej dokładności walidacyjnej.

    Parametry:
    model (nn.Module): Nieuczona sieć
    X_train (ndarray): Dane treningowe
    y_train (ndarray): Klasy treningowe (liczby całkowite)
    X_val (ndarray): Dane walidacyjne
    y_val (ndarray): Klasy walidacyjne
    epoki (int): Maksymalna liczba epok
    urzadzenie (torch.device): Urządzenie obliczeniowe
    rozmiar_paczki (int): Liczba próbek w paczce
    lr (float): Początkowy współczynnik uczenia (maleje według kosinusa do zera)
    waga_zaniku (float): Regularyzacja L2 (weight decay)
    norm (tuple | None): (średnie, odchylenia) kanałów obrazu do normalizacji
    augmentacja (bool): Czy stosować augmentację obrazów
    cierpliwosc (int | None): Po ilu epokach bez poprawy przerwać uczenie (None = nigdy)
    logger (Logger | None): Logger do zapisu postępów (domyślnie print)
    nazwa (str): Nazwa modelu w logach
    ziarno (int): Ziarno losowania kolejności próbek

    Zwraca:
    dict: Historia: listy epoka, strata_train, acc_train, strata_val, acc_val, czas_s
        oraz najlepsza_epoka, najlepszy_acc_val i czas_calkowity_s
    """
    log = logger.info if logger is not None else print
    model.to(urzadzenie)
    norm_t = _przygotuj_norm(norm, urzadzenie)
    optymalizator = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=waga_zaniku)
    harmonogram = torch.optim.lr_scheduler.CosineAnnealingLR(optymalizator, T_max=epoki)
    kryterium = nn.CrossEntropyLoss()
    generator = np.random.default_rng(ziarno)
    n = len(X_train)

    historia = {"epoka": [], "strata_train": [], "acc_train": [],
                "strata_val": [], "acc_val": [], "czas_s": []}
    najlepszy_acc, najlepsza_epoka, najlepszy_stan, bez_poprawy = -1.0, 0, None, 0
    start_calosci = time.perf_counter()
    log(f"[{nazwa}] start: {liczba_parametrow(model)} parametrów, urządzenie: {urzadzenie}, "
        f"{n} próbek treningowych, {len(X_val)} walidacyjnych")

    for epoka in range(1, epoki + 1):
        start = time.perf_counter()
        model.train()
        kolejnosc = generator.permutation(n)
        suma_strat, trafienia = 0.0, 0
        for poczatek in range(0, n, rozmiar_paczki):
            indeksy = kolejnosc[poczatek:poczatek + rozmiar_paczki]
            wejscie = _paczka(X_train, indeksy, urzadzenie, norm_t)
            if augmentacja:
                wejscie = _augmentuj(wejscie)
            etykiety = torch.from_numpy(y_train[indeksy]).long().to(urzadzenie)
            optymalizator.zero_grad()
            wyjscie = model(wejscie)
            strata = kryterium(wyjscie, etykiety)
            strata.backward()
            optymalizator.step()
            suma_strat += strata.item() * len(indeksy)
            trafienia += (wyjscie.argmax(1) == etykiety).sum().item()
        harmonogram.step()

        strata_val, acc_val = _ocen(model, X_val, y_val, urzadzenie, norm_t, kryterium)
        czas = time.perf_counter() - start
        historia["epoka"].append(epoka)
        historia["strata_train"].append(suma_strat / n)
        historia["acc_train"].append(trafienia / n)
        historia["strata_val"].append(strata_val)
        historia["acc_val"].append(acc_val)
        historia["czas_s"].append(czas)
        log(f"[{nazwa}] epoka {epoka:>3}/{epoki}  strata {suma_strat / n:.4f}  acc {trafienia / n:.4f}  |  "
            f"walidacja: strata {strata_val:.4f}  acc {acc_val:.4f}  ({czas:.1f} s)")

        if acc_val > najlepszy_acc:
            najlepszy_acc, najlepsza_epoka, bez_poprawy = acc_val, epoka, 0
            najlepszy_stan = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bez_poprawy += 1
            if cierpliwosc is not None and bez_poprawy >= cierpliwosc:
                log(f"[{nazwa}] wczesne zatrzymanie: brak poprawy walidacji od {cierpliwosc} epok")
                break

    model.load_state_dict(najlepszy_stan)
    historia["najlepsza_epoka"] = najlepsza_epoka
    historia["najlepszy_acc_val"] = najlepszy_acc
    historia["czas_calkowity_s"] = time.perf_counter() - start_calosci
    log(f"[{nazwa}] koniec: najlepsza epoka {najlepsza_epoka}, dokładność walidacyjna {najlepszy_acc:.4f}, "
        f"czas {historia['czas_calkowity_s']:.1f} s")
    return historia


def przewiduj(model, X, urzadzenie, norm=None, rozmiar_paczki=1024):
    """Zwraca prawdopodobieństwa klas dla wszystkich próbek.

    Parametry:
    model (nn.Module): Nauczona sieć
    X (ndarray): Dane
    urzadzenie (torch.device): Urządzenie obliczeniowe
    norm (tuple | None): (średnie, odchylenia) kanałów obrazu do normalizacji
    rozmiar_paczki (int): Rozmiar paczki

    Zwraca:
    ndarray: Tablica N x liczba_klas z prawdopodobieństwami (softmax)
    """
    model.to(urzadzenie)
    model.eval()
    norm_t = _przygotuj_norm(norm, urzadzenie)
    wyniki = []
    with torch.no_grad():
        for start in range(0, len(X), rozmiar_paczki):
            indeksy = np.arange(start, min(start + rozmiar_paczki, len(X)))
            wejscie = _paczka(X, indeksy, urzadzenie, norm_t)
            wyniki.append(torch.softmax(model(wejscie), dim=1).cpu().numpy())
    return np.concatenate(wyniki)
