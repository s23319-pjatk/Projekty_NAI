"""
Przygotowanie danych do silnika rekomendacji (Zadanie3, NAI)

opis Problemu:
Ankieta z ocenami filmów i seriali jest "szerokim" arkuszem Excela: w każdym wierszu jest jedna osoba,
a po jej imieniu następują kolejne pary "tytuł, ocena" (skala 1-10).
Silnik rekomendacji potrzebuje prostego słownika {osoba: {tytuł: ocena}}, dlatego ten skrypt:
      1. Wczytuje arkusz i zmienia pary "tytuł, ocena" na słownik,
      2. Czyści tytuły (spacje, cudzysłowy, tytuł liczbowy "1690" zapisany przez Excela jako liczba),
      3. Scala warianty zaopisu tego samego tytułu (wielkość liter, "&" / "i", literówki, polska i angielska wersja nazwy),
         bo bez tego te same filmy liczyły by się jako różne i osoby miały y mniej wspólnych filmów,
      4. Łączy podwójne wpisy tej samej osoby uśredniając ich oceny,
      5. Zastępuje imiona i nazwiska pseudonimami "Imię N." (dane trafiają do publicznego repozytorium), chyba że podano --pełne nazwy,
      6. Zapisuje wynik do pliku JSON.

Autotrzy:
 - Alicja Chełminiak (s29093)
 - Marceli Gosztyła (s23319)

 Przygotowanie środowiska:
      1. Zainstaluj Python 3.10+
      2. cd Zadanie_3
      3. pip install -r requirements.txt (tylko openpyxl, do czytania Excela)

Użycie:
      python przygotuj_dane.py                      # tebela_oceny.xlsx -> dane/oceny.json
      python przygotuj_dane.py --wejscie inny.xlsx --wyjscie dane/oceny.json
      python przygotuj_dane.py --pelne-nazwy        # bez pseudonimizacji
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import openpyxl

FOLDER = Path(__file__).resolve().parent

# Ręcznie ustallone warianty tytulow: klucz to znormalizowany zapis wariantu
# (patrz normalizuj), wartość to docelowy tytuł. Zwykłe różnice w wielkości
# liter i znakach interpunkcyjnych scalają się automatycznie i nie muszą tu być wpisane.
ALIASY = {
    "interstelar": "Interstellar",
    "forest gump": "Forrest Gump",
    "kampania braci": "Kompania Braci",
    "johny wick": "John Wick",
    "list do m": "Listy do M.",
    "list do m 2": "Listy do M. 2",
    "project hail mary": "Projekt Hail Mary",
    "hail mary": "Projekt Hail Mary",
    "dwunastu gniewnych": "Dwunastu gniewnych ludzi",
    "lotr return of the king": "Władca Pierścieni: Powrót Króla",
    "martian": "Marsjanin",
    "idiocracy": "Idiokracja",
    "grand budapest": "Grand Budapest Hotel",
    "better call saul": "Zadzwoń do Saula",
    "rycerz 7 królestw": "Rycerz siedmiu królestw",
    "diuna 2": "Diuna: Część druga",
    "diuna część druga": "Diuna: Część druga",
    "a minecraft movie": "Minecraft: Film",
    "f1": "F1: Film",
    "spider man brand new day": "Spider-Man: Całkiem nowy dzień",
    "star wars return of the sith": "Star Wars: Zemsta Sithów",
    "warcraft": "Warcraft: Początek",
    "home alone": "Kevin sam w domu",
    "la casa de papel": "Dom z papieru",
    "her": "Ona",
    "miasteczko south park": "South Park",
    "the odyssey": "Odyseja",
    "everything evryehere all at once": "Everything Everywhere All at Once",
}

# Poprawki pisowni imion w arkuszu (przed pseudonimizacją)
POPRAWKI_IMION = {"Pawel": "Paweł"}

def normalizuj (tytul):
    """Zamienia tytuł na klucz porównawczy: małe litery, bez interpunkcji.

    Parametry:
    tytuł (str): Tytuł filmu lub serialu

    Zwraca:
    str: Znormalizowany klucz, np. 'Rick & Morty' -> 'rick i morty'
    """
    klucz = tytul.lower().replace("&", " i ")
    klucz = re.sub(r"\band\b", " i ", klucz)
    klucz = re.sub(r"[^\w]+", " ", klucz)
    return klucz.strip()

def wyczysc_tytul(wartosc):
    """Czyści tytuł wczytany z komórki arkusza.

    Parametry:\
        wartosc (str | int | float): Zawartość komórki z tytułem

    Zwraca:\
        str: Tytuł bez twardych spacji, zbędnych odstępów i dudzysłowów na brzegach
    """
    # Excel zamienił serial "1670" na liczbę, a my potrzebujemy tekstu
    if isinstance(wartosc, float) and wartosc.is_integer():
        wartosc = int(wartosc)
        tytul = str(wartosc).replace("\xa0", " ")
        tytul = re.sub(r"\s+", " ", tytul).strip()
        return tytul.strip("\u201c\u201d\"'\u201e ")


def pseudonim(imie_nazwisko):
    """Zamienia imię i nazwisko na pseudonim w postaci 'Imię N.'.

    Parametry:
    imie_nazwisko (str): Pełne dane osoby z arkusza

    Zwraca:
    str: Np. 'Marceli Gosztyła' -> 'Marceli G.'
    """
    czesci = imie_nazwisko.split()
    imie = POPRAWKI_IMION.get(czesci[0], czesci[0])
    if len(czesci) == 1:
        return imie
    return f"{imie} {czesci[1][0].upper()}."


def wczytaj_arkusz(sciezka):
    """Wczytuje arkusz i zamienia każdy wiersz na listę par (tytuł, ocena).

    Parametry:
    sciezka (Path): Ścieżka do pliku .xlsx

    Zwraca:
    tuple[list, list]: (osoby, ostrzezenia), gdzie osoby to lista krotek
        (nazwa, [(tytuł, ocena), ...]), a ostrzezenia to teksty o pominiętych
        komórkach
    """
    arkusz = openpyxl.load_workbook(sciezka, data_only=True).active
    osoby, ostrzezenia = [], []
    # Pierwszy wiersz zawiera tylko nagłówek ("Oceny (1 słaby - 10 doskonały)")
    for wiersz in arkusz.iter_rows(min_row=2, values_only=True):
        if wiersz[0] is None:
            continue
        nazwa = str(wiersz[0]).strip()
        komorki = wiersz[1:]
        pary = []
        for i in range(0, len(komorki) - 1, 2):
            tytul, ocena = komorki[i], komorki[i + 1]
            if tytul is None and ocena is None:
                continue
            if tytul is None or not isinstance(ocena, (int, float)):
                ostrzezenia.append(f"{nazwa}: pominięto parę ({tytul!r}, {ocena!r})")
                continue
            if not 1 <= ocena <= 10:
                ostrzezenia.append(f"{nazwa}: ocena poza skalą 1-10 dla {tytul!r}: {ocena}")
                continue
            pary.append((wyczysc_tytul(tytul), float(ocena)))
        osoby.append((nazwa, pary))
    return osoby, ostrzezenia


def scal_tytuly(osoby):
    """Scala warianty tytułów i podwójne wpisy, budując słownik ocen.

    Parametry:
    osoby (list): Wynik funkcji wczytaj_arkusz (pierwszy element)

    Zwraca:
    tuple[dict, list]: (dane, raport), gdzie dane to {osoba: {tytuł: ocena}},
        a raport to lista komunikatów o scaleniach i duplikatach
    """
    nadpisania = {normalizuj(cel): cel for cel in ALIASY.values()}
    warianty = defaultdict(lambda: defaultdict(int))  # klucz -> wariant zapisu -> liczba
    oceny_osob = []
    for nazwa, pary in osoby:
        oceny = defaultdict(list)
        for tytul, ocena in pary:
            klucz = normalizuj(tytul)
            if klucz in ALIASY:
                klucz = normalizuj(ALIASY[klucz])
            warianty[klucz][tytul] += 1
            oceny[klucz].append(ocena)
        oceny_osob.append((nazwa, oceny))

    # Nazwa docelowa: z listy aliasów, a w innym wypadku najczęstszy wariant
    # (przy remisie ten z większą liczbą wielkich liter, czyli "Pulp Fiction")
    nazwy, raport = {}, []
    for klucz, warianty_klucza in warianty.items():
        if klucz in nadpisania:
            nazwy[klucz] = nadpisania[klucz]
        else:
            nazwy[klucz] = max(
                warianty_klucza,
                key=lambda w: (warianty_klucza[w], sum(z.isupper() for z in w)),
            )
        if len(warianty_klucza) > 1 or nazwy[klucz] not in warianty_klucza:
            lista = ", ".join(f"'{w}'" for w in sorted(warianty_klucza))
            raport.append(f"Scalono: {lista} -> '{nazwy[klucz]}'")

    dane = {}
    for nazwa, oceny in oceny_osob:
        dane[nazwa] = {}
        for klucz, lista_ocen in oceny.items():
            if len(lista_ocen) > 1:
                raport.append(
                    f"Duplikat u {nazwa}: '{nazwy[klucz]}' ma oceny {lista_ocen}, użyto średniej"
                )
            dane[nazwa][nazwy[klucz]] = round(sum(lista_ocen) / len(lista_ocen), 2)
    return dane, sorted(raport)


def main():
    """Wczytuje arkusz, czyści dane i zapisuje plik JSON.

    Parametry:
    brak

    Zwraca:
    None
    """
    parser = argparse.ArgumentParser(description="Konwersja ankiety Excel -> JSON")
    parser.add_argument("--wejscie", default=str(FOLDER / "tabela_oceny.xlsx"),
                        help="plik .xlsx z ankietą")
    parser.add_argument("--wyjscie", default=str(FOLDER / "dane" / "oceny.json"),
                        help="plik wynikowy .json")
    parser.add_argument("--pelne-nazwy", action="store_true",
                        help="nie zamieniaj imion i nazwisk na pseudonimy")
    args = parser.parse_args()

    osoby, ostrzezenia = wczytaj_arkusz(Path(args.wejscie))
    dane, raport = scal_tytuly(osoby)
    if not args.pelne_nazwy:
        dane = {pseudonim(nazwa): oceny for nazwa, oceny in dane.items()}

    wyjscie = Path(args.wyjscie)
    wyjscie.parent.mkdir(parents=True, exist_ok=True)
    with open(wyjscie, "w", encoding="utf-8") as plik:
        json.dump(dane, plik, ensure_ascii=False, indent=2)

    filmy = {f for oceny in dane.values() for f in oceny}
    print(f"Zapisano {wyjscie}")
    print(f"Osób: {len(dane)}, różnych tytułów: {len(filmy)}, "
          f"ocen: {sum(len(o) for o in dane.values())}")
    for linia in ostrzezenia + raport:
        print(" -", linia)


if __name__ == "__main__":
    main()
