"""
Silnik rekomendacji filmów i seriali (Zadanie 3, NAI)

Opis problemu:
    Na podstawie ankiety z ocenami filmów i seriali (skala 1-10) system
    proponuje wybranemu użytkownikowi:
      - 5 pozycji, których nie oglądał, a które powinny mu się spodobać
        (rekomendacje),
      - 5 pozycji, których nie oglądał, a lepiej je pominąć (antyrekomendacje).

    Użyto filtrowania kolaboratywnego opartego na użytkownikach:
      1. Dla wybranego użytkownika liczymy podobieństwo gustu do każdej innej
         osoby, porównując oceny filmów, które obie osoby widziały
         (metryka Euclidean albo Pearson).
      2. Dla każdego filmu, którego użytkownik nie oglądał, liczymy
         przewidywaną ocenę jako średnią ważoną ocen osób podobnych do niego
         (wagą jest podobieństwo).
      3. Filmy z najwyższą przewidywaną oceną to rekomendacje, a z najniższą
         to antyrekomendacje.

    Ulepszenia względem demo z zajęć (compute_scores.py), potrzebne, bo
    ankieta jest rzadka (osoby oceniły w dużej mierze różne filmy):
      - Euclidean liczony na średnim błędzie, a nie na sumie, żeby nie karać
        osób za to, że mają więcej wspólnych filmów,
      - minimalna liczba wspólnych filmów (domyślnie 3), bo przy mniejszej
        liczbie Pearson jest bezwartościowy (dla 2 filmów zawsze daje 1 lub -1),
      - kara za małą liczbę wspólnych filmów: podobieństwo liczone na
        mniej niż 5 wspólnych filmach jest proporcjonalnie osłabiane,
      - rekomendowany film musi mieć co najmniej 2 oceny osób podobnych (gdy
        przez to brakuje kandydatów, próg spada do 1, a takie pozycje są
        oznaczone jako mniej pewne),
      - gdy dla użytkownika nie ma podobnych osób (np. oceniło tylko 3 filmy),
        pokazujemy ranking ogólny i wyraźnie to zaznaczamy.

    Bonus: porównanie dwóch metryk (tryb "obie") oraz informacje o filmie
    z zewnętrznego API TMDB (opcja --info).

Autor:
    - Marceli Gosztyła (sXXXXX)

Przygotowanie środowiska:
    1. Zainstaluj Python 3.10+
    2. cd Zadanie_3
    3. Silnik nie wymaga żadnych dodatkowych bibliotek (tylko biblioteka
       standardowa). Plik requirements.txt dotyczy tylko skryptu
       przygotuj_dane.py.
    4. (opcjonalnie, do opcji --info) załóż darmowe konto na themoviedb.org,
       wygeneruj klucz API i ustaw go w terminalu:
         export TMDB_API_KEY="twój_klucz"        (macOS / Linux)
         set TMDB_API_KEY=twój_klucz             (Windows, cmd)

Użycie:
    python rekomendacje.py --lista
    python rekomendacje.py --uzytkownik "Marceli G."                  # obie metryki
    python rekomendacje.py -u "Marceli G." --metryka pearson
    python rekomendacje.py -u "Jakub G." --metryka euclidean
    python rekomendacje.py -u "Marceli G." --info                     # dane z TMDB

    Pseudonim można skrócić, jeśli pasuje tylko do jednej osoby (np. "Marceli").

Referencje:
    - Demo z zajęć: compute_scores.py (metryki Euclidean i Pearson)
    - Comparative study of the clustering algorithms (Medium, Analytics Vidhya)
    - Dokumentacja API TMDB: https://developer.themoviedb.org/docs
"""

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
DOMYSLNE_DANE = FOLDER / "dane" / "oceny.json"

# Od tylu wspólnych filmów podobieństwo liczy się w pełni (poniżej jest osłabiane)
PROG_PEWNOSCI = 5


def euklides(a, b):
    """Podobieństwo na podstawie odległości euklidesowej (średni błąd ocen).

    Parametry:
    a (list[float]): Oceny pierwszej osoby wspólnych filmów
    b (list[float]): Oceny drugiej osoby tych samych filmów (w tej samej kolejności)

    Zwraca:
    float: Wartość z przedziału (0, 1]; 1 oznacza identyczne oceny
    """
    blad = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))
    return 1 / (1 + blad)


def pearson(a, b):
    """Współczynnik korelacji Pearsona między ocenami dwóch osób.

    Parametry:
    a (list[float]): Oceny pierwszej osoby wspólnych filmów
    b (list[float]): Oceny drugiej osoby tych samych filmów (w tej samej kolejności)

    Zwraca:
    float: Wartość z przedziału [-1, 1]; 1 oznacza zgodne gusta, -1 przeciwne,
        a 0 także przypadek, gdy jedna z osób dała wszystkim filmom tę samą ocenę
        (wtedy korelacji nie da się policzyć)
    """
    n = len(a)
    suma_a, suma_b = sum(a), sum(b)
    sxy = sum(x * y for x, y in zip(a, b)) - suma_a * suma_b / n
    sxx = sum(x * x for x in a) - suma_a ** 2 / n
    syy = sum(y * y for y in b) - suma_b ** 2 / n
    if sxx < 1e-9 or syy < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


# Dostępne metryki: klucz -> (nazwa do wyświetlania, funkcja)
METRYKI = {
    "euclidean": ("Euclidean", euklides),
    "pearson": ("Pearson", pearson),
}


def wczytaj_dane(sciezka):
    """Wczytuje oceny z pliku JSON.

    Parametry:
    sciezka (Path | str): Ścieżka do pliku w formacie {osoba: {film: ocena}}

    Zwraca:
    dict: Słownik ocen
    """
    with open(sciezka, "r", encoding="utf-8") as plik:
        return json.load(plik)


def znajdz_uzytkownika(dane, tekst):
    """Dopasowuje wpisany tekst do pseudonimu użytkownika z danych.

    Parametry:
    dane (dict): Słownik ocen
    tekst (str): Pełny pseudonim lub jego początek (wielkość liter bez znaczenia)

    Zwraca:
    str: Pseudonim użytkownika występujący w danych

    Wyjątki:
    ValueError: Gdy nie ma takiej osoby albo tekst pasuje do kilku osób
    """
    if tekst in dane:
        return tekst
    pasujace = [n for n in dane if n.lower().startswith(tekst.lower())]
    if len(pasujace) == 1:
        return pasujace[0]
    if not pasujace:
        raise ValueError(f"Nie ma użytkownika '{tekst}'. Dostępni: {', '.join(dane)}")
    raise ValueError(f"'{tekst}' pasuje do kilku osób ({', '.join(pasujace)}). Podaj pełny pseudonim.")


def podobienstwo(dane, u1, u2, metryka, min_wspolnych=3):
    """Liczy podobieństwo gustu dwóch użytkowników na wspólnych filmach.

    Parametry:
    dane (dict): Słownik ocen
    u1 (str): Pierwszy użytkownik
    u2 (str): Drugi użytkownik
    metryka (str): Klucz metryki ('euclidean' lub 'pearson')
    min_wspolnych (int): Minimalna liczba wspólnych filmów; przy mniejszej
        liczbie podobieństwo wynosi 0

    Zwraca:
    tuple[float, int]: (podobieństwo, liczba wspólnych filmów). Podobieństwo
        jest osłabiane, gdy wspólnych filmów jest mniej niż PROG_PEWNOSCI.
    """
    wspolne = sorted(set(dane[u1]) & set(dane[u2]))
    n = len(wspolne)
    if n < min_wspolnych:
        return 0.0, n
    a = [dane[u1][film] for film in wspolne]
    b = [dane[u2][film] for film in wspolne]
    surowe = METRYKI[metryka][1](a, b)
    return surowe * min(n, PROG_PEWNOSCI) / PROG_PEWNOSCI, n


def podobni_uzytkownicy(dane, uzytkownik, metryka, min_wspolnych=3):
    """Znajduje osoby o gustach podobnych do wybranego użytkownika.

    Parametry:
    dane (dict): Słownik ocen
    uzytkownik (str): Użytkownik, dla którego szukamy podobnych osób
    metryka (str): Klucz metryki ('euclidean' lub 'pearson')
    min_wspolnych (int): Minimalna liczba wspólnych filmów

    Zwraca:
    list[tuple]: Lista (osoba, podobieństwo, liczba wspólnych filmów) tylko dla
        osób z dodatnim podobieństwem, od najbardziej podobnej
    """
    wynik = []
    for inny in dane:
        if inny == uzytkownik:
            continue
        sim, n = podobienstwo(dane, uzytkownik, inny, metryka, min_wspolnych)
        if sim > 0:
            wynik.append((inny, sim, n))
    wynik.sort(key=lambda x: x[1], reverse=True)
    return wynik


def przewidz_oceny(dane, uzytkownik, sasiedzi, min_ocen=2):
    """Przewiduje oceny filmów, których użytkownik nie oglądał.

    Przewidywana ocena to średnia ważona: suma(podobieństwo * ocena) podzielona
    przez sumę podobieństw osób, które film ocenily.

    Parametry:
    dane (dict): Słownik ocen
    uzytkownik (str): Użytkownik, dla którego liczymy przewidywania
    sasiedzi (list[tuple]): Wynik funkcji podobni_uzytkownicy
    min_ocen (int): Minimalna liczba ocen filmu od podobnych osób

    Zwraca:
    dict: {film: (przewidywana ocena, liczba ocen podobnych osób)}
    """
    sumy = defaultdict(lambda: [0.0, 0.0, 0])  # licznik, mianownik, liczba ocen
    for osoba, sim, _ in sasiedzi:
        for film, ocena in dane[osoba].items():
            if film in dane[uzytkownik]:
                continue
            wpis = sumy[film]
            wpis[0] += sim * ocena
            wpis[1] += sim
            wpis[2] += 1
    return {f: (l / m, k) for f, (l, m, k) in sumy.items() if k >= min_ocen}


def wybierz(przewidywania, ile):
    """Wybiera filmy najlepiej i najgorzej oceniane (bez powtórzeń).

    Parametry:
    przewidywania (dict): {film: (ocena, liczba ocen)}
    ile (int): Ile rekomendacji i ile antyrekomendacji wybrać (jeśli
        kandydatów jest mniej niż 2*ile, obie listy są krótsze)

    Zwraca:
    tuple[list, list]: (polecane, odradzane), listy krotek
        (film, (ocena, liczba ocen)); odradzane od najgorszego
    """
    ranking = sorted(przewidywania.items(), key=lambda p: (-p[1][0], -p[1][1], p[0]))
    k = min(ile, len(ranking) // 2)
    return ranking[:k], ranking[::-1][:k]


def ranking_ogolny(dane, uzytkownik, ile, min_ocen=2):
    """Ranking nieobejrzanych filmów według zwykłej średniej ocen wszystkich osób.

    Używany, gdy dla użytkownika nie da się znaleźć podobnych osób.

    Parametry:
    dane (dict): Słownik ocen
    uzytkownik (str): Użytkownik, który nie oglądał polecanych filmów
    ile (int): Ile rekomendacji i antyrekomendacji wybrać
    min_ocen (int): Minimalna liczba ocen filmu (obniżana do 1, gdy brakuje kandydatów)

    Zwraca:
    tuple[list, list]: (polecane, odradzane) jak w funkcji wybierz
    """
    oceny = defaultdict(list)
    for osoba, filmy in dane.items():
        if osoba == uzytkownik:
            continue
        for film, ocena in filmy.items():
            if film not in dane[uzytkownik]:
                oceny[film].append(ocena)
    for prog in range(min_ocen, 0, -1):
        kandydaci = {f: (sum(o) / len(o), len(o)) for f, o in oceny.items() if len(o) >= prog}
        if len(kandydaci) >= 2 * ile:
            break
    return wybierz(kandydaci, ile)


def rekomenduj(dane, uzytkownik, metryka, ile=5, min_wspolnych=3, min_ocen=2):
    """Tworzy rekomendacje i antyrekomendacje dla użytkownika.

    Parametry:
    dane (dict): Słownik ocen
    uzytkownik (str): Użytkownik, dla którego tworzymy listy
    metryka (str): Klucz metryki ('euclidean' lub 'pearson')
    ile (int): Ile rekomendacji i ile antyrekomendacji (domyślnie 5)
    min_wspolnych (int): Minimalna liczba wspólnych filmów dwóch osób
    min_ocen (int): Minimalna liczba ocen podobnych osób dla filmu; jeśli przez
        to kandydatów jest mniej niż 2*ile, próg jest obniżany do 1

    Zwraca:
    dict: Klucze: 'tryb' ('spersonalizowany' lub 'ogólny'), 'metryka',
        'sasiedzi', 'polecane', 'odradzane'
    """
    sasiedzi = podobni_uzytkownicy(dane, uzytkownik, metryka, min_wspolnych)
    wynik = {"metryka": metryka, "sasiedzi": sasiedzi}
    if not sasiedzi:
        wynik["tryb"] = "ogólny"
        wynik["polecane"], wynik["odradzane"] = ranking_ogolny(dane, uzytkownik, ile, min_ocen)
        return wynik
    for prog in range(min_ocen, 0, -1):
        przewidywania = przewidz_oceny(dane, uzytkownik, sasiedzi, prog)
        if len(przewidywania) >= 2 * ile:
            break
    wynik["tryb"] = "spersonalizowany"
    wynik["polecane"], wynik["odradzane"] = wybierz(przewidywania, ile)
    return wynik


def pobierz_info(tytul, klucz_api, jezyk="pl-PL", limit_czasu=10):
    """Pobiera podstawowe informacje o filmie lub serialu z API TMDB.

    Parametry:
    tytul (str): Tytuł do wyszukania
    klucz_api (str): Klucz API TMDB (v3)
    jezyk (str): Język opisu
    limit_czasu (int): Limit czasu zapytania w sekundach

    Zwraca:
    dict | None: Słownik z kluczami 'typ', 'tytul', 'rok', 'ocena', 'opis'
        albo None, gdy nic nie znaleziono lub nie ma połączenia z siecią
    """
    adres = "https://api.themoviedb.org/3/search/multi?" + urllib.parse.urlencode(
        {"api_key": klucz_api, "query": tytul, "language": jezyk, "include_adult": "false"}
    )
    try:
        with urllib.request.urlopen(adres, timeout=limit_czasu) as odpowiedz:
            odpowiedz_json = json.load(odpowiedz)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    for wynik in odpowiedz_json.get("results", []):
        typ = wynik.get("media_type")
        if typ == "movie":
            return {"typ": "film", "tytul": wynik.get("title"),
                    "rok": (wynik.get("release_date") or "")[:4],
                    "ocena": wynik.get("vote_average"), "opis": wynik.get("overview")}
        if typ == "tv":
            return {"typ": "serial", "tytul": wynik.get("name"),
                    "rok": (wynik.get("first_air_date") or "")[:4],
                    "ocena": wynik.get("vote_average"), "opis": wynik.get("overview")}
    return None


def forma_ocen(n):
    """Zwraca liczbę z poprawną polską formą słowa "ocena".

    Parametry:
    n (int): Liczba ocen

    Zwraca:
    str: Np. '1 ocena', '3 oceny', '5 ocen'
    """
    if n == 1:
        return "1 ocena"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} oceny"
    return f"{n} ocen"


def wypisz_liste(tytul, pozycje, etykieta, klucz_api=None):
    """Wypisuje listę rekomendacji lub antyrekomendacji.

    Parametry:
    tytul (str): Nagłówek listy
    pozycje (list): Lista krotek (film, (ocena, liczba ocen))
    etykieta (str): Opis liczby przy filmie ('przewidywana ocena' albo 'średnia ocen')
    klucz_api (str | None): Klucz TMDB; gdy podany, pod filmem wypisuje dodatkowe informacje

    Zwraca:
    None
    """
    print(f"\n{tytul}")
    if not pozycje:
        print("  (brak wystarczających danych)")
    for i, (film, (ocena, n)) in enumerate(pozycje, 1):
        print(f"  {i}. {film:<44} {etykieta} {ocena:4.1f}  ({forma_ocen(n)})")
        if klucz_api:
            info = pobierz_info(film, klucz_api)
            if info:
                opis = (info["opis"] or "brak opisu")[:140]
                print(f"       {info['typ']}, {info['rok']}, ocena TMDB {info['ocena']}: {opis}")
            else:
                print("       (brak informacji w TMDB)")


def wypisz_wynik(dane, uzytkownik, wynik, klucz_api=None):
    """Wypisuje pełny raport dla jednej metryki.

    Parametry:
    dane (dict): Słownik ocen
    uzytkownik (str): Użytkownik, którego dotyczy raport
    wynik (dict): Wynik funkcji rekomenduj
    klucz_api (str | None): Klucz TMDB do pobierania dodatkowych informacji

    Zwraca:
    None
    """
    nazwa = METRYKI[wynik["metryka"]][0]
    print("=" * 78)
    print(f"Użytkownik: {uzytkownik}  |  metryka: {nazwa}  |  oceniono: {len(dane[uzytkownik])} pozycji")
    if wynik["tryb"] == "ogólny":
        print("UWAGA: brak osób o podobnych gustach (za mało wspólnych filmów).")
        print("       Pokazano ranking ogólny (średnia ocen wszystkich), nie spersonalizowany.")
    else:
        print(f"Podobni użytkownicy ({len(wynik['sasiedzi'])}), najbardziej podobni:")
        for osoba, sim, n in wynik["sasiedzi"][:5]:
            print(f"  - {osoba:<12} podobieństwo {sim:5.2f}  (wspólnych pozycji: {n})")
    etykieta = "przewidywana ocena" if wynik["tryb"] == "spersonalizowany" else "średnia ocen"
    wypisz_liste("REKOMENDACJE (warto obejrzeć):", wynik["polecane"], etykieta, klucz_api)
    wypisz_liste("ANTYREKOMENDACJE (lepiej pominąć):", wynik["odradzane"], etykieta, klucz_api)
    if any(n == 1 for _, (_, n) in wynik["polecane"] + wynik["odradzane"]):
        print("\nUwaga: pozycje z 1 oceną opierają się na opinii jednej osoby, więc są mniej pewne.")
    print()


def porownaj(wynik1, wynik2):
    """Wypisuje, ile pozycji wspólnych mają listy z dwóch metryk.

    Parametry:
    wynik1 (dict): Wynik rekomenduj dla pierwszej metryki
    wynik2 (dict): Wynik rekomenduj dla drugiej metryki

    Zwraca:
    None
    """
    n1, n2 = METRYKI[wynik1["metryka"]][0], METRYKI[wynik2["metryka"]][0]
    print("=" * 78)
    print(f"PORÓWNANIE METRYK: {n1} vs {n2}")
    if wynik1["tryb"] != wynik2["tryb"]:
        print("  (jedna z list to ranking ogólny, bo dla tej metryki nie znaleziono podobnych osób)")
    for klucz, nazwa in (("polecane", "rekomendacje"), ("odradzane", "antyrekomendacje")):
        a = {film for film, _ in wynik1[klucz]}
        b = {film for film, _ in wynik2[klucz]}
        wspolne = sorted(a & b)
        print(f"  {nazwa}: wspólnych {len(wspolne)} z {max(len(a), len(b))}"
              + (f" ({', '.join(wspolne)})" if wspolne else ""))
    print()


def main():
    """Parsuje argumenty wiersza poleceń i uruchamia silnik rekomendacji.

    Parametry:
    brak

    Zwraca:
    None
    """
    parser = argparse.ArgumentParser(description="Silnik rekomendacji filmów i seriali")
    parser.add_argument("-u", "--uzytkownik", help="pseudonim użytkownika, np. \"Marceli G.\"")
    parser.add_argument("--metryka", choices=["euclidean", "pearson", "obie"], default="obie",
                        help="metryka podobieństwa (domyślnie obie, z porównaniem)")
    parser.add_argument("--dane", default=str(DOMYSLNE_DANE), help="plik JSON z ocenami")
    parser.add_argument("--ile", type=int, default=5, help="liczba rekomendacji i antyrekomendacji")
    parser.add_argument("--min-wspolnych", type=int, default=3,
                        help="minimalna liczba wspólnych filmów dwóch osób")
    parser.add_argument("--min-ocen", type=int, default=2,
                        help="minimalna liczba ocen filmu od podobnych osób")
    parser.add_argument("--info", action="store_true",
                        help="pobierz informacje o filmach z TMDB (wymaga TMDB_API_KEY)")
    parser.add_argument("--lista", action="store_true", help="wypisz użytkowników i zakończ")
    args = parser.parse_args()

    dane = wczytaj_dane(args.dane)
    if args.lista:
        for osoba, oceny in dane.items():
            print(f"{osoba:<12} {len(oceny):>3} ocen")
        return
    if not args.uzytkownik:
        parser.error("podaj --uzytkownik (albo użyj --lista)")
    try:
        uzytkownik = znajdz_uzytkownika(dane, args.uzytkownik)
    except ValueError as blad:
        sys.exit(str(blad))

    klucz_api = None
    if args.info:
        klucz_api = os.environ.get("TMDB_API_KEY")
        if not klucz_api:
            print("Brak zmiennej środowiskowej TMDB_API_KEY, pomijam informacje z TMDB.\n")

    metryki = ["euclidean", "pearson"] if args.metryka == "obie" else [args.metryka]
    wyniki = []
    for metryka in metryki:
        wynik = rekomenduj(dane, uzytkownik, metryka, args.ile, args.min_wspolnych, args.min_ocen)
        wypisz_wynik(dane, uzytkownik, wynik, klucz_api)
        wyniki.append(wynik)
    if len(wyniki) == 2:
        porownaj(*wyniki)


if __name__ == "__main__":
    main()
