[English](README.md) | Polski

# ShelfSight

![Długi regał przesuwa się w oknie, sieć zaznacza i podpisuje produkty, reguła wskazuje puste miejsca, dwa liczniki rosną](docs/assets/banner.webp)

[![CI](https://github.com/hapole0n/shelfsight/actions/workflows/ci.yml/badge.svg)](https://github.com/hapole0n/shelfsight/actions/workflows/ci.yml)
[![Licencja: AGPL-3.0](https://img.shields.io/badge/licencja-AGPL--3.0-000080)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-008080)

ShelfSight znajduje produkty na zdjęciach półek sklepowych oraz puste miejsca między nimi. **Półki są syntetyczne, rysuje je program. W żadnym prawdziwym sklepie tego nie sprawdzono.**

Pierwsza wersja powstała na hackathonie Hackology II w Lublinie, w weekend 23 maja 2026 (bez miejsca na podium). Autorem jej publicznego kodu jest Dmytro Verheles: [dtecx/hackology2026-public](https://github.com/dtecx/hackology2026-public). Jego commit jest tu pierwszy i niezmieniony.

Nowe od grudnia 2026: rysowane półki, mała sieć, nowy sposób łączenia kafelków, puste miejsca i wszystkie liczby na tej stronie.

Na 40 narysowanych zdjęciach, na których jest 6029 produktów, mała sieć osiąga **mAP 94,5 %** przy IoU 0,50 (przedział 95 %: od 93,7 do 95,1). Ta sama sieć ma 53,6 %, gdy całe zdjęcie musi się zmieścić w jednym wejściu 256 px. Metoda bez sieci, która zna tylko kolory, ma 21,5 %.

![Jedno zdjęcie oglądane w jednym wejściu, potem pocięte na 12 kafelków, których ramki są łączone dawnym i nowym sposobem](docs/assets/tiles.webp)

To pierwsze zdjęcie z pomiaru, jest na nim 375 produktów. Jedno wejście daje 29 ramek, a 12 kafelków 916 kawałków. Po połączeniu tak jak w maju zostaje 475 ramek, a po nowemu 377. Pomarańczowe ramki są przecięte granicą kafelka. Film tylko liczy ramki i nie mówi, czy każda jest dobra, od tego są tabele poniżej.

## Z kafelkami i bez nich

![mAP siedmiu sposobów oglądania tych samych zdjęć, z przedziałami, i to samo według wysokości produktu](docs/assets/variants.png)

Spośród 1309 produktów niższych niż 64 px brzeg zdjęcia ucina 518. Osobno są policzone w części [Czego sieć nie znajduje](#czego-sieć-nie-znajduje).

| Co dostaje sieć | mAP przy IoU 0,50 | przedział 95 % | mAP 0,50 do 0,95 | sekundy na zdjęcie |
|---|---:|---:|---:|---:|
| bez sieci, tylko kolory | 21,5 % | 19,5 do 24,7 | 9,7 % | 0,04 |
| całe zdjęcie w jednym wejściu 256 px | 53,6 % | 42,4 do 67,5 | 25,1 % | 0,03 |
| pełny rozmiar, 40 kafelków | 62,2 % | 51,3 do 70,6 | 29,9 % | 0,67 |
| pełny rozmiar, jedno przejście | 71,2 % | 61,4 do 78,3 | 34,8 % | 0,22 |
| dobrany rozmiar, kafelki łączone jak w maju | 92,2 % | 91,4 do 93,0 | 58,4 % | 0,16 |
| **dobrany rozmiar, kafelki łączone po nowemu** | **94,5 %** | 93,7 do 95,1 | 60,0 % | 0,18 |
| dobrany rozmiar, jedno przejście | 95,4 % | 94,6 do 95,9 | 60,9 % | 0,09 |

Rozmiar zdjęcia znaczy więcej niż kafelki. Sieć działa najlepiej, gdy produkt ma około 32 px wysokości. Dlatego program najpierw ogląda małą kopię zdjęcia, ustala na niej typową wysokość produktu, a potem zmniejsza zdjęcie, tutaj do 30 % szerokości (mediana).

![mAP według wysokości typowego produktu na obrazie, który dostaje sieć, najlepszy wynik przy 32 px](docs/assets/sizes.png)

Kafelki nie zwiększają dokładności tej sieci. Bez nich, w jednym przejściu i w tym samym rozmiarze, jest ona o 0,9 punktu lepsza (od 0,3 do 1,5). Kafelki przydają się po to, żeby zdjęcie o dowolnym rozmiarze przeszło przez wejście 256 px. Po zmniejszeniu wystarczało średnio 4,7 kafelka na zdjęcie. Nowy sposób łączenia daje o 2,3 punktu więcej niż majowy (od 1,7 do 2,7).

Przedziały pochodzą z 1000 losowań zdjęć ze zwracaniem. Sekundy to czas procesora w jednym wątku.

## Czego sieć nie znajduje

![Odsetek znalezionych produktów: całe, ucięte brzegiem zdjęcia, a potem same całe według wysokości, zasłonięcia, pochylenia, światła i nieostrości](docs/assets/conditions.png)

Przy progu 0,325, wybranym na 8 innych zdjęciach, sieć znajduje 91 % produktów, a 96 % jej ramek jest poprawnych. Liczba produktów na zdjęciu różni się od prawdziwej o 4,1 % (mediana), na najgorszym zdjęciu o 18 %.

Największym problemem są produkty ucięte brzegiem zdjęcia: sieć znajduje 68 % z 1443, a z 4586 całych 98 %. Na ucięte przypada 457 z 548 pominiętych produktów. Wśród całych rozmiar nie ma znaczenia. Wyróżniają się tylko produkty zasłonięte w ponad 40 %: sieć znajduje 67 % ze 105. Z całych produktów, które stoją krzywo albo są na ciemnych lub nieostrych zdjęciach, znajduje od 96 do 98 %.

![Osiem błędów: prawdziwy produkt w białej ramce, odpowiedź sieci w czerwonej](docs/assets/errors.png)

Spośród 5730 ramek 5481 jest poprawnych, 161 leży w złym miejscu, 58 ma złą nazwę, 24 nie pokazują niczego, a 6 to drugie ramki na tym samym produkcie. Najczęstsza zła nazwa to Klunox zamiast Miruk, 19 razy: brzeg zdjęcia ucina górę butelki, a biały pas nad czerwonym wygląda jak karton.

## Jak to działa

```mermaid
flowchart LR
    G[generator półek] -->|kafelki 192 px rysowane na bieżąco| T[uczenie]
    G -->|zdjęcia z innych ziaren| P[zdjęcie 1536 x 1024]
    T --> N[mała sieć]
    P --> S[szybki podgląd, zmniejszenie]
    S --> C[kafelki 256 px]
    C --> N
    N --> J[łączenie]
    J --> O[ramki i nazwy, format COCO]
    O --> Q[puste miejsca]
    O --> M[mAP, błędy]
```

**Półki.** [scene.py](src/shelfsight/shelves/scene.py) rysuje regał od przodu: półki, etykiety z cenami, grupy produktów, puste miejsca oraz produkty, które się zasłaniają albo stoją krzywo. Potem cały obraz przechodzi przez jedną homografię, jakby aparat stał trochę z boku, i dostaje światło, nieostrość i szum. Obrys każdego produktu przechodzi przez tę samą homografię, dlatego jego ramka jest dokładna. Test porównuje ją z narysowanymi pikselami. Wszystkie osiem produktów jest zmyślonych. Dwie butelki i dwie puszki różnią się głównie kolorem.

**Sieć.** [model.py](src/shelfsight/net/model.py) ma 186 892 parametry i nie używa ramek wzorcowych (anchors). Dla każdego pola 4 x 4 piksele podaje, na ile prawdopodobny jest tam środek każdego z produktów, jak duży jest produkt i jak daleko leży jego dokładny środek. W czasie uczenia zobaczyła 9000 kafelków, co zajęło 276 sekund procesora w jednym wątku, bez karty graficznej.

![To samo zdjęcie po każdej części uczenia, ramki są coraz lepsze, a błąd maleje](docs/assets/learning.webp)

**Puste miejsca.** [gaps.py](src/shelfsight/inference/gaps.py) nie dostaje pikseli. Bierze ramki i szuka wolnego odcinka między dwoma sąsiadami na tej samej półce. Zgłosił 392 puste miejsca, z czego 376 jest prawdziwych, a na zdjęciach jest ich 414. Z prawdziwych ramek znajduje 394 i nie zgłasza żadnego fałszywego.

### Łączenie kafelków

Produkt na granicy kafelka jest przecięty, a jego połówki wracają jako dwie ramki. Pierwsza wersja sprawdzała, w jakim stopniu ramki się pokrywają, i powyżej 70 % odrzucała słabszą. Połówka i cały produkt pokrywają się mniej, więc zostawały obie.

Teraz dwie ramki są porównywane tylko w tej części zdjęcia, którą widzą oba kafelki. Jeśli tam się zgadzają, należą do jednego produktu. Pierwszeństwo ma ramka, której nie przecina granica kafelka. Gdy przecięte są wszystkie, produkt jest większy niż zakładka między kafelkami i jego części są składane.

Żeby sprawdzić sam ten krok, sieć zastąpiono bezbłędnymi odpowiedziami: każdy z 40 kafelków w pełnym rozmiarze dostaje prawdziwe ramki, obcięte na swojej granicy. Biorą w tym udział wszystkie 6043 produkty z 40 zdjęć, także 14 zasłoniętych w ponad 75 %, których tabele powyżej nie obejmują. Powstaje z nich 14 299 kawałków. Po dawnym łączeniu zostaje 11 757 ramek, po nowym 6035.

## Co poszło nie tak i co zmieniłem

| Gdzie | Błąd | Teraz |
|---|---|---|
| maj 2026 | `enable_tiling` w ustawieniach niczego nie zmieniało, `predict.py` wywoływał YOLO bezpośrednio | ustawienie działa, `tests/test_join_tiles.py` |
| maj 2026 | połówki przeciętych produktów zostawały jako osobne produkty | łączone według części zdjęcia, którą widzą oba kafelki |
| maj 2026 | `predict.py` ładował PyTorch i Ultralytics nawet wtedy, gdy miał pominąć model | ładuje je dopiero, gdy są potrzebne |
| ta wersja | zdjęcia trafiały do sieci w pełnym rozmiarze. Sieć widzi tylko 119 px wokół punktu, więc ramki produktów powyżej 150 px miały 64 % prawdziwej wysokości | zdjęcie jest najpierw zmniejszane, 96 % prawdziwej wysokości, mAP 94 % zamiast 62 % |
| ta wersja | przy łączeniu każda ramka była porównywana z każdą. Przy słabo nauczonej sieci zajęło to całą pamięć i system zamknął program | porównywanie małymi częściami, test łączy 30 000 ramek i zajmuje mniej niż 50 MB |
| ta wersja | program zgłaszał puste miejsca na półkach uciętych brzegiem zdjęcia, gdzie nie da się tego ocenić | takie półki są pomijane |
| ta wersja | z pierwszego zestawienia braków wynikało, że trudne są produkty małe i pochylone. Wiele z nich ucinał brzeg zdjęcia | ucięte są liczone osobno, `tests/test_study.py`. Z małych, ale całych sieć znajduje 98 % |

## Uruchomienie

Potrzebny jest [uv](https://docs.astral.sh/uv/). Wagi są w repozytorium.

```bash
git clone https://github.com/hapole0n/shelfsight
cd shelfsight
uv sync
uv run shelfsight make --out runs/shelves --count 2 --seed 1
uv run shelfsight detect --input runs/shelves/images --output runs/found.json --draw runs/drawn
uv run shelfsight check --predictions runs/found.json --input runs/shelves/images --taxonomy runs/shelves/taxonomy.json
uv run pytest
```

W `runs/drawn` są zdjęcia z ramkami, a `runs/found.json` to plik w formacie COCO. Własne zdjęcia muszą mieć w nazwie sam numer, na przykład `000001.jpg`, ale sieć zna tylko osiem narysowanych produktów.

```bash
uv run shelfsight study                  # wszystkie liczby z tabel i wykresów, zapisuje results.json, około 5 minut
uv run shelfsight train --out runs/net   # 170 sekund uczenia, powtórzone polecenie uczy dalej
```

Nowe uczenie daje trochę inne wagi. To, z którego pochodzi ta strona, było zaplanowane na 1000 kroków, a w kroku 251 skrócone do 500. Plan i błędy są w [training.json](src/shelfsight/net/training.json).

Notatnik pokazuje jedno zdjęcie krok po kroku:

```bash
uv run --extra pictures --with jupyterlab jupyter lab notebooks/one_photo.ipynb
```

Sposób z pierwszej wersji, z modelem YOLO i własnymi danymi, nadal tu jest. Pliki w [scripts](scripts) przygotowują dane COCO i uczą model, a `predict.py` wykrywa:

```bash
uv sync --extra yolo
uv run shelfsight make --out runs/large --count 1 --width 2000 --height 1300
SHELFSIGHT_ENABLE_TILING=1 uv run --extra yolo python predict.py --input runs/large/images --output runs/yolo.json
```

Zdjęcie jest cięte, gdy jego dłuższy bok ma co najmniej 1600 px albo krótszy co najmniej 1200 px. Z narysowanego powstaje 6 kafelków, a próbka w [examples](examples) jest mniejsza i zostaje w całości. Ten sposób sprawdzono z biblioteką Ultralytics i nienauczoną siecią YOLO11. Nauczonej nie mierzono.

## Struktura

```text
src/shelfsight/shelves/     produkty, sceny, zapis do COCO
src/shelfsight/net/         sieć, cele i funkcja straty, uczenie, wagi
src/shelfsight/inference/   kafelki, łączenie, puste miejsca, pliki COCO i ich sprawdzanie
src/shelfsight/evaluation/  średnia precyzja, bezbłędne odpowiedzi, narzędzia do modeli YOLO
src/shelfsight/data/        z COCO do YOLO, podział na część uczącą i sprawdzającą
src/shelfsight/             metoda porównawcza, pomiary, polecenia
tests/                      87 testów, średnia precyzja jest porównywana z pycocotools
tools/                      filmy i wykresy z tej strony
notebooks/                  jedno zdjęcie krok po kroku
```

## Ograniczenia

- Tylko narysowane półki. Na prawdziwych zdjęciach są odbicia, tysiące produktów, pogniecione torebki i ręce klientów. Sieć prawdopodobnie by tam zawiodła, nie sprawdzono tego.
- Osiem produktów znanych z góry. Nowy produkt wymaga nowego uczenia.
- Zdjęcia do uczenia i do pomiaru pochodzą z tego samego generatora, różnią się tylko ziarnem. W prawdziwym sklepie liczby byłyby niższe.
- Sześć z siedmiu porównanych sposobów używa tej samej sieci. Inna może najlepiej działać w innym rozmiarze.
- Danych, listy produktów i wyników z zawodów tu nie ma, bo zabrania tego ich regulamin. Nic na tej stronie z nich nie powstało.

Pomysły na później: jeden stopień sieci więcej, żeby widziała więcej niż 119 px, dłuższe uczenie oraz zdjęcia jednej prawdziwej półki za zgodą sklepu.

## O projekcie

Hackology II, Lublin, weekend 23 maja 2026, razem z Dmytrem Verhelesem, zespół był dwuosobowy. Moja część to pomysł, kod, prezentacja i wystąpienie. Commit z 26 maja 2026 to publiczna wersja Dmytra, z jego datą i opisem, a jego README z tamtego dnia leży w [docs/README_2026-05-26.md](docs/README_2026-05-26.md). Wszystko, co jest po nim, powstało od 27 grudnia 2026 do 1 stycznia 2027 i commity mają te daty.

Licencja to AGPL-3.0, tak jak w pierwszej wersji, w której wybrano ją ze względu na Ultralytics. Sama biblioteka Ultralytics jest teraz dodatkiem. Nazwy i etykiety produktów są zmyślone. Czcionki w `tools/style/fonts` są na licencji SIL Open Font License.

Filmy w pełnej jakości i wagi są w [wydaniu](https://github.com/hapole0n/shelfsight/releases/tag/v1.0.0).

Oleh Kropyva, mail@kropyva.com
