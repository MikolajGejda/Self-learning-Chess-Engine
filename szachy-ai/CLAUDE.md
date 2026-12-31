# Szachy AI: przekazanie z czatu (stan na 2026-12-30)

Rozmawiamy po polsku. Właściciel projektu chce zostać specjalistą w tym temacie: tłumacz tak, żeby mógł to sam wyjaśnić komuś innemu.

## Cel (słowa właściciela)
- Własny silnik szachowy AI, który **uczy się przez rozgrywanie partii sam ze sobą**.
- Pytanie badawcze: **jakie ustawienie głębokości analizy posunięć (wobec liczby rozgrywanych partii) sprawia, że silnik uczy się najszybciej?**
- Docelowo publikacja naukowa na ten temat. Najpierw wartościowe eksperymenty i dużo danych.
- Ostatnia decyzja (2026-12-30): koniec ze Stockfishem w nauce, projekt polega na grze ze sobą.
  Nieustalone: czy Stockfish może zostać wyłącznie jako miernik w testach (nie jako nauczyciel). Zapytaj.

## Najpierw to: ocena pozycji jest martwa
- W `run/model.pt` i `run_sf/model.pt` głowa oceny (value) daje tę samą liczbę dla każdej pozycji: 0 ze 128 neuronów warstwy `net.value[3]` kiedykolwiek się aktywuje.
- Iteracja 10 samouczenia: działała (105/128). Iteracja 69: częściowo (57/128). Od iteracji 100: martwa.
- Prawdopodobna, niepotwierdzona przyczyna: cele oceny z partii remisowych (0) ściągnęły neurony ReLU na zawsze.
- **Nie uruchamiaj `START.bat` na tych modelach bez naprawy.** Sprawdzaj w każdej iteracji odchylenie standardowe oceny na stałym zestawie pozycji.
- Naprawa sprawdzona dla nauki ze Stockfishem: nowa inicjalizacja `net.value[0]`, `[3]`, `[5]` i usunięcie ich stanu z optymalizatora. Czy wytrzyma przy samouczeniu, nie wiadomo.

## Pliki
- `engine.py` sieć (6 bloków, 64 kanały) i MCTS; `train.py` samouczenie; `play.py`, `tactics.py` gra; `rating.py` szacunek Elo.
- `teach.py` / `UCZ.bat` nauka ze Stockfishem (folder `run_sf`); `pretrain.py` / `NAUCZ.bat` partie z Lichess.
- `run/` samouczenie i Lichess (579 iteracji, przed Stockfishem).
- `run_sf/model.pt` po 134 iteracjach ze Stockfishem; `run_sf/model_naprawiony.pt` ta sieć z naprawioną oceną (niepodmieniony).
- `..\eksperymenty-szachy\` wyniki: `PODSUMOWANIE.md`, wykresy, `kod_i_dane.zip` (skrypty eksperymentów).

Uwaga dla czystego samouczenia: wagi z `run_sf` pochodzą z nauki od Stockfisha. Punkt startu to `run/model.pt` z naprawioną oceną albo sieć od zera. Do decyzji właściciela.

## Stan
Żadna nauka nie działa od 2026-12-29 14:11.

## Co już zmierzono (nauczyciel = Stockfish, NIE samouczenie)
Serwer 2-rdzeniowy, krótkie przebiegi, 2-4 powtórzenia. Strata w setnych piona, mniej = lepiej.
- Od zera, 24 min: głębokość nauczyciela 4 -> 113, głębokość 10 -> 157.
- Na modelu właściciela po naprawie, 8 min, z przeszukiwaniem: głęb. 4 -> 59, 6 -> 58, 10 -> 73.
- Naprawiony bot kontra obecny, 40 partii: 32 wygrane, 8 remisów, 0 porażek (bez kontroli taktycznej z `tactics.py`).

Te wyniki **nie odpowiadają** na pytanie o samouczenie. Tam "głębokość" to liczba symulacji MCTS na ruch (`--sims`) i jej jeszcze nie badano.

## Propozycja następnego eksperymentu (jeszcze niezatwierdzona)
1. Wspólny start, ten sam czas zegarowy, `--sims` w {25, 50, 100, 200, 400} oraz wariant mieszany (większość ruchów płytko, część głęboko, jak w KataGo).
2. Osobno liczba kroków uczenia: `START.bat` na procesorze robi 200 kroków na 1000 nowych pozycji, czyli każda pozycja wraca średnio ok. 51 razy. Przy nauce ze Stockfishem zbyt częste powtarzanie szkodziło.
3. Co najmniej 3 powtórzenia, stały zestaw testowy i mecze między modelami; powtórzyć na kilku poziomach siły.
4. Laptop jest szybszy lub wolniejszy niż serwer z pomiarów: najpierw zmierz pozycje na sekundę dla każdego `--sims`.
