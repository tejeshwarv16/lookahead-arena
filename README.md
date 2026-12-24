# Look-ahead arena

An AI for a two-lane card battle game. It plays full matches by itself, suggests the three best plays while you play, and gets stronger by practising against itself.

![The arena, with three suggested plays](docs/arena.jpg)

It runs in an open-source simulator only. It does not connect to, read or control the real game.

## Results

Each test uses mirrored decks, and every deal is played twice with the sides swapped. Ranges are 95% bootstrap intervals.

| Test | Score | Matches |
|---|---|---|
| Version 1 (trained) against version 0 (hand-written score) | **78.7%** (73.3 to 83.7) | 300 |
| First training method against version 0 | 39.3% (33.7 to 44.7), rejected | 300 |

It has not been measured against human players.

## How it works

1. **Look ahead.** For every affordable card it tries about 30 spots on a copy of the match, runs each copy 10 seconds forward, then tries the squares around the best few.
2. **Judge the position.** A hand-written score (towers, troops, elixir) plus a small neural net with 32 hidden units. The net sees cards only through their stats, never their names, so a rebalanced card needs no new inputs.
3. **Learn from comparisons.** During self-play it stops at some positions, tries up to four plays from exactly the same state, and plays each on for 30 seconds with both sides acting. The net learns which turned out better.
4. **Keep only what wins.** A new version replaces the current one only if the lower end of its 95% interval is above 50%.

### What went wrong first

The first version learned from who won each match. It predicted winners better than the hand-written score (77.6% against 76.4%) but played much worse. Probing it showed why: it had learned that troops near your own towers are bad. They are there because you are under attack, so it had mistaken the defence for the cause of losing. Comparing plays from the same position removes that effect.

## Run it

You need Git, CMake, a C++17 compiler and Python 3.12.

```powershell
git clone --recurse-submodules https://github.com/tejeshwarv16/lookahead-arena
cd lookahead-arena
git -C engine apply ../engine-card-data.patch

python -m venv .venv
.venv\Scripts\activate            # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt

cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TESTING_CLASHROYALE=OFF "-DPYTHON_EXECUTABLE=$(python -c 'import sys; print(sys.executable)')"
cmake --build build --config Release --target clash_royale_env

python ai/serve.py                # then open http://localhost:5190
```

Train another version, with 500 practice matches:

```
python ai/learn.py 1 500
```

Run the checks: `python ai/check_agent.py`, `check_learn.py`, `check_serve.py` and `check_card_data.py`. So far this has only been run on Windows.

## Files

| File | What it does |
|---|---|
| `ai/agent.py` | The look-ahead player, the learned score, and head-to-head matches |
| `ai/learn.py` | Practice, training and the strength test |
| `ai/serve.py`, `ai/arena.html` | The local page: play with suggestions, or watch the AI |
| `ai/models/` | Trained versions, and a log of every attempt |
| `engine-card-data.patch` | My addition to the engine: read card stats from Python, and change or add cards at runtime |

## Limits

- The 10-second look-ahead assumes nobody else plays a card. Training makes up for some of that.
- Champions, heroes and evolutions are left out. New card numbers work, but new mechanics need engine code.
- Learning happens in rounds, not during a match.

## Credit

The simulator is [ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) by itzik123 and contributors (MIT licence). It is linked in `engine/` at a fixed version, not copied here. `engine-card-data.patch` changes their code, so it stays under their licence.

This is an unofficial project. It is not affiliated with, endorsed by or sponsored by Supercell. Clash Royale is a trademark of Supercell.
