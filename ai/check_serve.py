"""Self-checks for serve.py. Run: python check_serve.py"""
import serve, time, tempfile, agent
from serve import *
TMP = tempfile.TemporaryDirectory(); agent.DATA = TMP.name
a, b = list(DECKS)[:2]; print(len(DECKS), "decks")
t = time.time(); m = Match(a, b, seed=1)
while not m.done: m.advance(20, True, None); s = m.state(); json.dumps(s, default=float)
m0 = m; ours = [x for x in m.log if x["team"] == 0]
assert ours and any(x["team"] == 1 for x in m.log) and s["result"] in (0, .5, 1) and s["advice"] == []
print(f"auto match: {len(ours)} AI plays, result {s['result']}, {s['tick']} ticks in {time.time()-t:.1f}s")
m = Match(a, b, seed=2)
while len(m.advice) < 3: m.advance(10, False, None)
assert not any(x["team"] == 0 for x in m.log), "assist mode must never play for you"
adv = m.state()["advice"]; assert [x["gain"] for x in adv] == sorted((x["gain"] for x in adv), reverse=True)
before = m.env.get_elixir_for_team(0); p = adv[0]; m.advance(1, False, (p["slot"], p["cell"]))
assert m.log[-1]["by"] == "you" or any(x["by"] == "you" for x in m.log); assert m.env.get_elixir_for_team(0) < before
troop = next(i for i, c in enumerate(m.env.get_hand_for_team(0)) if not RAW[c]["is_spell"]); m.env.set_elixir_for_team(0, 10.0)
n = len(m.log); m.advance(1, False, (troop, 30 * W + 8)); assert m.note == "That card can't go there." and sum(x["team"] == 0 for x in m.log[n:]) == 0
m.env.set_elixir_for_team(0, 0.0); m.advance(1, False, (troop, 10 * W + 8)); assert "elixir" in m.note
for bad in (True, -1, 4, "1", 1.5, None):
    try: whole(bad, 0, 3)
    except ValueError: pass
    else: raise SystemExit(f"accepted {bad!r}")
m0.study.join(); saved = glob.glob(os.path.join(TMP.name, "page-*.npz")); assert len(saved) == 1, "only finished matches are saved"
with np.load(saved[0]) as d: assert d["x"].shape[1] == 2 * SIDE + 2 and len(d["y"]) == len(d["x"]) > 30, len(d["y"])
print("ALL SERVER CHECKS PASSED")
