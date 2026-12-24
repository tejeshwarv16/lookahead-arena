"""Watch the look-ahead AI play, or play yourself with its top three suggestions. Simulator only.
Run: python serve.py [port], then open http://localhost:5190"""
import json
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent import *

IDS = {INFO[c]["name"]: c for c in CARDS}
with open(os.path.join(ENGINE, "python_ai", "opponents", "decks", "meta_decks.json"), encoding="utf-8") as fh:
    DECKS = {d["name"]: (d["archetype"], [IDS[n] for n in d["cards"]]) for d in json.load(fh)["decks"]
             if all(n in IDS for n in d["cards"])}


def reasons(gain, learned):
    """What a play changes within 10 s compared with waiting, biggest first."""
    said = [(gain[1], "damages their towers"), (gain[0], "protects your towers"), (gain[3], "wears down their troops")]
    return [text for size, text in sorted(said, reverse=True) if size > 0.4] or ["stronger position later on" if learned else "small overall gain"]


class Match:
    def __init__(self, mine, theirs, seed=None):
        self.env = CE(DECKS[mine][1], DECKS[theirs][1], MAX_TICKS)
        seed = secrets.randbelow(1 << 30) if seed is None else seed
        self.env.seed(seed)
        self.rng, self.full_hp, self.log = np.random.default_rng(seed), {}, []
        self.done, self.note, self.advice, self.seen = False, "", [], []
        self.version, name = current()
        self.value = Value(name) if self.version else None
        self.think()

    def think(self):
        """The three best plays that are really different: another card, or the same card 4+ tiles away."""
        self.advice = []
        for p in rank_plays(self.env, 0, self.rng, value=self.value):
            if p[0] <= MARGIN or len(self.advice) == 3:
                break
            if all(p[1] != q[1] or max(abs(p[3] % W - q[3] % W), abs(p[3] // W - q[3] // W)) >= 4 for q in self.advice):
                self.advice.append(p)

    def record(self, team, slot, cell, by):
        self.log.append(dict(tick=self.env.get_current_tick(), team=team, by=by, x=cell % W,
                             y=cell // W if team == 0 else H - 1 - cell // W,
                             card=INFO[self.env.get_hand_for_team(team)[slot]]["name"]))

    def advance(self, ticks, auto, play):
        self.note, wait = "", (NOOP, 0.0, 0.0)
        while ticks > 0 and not self.done:
            due, me, foe, by_you = self.env.get_current_tick() % STEP == 0, wait, wait, False
            if play:
                slot, cell = play
                hand, slots = affordable(self.env, 0)
                if slot not in slots:
                    self.note = "Not enough elixir for that card yet."
                elif not can_place(self.env, 0, hand[slot], cell):
                    self.note = "That card can't go there."
                else:
                    self.record(0, slot, cell, "you")
                    me, by_you = (slot, float(cell % W), float(cell // W)), True
                play = None
            elif due and auto and self.advice:
                _, slot, _, cell, _ = self.advice[0]
                self.record(0, slot, cell, "AI")
                me = (slot, float(cell % W), float(cell // W))
            if due:
                foe = lookahead_actions([self.env], [1], self.rng, self.value)[0]
                if foe[0] != NOOP:
                    self.record(1, foe[0], int(foe[2]) * W + int(foe[1]), "opponent")
            if by_you or due and self.rng.random() < 0.1:       # positions the next training will learn from
                self.seen += [(self.env.snapshot(), t, a[0], int(a[2]) * W + int(a[1])) for t, a in ((0, me), (1, foe))]
            n = min(ticks, STEP - self.env.get_current_tick() % STEP)
            self.done = self.env.step_self_play_fast(*me, *foe, n).done
            ticks -= n
            if not self.done and (self.env.get_current_tick() % STEP == 0 or me != wait):
                self.think()
            if self.done:
                self.study = threading.Thread(target=self.learn)
                self.study.start()

    def learn(self):
        """After the match: go back to the saved positions and compare what was played with other plays."""
        rng = np.random.default_rng(len(self.seen))
        got = [compare_plays(env, t, rng, self.value, also=(slot, cell)) for env, t, slot, cell in self.seen]
        if any(got):
            save_lessons(f"page-{time.time_ns()}", [(0, *g) for g in got if g])

    def state(self):
        e, units = self.env, []
        for u in e.get_units():
            if not u.targetable and not u.tower and u.hp <= 0:
                continue
            full = self.full_hp[u.id] = max(u.hp, self.full_hp.get(u.id, 1))
            units.append(dict(id=u.id, name=u.name, team=u.team, x=u.x, y=u.y, hp=max(u.hp / full, 0), tower=u.tower,
                              building=u.building, flying=u.flying, deploying=u.deploy_ticks > 0))
        hand = e.get_hand_for_team(0)
        return dict(
            tick=e.get_current_tick(), max_ticks=MAX_TICKS, boost=e.get_elixir_multiplier(), units=units, note=self.note,
            elixir=[e.get_elixir_for_team(t) for t in (0, 1)],
            towers=[[max(e.get_tower_hp(t, s), 0) / e.get_tower_max_hp(t, s) for s in (0, 1, 2)] for t in (0, 1)],
            hand=[dict(name=INFO[c]["name"], cost=COST[c], ok=COST[c] <= e.get_elixir_for_team(0) + 1e-6,
                       legal="".join("1" if x else "0" for x in LEGAL[c])) for c in hand],
            advice=[] if self.done else [dict(slot=s, cell=cell, x=cell % W, y=cell // W, card=INFO[c]["name"], gain=round(g, 1),
                                              why=reasons(parts, self.version)) for g, s, c, cell, parts in self.advice],
            version=self.version, trained=self.value.info["matches"] if self.value else 0, log=self.log[-8:], result=result(e) if self.done else None)


LOCK, GAME = threading.Lock(), {}


def whole(v, lo, hi):
    if type(v) is not int or not lo <= v <= hi:
        raise ValueError(f"expected a whole number from {lo} to {hi}")
    return v


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            with open(os.path.join(HERE, "arena.html"), "rb") as fh:
                self.reply(200, fh.read(), "text/html")
        elif self.path == "/decks":
            self.reply(200, [dict(id=k, name=v[0], cards=[INFO[c]["name"] for c in v[1]]) for k, v in DECKS.items()])
        else:
            self.reply(404, dict(error="not found"))

    def do_POST(self):
        # Only this page may drive the match: a JSON body from another site needs a preflight, which gets a 501.
        if self.headers.get("Content-Type") != "application/json":
            return self.reply(415, dict(error="send JSON"))
        try:
            size = whole(int(self.headers.get("Content-Length", 0)), 1, 2000)
            ask = json.loads(self.rfile.read(size))
            with LOCK:
                if self.path == "/new":
                    GAME["m"] = Match(ask["mine"], ask["theirs"])
                elif self.path == "/tick":
                    play = ask.get("play")
                    play = (whole(play["slot"], 0, NOOP - 1), whole(play["cell"], 0, CELLS - 1)) if play else None
                    GAME["m"].advance(whole(ask["ticks"], 0, 40), ask.get("auto") is True, play)
                else:
                    return self.reply(404, dict(error="not found"))
                self.reply(200, GAME["m"].state())
        except (KeyError, ValueError, TypeError, AttributeError) as x:
            self.reply(400, dict(error=f"bad request: {x}"))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5190
    print(f"http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
