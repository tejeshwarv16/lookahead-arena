"""The look-ahead player: try a play on a copy of the match, run it 10 s forward, and judge the position."""
import functools
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..", "engine")
sys.path[:0] = [os.path.join(HERE, "..", "build"), os.path.join(HERE, "..", "build", "Release")]
import clash_royale_env as cr  # noqa: E402

CE = cr.ClashRoyaleEnv
H, W = CE.BOARD_HEIGHT, CE.BOARD_WIDTH
CELLS, NOOP, MAX_TICKS = H * W, CE.HAND_SIZE, 3600
HORIZON, STEP, MARGIN = 100, 10, 0.15

INFO = {c: cr.get_card_info(c) for c in cr.get_all_card_ids()}
# Plain cards only: Champions/Heroes need ability timing. Mirror copies another card, so it has no stats.
CARDS = sorted(c for c, i in INFO.items() if not (i["is_champion"] or i["is_hero"]) and i["name"] != "Mirror")
RAW = {c: cr.get_card_stats(c) for c in CARDS}
COST = {c: RAW[c]["cost"] for c in CARDS}


def _legal():
    e = CE(CARDS[:8], CARDS[:8], MAX_TICKS)
    e.seed(0)
    out = np.zeros((CE.NUM_CARD_IDS, CELLS), dtype=bool)
    for c in CARDS:
        out[c] = [e.is_valid_placement(c, float(i % W), float(i // W), 0) for i in range(CELLS)]
    return out


LEGAL = _legal()
LEGAL_CELLS = {c: np.flatnonzero(LEGAL[c]) for c in CARDS}


def step(env, team, slot, cell, ticks):
    """`team` plays `slot` at `cell` (its own frame), the other side waits."""
    a = (int(slot), float(cell % W), float(cell // W)) if slot != NOOP else (NOOP, 0.0, 0.0)
    b = (NOOP, 0.0, 0.0)
    return env.step_self_play_fast(*(a + b if team == 0 else b + a), ticks)


def can_place(env, team, card, cell):
    y = cell // W
    return env.is_valid_placement(card, float(cell % W), float(y if team == 0 else H - 1 - y), team)


SIDE = 14   # numbers per side in `features`: two lanes of 6, king tower hp, elixir


def tower_left(env, team, slot):
    """Share of hp left. The engine reports hp AND max hp as -1 for a destroyed tower, so never just divide."""
    hp = env.get_tower_hp(team, slot)
    return hp / env.get_tower_max_hp(team, slot) if hp > 0 else 0.0


def features(env, team):
    """The position from `team`'s side: [own side, enemy side, shared]. Cards appear only through their stats, so a
    new or changed card needs no new inputs. Each lane: tower hp, tower standing, elixir worth of troops at the back,
    at the front and across the river, and their damage per second."""
    x = np.zeros(2 * SIDE + 2)
    for side, t in ((0, team), (SIDE, 1 - team)):
        for lane in (0, 1):
            hp = tower_left(env, t, lane + 1)
            x[side + 6 * lane], x[side + 6 * lane + 1] = hp, hp > 0
        x[side + 12] = tower_left(env, t, 0)
        x[side + 13] = env.get_elixir_for_team(t)
    for u in env.get_units():
        r = RAW.get(u.card_id)
        if r and not u.tower and r["hp"] > 0 and u.hp > 0:
            at = (0 if u.team == team else SIDE) + 6 * (u.x >= W / 2)
            ahead, left = (u.y if u.team == 0 else H - 1 - u.y), min(u.hp / r["hp"], 1.0)
            x[at + 2 + (ahead >= 9) + (ahead >= 17)] += r["cost"] / r["count"] * left
            x[at + 5] += r["damage"] / max(r["hit_ticks"], 1) * left / 10
    x[-2:] = env.get_current_tick() / MAX_TICKS, env.get_elixir_multiplier()
    return x


def parts_of(x):
    """The hand-written score of a position in elixir-like units: [own towers, enemy towers, own units, enemy units,
    elixir]. Enemy entries are negative, so the sum is the position's value."""
    me, foe = x[:SIDE], x[SIDE:2 * SIDE]
    towers = [8 * (s[0] + s[6]) + 4 * (s[1] + s[7]) + 12 * s[12] + 4 * (s[12] > 0) for s in (me, foe)]
    units = [s[2:5].sum() + s[8:11].sum() for s in (me, foe)]
    return np.array([towers[0], -towers[1], units[0], -units[1], me[13] - foe[13]])


def position_parts(env, team):
    return parts_of(features(env, team))


def swap_sides(x):
    return np.concatenate([x[..., SIDE:2 * SIDE], x[..., :SIDE], x[..., 2 * SIDE:]], -1)


class Value:
    """How good a position is, learned from compare_plays: a * hand-written score + a small net that sees both sides
    alike. Its answers are divided by `a`, so they stay in the hand-written score's elixir-like units."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        self.info, self.a = d["info"], d["a"]
        self.scale, self.w1, self.b1, self.w2 = (np.array(d[k]) for k in ("scale", "w1", "b1", "w2"))

    def __call__(self, x):
        h = np.tanh(np.stack([x, swap_sides(x)]) / self.scale @ self.w1 + self.b1) @ self.w2
        return float(parts_of(x).sum() + (h[0] - h[1]) / self.a)


def outlook(env, team, slot=NOOP, cell=0):
    """The position 10 s after `team` makes this play and nobody else acts: what the look-ahead judges."""
    sim = env.snapshot()
    step(sim, team, slot, cell, HORIZON)
    return features(sim, team)


def position_value(env, team):
    return float(position_parts(env, team).sum())


def affordable(env, team):
    hand, elixir = env.get_hand_for_team(team), env.get_elixir_for_team(team)
    return hand, [i for i, c in enumerate(hand) if c in COST and COST[c] <= elixir + 1e-6]


def try_plays(env, team, slots, hand, k, rng):
    """k random legal plays and what each gains over waiting."""
    base = env.snapshot()
    step(base, team, NOOP, 0, HORIZON)
    base_v = position_value(base, team)
    out = []
    for _ in range(k):
        slot = int(rng.choice(slots))
        cell = int(rng.choice(LEGAL_CELLS[hand[slot]]))
        if not can_place(env, team, hand[slot], cell):
            continue
        sim = env.snapshot()
        step(sim, team, slot, cell, HORIZON)
        out.append((slot, hand[slot], cell, position_value(sim, team) - base_v))
    return out


def deal(rng):
    """A random deck."""
    return [int(c) for c in rng.choice(CARDS, 8, replace=False)]


def search_actions(envs, team_of, rng, k=16):
    """No learning: try k random plays in the engine and take the best. Works on any card by construction."""
    acts = []
    for e, t in zip(envs, team_of):
        hand, slots = affordable(e, t)
        tried = try_plays(e, t, slots, hand, k, rng) if slots else []
        best = max(tried, key=lambda x: x[3], default=None)
        acts.append((best[0], float(best[2] % W), float(best[2] // W)) if best and best[3] > MARGIN else (NOOP, 0.0, 0.0))
    return acts


DATA, MODELS = (os.path.join(HERE, d) for d in ("matches", "models"))


def current():
    """(version, agent name); version 0 is the hand-written score."""
    found = [int(m[1]) for f in glob.glob(os.path.join(MODELS, "v*.json")) if (m := re.fullmatch(r"v(\d+)\.json", os.path.basename(f)))]
    return (max(found), os.path.join(MODELS, f"v{max(found)}.json")) if found else (0, "lookahead")


def save_lessons(name, lessons):
    """lessons = [(match number, positions, scores), ...] from compare_plays."""
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(os.path.join(DATA, name + ".npz"), x=np.concatenate([x for _, x, _ in lessons]).astype(np.float32),
                        y=np.concatenate([y for *_, y in lessons]).astype(np.float32),
                        group=np.repeat(np.arange(len(lessons)), [len(y) for *_, y in lessons]),
                        match=np.repeat([m for m, *_ in lessons], [len(y) for *_, y in lessons]))


def rank_plays(env, team, rng, per_card=30, refine=5, value=None):
    """The look-ahead player. Tries `per_card` spots for every affordable card, then the squares around the
    `refine` best, and returns all of them best first as (gain over waiting, slot, card, cell, gain by part).
    `value` is a learned Value; without one, positions are judged by the hand-written score.
    assumes nobody else plays a card for 10 s; let the other side answer if it gets baited too easily."""
    hand, slots = affordable(env, team)
    if not slots:
        return []
    def judge(x):
        parts = parts_of(x)
        return (value(x) if value else float(parts.sum())), parts

    base_v, base = judge(outlook(env, team))
    tried = {}

    def attempt(slot, cell):
        if (slot, cell) in tried or not can_place(env, team, hand[slot], cell):
            return
        v, parts = judge(outlook(env, team, slot, cell))
        tried[slot, cell] = (v - base_v, slot, hand[slot], cell, parts - base)

    for slot in slots:
        spots = LEGAL_CELLS[hand[slot]]
        for cell in rng.choice(spots, min(per_card, len(spots)), replace=False):
            attempt(slot, int(cell))
    for _, slot, card, cell, _ in sorted(tried.values(), key=lambda t: -t[0])[:refine]:
        x, y = cell % W, cell // W
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            if 0 <= x + dx < W and 0 <= y + dy < H and LEGAL[card][(y + dy) * W + x + dx]:
                attempt(slot, (y + dy) * W + x + dx)
    return sorted(tried.values(), key=lambda t: -t[0])


def compare_plays(env, team, rng, value=None, also=None, tries=4, after=30):
    """The lesson of one position: a few different plays, each played on for `after` more decisions with BOTH sides
    acting. Returns (outlooks, how each turned out), or None with nothing to choose. Comparing plays from the SAME
    position is the point: learning from who won overall teaches that defending is bad, as it goes with losing."""
    plays = rank_plays(env, team, rng, per_card=10, refine=2, value=value)
    if not plays:
        return None
    picks = [(NOOP, 0), (plays[0][1], plays[0][3])] + ([also] if also else [])
    picks = list(dict.fromkeys(picks + [(plays[i][1], plays[i][3]) for i in rng.permutation(len(plays))[:tries]]))[:tries]
    seed, xs, ys = int(rng.integers(1 << 30)), [], []
    for slot, cell in picks:
        sim, same_luck = env.snapshot(), np.random.default_rng(seed)
        done = step(sim, team, slot, cell, STEP).done
        for _ in range(after):
            if done:
                break
            a, b = search_actions([sim, sim], [0, 1], same_luck, k=6)      # a quick player, so there is time for many
            done = sim.step_self_play_fast(*a, *b, STEP).done
        won = result(sim) if done else 0.5
        xs.append(outlook(env, team, slot, cell))
        ys.append(position_value(sim, team) + 20 * ((won if team == 0 else 1 - won) - 0.5))
    return np.array(xs), np.array(ys)


def lookahead_actions(envs, team_of, rng, value=None):
    acts = []
    for e, t in zip(envs, team_of):
        best = next(iter(rank_plays(e, t, rng, value=value)), None)
        acts.append((best[1], float(best[3] % W), float(best[3] // W)) if best and best[0] > MARGIN else (NOOP, 0.0, 0.0))
    return acts


BUILT_IN = {"search": search_actions, "lookahead": lookahead_actions}


def load_agent(name):
    """A BUILT_IN name, or a learned Value (.json) for the look-ahead."""
    return BUILT_IN.get(name) or functools.partial(lookahead_actions, value=Value(name))


def result(env):
    """1 / 0.5 / 0 for team 0."""
    dead = [env.get_tower_hp(t, 0) <= 0 for t in (0, 1)]
    if dead[0] != dead[1]:
        return float(dead[1])
    loser = env.resolve_timeout_outcome()
    return 0.5 if loser < 0 else float(loser == 1)


def play(job):
    """A vs B on mirrored decks, each deal played twice with sides swapped. Returns A's score per deal.
    job = (A, B, seed, deals); agents as in load_agent."""
    a, b, seed, deals = job
    rng = np.random.default_rng(seed)
    agents = [load_agent(x) for x in (a, b)]
    envs, a_side = [], []
    for _ in range(deals):
        d, s = deal(rng), int(rng.integers(1 << 30))
        for side in (0, 1):
            e = CE(d, d, MAX_TICKS)
            e.seed(s)
            envs.append(e); a_side.append(side)
    done = [False] * len(envs)
    while not all(done):
        live = [i for i, x in enumerate(done) if not x]
        ev = [envs[i] for i in live]
        acts = []
        for act, sides in ((agents[0], [a_side[i] for i in live]), (agents[1], [1 - a_side[i] for i in live])):
            acts.append(act(ev, sides, rng))
        for j, i in enumerate(live):
            x, y = (acts[0][j], acts[1][j]) if a_side[i] == 0 else (acts[1][j], acts[0][j])
            done[i] = envs[i].step_self_play_fast(*x, *y, STEP).done
    r = [result(e) if s == 0 else 1 - result(e) for e, s in zip(envs, a_side)]
    return [(r[i] + r[i + 1]) / 2 for i in range(0, len(r), 2)]
