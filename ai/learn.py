"""Learning by playing. Each round: play matches against itself, stopping at some positions to try several plays and
see how each turns out; learn from all saved lessons (from matches on the page too) which positions are worth more;
then keep the new version ONLY if it clearly beats the current one.
Run: python learn.py [rounds] [practice matches per round] [test deals, two matches each] [processes]
models/vN.json is version N (the page uses the newest); models/history.jsonl logs every attempt, kept or not."""
import ctypes
import glob
import time
from multiprocessing import Pool

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent import *
from serve import DECKS


def practise(job):
    """Matches of one version against itself, stopping at some positions to compare plays."""
    name, seed, n = job
    rng = np.random.default_rng(seed)
    value = Value(name) if name.endswith(".json") else None
    ready, lessons = [v[1] for v in DECKS.values()], []
    for m in range(n):
        env = CE(*(ready[rng.integers(len(ready))] if rng.random() < 0.5 else deal(rng) for _ in (0, 1)), MAX_TICKS)
        env.seed(int(rng.integers(1 << 30)))
        done = False
        while not done:
            acts = []
            for team in (0, 1):
                if rng.random() < 0.3 and (got := compare_plays(env, team, rng, value)):
                    lessons.append((m, *got))
                plays = rank_plays(env, team, rng, per_card=10, refine=2, value=value)
                best = plays[0] if plays and plays[0][0] > MARGIN else None
                if plays and rng.random() < 0.05:                # now and then something else, to see new positions
                    best = plays[rng.integers(len(plays))]
                acts.append((best[1], float(best[3] % W), float(best[3] // W)) if best else (NOOP, 0.0, 0.0))
            done = env.step_self_play_fast(*acts[0], *acts[1], STEP).done
    return lessons


def load_lessons(limit=200000):
    """The newest saved lessons: positions, how they turned out, lesson number, match number."""
    parts, n, groups, matches = [], 0, 0, 0
    for f in sorted(glob.glob(os.path.join(DATA, "*.npz")), key=os.path.getmtime, reverse=True):
        with np.load(f) as d:
            if "group" not in d or d["x"].shape[1] != 2 * SIDE + 2:      # saved by an older version of this code
                continue
            parts.append((d["x"], d["y"], d["group"] + groups, d["match"] + matches))
            n, groups, matches = n + len(d["y"]), groups + int(d["group"].max()) + 1, matches + int(d["match"].max()) + 1
        if n >= limit:
            break
    return [np.concatenate(p) for p in zip(*parts)]


def other_lane(x):
    """The same position mirrored left to right."""
    order = [s + i for s in (0, SIDE) for i in (*range(6, 12), *range(6), 12, 13)] + [2 * SIDE, 2 * SIDE + 1]
    return x[:, order]


def hand_score(x):
    """parts_of(x).sum() for many positions at once."""
    s = [8 * (p[:, 0] + p[:, 6]) + 4 * (p[:, 1] + p[:, 7]) + 12 * p[:, 12] + 4 * (p[:, 12] > 0) + p[:, 2:5].sum(1)
         + p[:, 8:11].sum(1) + p[:, 13] for p in (x[:, :SIDE], x[:, SIDE:2 * SIDE])]
    return s[0] - s[1]


def by_lesson(group):
    """Relabel lessons 0..n-1, and how many plays each compares."""
    _, g = np.unique(group, return_inverse=True)
    return torch.from_numpy(g), torch.from_numpy(np.bincount(g)).float()


def train(x, y, group, match, path, seed=0, hidden=32, epochs=80):
    """Fit a Value to which play turned out better WITHIN each lesson, stopping when matches it has not seen are
    judged no better. Returns how much its picks there gain over the average try, beside the hand-written score's."""
    torch.manual_seed(seed)
    rng, every = np.random.default_rng(seed), np.unique(match)
    held = np.isin(match, rng.permutation(every)[:max(1, len(every) * 15 // 100)])
    scale = np.maximum(x.std(0), 0.05); scale[:SIDE] = scale[SIDE:2 * SIDE] = np.maximum(scale[:SIDE], scale[SIDE:2 * SIDE])
    T = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
    pair = lambda v: T(np.stack([v, swap_sides(v)]) / scale)
    sets = {k: (T(hand_score(x[r])), pair(x[r]), pair(other_lane(x[r])), T(y[r]), *by_lesson(group[r])) for k, r in (("new", held), ("fit", ~held))}
    a = nn.Parameter(torch.tensor(0.5)); l1 = nn.Linear(x.shape[1], hidden); l2 = nn.Linear(hidden, 1, bias=False)
    nn.init.zeros_(l2.weight)                                    # starts out as exactly the hand-written score
    net = lambda s, z: a * s + (l2(torch.tanh(l1(z[0]))) - l2(torch.tanh(l1(z[1])))).squeeze(1)
    centre = lambda v, g, n: v - (torch.zeros(len(n)).index_add(0, g, v) / n)[g]
    loss_of = lambda p, t, g, n: F.smooth_l1_loss(centre(p, g, n) / 5, centre(t, g, n) / 5)

    def gain(p, t, g, n):
        """Average outcome of the play each lesson's top score picks, compared with that lesson's average."""
        t, order = centre(t, g, n).numpy(), np.lexsort((p.numpy(), g.numpy()))
        return float(t[order[np.cumsum(n.numpy()).astype(int) - 1]].mean())

    params = [a, *l1.parameters(), *l2.parameters()]
    opt, best, kept, bad = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.05), np.inf, None, 0
    s, z, flipped, t, g, n = sets["fit"]
    row_of = torch.argsort(g, stable=True); first = torch.cat([torch.zeros(1), n.cumsum(0)]).long()
    for _ in range(epochs):
        for some in torch.randperm(len(n)).split(256):
            r = torch.cat([row_of[first[i]:first[i + 1]] for i in some.tolist()])
            gb = torch.repeat_interleave(torch.arange(len(some)), n[some].long())
            loss = loss_of(net(s[r], (z if torch.rand(()) < 0.5 else flipped)[:, r]), t[r], gb, n[some])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sn, zn, _, tn, gn, nn_ = sets["new"]
            now = float(loss_of(net(sn, zn), tn, gn, nn_))
        if now < best - 1e-5:
            best, kept, bad = now, [p.detach().clone() for p in params], 0
        elif (bad := bad + 1) == 8:
            break
    with torch.no_grad():
        for p, k in zip(params, kept):
            p.copy_(k)
        learned = net(sn, zn)
    info = dict(matches=len(every), lessons=int(len(np.unique(group))), gain_hand=gain(sn, tn, gn, nn_), gain_learned=gain(learned, tn, gn, nn_),
                gain_best=float(torch.full((len(nn_),), -1e9).index_reduce(0, gn, centre(tn, gn, nn_), "amax").mean()))
    assert a > 0.02, "the learned score no longer follows the hand-written one; its units would be meaningless"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(info=info, a=float(a.detach()), scale=scale.tolist(), w1=l1.weight.T.tolist(), b1=l1.bias.tolist(),
                       w2=l2.weight[0].tolist()), fh)
    return info


def one_round(pool, workers, matches, deals):
    version, name = current()
    t, seed = time.time(), int.from_bytes(os.urandom(4), "little")
    each = max(1, min(10, matches // workers))
    jobs = [(name, seed + i, each) for i in range(-(-matches // each))]
    for i, got in enumerate(pool.imap_unordered(practise, jobs)):
        save_lessons(f"v{version}-{seed}-{i}", got)
        if (i + 1) % 20 == 0:
            print(f"  practised {(i + 1) * each} matches, {time.time() - t:.0f}s", flush=True)
    t1, trial = time.time(), os.path.join(MODELS, "trial.json")
    info = train(*load_lessons(), trial)
    print(f"  learned from {info['lessons']} lessons in {info['matches']} matches. On unseen ones its picks gain {info['gain_learned']:.2f}, "
          f"the hand-written score's {info['gain_hand']:.2f}, perfect picks {info['gain_best']:.2f}", flush=True)
    t2 = time.time()
    r = np.array(sum(pool.imap_unordered(play, [(trial, name, seed + 10 ** 6 + i, 2) for i in range(-(-deals // 2))]), []))
    low, high = np.quantile(np.random.default_rng(0).choice(r, (5000, len(r))).mean(1), (.025, .975))
    keep = bool(low > 0.5)
    if keep:
        os.replace(trial, os.path.join(MODELS, f"v{version + 1}.json"))
    row = dict(info, against=version, score=float(r.mean()), low=float(low), high=float(high), test_matches=2 * len(r), kept=keep,
               version=version + keep, seconds=[round(t1 - t), round(t2 - t1), round(time.time() - t2)])
    with open(os.path.join(MODELS, "history.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"  scores {r.mean():.1%} [{low:.1%}, {high:.1%}] against version {version} over {2 * len(r)} matches: "
          + (f"KEPT as version {version + 1}" if keep else f"not clearly better, staying on version {version}"), flush=True)
    return row


if __name__ == "__main__":
    rounds, matches, deals, workers = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((1, 1), (2, 1000), (3, 150), (4, 4)))
    os.makedirs(MODELS, exist_ok=True)
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)     # below normal, so the computer stays usable
    with Pool(workers) as pool:
        for k in range(rounds):
            print(f"round {k + 1} of {rounds}, current version {current()[0]}", flush=True)
            one_round(pool, workers, matches, deals)
