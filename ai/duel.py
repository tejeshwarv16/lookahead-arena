"""Two agents head to head on mirrored decks. Usage: duel.py <a> <b> [deals per worker]   (search, lookahead or a models/vN.json file)"""
import sys, time
from multiprocessing import Pool
from agent import *
if __name__ == "__main__":
    a, b, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
    t = time.time()
    with Pool(4) as p:
        r = np.array(sum(p.map(play, [(a, b, 9000 + i, n) for i in range(8)], chunksize=1), []))
    m = np.random.default_rng(0).choice(r, (5000, len(r))).mean(1)
    print(f"{a} scores {r.mean():.3f} [{np.quantile(m, .025):.3f}, {np.quantile(m, .975):.3f}] against {b}, {2 * len(r)} matches, {time.time() - t:.0f}s")
