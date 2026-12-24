"""Self-checks for learn.py. Run: python check_learn.py"""
import tempfile
import agent, learn
from learn import *
if __name__ == "__main__":
    t = time.time(); got = practise(("lookahead", 1, 3)); print(len(got), "lessons from 3 matches in", round(time.time() - t, 1), "s")
    x, y = np.concatenate([g[1] for g in got]).astype(np.float32), np.concatenate([g[2] for g in got])
    assert x.shape == (len(y), 2 * SIDE + 2) and {g[0] for g in got} <= {0, 1, 2} and all(2 <= len(g[2]) <= 4 for g in got)
    assert np.allclose(hand_score(x), [parts_of(v).sum() for v in x], atol=1e-3)
    assert np.allclose(other_lane(other_lane(x)), x) and np.allclose(hand_score(other_lane(x)), hand_score(x), atol=1e-3)
    # A made-up rule the hand-written score cannot see: damage per second decides, on top of a big offset per lesson
    # (some positions are simply better), which the comparison within a lesson must ignore.
    rng = np.random.default_rng(0); fake = np.repeat(x, 60, 0)[:8000]; fake[:, [5, 11, 19, 25]] = rng.random((len(fake), 4)) * 3
    group = np.arange(len(fake)) // 4; score = 6 * (fake[:, [5, 11]].sum(1) - fake[:, [19, 25]].sum(1)) + 30 * rng.standard_normal(2000)[group]
    with tempfile.TemporaryDirectory() as d:
        info = train(fake, score, group, group // 10, os.path.join(d, "v1.json")); print(info)
        assert info["gain_learned"] > 0.9 * info["gain_best"] > 3 * info["gain_hand"], "it must be able to learn a rule from comparisons"
        v = Value(os.path.join(d, "v1.json")); assert abs(v(x[5]) + v(swap_sides(x[5]))) < 1e-4, "both sides must agree who is ahead"
        agent.MODELS = agent.DATA = learn.DATA = d; assert current() == (1, os.path.join(d, "v1.json"))
        save_lessons("a", got); save_lessons("b", got); xx, yy, gg, mm = load_lessons()
        assert len(xx) == len(yy) == 2 * len(x) and len(np.unique(gg)) == 2 * len(got) and len(np.unique(mm)) == 2 * len({g[0] for g in got})
        assert len(play((os.path.join(d, "v1.json"), "lookahead", 1, 1))) == 1
    print("ALL LEARNING CHECKS PASSED")
