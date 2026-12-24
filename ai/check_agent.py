"""Self-checks for agent.py. Run: python check_agent.py"""
from agent import *

rng = np.random.default_rng(0)
e = CE(CARDS[:8], CARDS[:8], MAX_TICKS); e.seed(0); e.step_self_play_fast(NOOP, 0, 0, NOOP, 0, 0, 1)
before = position_parts(e, 0)
e.destroy_tower(1, 1)
lost = position_parts(e, 0) - before
assert abs(lost[1] - 12) < 1e-9 and abs(lost).sum() == abs(lost[1]), "a destroyed tower must count as gone"
assert np.allclose(features(e, 0), swap_sides(features(e, 1))), "both sides must see the same position"

e = CE(deal(rng), deal(rng), MAX_TICKS); e.seed(1); done, ranked = False, 0
while not done:
    tick, plays = e.get_current_tick(), rank_plays(e, 0, rng)
    assert e.get_current_tick() == tick, "looking ahead must not touch the real match"
    assert [p[0] for p in plays] == sorted((p[0] for p in plays), reverse=True)
    assert all(can_place(e, 0, card, cell) and COST[card] <= e.get_elixir_for_team(0) + 1e-6 for _, _, card, cell, _ in plays)
    ranked += len(plays)
    acts = lookahead_actions([e, e], [0, 1], rng)
    done = e.step_self_play_fast(*acts[0], *acts[1], STEP).done
assert ranked > 500 and result(e) in (0, 0.5, 1)
score = np.mean(play(("lookahead", "search", 3, 6)))
print("look-ahead against random search, 12 matches:", score); assert score > 0.5
print("ALL AGENT CHECKS PASSED")
