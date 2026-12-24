"""Can cards be rebalanced and added from plain data? Run: python check_card_data.py"""
from agent import cr
KNIGHT, NEW = 0, 180
DECK = [0, 6, 25, 40, 24, 72, 33, 7]

def spawn(card):
    e = cr.ClashRoyaleEnv(DECK, DECK, 3600); e.seed(1); e.inject(card, 9.0, 10.0, 0, deploy_ticks=0)
    e.step_self_play_fast(4, 0, 0, 4, 0, 0, 1)  # units join the board on the next tick
    return next(u for u in e.get_units() if u.card_id == card and not u.tower)

def tower_damage(card, ticks=250):
    """Damage one unattended unit does to towers."""
    e = cr.ClashRoyaleEnv(DECK, DECK, 3600); e.seed(1); e.inject(card, 3.5, 20.0, 0, deploy_ticks=0)
    for _ in range(ticks // 10): e.step_self_play_fast(4, 0, 0, 4, 0, 0, 10)
    return e.get_tower_damage_dealt(0)

hp0, dmg0 = spawn(KNIGHT).hp, tower_damage(KNIGHT)
print("knight before: hp", hp0, "tower damage", dmg0); assert dmg0 > 0
cr.derive_card(KNIGHT, NEW, "Royal Test Knight", {"cost": 5, "hp": hp0 * 2, "damage": 404})
print("new card:", cr.get_card_info(NEW), "hp", spawn(NEW).hp, "tower damage", tower_damage(NEW))
assert spawn(NEW).hp == hp0 * 2 and tower_damage(NEW) > dmg0 and spawn(KNIGHT).hp == hp0
# The new card is drawn and played from a real deck, and pays its new cost.
e = cr.ClashRoyaleEnv([NEW] + DECK[1:], DECK, 3600)
for s in range(50):
    e.seed(s)
    if NEW in e.get_hand(): break
e.set_elixir_for_team(0, 10.0); slot = e.get_hand().index(NEW)
e.step(slot, 9.0, 10.0, 1); assert any(u.card_id == NEW for u in e.get_units())
print("played from deck, elixir left", round(e.get_elixir(), 2)); assert 4.9 < e.get_elixir() < 5.2
cr.derive_card(KNIGHT, KNIGHT, overrides={"hp": 1000}); assert spawn(KNIGHT).hp == 1000
for bad in ({"hpp": 1}, {"hp": -5}, {"hp": float("nan")}):
    try: cr.derive_card(KNIGHT, 181, overrides=bad)
    except ValueError as x: print("rejected:", x)
    else: raise SystemExit("bad data accepted")
print("ALL CARD DATA CHECKS PASSED")
