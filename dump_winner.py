# /// script
# dependencies = ["numpy>=1.26"]
# requires-python = ">=3.11"
# ///
from simulator import load_pokemon, mega_map, build_team, ROOT

mons = load_pokemon(ROOT / "pokemon.csv")
megas = mega_map(mons)

team = build_team(["Talonflame","Garchomp","Basculegion","Kingambit","Sneasler","Floette"], mons, megas)
print("=== Winning roster build (Pikalytics #2 Feitosa Fairy Spam) ===\n")
for b in team:
    sp = "/".join(str(b.sp.get(s, 0)) for s in ["hp","atk","df","spa","spd","spe"])
    stats = "/".join(f"{int(b.stat(s))}" for s in ["hp","atk","df","spa","spd","spe"])
    print(f"{b.mon.name:<22} mega={b.is_mega}")
    print(f"  ability: {b.ability}")
    print(f"  item:    {b.item}")
    print(f"  nature:  {b.nature}")
    print(f"  SP:      {sp}")
    print(f"  stats:   {stats}")
    print(f"  moves:   {list(b.moves)}")
    print()
