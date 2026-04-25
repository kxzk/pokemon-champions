# /// script
# dependencies = ["pandas>=2.0", "numpy>=1.26"]
# requires-python = ">=3.11"
# ///

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
L = 50  # level cap

# --- Type chart (Gen 6+) -----------------------------------------------------

TYPES = [
    "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison",
    "ground", "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark",
    "steel", "fairy",
]

# effectiveness[attacker][defender] = multiplier
_RAW_CHART: dict[str, dict[str, float]] = {
    "normal":   {"rock": 0.5, "ghost": 0.0, "steel": 0.5},
    "fire":     {"fire": 0.5, "water": 0.5, "grass": 2.0, "ice": 2.0, "bug": 2.0, "rock": 0.5, "dragon": 0.5, "steel": 2.0},
    "water":    {"fire": 2.0, "water": 0.5, "grass": 0.5, "ground": 2.0, "rock": 2.0, "dragon": 0.5},
    "electric": {"water": 2.0, "electric": 0.5, "grass": 0.5, "ground": 0.0, "flying": 2.0, "dragon": 0.5},
    "grass":    {"fire": 0.5, "water": 2.0, "grass": 0.5, "poison": 0.5, "ground": 2.0, "flying": 0.5, "bug": 0.5, "rock": 2.0, "dragon": 0.5, "steel": 0.5},
    "ice":      {"fire": 0.5, "water": 0.5, "grass": 2.0, "ice": 0.5, "ground": 2.0, "flying": 2.0, "dragon": 2.0, "steel": 0.5},
    "fighting": {"normal": 2.0, "ice": 2.0, "poison": 0.5, "flying": 0.5, "psychic": 0.5, "bug": 0.5, "rock": 2.0, "ghost": 0.0, "dark": 2.0, "steel": 2.0, "fairy": 0.5},
    "poison":   {"grass": 2.0, "poison": 0.5, "ground": 0.5, "rock": 0.5, "ghost": 0.5, "steel": 0.0, "fairy": 2.0},
    "ground":   {"fire": 2.0, "electric": 2.0, "grass": 0.5, "poison": 2.0, "flying": 0.0, "bug": 0.5, "rock": 2.0, "steel": 2.0},
    "flying":   {"electric": 0.5, "grass": 2.0, "fighting": 2.0, "bug": 2.0, "rock": 0.5, "steel": 0.5},
    "psychic":  {"fighting": 2.0, "poison": 2.0, "psychic": 0.5, "dark": 0.0, "steel": 0.5},
    "bug":      {"fire": 0.5, "grass": 2.0, "fighting": 0.5, "poison": 0.5, "flying": 0.5, "psychic": 2.0, "ghost": 0.5, "dark": 2.0, "steel": 0.5, "fairy": 0.5},
    "rock":     {"fire": 2.0, "ice": 2.0, "fighting": 0.5, "ground": 0.5, "flying": 2.0, "bug": 2.0, "steel": 0.5},
    "ghost":    {"normal": 0.0, "psychic": 2.0, "ghost": 2.0, "dark": 0.5},
    "dragon":   {"dragon": 2.0, "steel": 0.5, "fairy": 0.0},
    "dark":     {"fighting": 0.5, "psychic": 2.0, "ghost": 2.0, "dark": 0.5, "fairy": 0.5},
    "steel":    {"fire": 0.5, "water": 0.5, "electric": 0.5, "ice": 2.0, "rock": 2.0, "steel": 0.5, "fairy": 2.0},
    "fairy":    {"fire": 0.5, "fighting": 2.0, "poison": 0.5, "dragon": 2.0, "dark": 2.0, "steel": 0.5},
}

def type_mult(atk_type: str, def_types: tuple[str, ...]) -> float:
    m = 1.0
    for d in def_types:
        if d:
            m *= _RAW_CHART.get(atk_type, {}).get(d, 1.0)
    return m

# --- Pokemon data ------------------------------------------------------------

@dataclass(frozen=True)
class Mon:
    key: str
    name: str
    t1: str
    t2: str
    hp: int
    atk: int
    df: int
    spa: int
    spd: int
    spe: int
    abilities: tuple[str, ...]
    moves: frozenset[str]

    @property
    def types(self) -> tuple[str, ...]:
        return (self.t1, self.t2) if self.t2 else (self.t1,)

    @property
    def best_stab(self) -> tuple[str, str, int]:
        """(move_type, category, base_power) for the strongest STAB attack we can reason about."""
        return _best_stab(self)


# Simple move DB: type, category, power. Only the moves we care about for scoring.
# Covers high-BP STABs used by meta mons. Unknown moves fall back to typeless neutral 70 BP.
MOVE_DB: dict[str, tuple[str, Literal["physical", "special"], int]] = {
    # Fire
    "flare-blitz": ("fire", "physical", 120),
    "heat-wave": ("fire", "special", 95),
    "flamethrower": ("fire", "special", 90),
    "fire-blast": ("fire", "special", 110),
    "overheat": ("fire", "special", 130),
    "sacred-fire": ("fire", "physical", 100),
    "pyro-ball": ("fire", "physical", 120),
    "temper-flare": ("fire", "physical", 75),
    # Water
    "hydro-pump": ("water", "special", 110),
    "scald": ("water", "special", 80),
    "surf": ("water", "special", 90),
    "liquidation": ("water", "physical", 85),
    "wave-crash": ("water", "physical", 120),
    "jet-punch": ("water", "physical", 80),
    "aqua-jet": ("water", "physical", 40),
    "flip-turn": ("water", "physical", 60),
    "muddy-water": ("water", "special", 90),
    "ice-beam": ("ice", "special", 90),
    "blizzard": ("ice", "special", 110),
    "icicle-spear": ("ice", "physical", 25),  # multi-hit
    "triple-axel": ("ice", "physical", 40),   # multi-hit
    "ice-spinner": ("ice", "physical", 80),
    "ice-punch": ("ice", "physical", 75),
    "icy-wind": ("ice", "special", 55),
    # Electric
    "thunderbolt": ("electric", "special", 90),
    "thunder": ("electric", "special", 110),
    "electro-shot": ("electric", "special", 130),
    "volt-switch": ("electric", "special", 70),
    "wild-charge": ("electric", "physical", 90),
    "discharge": ("electric", "special", 80),
    # Grass
    "giga-drain": ("grass", "special", 75),
    "energy-ball": ("grass", "special", 90),
    "leaf-storm": ("grass", "special", 130),
    "power-whip": ("grass", "physical", 120),
    "matcha-gotcha": ("grass", "special", 80),
    "seed-bomb": ("grass", "physical", 80),
    "grassy-glide": ("grass", "physical", 55),
    # Ice covered above
    # Fighting
    "close-combat": ("fighting", "physical", 120),
    "high-jump-kick": ("fighting", "physical", 130),
    "drain-punch": ("fighting", "physical", 75),
    "mach-punch": ("fighting", "physical", 40),
    "low-kick": ("fighting", "physical", 60),  # variable; assume decent
    "aura-sphere": ("fighting", "special", 80),
    "focus-blast": ("fighting", "special", 120),
    "superpower": ("fighting", "physical", 120),
    "body-press": ("fighting", "physical", 80),
    # Poison
    "sludge-bomb": ("poison", "special", 90),
    "gunk-shot": ("poison", "physical", 120),
    "poison-jab": ("poison", "physical", 80),
    "sludge-wave": ("poison", "special", 95),
    # Ground
    "earthquake": ("ground", "physical", 100),
    "earth-power": ("ground", "special", 90),
    "high-horsepower": ("ground", "physical", 95),
    "stomping-tantrum": ("ground", "physical", 75),
    "bulldoze": ("ground", "physical", 60),
    # Flying
    "hurricane": ("flying", "special", 110),
    "brave-bird": ("flying", "physical", 120),
    "air-slash": ("flying", "special", 75),
    "acrobatics": ("flying", "physical", 55),
    "dual-wingbeat": ("flying", "physical", 40),
    "aerial-ace": ("flying", "physical", 60),
    # Psychic
    "psychic": ("psychic", "special", 90),
    "psyshock": ("psychic", "special", 80),
    "expanding-force": ("psychic", "special", 80),
    "zen-headbutt": ("psychic", "physical", 80),
    "psychic-noise": ("psychic", "special", 75),
    # Bug
    "bug-buzz": ("bug", "special", 90),
    "x-scissor": ("bug", "physical", 80),
    "u-turn": ("bug", "physical", 70),
    "lunge": ("bug", "physical", 80),
    # Rock
    "rock-slide": ("rock", "physical", 75),
    "stone-edge": ("rock", "physical", 100),
    "power-gem": ("rock", "special", 80),
    "meteor-beam": ("rock", "special", 120),
    "head-smash": ("rock", "physical", 150),
    # Ghost
    "shadow-ball": ("ghost", "special", 80),
    "poltergeist": ("ghost", "physical", 110),
    "phantom-force": ("ghost", "physical", 90),
    "shadow-claw": ("ghost", "physical", 70),
    "hex": ("ghost", "special", 65),
    "last-respects": ("ghost", "physical", 50),  # scales, treat as floor
    # Dragon
    "draco-meteor": ("dragon", "special", 130),
    "dragon-pulse": ("dragon", "special", 85),
    "outrage": ("dragon", "physical", 120),
    "dragon-claw": ("dragon", "physical", 80),
    "scale-shot": ("dragon", "physical", 25),  # multi
    "breaking-swipe": ("dragon", "physical", 60),
    "dragon-darts": ("dragon", "physical", 50),  # 2 hits
    "dragon-rush": ("dragon", "physical", 100),
    # Dark
    "dark-pulse": ("dark", "special", 80),
    "crunch": ("dark", "physical", 80),
    "knock-off": ("dark", "physical", 65),
    "kowtow-cleave": ("dark", "physical", 85),
    "sucker-punch": ("dark", "physical", 70),
    "foul-play": ("dark", "physical", 95),
    "darkest-lariat": ("dark", "physical", 85),
    "throat-chop": ("dark", "physical", 80),
    # Steel
    "iron-head": ("steel", "physical", 80),
    "flash-cannon": ("steel", "special", 80),
    "gigaton-hammer": ("steel", "physical", 160),
    "meteor-mash": ("steel", "physical", 90),
    "steel-beam": ("steel", "special", 140),
    "smart-strike": ("steel", "physical", 70),
    "iron-tail": ("steel", "physical", 100),
    # Fairy
    "moonblast": ("fairy", "special", 95),
    "play-rough": ("fairy", "physical", 90),
    "dazzling-gleam": ("fairy", "special", 80),
    "draining-kiss": ("fairy", "special", 50),
    "alluring-voice": ("fairy", "special", 80),
    "hyper-voice": ("normal", "special", 90),  # Pixilate → fairy on Gardevoir handled below
    # Normal
    "body-slam": ("normal", "physical", 85),
    "return": ("normal", "physical", 102),
    "headbutt": ("normal", "physical", 70),
    "double-edge": ("normal", "physical", 120),
    "facade": ("normal", "physical", 70),
    "population-bomb": ("normal", "physical", 20),  # multi up to 10
    # Signature / key moves
    "dire-claw": ("poison", "physical", 80),
    "fake-out": ("normal", "physical", 40),
    "parting-shot": ("dark", "special", 0),  # util only
    "helping-hand": ("normal", "special", 0),
    "protect": ("normal", "special", 0),
    "tailwind": ("flying", "special", 0),
    "trick-room": ("psychic", "special", 0),
    "rage-powder": ("bug", "special", 0),
    "follow-me": ("normal", "special", 0),
    "encore": ("normal", "special", 0),
    "taunt": ("dark", "special", 0),
    "wide-guard": ("rock", "special", 0),
    "recover": ("normal", "special", 0),
    "salt-cure": ("rock", "special", 40),  # plus tick
    "weather-ball": ("fire", "special", 100),  # treat as fire for sun team scoring
}

# Item boost: type-boost items give 1.2 (matches "soft sand" / "charcoal" effect).
# Mega stones encoded as dict of species -> (boost, abil, stat deltas)
ITEM_TYPE_BOOST = {
    "charcoal": "fire", "mystic-water": "water", "magnet": "electric",
    "miracle-seed": "grass", "never-melt-ice": "ice", "black-belt": "fighting",
    "poison-barb": "poison", "soft-sand": "ground", "sharp-beak": "flying",
    "twisted-spoon": "psychic", "silver-powder": "bug", "hard-stone": "rock",
    "spell-tag": "ghost", "dragon-fang": "dragon", "black-glasses": "dark",
    "metal-coat": "steel", "fairy-feather": "fairy", "silk-scarf": "normal",
}

# Mega evolutions: species -> (mega_name, hp, atk, def, spa, spd, spe, ability, t1, t2)
# Pulled from pokemon.csv 'Mega X' rows — we handle base species + stone lookup.


# --- Load CSV ----------------------------------------------------------------

def load_pokemon(path: Path) -> dict[str, Mon]:
    mons: dict[str, Mon] = {}
    with path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            name = row["name"]
            key = row["key"]
            mons[name.lower()] = Mon(
                key=key,
                name=name,
                t1=row["type1"],
                t2=row["type2"] or "",
                hp=int(row["hp"]),
                atk=int(row["attack"]),
                df=int(row["defense"]),
                spa=int(row["special_attack"]),
                spd=int(row["special_defense"]),
                spe=int(row["speed"]),
                abilities=tuple(row["abilities"].split("|")),
                moves=frozenset(row["moves"].split("|")),
            )
    return mons


# --- Build / role assignment -------------------------------------------------

@dataclass
class Build:
    mon: Mon
    role: str
    ability: str
    item: str
    nature_plus: str | None  # stat name (+10%)
    nature_minus: str | None
    sp: dict[str, int]  # stat name -> SP
    moves: tuple[str, ...]
    mega_name: str | None = None

    @property
    def effective_speed(self) -> float:
        s = self.mon.spe + self.sp.get("spe", 0)
        if self.nature_plus == "spe": s *= 1.1
        if self.nature_minus == "spe": s *= 0.9
        if self.item == "choice-scarf": s *= 1.5
        return s


def pick_role(m: Mon) -> str:
    """Heuristic role assignment from base stats."""
    atk, spa = m.atk, m.spa
    bulk = m.hp + (m.df + m.spd) // 2
    # Classify
    if m.spe <= 60 and bulk >= 240:
        return "tr_attacker" if max(atk, spa) >= 100 else "support"
    if m.spe >= 100 and max(atk, spa) >= 100:
        return "fast_physical" if atk > spa else "fast_special"
    if bulk >= 250:
        return "wall"
    return "fast_physical" if atk > spa else "fast_special"


# Mega species lookup: base_name_lower -> Mega Mon row
def mega_map(mons: dict[str, Mon]) -> dict[str, Mon]:
    out: dict[str, Mon] = {}
    for name, mon in mons.items():
        if name.startswith("mega "):
            base = name.removeprefix("mega ")
            # Take the first form if multiple megas (e.g., Charizard -> X first)
            if base not in out:
                out[base] = mon
    return out


def build_for(m: Mon, megas: dict[str, Mon], prefer_mega: bool = False) -> Build:
    """Concrete build for a mon, optionally megaed."""
    role = pick_role(m)

    if prefer_mega and m.name.lower() in megas:
        m = megas[m.name.lower()]
        role = pick_role(m)  # re-evaluate

    # Ability: prefer intimidate > magic-bounce > prankster > armor-tail > pure-power > pixilate > etc.
    abil_priority = [
        "intimidate", "magic-bounce", "prankster", "armor-tail", "pure-power",
        "pixilate", "drought", "drizzle", "sand-stream", "unburden",
        "sand-rush", "protean", "infiltrator", "defiant", "adaptability",
        "magic-guard", "purifying-salt", "stamina", "rough-skin", "flash-fire",
        "flame-body", "tough-claws", "huge-power", "technician", "parental-bond",
    ]
    ability = m.abilities[0]
    for a in abil_priority:
        if a in m.abilities:
            ability = a
            break

    # Item + nature + SP by role
    if role == "fast_physical":
        item = "choice-scarf" if m.spe >= 95 and "protect" not in _likely_moves(m, role) else _boost_item_for_attack_type(m, physical=True)
        nature_plus, nature_minus = "spe", "spa"
        sp = {"hp": 2, "atk": 32, "spe": 32}
    elif role == "fast_special":
        item = _boost_item_for_attack_type(m, physical=False)
        nature_plus, nature_minus = "spe", "atk"
        sp = {"hp": 2, "spa": 32, "spe": 32}
    elif role == "tr_attacker":
        item = _boost_item_for_attack_type(m, physical=m.atk >= m.spa)
        nature_plus, nature_minus = "atk" if m.atk >= m.spa else "spa", "spe"
        sp = {"hp": 32, "atk": 32 if m.atk >= m.spa else 0, "spa": 32 if m.spa > m.atk else 0, "spe": 0}
        # 32+32 = 64, leave 2
        sp["df"] = 2
    elif role == "wall":
        item = "leftovers"
        if m.df >= m.spd:
            nature_plus, nature_minus = "df", "atk" if m.atk <= m.spa else "spa"
            sp = {"hp": 32, "df": 32, "spd": 2}
        else:
            nature_plus, nature_minus = "spd", "atk" if m.atk <= m.spa else "spa"
            sp = {"hp": 32, "df": 2, "spd": 32}
    else:  # support
        item = "leftovers"
        nature_plus, nature_minus = "spe", "atk"
        sp = {"hp": 32, "spd": 32, "spe": 2}

    moves = _likely_moves(m, role)

    return Build(
        mon=m, role=role, ability=ability, item=item,
        nature_plus=nature_plus, nature_minus=nature_minus,
        sp=sp, moves=moves,
        mega_name=m.name if m.name.lower().startswith("mega ") else None,
    )


def _boost_item_for_attack_type(m: Mon, physical: bool) -> str:
    """Pick the type-boost item matching the mon's strongest STAB."""
    stab_types = [m.t1] + ([m.t2] if m.t2 else [])
    # Find best move in each stab type
    best_bp = 0
    best_type = stab_types[0]
    for t in stab_types:
        for mv in m.moves:
            if mv in MOVE_DB:
                mtype, cat, bp = MOVE_DB[mv]
                if mtype == t and ((cat == "physical") == physical) and bp > best_bp:
                    best_bp = bp
                    best_type = t
    for item, ty in ITEM_TYPE_BOOST.items():
        if ty == best_type:
            return item
    return "leftovers"


def _likely_moves(m: Mon, role: str) -> tuple[str, ...]:
    """Pick 4 plausible moves from the mon's legal movepool."""
    pool = m.moves
    chosen: list[str] = []

    # Signature utility moves if available
    utility_priority = [
        "fake-out", "protect", "tailwind", "trick-room", "rage-powder",
        "follow-me", "helping-hand", "encore", "taunt", "wide-guard",
        "parting-shot", "u-turn", "volt-switch", "recover", "salt-cure",
        "swords-dance", "nasty-plot", "calm-mind", "dragon-dance", "quiver-dance",
    ]

    # STAB moves (strongest)
    stab_types = [m.t1] + ([m.t2] if m.t2 else [])
    stab_moves = sorted(
        (mv for mv in pool if mv in MOVE_DB and MOVE_DB[mv][0] in stab_types and MOVE_DB[mv][2] > 0),
        key=lambda mv: -MOVE_DB[mv][2],
    )
    for mv in stab_moves[:2]:
        if mv not in chosen:
            chosen.append(mv)

    # Coverage (strong non-STAB offensive)
    cov = sorted(
        (mv for mv in pool if mv in MOVE_DB and MOVE_DB[mv][0] not in stab_types and MOVE_DB[mv][2] >= 75),
        key=lambda mv: -MOVE_DB[mv][2],
    )
    if role in ("fast_physical", "fast_special", "tr_attacker") and cov:
        for mv in cov[:1]:
            if mv not in chosen:
                chosen.append(mv)

    # Fill with utility
    for u in utility_priority:
        if len(chosen) >= 4:
            break
        if u in pool and u not in chosen:
            chosen.append(u)

    # Pad
    for mv in pool:
        if len(chosen) >= 4:
            break
        if mv in MOVE_DB and mv not in chosen:
            chosen.append(mv)

    return tuple(chosen[:4])


# --- Damage model ------------------------------------------------------------

def effective_stat(base: int, sp: int, nature_plus: bool, nature_minus: bool) -> float:
    # L50: stat = floor((2*base + 31 + 2*sp_eq) * 50/100) + 5
    # Approximation: base + sp + 15 baseline, apply nature
    v = base + sp + 5  # rough L50 level contribution
    if nature_plus: v *= 1.1
    if nature_minus: v *= 0.9
    return v


def damage_fraction(attacker: Build, defender: Build, move_key: str) -> float:
    """Expected fraction of defender HP dealt by one hit. No crit, no weather, no Intimidate layering (applied at matchup level)."""
    if move_key not in MOVE_DB:
        return 0.0
    mtype, cat, bp = MOVE_DB[move_key]
    if bp == 0:
        return 0.0

    a = attacker.mon
    d = defender.mon

    # STAB
    stab = 1.5 if mtype in (a.t1, a.t2) else 1.0
    # Pixilate / aerilate: Hyper Voice becomes Fairy
    if attacker.ability == "pixilate" and mtype == "normal":
        mtype = "fairy"
        stab = 1.5
        bp = int(bp * 1.2)
    if attacker.ability == "adaptability" and stab == 1.5:
        stab = 2.0

    # Type effectiveness
    eff = type_mult(mtype, d.types)

    # Immunity abilities
    if eff > 0:
        if defender.ability == "flash-fire" and mtype == "fire": return 0.0
        if defender.ability == "levitate" and mtype == "ground": return 0.0
        if defender.ability == "water-absorb" and mtype == "water": return 0.0
        if defender.ability == "volt-absorb" and mtype == "electric": return 0.0
        if defender.ability == "sap-sipper" and mtype == "grass": return 0.0
        if defender.ability == "lightning-rod" and mtype == "electric": return 0.0

    # Stat ratio
    if cat == "physical":
        atk_stat = effective_stat(a.atk, attacker.sp.get("atk", 0),
                                   attacker.nature_plus == "atk", attacker.nature_minus == "atk")
        def_stat = effective_stat(d.df, defender.sp.get("df", 0),
                                   defender.nature_plus == "df", defender.nature_minus == "df")
        # Intimidate layer: defender's ally Intimidate drops atk by ~25% effective (simplification)
    else:
        atk_stat = effective_stat(a.spa, attacker.sp.get("spa", 0),
                                   attacker.nature_plus == "spa", attacker.nature_minus == "spa")
        def_stat = effective_stat(d.spd, defender.sp.get("spd", 0),
                                   defender.nature_plus == "spd", defender.nature_minus == "spd")

    # Item boost
    item_mult = 1.0
    if attacker.item in ITEM_TYPE_BOOST and ITEM_TYPE_BOOST[attacker.item] == mtype:
        item_mult = 1.2

    # Ability boosts
    ab_mult = 1.0
    if attacker.ability == "tough-claws" and cat == "physical" and bp >= 60:
        ab_mult *= 1.3
    if attacker.ability == "technician" and bp <= 60:
        ab_mult *= 1.5
    if attacker.ability == "pure-power" or attacker.ability == "huge-power":
        if cat == "physical":
            atk_stat *= 2
    if attacker.ability == "defiant":
        # assume +2 from Intimidate ally pressure over a match
        if cat == "physical":
            atk_stat *= 1.3
    if attacker.ability == "supreme-overlord":
        # assume 1 ally fainted
        atk_stat *= 1.1
    if attacker.ability == "parental-bond":
        ab_mult *= 1.25  # second hit at 25%

    # Defender ability reductions
    if defender.ability == "multiscale" and True:  # assume full HP
        item_mult *= 0.5
    if defender.ability == "solid-rock" and eff > 1:
        item_mult *= 0.75
    if defender.ability == "fur-coat" and cat == "physical":
        def_stat *= 2

    # Damage formula (simplified Gen 5+)
    base_dmg = (((2 * L / 5 + 2) * bp * atk_stat / def_stat) / 50) + 2
    total = base_dmg * stab * eff * item_mult * ab_mult

    # Defender HP
    hp_stat = effective_stat(d.hp, defender.sp.get("hp", 0),
                              defender.nature_plus == "hp", defender.nature_minus == "hp") + L
    # HP formula: floor((2*base + 31 + sp_eq) * L/100) + L + 10 — approx
    hp_total = 2 * d.hp + defender.sp.get("hp", 0) + L + 10

    return float(total / hp_total)


def best_damage_against(attacker: Build, defender: Build) -> float:
    return max((damage_fraction(attacker, defender, mv) for mv in attacker.moves), default=0.0)


# --- Meta archetypes ---------------------------------------------------------

# Archetype -> list of member names (lowercase to match CSV)
# Derived from clustering pikalytics top-195.
ARCHETYPES: dict[str, list[str]] = {
    "fairy_spam": ["sneasler", "kingambit", "floette", "aerodactyl", "maushold", "delphox"],
    "sun": ["charizard", "venusaur", "incineroar", "garchomp", "milotic", "sneasler"],
    "rain": ["pelipper", "basculegion", "archaludon", "dragonite", "sneasler", "kingambit"],
    "sand": ["tyranitar", "excadrill", "rotom", "sinistcha", "incineroar", "corviknight"],
    "fat_balance": ["incineroar", "sinistcha", "floette", "aerodactyl", "garchomp", "rotom"],
    "hyper_offense": ["dragapult", "kingambit", "sneasler", "aerodactyl", "whimsicott", "garchomp"],
}
ARCHETYPE_FREQ: dict[str, float] = {
    "fairy_spam": 0.30,
    "sun": 0.15,
    "rain": 0.12,
    "sand": 0.10,
    "fat_balance": 0.18,
    "hyper_offense": 0.15,
}


# --- Team scoring ------------------------------------------------------------

def build_team(names: list[str], mons: dict[str, Mon], megas: dict[str, Mon]) -> list[Build]:
    """Build a team. Apply mega to the first eligible mon in the team (one mega)."""
    builds: list[Build] = []
    mega_used = False
    for n in names:
        key = n.lower()
        if key not in mons:
            # Try resolving "Charizard" -> "Charizard" (present) or formes
            print(f"  ! unknown mon: {n}")
            continue
        m = mons[key]
        prefer_mega = (not mega_used) and (key in megas)
        b = build_for(m, megas, prefer_mega=prefer_mega)
        if b.mon.name.lower().startswith("mega "):
            mega_used = True
        builds.append(b)
    return builds


_WEATHER_ABILITY = {"drought": "sun", "drizzle": "rain", "sand-stream": "sand"}
_WEATHER_BOOST = {
    "sun":  {"fire": 1.5, "water": 0.5},
    "rain": {"water": 1.5, "fire": 0.5},
    "sand": {},
}


def team_weather(team: list[Build]) -> str | None:
    for b in team:
        if b.ability in _WEATHER_ABILITY:
            return _WEATHER_ABILITY[b.ability]
    return None


def lineup_winrate(team: list[Build], opponent: list[Build], megas: dict[str, Mon]) -> float:
    """Score 4v4 with weather + intimidate layering."""
    our_w = team_weather(team)
    opp_w = team_weather(opponent)
    # If both have weather, we model the slower setter winning (realistic: Drizzle vs Drought is speed-tied)
    active_w = our_w  # optimistically assume ours wins — directional only
    if opp_w and not our_w:
        active_w = opp_w

    # Intimidate count
    our_int = min(2, sum(1 for b in team if b.ability == "intimidate"))
    opp_int = min(2, sum(1 for b in opponent if b.ability == "intimidate"))
    our_atk_m = max(0.5, 1.0 - 0.25 * opp_int)
    opp_atk_m = max(0.5, 1.0 - 0.25 * our_int)

    def dmg(attacker: Build, defender: Build, atk_m: float, attacker_side_w: str | None) -> float:
        base = best_damage_against(attacker, defender)
        if base == 0:
            return 0.0
        # Apply weather boost if attacker uses a matching-type STAB move and weather is active
        if attacker_side_w:
            for mv in attacker.moves:
                if mv in MOVE_DB:
                    mt, _, bp = MOVE_DB[mv]
                    if bp > 0 and mt in (attacker.mon.t1, attacker.mon.t2):
                        boost = _WEATHER_BOOST.get(attacker_side_w, {}).get(mt, 1.0)
                        if boost != 1.0:
                            base *= boost
                            break
        return base * atk_m

    def mon_value(attacker: Build, opp: list[Build], our_side: bool) -> float:
        atk_m = our_atk_m if our_side else opp_atk_m
        w = active_w  # everyone fights under the active weather
        off = np.mean([dmg(attacker, d, atk_m, w) for d in opp])
        taken_m = opp_atk_m if our_side else our_atk_m
        taken = np.mean([dmg(d, attacker, taken_m, w) for d in opp])
        spd_adv = np.mean([1.0 if attacker.effective_speed > d.effective_speed else 0.0 for d in opp])
        return off - 0.7 * taken + 0.15 * spd_adv

    our_sc = sorted([(mon_value(b, opponent, True), b) for b in team], key=lambda x: -x[0])
    their_sc = sorted([(mon_value(b, team, False), b) for b in opponent], key=lambda x: -x[0])
    our_4 = [b for _, b in our_sc[:4]]
    their_4 = [b for _, b in their_sc[:4]]

    our_off = np.mean([np.mean([dmg(a, d, our_atk_m, active_w) for d in their_4]) for a in our_4])
    their_off = np.mean([np.mean([dmg(a, d, opp_atk_m, active_w) for d in our_4]) for a in their_4])
    delta = our_off - their_off
    return float(1.0 / (1.0 + np.exp(-5 * delta)))


def score_team(team_names: list[str], mons: dict[str, Mon], megas: dict[str, Mon]) -> dict:
    team = build_team(team_names, mons, megas)
    per_arch: dict[str, float] = {}
    for arch, members in ARCHETYPES.items():
        opp = build_team(members, mons, megas)
        wr = lineup_winrate(team, opp, megas)
        per_arch[arch] = wr
    weighted = sum(ARCHETYPE_FREQ[a] * wr for a, wr in per_arch.items())
    # Shared weakness penalty: how many types hit ≥3 of team 2x+?
    shared_weak = 0
    for t in TYPES:
        hit = sum(1 for b in team if type_mult(t, b.mon.types) >= 2.0)
        if hit >= 3:
            shared_weak += 1
    return {
        "weighted": weighted - 0.05 * shared_weak,
        "per_arch": per_arch,
        "shared_weak": shared_weak,
        "team": [f"{b.mon.name} ({b.role}, {b.ability}, {b.item})" for b in team],
    }


# --- Top-tier teams to evaluate ----------------------------------------------

PIKALYTICS_TOP = [
    ("#1 Hyungwoo Shin (Sun)", ["Charizard", "Sneasler", "Milotic", "Garchomp", "Incineroar", "Venusaur"]),
    ("#2 Z2R Feitosa (Fairy Spam)", ["Talonflame", "Garchomp", "Basculegion", "Kingambit", "Sneasler", "Floette"]),
    ("#4 Benny V", ["Basculegion", "Kingambit", "Rotom", "Froslass", "Sneasler", "Clefable"]),
    ("#5 lukasjoel1", ["Garchomp", "Tyranitar", "Gengar", "Whimsicott", "Rotom", "Sneasler"]),
    ("#6 Jiang Jin-Hao (TR)", ["Incineroar", "Hatterene", "Farigiraf", "Torkoal", "Kingambit", "Charizard"]),
    ("#8 Arekusabi", ["Charizard", "Kingambit", "Incineroar", "Floette", "Aerodactyl", "Sneasler"]),
    ("#10 Juan Benitez", ["Charizard", "Whimsicott", "Farigiraf", "Sneasler", "Garchomp", "Kingambit"]),
    ("#12 Joseph Ugarte (Sand)", ["Excadrill", "Tyranitar", "Corviknight", "Hydreigon", "Rotom", "Mimikyu"]),
    ("#16 leoscerni (Rain)", ["Meganium", "Sableye", "Archaludon", "Basculegion", "Pelipper", "Sneasler"]),
    ("#20 DragonMasterCody (Rain)", ["Pelipper", "Rotom", "Basculegion", "Quaquaval", "Gengar", "Kingambit"]),
]

CANDIDATE_TEAMS = [
    ("Team A (Meta balance, my build)", ["Aerodactyl", "Sneasler", "Kingambit", "Incineroar", "Sinistcha", "Whimsicott"]),
    ("Team B (Priority + Mega Garde)", ["Gardevoir", "Dragapult", "Farigiraf", "Incineroar", "Garganacl", "Garchomp"]),
    ("Team C (Sun homage)", ["Charizard", "Venusaur", "Incineroar", "Garchomp", "Milotic", "Sneasler"]),
    ("Team D (TR anti-HO)", ["Farigiraf", "Sinistcha", "Medicham", "Rhyperior", "Conkeldurr", "Tinkaton"]),
    ("Team E (Scarf Dragapult + Dark spam)", ["Dragapult", "Kingambit", "Incineroar", "Tyranitar", "Sneasler", "Whimsicott"]),
]


# --- Main --------------------------------------------------------------------

# --- Search -----------------------------------------------------------------

# Candidate pool: meta-viable mons from pikalytics frequency + strong uninvestigated picks.
SEARCH_POOL = [
    "Sneasler", "Kingambit", "Garchomp", "Incineroar", "Floette", "Aerodactyl",
    "Sinistcha", "Basculegion", "Charizard", "Tyranitar", "Whimsicott", "Farigiraf",
    "Pelipper", "Archaludon", "Milotic", "Venusaur", "Hatterene", "Dragapult",
    "Gardevoir", "Medicham", "Rhyperior", "Conkeldurr", "Tinkaton", "Gengar",
    "Corviknight", "Rotom", "Froslass", "Excadrill", "Torkoal", "Palafin",
    "Kangaskhan", "Mamoswine", "Maushold", "Scizor", "Volcarona", "Clefable",
    "Dragonite", "Garganacl", "Talonflame", "Aegislash", "Delphox", "Kommo-o",
    "Glimmora", "Manectric", "Kleavor", "Primarina", "Meganium", "Gyarados",
]


def local_search(seed: list[str], mons: dict, megas: dict, iters: int = 50) -> tuple[list[str], dict]:
    """Hill-climb: swap one mon for a candidate, keep if score improves."""
    current = list(seed)
    best_r = score_team(current, mons, megas)
    best_score = best_r["weighted"]

    pool = [p for p in SEARCH_POOL if p not in current]

    for _ in range(iters):
        improved = False
        # Try every swap (idx in team, candidate from pool)
        for idx in range(len(current)):
            for cand in pool:
                trial = list(current)
                trial[idx] = cand
                # Same-species clause: ensure no dupes
                if len(set(t.lower() for t in trial)) < len(trial):
                    continue
                try:
                    r = score_team(trial, mons, megas)
                except Exception:
                    continue
                if r["weighted"] > best_score + 0.005:
                    best_score = r["weighted"]
                    current = trial
                    best_r = r
                    pool = [p for p in SEARCH_POOL if p not in current]
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    return current, best_r


def print_full_build(name: str, team_names: list[str], mons: dict, megas: dict) -> None:
    team = build_team(team_names, mons, megas)
    print(f"\n=== {name} ===")
    print(f"Roster: {team_names}\n")
    for b in team:
        sp_str = "/".join(str(b.sp.get(s, 0)) for s in ["hp","atk","df","spa","spd","spe"])
        nat = f"{b.nature_plus}+/{b.nature_minus}-" if b.nature_plus else "serious"
        moves = ", ".join(b.moves)
        print(f"  {b.mon.name:<22} {b.role:<14} abi={b.ability:<16} item={b.item:<16}")
        print(f"    SP={sp_str:<18} nature={nat:<14} eff_spe={b.effective_speed:.0f}")
        print(f"    moves: {moves}")


def main() -> None:
    mons = load_pokemon(ROOT / "pokemon.csv")
    megas = mega_map(mons)
    print(f"Loaded {len(mons)} mons, {len(megas)} with mega forms.\n")

    all_teams = PIKALYTICS_TOP + CANDIDATE_TEAMS
    results = []
    for label, team_names in all_teams:
        try:
            r = score_team(team_names, mons, megas)
            results.append((label, r, team_names))
        except KeyError as e:
            print(f"SKIP {label}: missing {e}")

    results.sort(key=lambda x: -x[1]["weighted"])

    print(f"{'Rank':<5} {'Team':<40} {'Score':>7}  {'Fairy':>6} {'Sun':>6} {'Rain':>6} {'Sand':>6} {'Fat':>6} {'HO':>6}  SW")
    print("-" * 110)
    for i, (label, r, _) in enumerate(results, 1):
        pa = r["per_arch"]
        print(f"{i:<5} {label[:39]:<40} {r['weighted']:>6.3f}  "
              f"{pa['fairy_spam']:>6.2f} {pa['sun']:>6.2f} {pa['rain']:>6.2f} "
              f"{pa['sand']:>6.2f} {pa['fat_balance']:>6.2f} {pa['hyper_offense']:>6.2f}  "
              f"{r['shared_weak']}")

    # Local search from top-3 seeds to find optimized teams
    print("\n=== Local search ===\n")
    seeds = results[:3]
    best_found: list[tuple[str, list[str], dict]] = []
    for label, _, team_names in seeds:
        seed_score = score_team(team_names, mons, megas)["weighted"]
        opt_names, opt_r = local_search(team_names, mons, megas, iters=30)
        delta = opt_r["weighted"] - seed_score
        tag = f"OPT from {label[:25]}"
        best_found.append((tag, opt_names, opt_r))
        print(f"  seed {label[:35]:<35} {seed_score:.3f}  →  optimized {opt_r['weighted']:.3f} (+{delta:.3f})")
        print(f"    → {opt_names}")

    # Rank all
    print("\n=== Final ranked (meta + optimized) ===\n")
    final = [(lbl, r["weighted"], names) for (lbl, r, names) in results]
    final += [(lbl, r["weighted"], names) for (lbl, names, r) in best_found]
    final.sort(key=lambda x: -x[1])
    for i, (lbl, sc, _) in enumerate(final[:10], 1):
        print(f"  {i:<3} {lbl[:45]:<45} {sc:.3f}")

    # Print full build details for the winner
    winner = final[0]
    print_full_build(winner[0], winner[2], mons, megas)


if __name__ == "__main__":
    main()
