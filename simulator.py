# /// script
# dependencies = ["numpy>=1.26"]
# requires-python = ">=3.11"
# ///
"""
Pokemon Champions battle simulator with:
  - Correct Champions stat formula (Smogon research)
  - Damage RNG 86-100 (Champions-specific)
  - Status effects (burn/paralysis/sleep) with Champions timings
  - Trick Room speed reversal
  - Weather (sun/rain/sand)
  - Intimidate stacking
  - Switching mechanics via greedy policy
  - Monte Carlo 4v4 battles from 6-mon rosters

Run:  uv run simulator.py
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).parent

# --- Type chart --------------------------------------------------------------

TYPES = [
    "normal","fire","water","electric","grass","ice","fighting","poison",
    "ground","flying","psychic","bug","rock","ghost","dragon","dark","steel","fairy",
]
_CHART: dict[str, dict[str, float]] = {
    "normal":   {"rock":0.5,"ghost":0.0,"steel":0.5},
    "fire":     {"fire":0.5,"water":0.5,"grass":2.0,"ice":2.0,"bug":2.0,"rock":0.5,"dragon":0.5,"steel":2.0},
    "water":    {"fire":2.0,"water":0.5,"grass":0.5,"ground":2.0,"rock":2.0,"dragon":0.5},
    "electric": {"water":2.0,"electric":0.5,"grass":0.5,"ground":0.0,"flying":2.0,"dragon":0.5},
    "grass":    {"fire":0.5,"water":2.0,"grass":0.5,"poison":0.5,"ground":2.0,"flying":0.5,"bug":0.5,"rock":2.0,"dragon":0.5,"steel":0.5},
    "ice":      {"fire":0.5,"water":0.5,"grass":2.0,"ice":0.5,"ground":2.0,"flying":2.0,"dragon":2.0,"steel":0.5},
    "fighting": {"normal":2.0,"ice":2.0,"poison":0.5,"flying":0.5,"psychic":0.5,"bug":0.5,"rock":2.0,"ghost":0.0,"dark":2.0,"steel":2.0,"fairy":0.5},
    "poison":   {"grass":2.0,"poison":0.5,"ground":0.5,"rock":0.5,"ghost":0.5,"steel":0.0,"fairy":2.0},
    "ground":   {"fire":2.0,"electric":2.0,"grass":0.5,"poison":2.0,"flying":0.0,"bug":0.5,"rock":2.0,"steel":2.0},
    "flying":   {"electric":0.5,"grass":2.0,"fighting":2.0,"bug":2.0,"rock":0.5,"steel":0.5},
    "psychic":  {"fighting":2.0,"poison":2.0,"psychic":0.5,"dark":0.0,"steel":0.5},
    "bug":      {"fire":0.5,"grass":2.0,"fighting":0.5,"poison":0.5,"flying":0.5,"psychic":2.0,"ghost":0.5,"dark":2.0,"steel":0.5,"fairy":0.5},
    "rock":     {"fire":2.0,"ice":2.0,"fighting":0.5,"ground":0.5,"flying":2.0,"bug":2.0,"steel":0.5},
    "ghost":    {"normal":0.0,"psychic":2.0,"ghost":2.0,"dark":0.5},
    "dragon":   {"dragon":2.0,"steel":0.5,"fairy":0.0},
    "dark":     {"fighting":0.5,"psychic":2.0,"ghost":2.0,"dark":0.5,"fairy":0.5},
    "steel":    {"fire":0.5,"water":0.5,"electric":0.5,"ice":2.0,"rock":2.0,"steel":0.5,"fairy":2.0},
    "fairy":    {"fire":0.5,"fighting":2.0,"poison":0.5,"dragon":2.0,"dark":2.0,"steel":0.5},
}
def type_mult(atk: str, defs: tuple[str, ...]) -> float:
    m = 1.0
    for d in defs:
        if d: m *= _CHART.get(atk, {}).get(d, 1.0)
    return m

# --- Move database -----------------------------------------------------------

# type, category, power, secondary_effect (status/chance), priority
MOVE_DB: dict[str, tuple[str, str, int, dict, int]] = {
    # Fire
    "flare-blitz": ("fire","physical",120,{"recoil":0.33,"burn":0.1},0),
    "heat-wave": ("fire","special",95,{"burn":0.1,"spread":True},0),
    "flamethrower": ("fire","special",90,{"burn":0.1},0),
    "fire-blast": ("fire","special",110,{"burn":0.1},0),
    "overheat": ("fire","special",130,{"self_spa_drop":2},0),
    "temper-flare": ("fire","physical",75,{},0),
    # Water
    "hydro-pump": ("water","special",110,{},0),
    "scald": ("water","special",80,{"burn":0.3},0),
    "surf": ("water","special",90,{"spread":True},0),
    "liquidation": ("water","physical",85,{},0),
    "wave-crash": ("water","physical",120,{"recoil":0.33},0),
    "jet-punch": ("water","physical",80,{},1),
    "aqua-jet": ("water","physical",40,{},1),
    "flip-turn": ("water","physical",60,{"switch":True},0),
    # Ice
    "ice-beam": ("ice","special",90,{"freeze":0.1},0),
    "blizzard": ("ice","special",110,{"freeze":0.1,"spread":True},0),
    "ice-punch": ("ice","physical",75,{"freeze":0.1},0),
    "icicle-spear": ("ice","physical",25,{"hits":3},0),
    "triple-axel": ("ice","physical",40,{"hits":3,"accuracy":0.9},0),
    "ice-spinner": ("ice","physical",80,{},0),
    # Electric
    "thunderbolt": ("electric","special",90,{"paralyze":0.1},0),
    "thunder": ("electric","special",110,{"paralyze":0.3,"accuracy":0.7},0),
    "electro-shot": ("electric","special",130,{"charge_except_rain":True},0),
    "volt-switch": ("electric","special",70,{"switch":True},0),
    "wild-charge": ("electric","physical",90,{"recoil":0.25},0),
    # Grass
    "giga-drain": ("grass","special",75,{"drain":0.5},0),
    "energy-ball": ("grass","special",90,{},0),
    "leaf-storm": ("grass","special",130,{"self_spa_drop":2},0),
    "power-whip": ("grass","physical",120,{"accuracy":0.85},0),
    "matcha-gotcha": ("grass","special",80,{"drain":0.5,"spread":True},0),
    "seed-bomb": ("grass","physical",80,{},0),
    "grassy-glide": ("grass","physical",55,{"terrain_priority":"grassy"},0),
    # Fighting
    "close-combat": ("fighting","physical",120,{"self_def_drop":1,"self_spd_drop":1},0),
    "high-jump-kick": ("fighting","physical",130,{"crash":0.5,"accuracy":0.9},0),
    "drain-punch": ("fighting","physical",75,{"drain":0.5},0),
    "mach-punch": ("fighting","physical",40,{},1),
    "aura-sphere": ("fighting","special",80,{},0),
    "focus-blast": ("fighting","special",120,{"accuracy":0.7},0),
    "superpower": ("fighting","physical",120,{"self_atk_drop":1,"self_def_drop":1},0),
    "body-press": ("fighting","physical",80,{"use_def_stat":True},0),
    "low-kick": ("fighting","physical",60,{},0),
    # Poison
    "sludge-bomb": ("poison","special",90,{"poison":0.3},0),
    "gunk-shot": ("poison","physical",120,{"poison":0.3,"accuracy":0.8},0),
    "poison-jab": ("poison","physical",80,{"poison":0.3},0),
    # Ground
    "earthquake": ("ground","physical",100,{"spread":True},0),
    "earth-power": ("ground","special",90,{"spd_drop_target":0.1},0),
    "high-horsepower": ("ground","physical",95,{},0),
    "stomping-tantrum": ("ground","physical",75,{},0),
    # Flying
    "hurricane": ("flying","special",110,{"confuse":0.3,"accuracy":0.7},0),
    "brave-bird": ("flying","physical",120,{"recoil":0.33},0),
    "air-slash": ("flying","special",75,{"flinch":0.3},0),
    "acrobatics": ("flying","physical",55,{},0),
    "dual-wingbeat": ("flying","physical",40,{"hits":2,"accuracy":0.9},0),
    # Psychic
    "psychic": ("psychic","special",90,{"spd_drop_target":0.1},0),
    "psyshock": ("psychic","special",80,{"use_def_stat":True},0),
    "zen-headbutt": ("psychic","physical",80,{"flinch":0.2},0),
    "psychic-noise": ("psychic","special",75,{"heal_block":True},0),
    # Bug
    "bug-buzz": ("bug","special",90,{},0),
    "x-scissor": ("bug","physical",80,{},0),
    "u-turn": ("bug","physical",70,{"switch":True},0),
    "lunge": ("bug","physical",80,{"atk_drop_target":1},0),
    # Rock
    "rock-slide": ("rock","physical",75,{"flinch":0.3,"spread":True},0),
    "stone-edge": ("rock","physical",100,{"crit":0.125,"accuracy":0.8},0),
    "power-gem": ("rock","special",80,{},0),
    "meteor-beam": ("rock","special",120,{"charge":True,"self_spa_up":1},0),
    # Ghost
    "shadow-ball": ("ghost","special",80,{"spd_drop_target":0.2},0),
    "poltergeist": ("ghost","physical",110,{},0),
    "phantom-force": ("ghost","physical",90,{"charge":True},0),
    "shadow-claw": ("ghost","physical",70,{"crit":0.125},0),
    "hex": ("ghost","special",65,{"status_2x":True},0),
    "last-respects": ("ghost","physical",50,{"scale_with_fainted":True},0),
    # Dragon
    "draco-meteor": ("dragon","special",130,{"self_spa_drop":2,"accuracy":0.9},0),
    "dragon-pulse": ("dragon","special",85,{},0),
    "outrage": ("dragon","physical",120,{"lock":3,"confuse_self":True},0),
    "dragon-claw": ("dragon","physical",80,{},0),
    "breaking-swipe": ("dragon","physical",60,{"atk_drop_target":1,"spread":True},0),
    "dragon-darts": ("dragon","physical",50,{"hits":2},0),
    "scale-shot": ("dragon","physical",25,{"hits":3,"self_def_drop":1,"self_spe_up":1},0),
    # Dark
    "dark-pulse": ("dark","special",80,{"flinch":0.2},0),
    "crunch": ("dark","physical",80,{"def_drop_target":0.2},0),
    "knock-off": ("dark","physical",65,{"knock":True},0),
    "kowtow-cleave": ("dark","physical",85,{"always_hit":True},0),
    "sucker-punch": ("dark","physical",70,{"only_if_attacking":True},1),
    "foul-play": ("dark","physical",95,{"use_target_atk":True},0),
    "darkest-lariat": ("dark","physical",85,{"ignore_boosts":True},0),
    "throat-chop": ("dark","physical",80,{"block_sound":True},0),
    "parting-shot": ("dark","status",0,{"atk_drop_target":1,"spa_drop_target":1,"switch":True},0),
    # Steel
    "iron-head": ("steel","physical",80,{"flinch":0.3},0),
    "flash-cannon": ("steel","special",80,{"spd_drop_target":0.1},0),
    "gigaton-hammer": ("steel","physical",160,{"cooldown":True},0),
    "steel-beam": ("steel","special",140,{"self_damage":0.5},0),
    # Fairy
    "moonblast": ("fairy","special",95,{"spa_drop_target":0.3},0),
    "play-rough": ("fairy","physical",90,{"atk_drop_target":0.1,"accuracy":0.9},0),
    "dazzling-gleam": ("fairy","special",80,{"spread":True},0),
    "draining-kiss": ("fairy","special",50,{"drain":0.75},0),
    # Normal
    "hyper-voice": ("normal","special",90,{"spread":True},0),
    "body-slam": ("normal","physical",85,{"paralyze":0.3},0),
    "return": ("normal","physical",102,{},0),
    "headbutt": ("normal","physical",70,{"flinch":0.3},0),
    "double-edge": ("normal","physical",120,{"recoil":0.33},0),
    "facade": ("normal","physical",70,{"doubled_if_statused":True},0),
    "fake-out": ("normal","physical",40,{"flinch":1.0,"first_turn_only":True},3),
    # Signature
    "dire-claw": ("poison","physical",80,{"status_any":0.5},0),
    "population-bomb": ("normal","physical",20,{"hits":10,"accuracy":0.9},0),
    # Status / utility
    "protect": ("normal","status",0,{"protect":True},4),
    "helping-hand": ("normal","status",0,{"boost_ally":1.5},5),
    "tailwind": ("flying","status",0,{"tailwind":4},0),
    "trick-room": ("psychic","status",0,{"trick_room":5},-7),
    "rage-powder": ("bug","status",0,{"redirect":True},3),
    "follow-me": ("normal","status",0,{"redirect":True},3),
    "encore": ("normal","status",0,{"encore":True},5),
    "taunt": ("dark","status",0,{"taunt":True},0),
    "wide-guard": ("rock","status",0,{"wide_guard":True},3),
    "recover": ("normal","status",0,{"heal":0.5},0),
    "salt-cure": ("rock","special",40,{"salt_cure":True},0),
    "weather-ball": ("normal","special",50,{"weather_type":True},0),  # becomes fire/water/rock/ice + 100BP in weather
}

# Items that boost type damage by 1.2
ITEM_TYPE_BOOST = {
    "charcoal":"fire","mystic-water":"water","magnet":"electric","miracle-seed":"grass",
    "never-melt-ice":"ice","black-belt":"fighting","poison-barb":"poison","soft-sand":"ground",
    "sharp-beak":"flying","twisted-spoon":"psychic","silver-powder":"bug","hard-stone":"rock",
    "spell-tag":"ghost","dragon-fang":"dragon","black-glasses":"dark","metal-coat":"steel",
    "fairy-feather":"fairy","silk-scarf":"normal",
}

# --- Data load ---------------------------------------------------------------

@dataclass(frozen=True)
class Mon:
    key: str; name: str; t1: str; t2: str
    hp: int; atk: int; df: int; spa: int; spd: int; spe: int
    abilities: tuple[str, ...]; moves: frozenset[str]

    @property
    def types(self) -> tuple[str, ...]:
        return (self.t1, self.t2) if self.t2 else (self.t1,)

def load_pokemon(path: Path) -> dict[str, Mon]:
    out: dict[str, Mon] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row["name"].lower()] = Mon(
                key=row["key"], name=row["name"],
                t1=row["type1"], t2=row["type2"] or "",
                hp=int(row["hp"]), atk=int(row["attack"]), df=int(row["defense"]),
                spa=int(row["special_attack"]), spd=int(row["special_defense"]), spe=int(row["speed"]),
                abilities=tuple(row["abilities"].split("|")),
                moves=frozenset(row["moves"].split("|")),
            )
    return out

def mega_map(mons: dict[str, Mon]) -> dict[str, Mon]:
    out: dict[str, Mon] = {}
    for name, m in mons.items():
        if name.startswith("mega "):
            base = name.removeprefix("mega ")
            out.setdefault(base, m)
    return out

# --- Stats & build ----------------------------------------------------------

# Champions stat formula (Smogon mechanics research):
#   HP  = baseHP + SP + 75
#   stat = nature * (base + SP + 20)
def champ_hp(base: int, sp: int) -> int:
    return base + sp + 75

def champ_stat(base: int, sp: int, nat: float) -> float:
    return nat * (base + sp + 20)

NATURE: dict[str, dict[str, float]] = {
    "serious": {},
    "jolly":   {"spe": 1.1, "spa": 0.9},
    "adamant": {"atk": 1.1, "spa": 0.9},
    "modest":  {"spa": 1.1, "atk": 0.9},
    "timid":   {"spe": 1.1, "atk": 0.9},
    "careful": {"spd": 1.1, "spa": 0.9},
    "bold":    {"df":  1.1, "atk": 0.9},
    "impish":  {"df":  1.1, "spa": 0.9},
    "brave":   {"atk": 1.1, "spe": 0.9},
    "relaxed": {"df":  1.1, "spe": 0.9},
    "quiet":   {"spa": 1.1, "spe": 0.9},
    "sassy":   {"spd": 1.1, "spe": 0.9},
}

@dataclass
class Build:
    mon: Mon
    ability: str
    item: str
    nature: str
    sp: dict[str, int]
    moves: tuple[str, ...]
    is_mega: bool = False

    def stat(self, s: str) -> float:
        nat_mults = NATURE.get(self.nature, {})
        n = nat_mults.get(s, 1.0)
        if s == "hp":
            return champ_hp(self.mon.hp, self.sp.get("hp", 0))
        base = {"atk": self.mon.atk, "df": self.mon.df, "spa": self.mon.spa,
                "spd": self.mon.spd, "spe": self.mon.spe}[s]
        return champ_stat(base, self.sp.get(s, 0), n)

    @property
    def max_hp(self) -> int:
        return int(self.stat("hp"))

    @property
    def spe(self) -> float:
        return self.stat("spe")

# --- Build selection (auto) -------------------------------------------------

_ABIL_PRIORITY = [
    "intimidate","magic-bounce","prankster","armor-tail","pure-power","pixilate",
    "drought","drizzle","sand-stream","unburden","sand-rush","protean","infiltrator",
    "defiant","adaptability","magic-guard","purifying-salt","stamina","rough-skin",
    "liquid-voice","flash-fire","flame-body","tough-claws","huge-power","technician",
    "parental-bond","multiscale","mold-breaker","supreme-overlord","hospitality",
]

def _pick_ability(m: Mon) -> str:
    for a in _ABIL_PRIORITY:
        if a in m.abilities: return a
    return m.abilities[0] if m.abilities else ""

def _pick_role(m: Mon) -> str:
    atk, spa = m.atk, m.spa
    bulk = m.hp + (m.df + m.spd) // 2
    if m.spe <= 60 and bulk >= 230: return "tr" if max(atk, spa) >= 100 else "support"
    if m.spe >= 95 and max(atk, spa) >= 100: return "fast_phys" if atk > spa else "fast_spec"
    if bulk >= 250: return "wall"
    return "fast_phys" if atk > spa else "fast_spec"

_UTILITY_PRIORITY = [
    "fake-out","protect","tailwind","trick-room","rage-powder","follow-me",
    "helping-hand","encore","taunt","wide-guard","parting-shot","u-turn",
    "volt-switch","recover","swords-dance","nasty-plot","calm-mind",
    "dragon-dance","quiver-dance",
]

def _pick_moves(m: Mon, role: str) -> tuple[str, ...]:
    pool = m.moves
    stab = (m.t1, m.t2)
    stab_sorted = sorted(
        (mv for mv in pool if mv in MOVE_DB and MOVE_DB[mv][0] in stab and MOVE_DB[mv][2] > 0),
        key=lambda mv: -MOVE_DB[mv][2],
    )
    chosen: list[str] = []
    for mv in stab_sorted[:2]:
        if mv not in chosen: chosen.append(mv)

    # Coverage
    cov = sorted(
        (mv for mv in pool if mv in MOVE_DB and MOVE_DB[mv][0] not in stab and MOVE_DB[mv][2] >= 75),
        key=lambda mv: -MOVE_DB[mv][2],
    )
    if role in ("fast_phys","fast_spec","tr") and cov:
        for mv in cov[:1]:
            if mv not in chosen: chosen.append(mv)

    for u in _UTILITY_PRIORITY:
        if len(chosen) >= 4: break
        if u in pool and u not in chosen:
            chosen.append(u)
    for mv in pool:
        if len(chosen) >= 4: break
        if mv in MOVE_DB and mv not in chosen:
            chosen.append(mv)
    return tuple(chosen[:4])

def _pick_item(m: Mon, role: str, moves: tuple[str, ...]) -> str:
    if role in ("wall","support","tr"): return "leftovers"
    # Best STAB attacker type → matching boost item
    best_bp = 0; best_type = m.t1
    for mv in moves:
        if mv in MOVE_DB:
            mt, _, bp, _, _ = MOVE_DB[mv]
            if bp > 0 and mt in (m.t1, m.t2) and bp > best_bp:
                best_bp, best_type = bp, mt
    for it, ty in ITEM_TYPE_BOOST.items():
        if ty == best_type: return it
    return "focus-sash"

def _pick_nature(m: Mon, role: str) -> str:
    if role == "fast_phys": return "jolly"
    if role == "fast_spec": return "timid" if m.atk <= 60 else "modest"
    if role == "tr": return "brave" if m.atk >= m.spa else "quiet"
    if role == "wall": return "impish" if m.df < m.spd else "careful"
    return "careful"

def _pick_sp(role: str) -> dict[str, int]:
    if role == "fast_phys": return {"hp":2,"atk":32,"spe":32}
    if role == "fast_spec": return {"hp":2,"spa":32,"spe":32}
    if role == "tr":        return {"hp":32,"atk":32,"df":2}
    if role == "wall":      return {"hp":32,"df":16,"spd":16,"spe":2}
    return {"hp":32,"spd":32,"spe":2}  # support

def build_for(m: Mon) -> Build:
    role = _pick_role(m)
    moves = _pick_moves(m, role)
    return Build(
        mon=m, ability=_pick_ability(m),
        item=_pick_item(m, role, moves),
        nature=_pick_nature(m, role),
        sp=_pick_sp(role), moves=moves,
        is_mega=m.name.lower().startswith("mega "),
    )

def build_team(names: list[str], mons: dict[str, Mon], megas: dict[str, Mon]) -> list[Build]:
    out: list[Build] = []
    mega_used = False
    for n in names:
        key = n.lower()
        if key not in mons: continue
        m = mons[key]
        if not mega_used and key in megas:
            m = megas[key]; mega_used = True
        out.append(build_for(m))
    return out

# --- Battle state ----------------------------------------------------------

@dataclass
class ActiveMon:
    build: Build
    hp: int
    status: str | None = None  # "brn" | "par" | "slp" | "frz" | "psn" | "tox" | None
    sleep_turns: int = 0  # Champions: turn counter
    freeze_turns: int = 0
    stages: dict[str, int] = field(default_factory=lambda: {"atk":0,"df":0,"spa":0,"spd":0,"spe":0})
    protected_last: bool = False
    just_switched_in: bool = True
    charging: str | None = None  # move name if charging (e.g., phantom-force)
    tox_counter: int = 0

    @property
    def alive(self) -> bool: return self.hp > 0

    def stat_stage_mult(self, s: str) -> float:
        n = self.stages[s]
        if n >= 0: return (2 + n) / 2
        return 2 / (2 - n)

    def eff_stat(self, s: str) -> float:
        raw = self.build.stat(s)
        raw *= self.stat_stage_mult(s)
        if s == "atk" and self.status == "brn":
            raw *= 0.5
        if s == "spe" and self.status == "par":
            raw *= 0.5
        return raw

@dataclass
class Side:
    roster: list[Build]
    active: list[ActiveMon]     # 2 slots (doubles); None-valued fainted
    bench: list[ActiveMon]
    tailwind_turns: int = 0
    intimidate_stacks: int = 0  # cumulative Intim attack debuff we've dropped onto opponent? handled per-switch
    has_weather_setter: bool = False
    has_tr_setter: bool = False

# --- Damage calc (Champions-specific) --------------------------------------

def calc_damage(
    attacker: ActiveMon, defender: ActiveMon, move: str,
    weather: str | None, tr: bool, spread: bool,
    attacker_side: Side, defender_side: Side,
) -> tuple[int, bool, dict]:
    """Returns (damage, hit, meta) where meta carries effect info."""
    if move not in MOVE_DB:
        return 0, False, {}
    mtype, cat, bp, effects, _prio = MOVE_DB[move]
    meta: dict = {"effects": effects, "type": mtype, "cat": cat}

    if cat == "status" or bp == 0:
        return 0, True, meta  # utility

    # Weather Ball: becomes weather type + 100 BP
    if move == "weather-ball":
        if weather == "sun": mtype = "fire"
        elif weather == "rain": mtype = "water"
        elif weather == "sand": mtype = "rock"
        bp = 100 if weather else 50
        meta["type"] = mtype

    # Electro Shot: auto-fires in rain
    if move == "electro-shot" and weather != "rain":
        # Treat as a charging move (lose a turn) — for sim simplicity, halve BP this turn
        bp = int(bp * 0.5)
        meta["charged"] = True

    # Accuracy
    acc = effects.get("accuracy", 1.0)
    if effects.get("always_hit"): acc = 1.0
    if random.random() > acc:
        return 0, False, meta

    # STAB
    atk_mon = attacker.build.mon
    is_stab = mtype in (atk_mon.t1, atk_mon.t2)
    stab = 1.5 if is_stab else 1.0
    if attacker.build.ability == "adaptability" and is_stab:
        stab = 2.0
    if attacker.build.ability == "pixilate" and mtype == "normal":
        mtype = "fairy"; stab = 1.5; bp = int(bp * 1.2); meta["type"] = "fairy"
    if attacker.build.ability == "liquid-voice" and move in ("hyper-voice","alluring-voice","boomburst"):
        mtype = "water"; stab = 1.5 if "water" in (atk_mon.t1, atk_mon.t2) else 1.0; meta["type"] = "water"

    # Type effectiveness
    eff = type_mult(mtype, defender.build.mon.types)

    # Ability immunities
    def_ab = defender.build.ability
    if eff > 0:
        if def_ab == "flash-fire" and mtype == "fire": return 0, True, {**meta, "immune":True}
        if def_ab == "levitate" and mtype == "ground": return 0, True, {**meta, "immune":True}
        if def_ab == "water-absorb" and mtype == "water": return 0, True, {**meta, "immune":True}
        if def_ab == "volt-absorb" and mtype == "electric": return 0, True, {**meta, "immune":True}
        if def_ab == "sap-sipper" and mtype == "grass": return 0, True, {**meta, "immune":True}
        if def_ab == "lightning-rod" and mtype == "electric": return 0, True, {**meta, "immune":True}
        if def_ab == "motor-drive" and mtype == "electric": return 0, True, {**meta, "immune":True}
    if eff == 0:
        return 0, True, {**meta, "immune":True}

    # Stats
    if effects.get("use_def_stat"):
        atk_stat = attacker.eff_stat("df")
    elif effects.get("use_target_atk"):
        atk_stat = defender.eff_stat("atk")
    elif cat == "physical":
        atk_stat = attacker.eff_stat("atk")
    else:
        atk_stat = attacker.eff_stat("spa")

    if effects.get("use_def_stat") or cat == "physical":
        def_stat = defender.eff_stat("df")
    else:
        def_stat = defender.eff_stat("spd")

    if attacker.build.ability in ("pure-power","huge-power") and cat == "physical":
        atk_stat *= 2
    if defender.build.ability == "fur-coat" and cat == "physical":
        def_stat *= 2

    # Item boost
    item_mult = 1.0
    if attacker.build.item in ITEM_TYPE_BOOST and ITEM_TYPE_BOOST[attacker.build.item] == mtype:
        item_mult = 1.2

    # Ability boosts
    ab = attacker.build.ability
    ab_mult = 1.0
    if ab == "tough-claws" and cat == "physical" and bp >= 60: ab_mult *= 1.3
    if ab == "technician" and bp <= 60: ab_mult *= 1.5
    if ab == "supreme-overlord":
        fainted = sum(1 for x in attacker_side.roster if x is not None) - \
                  sum(1 for x in attacker_side.active + attacker_side.bench if x.alive)
        ab_mult *= 1.0 + 0.1 * max(0, fainted)
    if ab == "parental-bond" and cat in ("physical","special") and bp > 0:
        ab_mult *= 1.25
    if ab == "sand-force" and weather == "sand" and mtype in ("rock","ground","steel"):
        ab_mult *= 1.3

    # Defender reductions
    if def_ab == "multiscale" and defender.hp == defender.build.max_hp:
        item_mult *= 0.5
    if def_ab == "solid-rock" and eff > 1:
        item_mult *= 0.75
    if def_ab == "purifying-salt" and mtype == "ghost":
        item_mult *= 0.5

    # Weather multipliers
    if weather == "sun":
        if mtype == "fire": ab_mult *= 1.5
        if mtype == "water": ab_mult *= 0.5
    elif weather == "rain":
        if mtype == "water": ab_mult *= 1.5
        if mtype == "fire": ab_mult *= 0.5

    # Burn
    if attacker.status == "brn" and cat == "physical" and ab != "guts":
        atk_stat *= 0.5
    if ab == "guts" and attacker.status is not None and cat == "physical":
        atk_stat *= 1.5

    # Screens / spread reduction in doubles
    spread_mult = 0.75 if (spread and effects.get("spread")) else 1.0

    # Base damage (L50) — per-step flooring per mainline
    L = 50
    base = (((2 * L // 5 + 2) * bp * atk_stat) // def_stat) // 50 + 2

    # Crit (Gen 6+: 1.5x, not 2.0x)
    crit_chance = 1/24
    if effects.get("crit"): crit_chance = effects["crit"]
    crit = 1.5 if random.random() < crit_chance else 1.0

    # Hex doubles on statused target
    extra = 1.0
    if effects.get("status_2x") and defender.status is not None:
        extra = 2.0

    # Champions RNG 86-100
    rng = random.randint(86, 100) / 100.0

    # Multi-hits
    hits = effects.get("hits", 1)

    total_base = base * stab * eff * item_mult * ab_mult * crit * rng * spread_mult * extra
    total = int(total_base * hits)

    return max(1, total), True, meta

# --- Simulation engine -----------------------------------------------------

def opponent_alive(side: Side) -> list[ActiveMon]:
    return [m for m in side.active if m.alive]

def get_speed_order(active: list[tuple[ActiveMon, str]], tr: bool) -> list[int]:
    """Return indices ordered by move priority, then speed (or reverse under TR)."""
    order = list(range(len(active)))
    def key(i):
        mon, move = active[i]
        pri = MOVE_DB[move][4] if move in MOVE_DB else 0
        # Prankster: status moves get +1
        if mon.build.ability == "prankster" and move in MOVE_DB and MOVE_DB[move][1] == "status":
            pri += 1
        spe = mon.eff_stat("spe")
        if tr: spe = -spe
        return (-pri, -spe, random.random())
    order.sort(key=key)
    return order

def apply_end_of_turn_status(mon: ActiveMon) -> None:
    if not mon.alive: return
    max_hp = mon.build.max_hp
    if mon.status == "brn":
        mon.hp = max(0, mon.hp - max_hp // 16)
    elif mon.status == "psn":
        mon.hp = max(0, mon.hp - max_hp // 8)
    elif mon.status == "tox":
        mon.tox_counter += 1
        mon.hp = max(0, mon.hp - (max_hp * mon.tox_counter) // 16)
    # Leftovers
    if mon.build.item == "leftovers" and mon.hp < max_hp:
        mon.hp = min(max_hp, mon.hp + max_hp // 16)

def choose_target(attacker: ActiveMon, targets: list[ActiveMon]) -> ActiveMon | None:
    live = [t for t in targets if t.alive]
    if not live: return None
    # Prefer super-effective; break ties by lowest HP%
    def key(t: ActiveMon) -> tuple[float, float]:
        best_mult = 0.0
        for mv in attacker.build.moves:
            if mv in MOVE_DB and MOVE_DB[mv][2] > 0:
                e = type_mult(MOVE_DB[mv][0], t.build.mon.types)
                if e > best_mult: best_mult = e
        return (-best_mult, t.hp / t.build.max_hp)
    return min(live, key=key)

def choose_move(attacker: ActiveMon, opp_targets: list[ActiveMon], ally: ActiveMon | None, state: dict) -> str:
    """Greedy-ish policy: max expected damage, TR/tailwind setup turn 1 if slow."""
    moves = attacker.build.moves
    live_opps = [t for t in opp_targets if t.alive]
    if not live_opps: return "protect" if "protect" in moves else moves[0]

    # Turn-1 Fake Out if available
    if attacker.just_switched_in and "fake-out" in moves:
        return "fake-out"

    # Speed control setup
    if not state.get("tr_setter_acted") and "trick-room" in moves and attacker.eff_stat("spe") < 80:
        return "trick-room"
    if not state.get("tailwind_up") and "tailwind" in moves and state["turn"] <= 2:
        return "tailwind"

    # Max damage projection: pick move with highest expected damage × target HP%
    best = None
    best_score = -1
    for mv in moves:
        if mv not in MOVE_DB: continue
        mt, cat, bp, _, _ = MOVE_DB[mv]
        if bp == 0: continue
        # Rough projection vs target with highest SE
        for t in live_opps:
            e = type_mult(mt, t.build.mon.types)
            if e == 0: continue
            stab = 1.5 if mt in (attacker.build.mon.types) else 1.0
            proj = bp * stab * e
            if proj > best_score:
                best_score = proj; best = mv
    if best: return best
    # Fallback
    return moves[0]

def simulate_battle(team_a: list[Build], team_b: list[Build], max_turns: int = 15) -> str:
    """Returns 'A', 'B', or 'draw'."""
    # Each side brings best 4 by raw offensive value; lead = best 2
    def bring4(team: list[Build], opp: list[Build]) -> list[Build]:
        def val(b: Build) -> float:
            # Offensive expected damage vs avg opp
            tot = 0.0
            for o in opp:
                for mv in b.moves:
                    if mv in MOVE_DB and MOVE_DB[mv][2] > 0:
                        mt = MOVE_DB[mv][0]
                        e = type_mult(mt, o.mon.types)
                        stab = 1.5 if mt in (b.mon.types) else 1.0
                        tot += MOVE_DB[mv][2] * stab * e
                        break
            return tot
        return sorted(team, key=lambda b: -val(b))[:4]

    a4 = bring4(team_a, team_b)
    b4 = bring4(team_b, team_a)

    def mk_side(mons: list[Build]) -> Side:
        actives = [ActiveMon(build=m, hp=m.max_hp) for m in mons[:2]]
        bench = [ActiveMon(build=m, hp=m.max_hp) for m in mons[2:]]
        return Side(roster=mons, active=actives, bench=bench,
                    has_weather_setter=any(b.ability in ("drought","drizzle","sand-stream") for b in mons),
                    has_tr_setter=any("trick-room" in b.moves for b in mons))

    A = mk_side(a4); B = mk_side(b4)

    # Initial weather
    weather: str | None = None
    # Fastest weather setter active wins
    all_setters = [(s, m) for s in [A, B] for m in s.active if m.build.ability in ("drought","drizzle","sand-stream")]
    if all_setters:
        winner = max(all_setters, key=lambda p: p[1].eff_stat("spe"))
        w_abil = winner[1].build.ability
        weather = {"drought":"sun","drizzle":"rain","sand-stream":"sand"}[w_abil]

    # Initial Intimidate
    for side, opp in [(A, B), (B, A)]:
        for m in side.active:
            if m.build.ability == "intimidate":
                for o in opp.active:
                    if o.alive and o.build.ability not in ("clear-body","own-tempo","inner-focus","scrappy"):
                        o.stages["atk"] = max(-6, o.stages["atk"] - 1)

    tr = False; tr_turns = 0
    state_a = {"turn": 0, "tailwind_up": False, "tr_setter_acted": False}
    state_b = {"turn": 0, "tailwind_up": False, "tr_setter_acted": False}

    for turn in range(1, max_turns + 1):
        state_a["turn"] = turn; state_b["turn"] = turn

        # Pick moves for each active mon
        choices: list[tuple[ActiveMon, str, Side, Side]] = []  # (mon, move, side, opp_side)
        for mon in A.active:
            if not mon.alive: continue
            mv = choose_move(mon, B.active, None, state_a)
            choices.append((mon, mv, A, B))
        for mon in B.active:
            if not mon.alive: continue
            mv = choose_move(mon, A.active, None, state_b)
            choices.append((mon, mv, B, A))

        # Order by priority + speed (or inverse under TR)
        order = get_speed_order([(m, mv) for (m, mv, _, _) in choices], tr)

        for idx in order:
            attacker, move, side, opp = choices[idx]
            if not attacker.alive: continue

            # Status-prevents-move
            if attacker.status == "slp":
                # Champions sleep: turn 1 asleep, turn 2 1/3 chance to wake, turn 3 wakes
                attacker.sleep_turns += 1
                if attacker.sleep_turns == 1: continue
                if attacker.sleep_turns == 2 and random.random() >= 1/3: continue
                if attacker.sleep_turns >= 3: attacker.status = None; attacker.sleep_turns = 0
            if attacker.status == "frz":
                attacker.freeze_turns += 1
                if random.random() < 0.25 or attacker.freeze_turns >= 3:
                    attacker.status = None; attacker.freeze_turns = 0
                else:
                    continue
            if attacker.status == "par" and random.random() < 1/8:
                continue  # Champions paralysis: 1/8

            if move not in MOVE_DB:
                continue

            mtype, cat, bp, effects, _ = MOVE_DB[move]

            # Utility moves
            if cat == "status":
                if move == "trick-room":
                    tr = not tr; tr_turns = 5 if tr else 0
                    if side is A: state_a["tr_setter_acted"] = True
                    else: state_b["tr_setter_acted"] = True
                elif move == "tailwind":
                    side.tailwind_turns = 4
                    if side is A: state_a["tailwind_up"] = True
                    else: state_b["tailwind_up"] = True
                elif move == "protect":
                    attacker.protected_last = True
                elif move == "recover":
                    attacker.hp = min(attacker.build.max_hp, attacker.hp + attacker.build.max_hp // 2)
                # Other status: no-op for sim simplicity
                continue

            # Pick target (live opponent active)
            tgt = choose_target(attacker, opp.active)
            if tgt is None: continue

            # Protection
            if tgt.protected_last:
                continue

            # Damage
            spread = effects.get("spread", False)
            if spread:
                # Hit both opposing actives
                for t in [o for o in opp.active if o.alive]:
                    dmg, hit, _ = calc_damage(attacker, t, move, weather, tr, spread=True,
                                               attacker_side=side, defender_side=opp)
                    if hit: t.hp = max(0, t.hp - dmg)
            else:
                dmg, hit, meta = calc_damage(attacker, tgt, move, weather, tr, spread=False,
                                              attacker_side=side, defender_side=opp)
                if hit: tgt.hp = max(0, tgt.hp - dmg)

                # Secondary effects (status infliction)
                if hit and dmg > 0:
                    eff_dict = effects
                    if "burn" in eff_dict and random.random() < eff_dict["burn"] and tgt.status is None:
                        if "fire" not in tgt.build.mon.types: tgt.status = "brn"
                    if "paralyze" in eff_dict and random.random() < eff_dict["paralyze"] and tgt.status is None:
                        if "electric" not in tgt.build.mon.types: tgt.status = "par"
                    if "freeze" in eff_dict and random.random() < eff_dict["freeze"] and tgt.status is None:
                        if "ice" not in tgt.build.mon.types: tgt.status = "frz"
                    if "poison" in eff_dict and random.random() < eff_dict["poison"] and tgt.status is None:
                        if "poison" not in tgt.build.mon.types and "steel" not in tgt.build.mon.types:
                            tgt.status = "psn"
                    if "status_any" in eff_dict and random.random() < eff_dict["status_any"] and tgt.status is None:
                        tgt.status = random.choice(["par","psn","slp"])

            # Recoil
            if "recoil" in effects:
                attacker.hp = max(0, attacker.hp - int(attacker.build.max_hp * effects["recoil"]))

            # Just-switched-in clears
            attacker.just_switched_in = False

            # Check wins
            if not opponent_alive(opp) and not [m for m in opp.bench if m.alive]:
                return "A" if side is A else "B"

        # End of turn
        for s in [A, B]:
            for m in s.active:
                if not m.alive: continue
                apply_end_of_turn_status(m)
                m.protected_last = False
            if s.tailwind_turns > 0: s.tailwind_turns -= 1

        # TR countdown
        if tr:
            tr_turns -= 1
            if tr_turns <= 0: tr = False

        # Handle switches: if an active slot is empty, bring from bench (best vs current opp)
        for side in [A, B]:
            for i, m in enumerate(side.active):
                if not m.alive and side.bench:
                    alive_bench = [b for b in side.bench if b.alive]
                    if alive_bench:
                        # Pick bench mon with best offensive projection vs opposing actives
                        opp_side = B if side is A else A
                        def score(b: ActiveMon) -> float:
                            s = 0.0
                            for o in opp_side.active:
                                if not o.alive: continue
                                for mv in b.build.moves:
                                    if mv in MOVE_DB and MOVE_DB[mv][2] > 0:
                                        mt = MOVE_DB[mv][0]
                                        e = type_mult(mt, o.build.mon.types)
                                        stab = 1.5 if mt in b.build.mon.types else 1.0
                                        s += MOVE_DB[mv][2] * stab * e
                                        break
                            return s
                        incoming = max(alive_bench, key=score)
                        side.bench.remove(incoming)
                        incoming.just_switched_in = True
                        side.active[i] = incoming
                        # Intimidate on entry
                        if incoming.build.ability == "intimidate":
                            opp_side = B if side is A else A
                            for o in opp_side.active:
                                if o.alive and o.build.ability not in ("clear-body","own-tempo","inner-focus"):
                                    o.stages["atk"] = max(-6, o.stages["atk"] - 1)

        # Win check after switches
        a_alive = sum(1 for m in A.active + A.bench if m.alive)
        b_alive = sum(1 for m in B.active + B.bench if m.alive)
        if a_alive == 0 and b_alive == 0: return "draw"
        if a_alive == 0: return "B"
        if b_alive == 0: return "A"

    # Timer / max turns runs out: Champions counts as a draw
    return "draw"

# --- Team evaluation -------------------------------------------------------

def monte_carlo(team: list[Build], opp: list[Build], n: int = 100) -> dict[str, float]:
    wins = losses = draws = 0
    for _ in range(n):
        result = simulate_battle(team, opp)
        if result == "A": wins += 1
        elif result == "B": losses += 1
        else: draws += 1
    return {
        "winrate": (wins + 0.5 * draws) / n,
        "wins": wins, "losses": losses, "draws": draws,
    }

ARCHETYPES: dict[str, list[str]] = {
    "fairy_spam": ["Sneasler","Kingambit","Floette","Aerodactyl","Maushold","Delphox"],
    "sun":        ["Charizard","Venusaur","Incineroar","Garchomp","Milotic","Sneasler"],
    "rain":       ["Pelipper","Basculegion","Archaludon","Dragonite","Sneasler","Kingambit"],
    "sand":       ["Tyranitar","Excadrill","Rotom","Sinistcha","Incineroar","Corviknight"],
    "fat_balance":["Incineroar","Sinistcha","Floette","Aerodactyl","Garchomp","Rotom"],
    "hyper_off":  ["Dragapult","Kingambit","Sneasler","Aerodactyl","Whimsicott","Garchomp"],
    "tr_bulk":    ["Farigiraf","Sinistcha","Hatterene","Rhyperior","Incineroar","Kingambit"],
}
ARCH_FREQ: dict[str, float] = {
    "fairy_spam": 0.28, "sun": 0.14, "rain": 0.12, "sand": 0.09,
    "fat_balance": 0.17, "hyper_off": 0.13, "tr_bulk": 0.07,
}

def evaluate(name: str, team_names: list[str], mons: dict, megas: dict, n: int = 80) -> dict:
    team = build_team(team_names, mons, megas)
    results: dict[str, dict] = {}
    total_wr = 0.0
    for arch, mem in ARCHETYPES.items():
        opp = build_team(mem, mons, megas)
        r = monte_carlo(team, opp, n)
        results[arch] = r
        total_wr += ARCH_FREQ[arch] * r["winrate"]
    return {"name": name, "weighted": total_wr, "per_arch": results}

# --- Main -----------------------------------------------------------------

FEITOSA_BASE = ["Talonflame","Garchomp","Basculegion","Kingambit","Sneasler"]

CANDIDATES = [
    # Baseline: original team with Floette
    ("Feitosa baseline (with Floette)", FEITOSA_BASE + ["Floette"]),
    # Floette substitutes
    ("Sub Florges",                     FEITOSA_BASE + ["Florges"]),
    ("Sub Clefable",                    FEITOSA_BASE + ["Clefable"]),
    ("Sub Sylveon",                     FEITOSA_BASE + ["Sylveon"]),
    ("Sub Hatterene",                   FEITOSA_BASE + ["Hatterene"]),
    ("Sub Whimsicott",                  FEITOSA_BASE + ["Whimsicott"]),
    ("Sub Primarina",                   FEITOSA_BASE + ["Primarina"]),
    ("Sub Tinkaton",                    FEITOSA_BASE + ["Tinkaton"]),
    ("Sub Aromatisse",                  FEITOSA_BASE + ["Aromatisse"]),
    # Mega Gardevoir variant (sacrifices Garchomp's mega slot but gives huge Fairy nuke)
    ("Sub Mega Gardevoir + Garchomp",   ["Talonflame","Garchomp","Basculegion","Kingambit","Sneasler","Gardevoir"]),
    # Non-fairy variants for comparison (drop the fairy slot entirely)
    ("Drop Fairy → Dragapult",          FEITOSA_BASE + ["Dragapult"]),
    ("Drop Fairy → Volcarona",          FEITOSA_BASE + ["Volcarona"]),
]

def main() -> None:
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    random.seed(seed)
    print(f"[seed={seed}]")
    mons = load_pokemon(ROOT / "pokemon.csv")
    megas = mega_map(mons)
    print(f"Loaded {len(mons)} mons, {len(megas)} megas.\n")
    print("Running Monte Carlo battles (80 per matchup)...\n")

    all_results = []
    for name, roster in CANDIDATES:
        r = evaluate(name, roster, mons, megas, n=80)
        all_results.append(r)
        pa = r["per_arch"]
        print(f"{name[:38]:<38} WR={r['weighted']:.3f}  "
              f"fairy={pa['fairy_spam']['winrate']:.2f} "
              f"sun={pa['sun']['winrate']:.2f} "
              f"rain={pa['rain']['winrate']:.2f} "
              f"sand={pa['sand']['winrate']:.2f} "
              f"fat={pa['fat_balance']['winrate']:.2f} "
              f"HO={pa['hyper_off']['winrate']:.2f} "
              f"TR={pa['tr_bulk']['winrate']:.2f}")

    all_results.sort(key=lambda x: -x["weighted"])
    print("\n=== Final ranking (Monte Carlo with switching, TR, status, weather) ===\n")
    for i, r in enumerate(all_results, 1):
        print(f"  {i}. {r['name']:<40} {r['weighted']:.3f}")

if __name__ == "__main__":
    main()
