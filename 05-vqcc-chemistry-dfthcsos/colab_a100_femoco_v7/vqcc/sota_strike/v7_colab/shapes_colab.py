# SPDX-License-Identifier: Apache-2.0
"""Unified shape, seed, and stem registry for multi-seed Colab A100/H100 runs."""
from __future__ import annotations

BASE_SHAPES: dict[str, tuple[int, int, int]] = {
    "As":   (11, 127, 42),
    "Aq":   (11, 127, 42),
    "A":    (11, 127, 42),
    "B":    (10, 127, 43),
    "B47":  (10, 127, 47),
    "C":    (9,  127, 53),
    "D":    (11, 127, 37),
    "E":    (11, 127, 39),
    "F":    (12, 111, 44),
    "G945": (9,  127, 45),
    "G948": (9,  127, 48),
    "G950": (9,  127, 50),
}

BASE_STEMS: dict[str, str] = {
    "As":   "base_11_127_42_shl",
    "Aq":   "base_11_127_42_q64",
    "A":    "base_11_127_42",
    "B":    "base_10_127_43",
    "B47":  "base_10_127_47",
    "C":    "base_9_127_53",
    "D":    "base_11_127_37",
    "E":    "base_11_127_39",
    "F":    "base_12_111_44",
    "G945": "base_9_127_45",
    "G948": "base_9_127_48",
    "G950": "base_9_127_50",
}

SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1001, 1111)
SKEW_BASES = {"B", "B47", "C", "D", "E", "F", "G945", "G948", "G950"}
LONG_TAIL_BASES = {"B", "B47", "D", "E", "G945", "G948", "G950"}

SHAPES: dict[str, tuple[int, int, int]] = dict(BASE_SHAPES)
STEMS: dict[str, str] = dict(BASE_STEMS)
SEED_MAP: dict[str, int] = {k: 42 for k in BASE_SHAPES}
BASE_OF: dict[str, str] = {k: k for k in BASE_SHAPES}

for _base, _shape in BASE_SHAPES.items():
    if _base in ("As", "Aq"):
        continue
    _r, _b, _c = _shape
    for _sd in SEEDS:
        _tag = f"{_base}s{_sd}"
        SHAPES[_tag] = _shape
        STEMS[_tag] = f"base_{_r}_{_b}_{_c}_s{_sd}"
        SEED_MAP[_tag] = _sd
        BASE_OF[_tag] = _base


def seed_of(name: str) -> int:
    return SEED_MAP[name]


def base_of(name: str) -> str:
    return BASE_OF[name]


def use_skew_tree(name: str) -> bool:
    return base_of(name) in SKEW_BASES


def use_long_tail(name: str) -> bool:
    return base_of(name) in LONG_TAIL_BASES
