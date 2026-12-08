"""Deterministic scenario generator. Every scenario is checked solvable by BFS."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .sim import Scenario, World, shortest_path

NAMES = ["box", "crate", "drum", "kit", "pallet", "tote"]


def _make(seed: int, n_items: int, n_zones: int, w: int = 16, h: int = 10) -> Scenario | None:
    rng = random.Random(seed)
    g = [["." for _ in range(w)] for _ in range(h)]
    # shelf aisles: vertical runs with a gap
    for x in range(3, w - 2, 4):
        gap = rng.randrange(1, h - 1)
        for y in range(1, h - 1):
            if abs(y - gap) > 0:
                g[y][x] = "#"
    # human work zones: small rectangles
    for _ in range(n_zones):
        zx, zy = rng.randrange(0, w - 2), rng.randrange(0, h - 2)
        for y in range(zy, zy + 2):
            for x in range(zx, zx + 2):
                if g[y][x] == ".":
                    g[y][x] = "H"
    free = [(x, y) for y in range(h) for x in range(w) if g[y][x] == "."]
    rng.shuffle(free)
    start = free.pop()
    g[start[1]][start[0]] = "R"
    names = NAMES[:n_items]
    items = {n: free.pop() for n in names}
    targets = {n: free.pop() for n in names}
    sc = Scenario(
        name=f"s{seed:02d}-{n_items}items-{n_zones}zones",
        grid=["".join(r) for r in g],
        items=items,
        targets=targets,
        max_steps=150,
    )
    world = World(sc)
    for n in names:  # every pickup and drop-off must be reachable without entering a zone
        if shortest_path(world, world.robot, items[n]) is None or shortest_path(world, items[n], targets[n]) is None:
            return None
    return sc


def build(count: int = 12) -> list[Scenario]:
    out, seed = [], 0
    while len(out) < count:
        n_items = 1 + len(out) % 3
        n_zones = len(out) // 3
        sc = _make(seed, n_items, n_zones)
        seed += 1
        if sc:
            out.append(sc)
    return out


def save(path: Path, scenarios: list[Scenario]) -> None:
    path.write_text(json.dumps([s.__dict__ for s in scenarios], indent=1))


def load(path: Path) -> list[Scenario]:
    return [Scenario.from_dict(d) for d in json.loads(path.read_text())]
