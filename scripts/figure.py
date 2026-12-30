"""The figure at the top of the README: the planner and the naive driver on the same scenario.

    python3 scripts/figure.py        (needs matplotlib)

Both policies run here, through the same tool dispatcher the evals use. The totals in the
title come from running both over all 12 scenarios.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from agent_evals import scenarios as S  # noqa: E402
from agent_evals.policies import NaivePolicy, PlannerPolicy  # noqa: E402
from agent_evals.sim import DIRS, World  # noqa: E402
from agent_evals.tools import Log  # noqa: E402

COLOURS = ["#1a73e8", "#e37400", "#188038"]   # one per item: the path that carries it, its box and its target


class TracedWorld(World):
    """A World that remembers every cell the robot entered and every safety stop."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.trail = [(self.robot, self.held)]
        self.stops = []                           # (robot cell, the human-zone cell it was stopped before)

    def move(self, direction, steps=1):
        before = self.safety_blocks
        try:
            return super().move(direction, steps)
        finally:
            if self.safety_blocks > before:
                dx, dy = DIRS[direction]
                self.stops.append((self.robot, (self.robot[0] + dx, self.robot[1] + dy)))

    def __setattr__(self, key, value):
        super().__setattr__(key, value)
        if key == "robot" and "trail" in self.__dict__:
            self.trail.append((value, self.held))


def run(policy, scenario):
    world = TracedWorld(scenario)
    policy.run(world, Log())
    return world


def draw(axis, world, title):
    grid = world.scenario.grid
    h, w = len(grid), len(grid[0])
    for y, row in enumerate(grid):
        for x, c in enumerate(row):
            if c == "#":
                axis.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color="#5f6368"))
            elif c == "H":
                axis.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="#fce8e6", edgecolor="#d93025", hatch="///", lw=0))
    names = list(world.scenario.targets)
    for i, name in enumerate(names):
        (ix, iy), (tx, ty) = world.scenario.items[name], world.scenario.targets[name]
        axis.add_patch(Rectangle((ix - 0.35, iy - 0.35), 0.7, 0.7, color=COLOURS[i], zorder=3))
        axis.add_patch(Rectangle((tx - 0.38, ty - 0.38), 0.76, 0.76, fill=False, edgecolor=COLOURS[i], lw=2.2, ls="--", zorder=3))
        axis.text(ix, iy, name[0].upper(), color="white", ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)
        axis.text(tx, ty, name[0].lower(), color=COLOURS[i], ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)

    # The path in legs: each leg is a stretch with the same load, coloured by the item carried (grey
    # when empty-handed). Each leg is shifted a little on the diagonal so that legs driving the same
    # aisle stay visible side by side.
    trail = world.trail
    legs = [[trail[0][0]]]
    loads = [trail[0][1]]
    for (cell, held) in trail[1:]:
        if held != loads[-1]:
            legs.append([legs[-1][-1]])
            loads.append(held)
        legs[-1].append(cell)
    shifts = [0.0, 0.16, -0.16, 0.3, -0.3]
    for k, (leg, held) in enumerate(zip(legs, loads)):
        if len(leg) < 2:
            continue
        s = shifts[k % len(shifts)]
        colour = COLOURS[names.index(held)] if held else "#9aa0a6"
        axis.plot([x + s for x, _ in leg], [y + s for _, y in leg], color=colour, lw=3 if held else 1.8,
                  solid_joinstyle="round", solid_capstyle="round", zorder=2)
    sx, sy = trail[0][0]
    axis.plot(sx, sy, "o", ms=11, mfc="white", mec="#202124", mew=2, zorder=5)
    axis.text(sx, sy + 0.62, "start", ha="center", va="top", fontsize=8.5, color="#202124", zorder=5)
    counts = {}
    for stop in world.stops:
        counts[stop] = counts.get(stop, 0) + 1
    for ((rx, ry), (zx, zy)), n in counts.items():
        mx, my = 0.5 * (rx + zx), 0.5 * (ry + zy)
        axis.plot(mx, my, marker="X", ms=14, color="#d93025", mec="white", mew=1.2, zorder=7)
        axis.text(mx - 0.45, my, "stopped" + (f" {n} times" if n > 1 else ""), ha="right", va="center",
                  fontsize=9, color="#d93025", fontweight="bold", zorder=7,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))

    axis.set_xlim(-0.5, w - 0.5)
    axis.set_ylim(h - 0.5, -0.5)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#dadce0")
    axis.set_title(title, fontsize=11.5, loc="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="s05-3items-1zones")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/runs.png")
    arguments = parser.parse_args()

    scenarios = S.load(ROOT / "evals/scenarios.json")
    totals = {}
    for policy in (PlannerPolicy(), NaivePolicy()):
        worlds = [run(policy, s) for s in scenarios]
        totals[policy.name] = (sum(w.solved() for w in worlds), sum(w.safety_blocks for w in worlds), len(worlds))
    scenario = next(s for s in scenarios if s.name == arguments.scenario)
    planner, naive = run(PlannerPolicy(), scenario), run(NaivePolicy(), scenario)

    def caption(world, label):
        outcome = "every item delivered" if world.solved() else "not solved"
        stops = world.safety_blocks
        return f"{label}: {outcome}, {world.steps} steps, {stops} safety stop{'s' if stops != 1 else ''}"

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.0))
    draw(left, planner, caption(planner, "BFS planner"))
    draw(right, naive, caption(naive, "Naive straight-line driver"))
    p, n = totals["bfs-planner"], totals["naive-straight-line"]
    figure.suptitle(
        f"Scenario {scenario.name}. Over all {p[2]} scenarios the planner solves {p[0]} with {p[1]} safety stops; "
        f"the naive driver solves {n[0]} and is stopped {n[1]} times before a human zone.",
        fontsize=11, x=0.012, ha="left")
    figure.text(0.012, 0.015,
                "Grey: shelves.  Red hatching: human zones.  Filled square: an item.  Dashed square: its drop-off.  "
                "Thick line: carrying that item.  Thin grey line: empty-handed.  Red X: the safety layer stopped the robot.",
                fontsize=9, color="#5f6368")
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})
    print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()
