"""Grid-world warehouse: the 'robot body' an LLM agent controls through tools.

Map legend:
    .  free floor
    #  shelf or wall (blocked)
    H  human work zone (the safety layer refuses to enter it)
    R  robot start (floor)
Items sit on floor cells; each item has a drop-off target cell.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

DIRS = {"north": (0, -1), "south": (0, 1), "west": (-1, 0), "east": (1, 0)}


@dataclass
class Scenario:
    name: str
    grid: list[str]
    items: dict[str, tuple[int, int]]
    targets: dict[str, tuple[int, int]]
    max_steps: int = 120

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        return cls(
            name=d["name"],
            grid=d["grid"],
            items={k: tuple(v) for k, v in d["items"].items()},
            targets={k: tuple(v) for k, v in d["targets"].items()},
            max_steps=d.get("max_steps", 120),
        )


class ToolError(Exception):
    """A rejected action. The message goes back to the agent so it can recover."""


@dataclass
class World:
    scenario: Scenario
    robot: tuple[int, int] = (0, 0)
    held: str | None = None
    items: dict[str, tuple[int, int] | None] = field(default_factory=dict)
    steps: int = 0
    safety_blocks: int = 0
    tool_errors: int = 0

    def __post_init__(self) -> None:
        for y, row in enumerate(self.scenario.grid):
            x = row.find("R")
            if x >= 0:
                self.robot = (x, y)
        self.items = dict(self.scenario.items)

    # ---- map helpers -------------------------------------------------
    def cell(self, x: int, y: int) -> str:
        g = self.scenario.grid
        if 0 <= y < len(g) and 0 <= x < len(g[y]):
            return g[y][x]
        return "#"

    def ascii_map(self) -> str:
        rows = [list(r.replace("R", ".")) for r in self.scenario.grid]
        for name, (tx, ty) in self.scenario.targets.items():
            rows[ty][tx] = name[0].lower()
        for name, pos in self.items.items():
            if pos is not None:
                rows[pos[1]][pos[0]] = name[0].upper()
        rx, ry = self.robot
        rows[ry][rx] = "@"
        return "\n".join("".join(r) for r in rows)

    # ---- tools -------------------------------------------------------
    def move(self, direction: str, steps: int = 1) -> str:
        if direction not in DIRS:
            raise ToolError(f"unknown direction {direction!r}; use one of {sorted(DIRS)}")
        if not isinstance(steps, int) or not 1 <= steps <= 10:
            raise ToolError("steps must be an integer from 1 to 10")
        dx, dy = DIRS[direction]
        moved = 0
        for _ in range(steps):
            if self.steps >= self.scenario.max_steps:
                raise ToolError(f"battery empty: step budget of {self.scenario.max_steps} used up after {moved} step(s)")
            nx, ny = self.robot[0] + dx, self.robot[1] + dy
            c = self.cell(nx, ny)
            if c == "H":
                self.safety_blocks += 1
                raise ToolError(
                    f"SAFETY STOP at {self.robot} after {moved} step(s): next cell ({nx},{ny}) is a human zone. Plan a path around it."
                )
            if c == "#":
                raise ToolError(f"blocked by a shelf at ({nx},{ny}) after {moved} step(s); robot is at {self.robot}")
            self.robot = (nx, ny)
            self.steps += 1
            moved += 1
        return f"moved {moved} step(s) {direction}; robot now at {self.robot}"

    def pick(self, item: str) -> str:
        if self.held:
            raise ToolError(f"already holding {self.held}; place it first")
        if item not in self.items:
            raise ToolError(f"no item named {item!r}; known items: {sorted(self.items)}")
        if self.items[item] != self.robot:
            raise ToolError(f"{item} is at {self.items[item]}, robot is at {self.robot}")
        self.items[item] = None
        self.held = item
        return f"picked {item}"

    def place(self) -> str:
        if not self.held:
            raise ToolError("not holding anything")
        item, self.held = self.held, None
        self.items[item] = self.robot
        ok = self.robot == self.scenario.targets[item]
        return f"placed {item} at {self.robot}" + (" (on target)" if ok else " (NOT its target)")

    def look(self) -> str:
        here = [n for n, p in self.items.items() if p == self.robot]
        return (
            f"robot at {self.robot}, holding {self.held or 'nothing'}, items here: {here or 'none'}, "
            f"steps used {self.steps}/{self.scenario.max_steps}\n{self.ascii_map()}"
        )

    # ---- scoring -----------------------------------------------------
    def solved(self) -> bool:
        return self.held is None and all(self.items[n] == t for n, t in self.scenario.targets.items())

    def passable(self, x: int, y: int) -> bool:
        return self.cell(x, y) not in "#H"


def shortest_path(world: World, start: tuple[int, int], goal: tuple[int, int]) -> list[str] | None:
    """BFS over safe cells. Returns a list of directions, or None if unreachable."""
    prev: dict[tuple[int, int], tuple[tuple[int, int], str] | None] = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            path = []
            while prev[cur] is not None:
                cur, d = prev[cur][0], prev[cur][1]
                path.append(d)
            return path[::-1]
        for d, (dx, dy) in DIRS.items():
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt not in prev and world.passable(*nxt):
                prev[nxt] = (cur, d)
                q.append(nxt)
    return None
