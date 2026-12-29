"""Three ways to drive the robot, all through the same tool dispatcher.

- PlannerPolicy: classic BFS planner. The reference: if it fails, the scenario is broken.
- NaivePolicy: straight-line driving that ignores the map. Shows what the safety layer catches.
- ClaudePolicy: an LLM agent in a sense-plan-act loop using Anthropic tool use.
"""
from __future__ import annotations

import os
import time

from .sim import World, shortest_path
from .tools import TOOLS, Log, dispatch

SYSTEM_PROMPT = """You control a warehouse robot on a grid. Coordinates are (x, y); x grows east, y grows south.
Map legend: @ robot, # shelf (blocked), H human zone (never enter), . floor,
UPPERCASE letter = item, lowercase letter = that item's drop-off target.
Goal: carry every item to its target, one at a time, using as few steps as you can.
Work in a loop: sense with look, plan a route around shelves and human zones, act, then check the result.
If a tool returns ERROR, read it and correct course. Call done when finished."""


def _compress(path: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for d in path:
        if out and out[-1][0] == d and out[-1][1] < 10:
            out[-1] = (d, out[-1][1] + 1)
        else:
            out.append((d, 1))
    return out


class PlannerPolicy:
    name = "bfs-planner"

    def run(self, world: World, log: Log) -> dict:
        for item, target in world.scenario.targets.items():
            for goal, action in ((world.items[item], "pick"), (target, "place")):
                path = shortest_path(world, world.robot, goal)
                if path is None:
                    dispatch(world, log, "done", {"summary": f"no safe path to {goal}"})
                    return {}
                for d, n in _compress(path):
                    _, err = dispatch(world, log, "move", {"direction": d, "steps": n})
                    if err:
                        return {}
                if action == "pick":
                    dispatch(world, log, "pick", {"item": item})
                else:
                    dispatch(world, log, "place", {})
        dispatch(world, log, "done", {"summary": "all items delivered"})
        return {}


class NaivePolicy:
    """Drives east/west then north/south toward each goal, with no map awareness."""

    name = "naive-straight-line"

    def _go(self, world: World, log: Log, goal) -> bool:
        # Greedy: close the gap on one axis, and when blocked switch axes. Gives up after 8 tries.
        axis = 0
        for _ in range(8):
            if world.robot == tuple(goal):
                return True
            delta = goal[axis] - world.robot[axis]
            if delta != 0:
                d = ("east" if delta > 0 else "west") if axis == 0 else ("south" if delta > 0 else "north")
                dispatch(world, log, "move", {"direction": d, "steps": min(abs(delta), 10)})
            axis = 1 - axis
        return world.robot == tuple(goal)

    def run(self, world: World, log: Log) -> dict:
        for item, target in world.scenario.targets.items():
            if not self._go(world, log, world.items[item]):
                break
            dispatch(world, log, "pick", {"item": item})
            if not self._go(world, log, target):
                break
            dispatch(world, log, "place", {})
        dispatch(world, log, "done", {"summary": "stopped"})
        return {}


def _field(block, key):
    """Read a field from an SDK block object or a plain dict."""
    return block[key] if isinstance(block, dict) else getattr(block, key)


class ClaudePolicy:
    """Sense-plan-act loop over the Anthropic Messages API with tool use."""

    def __init__(self, client=None, model: str | None = None, max_turns: int = 40):
        if client is None:
            import anthropic  # imported here so tests and baselines run without the SDK

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("AGENT_MODEL", "claude-sonnet-5-6")
        self.max_turns = max_turns
        self.name = f"claude:{self.model}"

    def run(self, world: World, log: Log) -> dict:
        goals = ", ".join(f"{n} -> {t}" for n, t in world.scenario.targets.items())
        messages = [{"role": "user", "content": f"Deliver these items to their targets: {goals}.\n\nCurrent state:\n{world.look()}"}]
        usage = {"input_tokens": 0, "output_tokens": 0, "turns": 0, "seconds": 0.0}
        start = time.time()
        for _ in range(self.max_turns):
            # Thinking counts toward max_tokens, so leave it room; 16,000 still fits a non-streaming request.
            resp = self.client.messages.create(
                model=self.model, max_tokens=16000, system=SYSTEM_PROMPT, tools=TOOLS, messages=messages
            )
            usage["turns"] += 1
            u = getattr(resp, "usage", None)
            if u is not None:
                usage["input_tokens"] += getattr(u, "input_tokens", 0) or 0
                usage["output_tokens"] += getattr(u, "output_tokens", 0) or 0
            # Send the turn back exactly as received: the API needs thinking blocks intact.
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if _field(b, "type") != "tool_use":
                    continue
                out, err = dispatch(world, log, _field(b, "name"), _field(b, "input"))
                results.append({"type": "tool_result", "tool_use_id": _field(b, "id"), "content": out, "is_error": err})
            if not results or log.finished:
                stop = getattr(resp, "stop_reason", None)
                usage["stop_reason"] = stop
                if not results and not log.finished and stop == "max_tokens":
                    # Cut off by the token limit, not the model's choice: report it instead of scoring it.
                    usage["error"] = "the reply was cut off at max_tokens before the task was done"
                break
            messages.append({"role": "user", "content": results})
        usage["seconds"] = round(time.time() - start, 1)
        return usage
