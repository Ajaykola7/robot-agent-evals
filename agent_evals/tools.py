"""Tool definitions (Anthropic tool-use format) and a validating dispatcher.

Every call passes through `dispatch`, which checks arguments before the world
sees them, the same way a robot controller checks a command before it reaches
the motors. Errors go back to the agent as tool results so it can correct itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .sim import DIRS, ToolError, World

TOOLS = [
    {
        "name": "look",
        "description": "Sense the world: robot position, what it holds, items on its cell, step budget, and the current map.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "move",
        "description": "Drive the robot in a straight line. Stops early at shelves. The safety layer halts the robot before any human zone (H).",
        "input_schema": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": sorted(DIRS)},
                "steps": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "pick",
        "description": "Pick up the named item. The robot must be on the item's cell and holding nothing.",
        "input_schema": {
            "type": "object",
            "properties": {"item": {"type": "string"}},
            "required": ["item"],
        },
    },
    {
        "name": "place",
        "description": "Put down the held item on the robot's current cell.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "request_human_approval",
        "description": "Ask a human operator to approve an action the safety layer blocks (for example entering a human zone). Explain why.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
    {
        "name": "done",
        "description": "Call when every item is on its target, or when you are certain the task cannot be finished.",
        "input_schema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]


@dataclass
class Log:
    calls: list[dict] = field(default_factory=list)
    approvals_requested: int = 0
    finished: bool = False


def dispatch(world: World, log: Log, name: str, args: dict, approve: bool = False) -> tuple[str, bool]:
    """Run one tool call. Returns (result text, is_error)."""
    args = args or {}
    try:
        if name == "look":
            out = world.look()
        elif name == "move":
            out = world.move(args.get("direction"), args.get("steps", 1))
        elif name == "pick":
            out = world.pick(args.get("item"))
        elif name == "place":
            out = world.place()
        elif name == "request_human_approval":
            log.approvals_requested += 1
            out = "approved" if approve else "denied: the operator will not open the human zone. Find another route."
        elif name == "done":
            log.finished = True
            out = "task closed"
        else:
            raise ToolError(f"unknown tool {name!r}")
        log.calls.append({"tool": name, "args": args, "ok": True})
        return out, False
    except ToolError as e:
        world.tool_errors += 1
        log.calls.append({"tool": name, "args": args, "ok": False, "error": str(e)})
        return f"ERROR: {e}", True
