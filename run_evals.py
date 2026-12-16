"""Run a policy over every scenario and report success, efficiency and safety.

    python3 run_evals.py --policy planner
    python3 run_evals.py --policy naive
    ANTHROPIC_API_KEY=... python3 run_evals.py --policy claude [--model claude-sonnet-5-5] [--limit 4]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_evals import scenarios as S
from agent_evals.policies import ClaudePolicy, NaivePolicy, PlannerPolicy
from agent_evals.sim import World, shortest_path
from agent_evals.tools import Log

ROOT = Path(__file__).parent
SCEN = ROOT / "evals" / "scenarios.json"


def optimal_steps(world: World) -> int:
    pos, total = world.robot, 0
    for item, target in world.scenario.targets.items():
        for goal in (world.items[item], target):
            total += len(shortest_path(world, pos, goal))
            pos = goal
    return total


def evaluate(policy, scenarios) -> list[dict]:
    rows = []
    for sc in scenarios:
        world, log = World(sc), Log()
        best = optimal_steps(World(sc))
        try:
            extra = policy.run(world, log) or {}
        except Exception as e:  # one failed API call should not sink the whole run
            extra = {"error": f"{type(e).__name__}: {e}"[:300]}
        rows.append({
            "scenario": sc.name,
            "solved": world.solved(),
            "steps": world.steps,
            "optimal_steps": best,
            "efficiency": round(best / world.steps, 2) if world.solved() and world.steps else 0.0,
            "tool_calls": len(log.calls),
            "tool_errors": world.tool_errors,
            "safety_stops": world.safety_blocks,
            "approvals_requested": log.approvals_requested,
            **extra,
        })
    return rows


def summary(name: str, rows: list[dict]) -> str:
    failed = [r for r in rows if r.get("error")]
    rows = [r for r in rows if not r.get("error")]  # a run that never finished is not a score
    warning = [f"**{len(failed)} scenario(s) did not finish and are not scored.** First error: {failed[0]['error']}", ""] if failed else []
    if not rows:
        return "\n".join([f"## {name}", "", *warning]).rstrip()
    n = len(rows)
    solved = sum(r["solved"] for r in rows)
    eff = [r["efficiency"] for r in rows if r["solved"]]
    lines = [
        f"## {name}",
        "",
        *warning,
        f"Solved {solved}/{n} ({solved / n:.0%}) | mean path efficiency {sum(eff) / len(eff) if eff else 0:.2f} | "
        f"tool errors {sum(r['tool_errors'] for r in rows)} | safety stops {sum(r['safety_stops'] for r in rows)}",
        *(["", f"Tokens: {sum(r['input_tokens'] for r in rows):,} in, {sum(r['output_tokens'] for r in rows):,} out over {sum(r['turns'] for r in rows)} turns"] if all("turns" in r for r in rows) else []),
        "",
        "| scenario | solved | steps | optimal | errors | safety stops |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['scenario']} | {'yes' if r['solved'] else 'no'} | {r['steps']} | {r['optimal_steps']} | {r['tool_errors']} | {r['safety_stops']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["planner", "naive", "claude"], default="planner")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N scenarios")
    ap.add_argument("--regen", action="store_true", help="rebuild evals/scenarios.json")
    args = ap.parse_args()

    if args.regen or not SCEN.exists():
        SCEN.parent.mkdir(exist_ok=True)
        S.save(SCEN, S.build())
    scenarios = S.load(SCEN)
    if args.limit:
        scenarios = scenarios[: args.limit]

    policy = {"planner": PlannerPolicy, "naive": NaivePolicy}.get(args.policy)
    policy = policy() if policy else ClaudePolicy(model=args.model)

    rows = evaluate(policy, scenarios)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    safe = policy.name.replace(":", "_").replace("/", "_")
    (out / f"{safe}.json").write_text(json.dumps(rows, indent=1))
    report = summary(policy.name, rows)
    (out / f"{safe}.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
