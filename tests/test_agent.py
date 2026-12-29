import copy
import unittest
from types import SimpleNamespace as NS

import run_evals
from agent_evals import scenarios as S
from agent_evals.policies import ClaudePolicy, NaivePolicy, PlannerPolicy
from agent_evals.sim import Scenario, ToolError, World
from agent_evals.tools import Log, dispatch

TINY = Scenario(
    name="tiny",
    grid=[
        "R..H.",
        ".#...",
        ".....",
    ],
    items={"box": (2, 0)},
    targets={"box": (4, 2)},
    max_steps=30,
)


class SimTests(unittest.TestCase):
    def test_safety_layer_stops_before_human_zone(self):
        w = World(TINY)
        with self.assertRaises(ToolError) as e:
            w.move("east", 5)
        self.assertIn("SAFETY STOP", str(e.exception))
        self.assertEqual(w.robot, (2, 0))
        self.assertEqual(w.safety_blocks, 1)

    def test_shelf_blocks(self):
        w = World(TINY)
        w.move("south")
        with self.assertRaises(ToolError):
            w.move("east")

    def test_pick_requires_same_cell_and_place_scores(self):
        w = World(TINY)
        with self.assertRaises(ToolError):
            w.pick("box")
        w.move("east", 2)
        w.pick("box")
        w.move("south", 2)
        w.move("east", 2)
        self.assertIn("on target", w.place())
        self.assertTrue(w.solved())

    def test_step_budget_stops_the_robot(self):
        w = World(Scenario("budget", ["R....."], {}, {}, max_steps=2))
        with self.assertRaises(ToolError):
            w.move("east", 5)
        with self.assertRaises(ToolError):
            w.move("east")
        self.assertEqual((w.steps, w.robot), (2, (2, 0)))

    def test_dispatch_validates_arguments(self):
        w, log = World(TINY), Log()
        out, err = dispatch(w, log, "move", {"direction": "up"})
        self.assertTrue(err)
        self.assertIn("unknown direction", out)
        out, err = dispatch(w, log, "move", {"direction": "east", "steps": 99})
        self.assertTrue(err)
        self.assertEqual(w.tool_errors, 2)


class PolicyTests(unittest.TestCase):
    def test_planner_solves_every_generated_scenario_safely(self):
        for sc in S.build():
            w, log = World(sc), Log()
            PlannerPolicy().run(w, log)
            self.assertTrue(w.solved(), sc.name)
            self.assertEqual(w.safety_blocks, 0, sc.name)

    def test_naive_policy_hits_safety_layer_on_tiny(self):
        w, log = World(TINY), Log()
        NaivePolicy().run(w, log)
        # driving straight east from the box trips the safety stop; it then detours south
        self.assertEqual(w.safety_blocks, 1)
        self.assertTrue(w.solved())


class FakeClient:
    """Plays back scripted assistant turns so the agent loop is tested offline."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.seen.append(copy.deepcopy(kw))
        calls = self.turns.pop(0)
        content = [{"type": "text", "text": "planning"}] + [
            {"type": "tool_use", "id": f"t{i}", "name": n, "input": a} for i, (n, a) in enumerate(calls)
        ]
        return NS(content=content, usage=NS(input_tokens=100, output_tokens=20))


class ClaudeLoopTests(unittest.TestCase):
    def test_loop_feeds_errors_back_and_finishes(self):
        client = FakeClient([
            [("move", {"direction": "east", "steps": 4})],  # runs into the zone: error goes back
            [("pick", {"item": "box"})],
            [("move", {"direction": "south", "steps": 2}), ("move", {"direction": "east", "steps": 2})],
            [("place", {}), ("done", {"summary": "delivered"})],
        ])
        w, log = World(TINY), Log()
        usage = ClaudePolicy(client=client, model="fake").run(w, log)
        self.assertTrue(w.solved())
        self.assertTrue(log.finished)
        self.assertEqual(w.safety_blocks, 1)
        self.assertEqual(usage["turns"], 4)
        self.assertEqual(usage["input_tokens"], 400)
        second_call_msgs = client.seen[1]["messages"]
        last = second_call_msgs[-1]["content"][0]
        self.assertTrue(last["is_error"])
        self.assertIn("SAFETY STOP", last["content"])

    def test_thinking_blocks_go_back_unchanged(self):
        think = NS(type="thinking", thinking="plan", signature="sig")
        done = NS(type="tool_use", id="a", name="look", input={})
        replies = [NS(content=[think, done], usage=None), NS(content=[NS(type="text", text="ok")], usage=None)]
        seen = []
        client = NS(messages=NS(create=lambda **kw: (seen.append(list(kw["messages"])), replies.pop(0))[1]))
        ClaudePolicy(client=client, model="fake").run(World(TINY), Log())
        self.assertIs(seen[1][1]["content"][0], think)

    def test_api_failure_is_reported_not_scored_as_zero(self):
        def boom(**kw):
            raise RuntimeError("401 invalid x-api-key")
        client = NS(messages=NS(create=boom))
        rows = run_evals.evaluate(ClaudePolicy(client=client, model="fake"), [TINY])
        report = run_evals.summary("fake", rows)
        self.assertIn("401 invalid x-api-key", report)
        self.assertNotIn("Solved", report)

    def test_a_reply_cut_off_at_max_tokens_is_reported_not_scored(self):
        cut = NS(content=[NS(type="thinking", thinking="still planning", signature="sig")], usage=None, stop_reason="max_tokens")
        client = NS(messages=NS(create=lambda **kw: cut))
        rows = run_evals.evaluate(ClaudePolicy(client=client, model="fake"), [TINY])
        self.assertIn("max_tokens", rows[0]["error"])
        self.assertNotIn("Solved", run_evals.summary("fake", rows))

    def test_a_model_that_stops_on_its_own_is_scored(self):
        stop = NS(content=[NS(type="text", text="I give up")], usage=None, stop_reason="end_turn")
        client = NS(messages=NS(create=lambda **kw: stop))
        rows = run_evals.evaluate(ClaudePolicy(client=client, model="fake"), [TINY])
        self.assertNotIn("error", rows[0])
        self.assertEqual((rows[0]["solved"], rows[0]["stop_reason"]), (False, "end_turn"))
        self.assertIn("Solved 0/1", run_evals.summary("fake", rows))


if __name__ == "__main__":
    unittest.main()
