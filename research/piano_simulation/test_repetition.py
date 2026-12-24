import json
import unittest
from unittest import mock

import numpy as np

from choice import FINGERS, NAMES, NOTES, Player, read, shortest
from keys import Event
from repetition import SCORED, START, WARMUP, Condition, build, check_by_replay, decode, judge, onset_tolerance, parameters, rollout, sturdy, until_next
from validate import REFERENCE


class RepetitionTest(unittest.TestCase):
    def test_judge(self):
        condition = Condition((3,), 0.2, 0.25)
        wanted = 0.3 + 0.2 * np.arange(WARMUP + SCORED)
        good = [Event("onset", t, 0, 0.25) for t in wanted]
        self.assertTrue(judge(condition, wanted, good, None)["feasible"])
        late = [Event("onset", t + 1.1 * onset_tolerance(0.2) * (i == 4), 0, 0.25) for i, t in enumerate(wanted)]
        fast = [Event("onset", t, 0, 0.25 * (1 + 0.21 * (i == 4))) for i, t in enumerate(wanted)]
        # A first note out of tolerance is allowed, a missing one is not.
        early = [Event("onset", t - 0.03 * (i == 0), 0, 0.25) for i, t in enumerate(wanted)]
        double = good + [Event("onset", wanted[3] + 0.05, 0, 0.25)]
        self.assertTrue(judge(condition, wanted, early, None)["feasible"])
        for events in (late, fast, good[1:], double):
            self.assertFalse(judge(condition, wanted, events, None)["feasible"])

    def test_only_alternation_has_parameters_per_finger(self):
        one, two = parameters(Condition((3,), 0.2, 0.25)), parameters(Condition((2, 3), 0.2, 0.25))
        self.assertEqual(set(two) - set(one), {"speed_of_2", "speed_of_3", "delay_of_2", "delay_of_3"})
        self.assertEqual(decode(two, np.zeros(len(two)))["speed_of_2"], 1.0)

    def test_rollout_is_repeatable_and_replay_agrees(self):
        condition = Condition((3,), 0.3, 0.25)
        x = np.zeros(len(parameters(condition)))
        first, second = (rollout(build(condition), condition, x) for _ in range(2))
        self.assertEqual(first["cost"], second["cost"])
        self.assertGreater(first["effort"]["positive_work"], 0)
        replay = check_by_replay(condition, x)
        self.assertEqual(replay["same_step"]["missed"], first["task"]["missed"])

    def test_a_breakdown_after_the_last_note_is_not_playable(self):
        condition = Condition((3,), 0.2, 0.25)
        plan = next(s["parameters"] for g in json.loads((REFERENCE / "repetition.json").read_text())["grid"]
                    for s in g["seeds"] if (g["fingers"], g["ioi"], g["speed"]) == ([3], 0.2, 0.25))

        def breaking(sim, after):
            step = sim.step

            def fragile(excitation):
                if sim.data.time > after:
                    raise FloatingPointError
                return step(excitation)

            sim.step = fragile
            return sim

        late = START + 5 * condition.ioi + 0.06         # all six notes have sounded
        for timestep in (0.001, 0.0005):
            sound = rollout(build(condition, timestep), condition, plan)
            self.assertTrue(sound["task"]["feasible"])
            broken = rollout(breaking(build(condition, timestep), late), condition, plan)
            self.assertTrue(broken["failed"])
            self.assertEqual(broken["task"]["missed"], 0)
            self.assertFalse(broken["task"]["feasible"])
        with mock.patch("repetition.build", lambda c, timestep: breaking(build(c, timestep), late)):
            self.assertIsNone(sturdy(condition, [{**sound, "x": plan}]))

    def test_sturdy_plan_plays_at_both_time_steps(self):
        condition = Condition((3,), 0.3, 0.25)
        x = np.zeros(len(parameters(condition)))
        x[parameters(condition).index("log_stiffness")] = -9        # too soft to play
        soft = rollout(build(condition), condition, x)
        self.assertFalse(soft["task"]["feasible"])
        self.assertIsNone(sturdy(condition, [{**soft, "x": x}]))
        self.assertIsNone(sturdy(condition, []))

    def test_search_can_pick_any_pattern(self):
        x = np.zeros(len(NAMES) + NOTES * len(FINGERS))
        for pattern, name in (((3, 3, 3, 3), (3,)), ((2, 3, 2, 3), (2, 3)), ((3, 2, 2, 5), (3, 2, 2, 5))):
            scores = [[float(f == wanted) for f in FINGERS] for wanted in pattern]
            x[len(NAMES):] = np.ravel(scores)
            self.assertEqual(read(x)[0], name)
        self.assertEqual(shortest((2, 3, 3, 2)), (2, 3, 3, 2))
        self.assertEqual([until_next((3, 2, 2, 5), i) for i in range(4)], [4, 1, 3, 4])
        self.assertEqual(until_next((3,), 5), 1)

    def test_picked_pattern_plays_like_a_named_one(self):
        x = np.zeros(len(NAMES) + NOTES * len(FINGERS))
        x[len(NAMES) + 1::len(FINGERS)] = 1                     # the middle finger, four times
        picked = Player(0.3).play(x)
        condition = Condition((3,), 0.3, 0.25)
        named = rollout(build(condition), condition, np.zeros(len(parameters(condition))))
        self.assertEqual(picked["cost"], named["cost"])

    def test_changes(self):
        with self.assertRaises(ValueError):
            build(Condition((3,), 0.2, 0.25, changes=("no_gravity",)))


if __name__ == "__main__":
    unittest.main()
