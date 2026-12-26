import itertools
import json
import os
import subprocess
import xml.etree.ElementTree as ET
import random
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from external import path_breaks
from predict import score
from pig import read, errors, evaluate
from oracle import audit, position, conflict, report, solve, press_oracle, ResourceLimit
from test_develop import fixture


def exhaustive(notes, votes, rule):
    # All paths and all interval pairs. Independent table from SPANS.
    maxima = ((0,10,12,14,15), (0,0,5,7,10), (0,0,0,4,7),
              (0,0,0,0,5), (0,0,0,0,0))
    best = None
    for path in itertools.product(range(1, 6), repeat=len(notes)):
        for a, b in itertools.combinations(range(len(notes)), 2):
            if notes[a][1] <= notes[b][0]:
                continue
            f, g = path[a], path[b]
            d = notes[b][2] - notes[a][2]
            if d * (g-f) <= 0:
                break
            lo, hi = sorted((f, g))
            limit = maxima[lo-1][hi-1] + 2 * (rule == "relaxed")
            if rule != "classic" and (lo,hi) == (2,5) and abs(d) < 2:
                break
            if abs(d) > (4 + 3*(hi-lo) if rule == "classic" else limit):
                break
        else:
            hits = sum(votes[n[3]][f] for n, f in zip(notes, path))
            best = min(best or (-hits, path), (-hits, path))
    if best is None:
        return None
    return -best[0], {n[3]: f for n, f in zip(notes, best[1])}


# Practical min, comfortable min, relaxed min and max, comfortable max, practical max.
SPANS = {(1,2): (1,1,1,5,8,10), (1,3): (1,1,3,7,10,12), (1,4): (1,1,5,9,12,14),
         (1,5): (1,1,7,10,13,15), (2,3): (1,1,1,2,3,5), (2,4): (1,1,3,4,5,7),
         (2,5): (2,2,5,6,8,10), (3,4): (1,1,1,2,2,4), (3,5): (1,1,3,4,5,7),
         (4,5): (1,1,1,2,3,5)}


def bem_cost(notes, path, weights, unit_ms):
    """BEM-1 objective of one legal path, written from its description.

    notes: (on, off, pitch) in units of unit_ms, sorted. Broken limits are not
    priced here, but notes they release stop sounding.
    """
    released, _ = path_breaks(notes, path)
    ends = {(on, p): off for on, off, p in notes}
    ends.update({(on, p): tick for on, p, tick in released})
    total = [0]*9
    previous_wrist = previous_on = None
    singles = []  # (pitch, finger) of the unbroken run of single notes
    for on in sorted({n[0] for n in notes}):
        new = [(p, f) for (o, _, p), f in zip(notes, path) if o == on]
        held = [(p, f) for (o, _, p), f in zip(notes, path) if o < on < ends[o, p]]
        for i, (p, f) in enumerate(new):
            for q, g in held + new[:i]:
                low, high = sorted(((f, p), (g, q)))
                d = high[1] - low[1]
                _, cmin, lo, hi, cmax, _ = SPANS[low[0], high[0]]
                total[0] += max(lo-d, d-hi, 0)**2 + 3*max(cmin-d, d-cmax, 0)**2
            total[4] += f in (1, 5) and p % 12 in (1, 3, 6, 8, 10)
        # Keyboard position with a 14-unit octave, minus each finger's offset.
        places = [14*(p//12) + p % 12 + (p % 12 > 4) - 2*(f-1) for p, f in held + new]
        wrist = (sum(places) + len(places)//2)//len(places)
        total[0] += sum(abs(v - wrist) for v in places)
        ms = max(1, unit_ms*(on - previous_on)) if previous_on is not None else 1
        if previous_wrist is not None:
            shift = abs(wrist - previous_wrist)
            total[1] += shift
            total[7] += max(0, shift*20 - ms)//20
        if len(new) == 1:
            p, f = new[0]
            if singles:
                q, g = singles[-1]
                if p == q:
                    total[5] += f == g and ms < 150
                elif f == g:
                    total[8] += 1
                elif (p > q) != (f > g):
                    if 1 in (f, g):
                        total[3] += 4 if 5 in (f, g) else 1
                    else:
                        total[2] += 1
                if len(singles) > 1:
                    r, h = singles[-2]
                    total[6] += (h == f == 1 != g and (q - r)*(p - q) > 0
                                 or (h, g, f) in ((3, 5, 4), (4, 5, 3)))
            singles.append((p, f))
        else:
            singles = []
        previous_wrist, previous_on = wrist, on
    return sum(a*b for a, b in zip(total, weights))


class Oracle(unittest.TestCase):
    def test_exhaustive(self):
        rng = random.Random(42)
        for _ in range(80):
            notes, votes = [], []
            for i in range(4):
                on = rng.randrange(4)
                notes.append((on, on+rng.randint(1,3), rng.randrange(20), i))
                votes.append(Counter(rng.randint(1,5) for _ in range(3)))
            notes.sort()
            for rule in ("bem", "classic", "relaxed"):
                self.assertEqual(solve(notes, votes, rule), exhaustive(notes, votes, rule))

    def test_compact_trace_preserves_layer_indices_and_ties(self):
        from unittest.mock import patch

        # A note index is not a trace-node index. These values also exercise
        # the unbounded Python integer contract for the original indices.
        indices = (10**100, -3, 8, 12)
        notes = [(0, 2, 2, indices[0]), (0, 1, 4, indices[1]),
                 (1, 3, 5, indices[2]), (2, 3, 7, indices[3])]
        votes = {i: Counter() for i in indices}
        for rule in ("bem", "classic", "relaxed"):
            expected = exhaustive(notes, votes, rule)
            self.assertIsNotNone(expected)
            result = solve(notes, votes, rule)
            self.assertEqual(result, expected)
            self.assertEqual(tuple(result[1]), indices[::-1])
            # Unbounded parent representation for hypothetical wider Python.
            with patch("oracle.sys.maxsize", 1 << 70):
                self.assertEqual(solve(notes, votes, rule), expected)
        self.assertEqual(solve([], {}, "bem"), (0, {}))
        with self.assertRaises(KeyError):
            solve(notes, {}, "bem")
        with self.assertRaisesRegex(RuntimeError, "oracle replay failed"):
            solve([(0, 1, 0, 0), (1, 2, 0, 0)], {0: Counter({1: 1})}, "bem")

    def test_masked_reference_bound_keeps_unobserved_occupancy(self):
        from oracle import masked_reference_bound

        # The unobserved lower key occupies a finger, so the upper key
        # cannot use right-hand finger 1. Dropping the masked row lies.
        rows = [(0, 1, 60, "R", None), (0, 1, 64, "R", 1)]
        for rule in ("bem", "classic", "relaxed"):
            actual = masked_reference_bound(rows, rule)
            self.assertEqual((actual["status"], actual["observed"], actual["matches"],
                              actual["upper_bound"]), ("exact", 1, 0, 0.0))
            self.assertEqual(masked_reference_bound(rows[1:], rule)["matches"], 1)
            other = masked_reference_bound([(0, 1, 60, "R", -1)], rule)
            self.assertEqual((other["observed"], other["matches"], other["upper_bound"]),
                             (1, 0, 0.0))
            unobserved = masked_reference_bound([(0, 1, 60, "L", None)], rule)
            self.assertEqual((unobserved["status"], unobserved["observed"],
                              unobserved["upper_bound"]), ("exact", 0, None))
            missing_hand = masked_reference_bound([(0, 1, 60, None, 1)], rule)
            self.assertEqual((missing_hand["status"], missing_hand["observed"],
                              missing_hand["upper_bound"]), ("unsupported_hand", 1, None))
            infeasible = masked_reference_bound([(0, 1, 60, "R", 1),
                                                  (0, 1, 60, "R", None)], rule)
            self.assertEqual((infeasible["status"], infeasible["matches"]),
                             ("infeasible", None))
            cap = masked_reference_bound(rows, rule, max_states=1)
            self.assertEqual((cap["status"], cap["peak_states"], cap["matches"]),
                             ("resource_limit", 2, None))
        self.assertEqual(masked_reference_bound([])["upper_bound"], None)
        for invalid in ((-1, 1, 60, "R", 2), (1, 1, 60, "R", 2),
                        (0, 1, 109, "R", 2), (0, 1, 60, "?", 2),
                        (0, 1, 60, "R", 0), (0, 1, 60, "R", True),
                        (0.0, 1, 60, "R", 2)):
            with self.assertRaises(ValueError):
                masked_reference_bound([invalid])
        for cap in (-1, False, 1.0):
            with self.assertRaises(ValueError):
                masked_reference_bound(rows, max_states=cap)

    def test_masked_reference_bound_matches_exhaustive(self):
        from oracle import masked_reference_bound

        def coordinate(pitch, hand, rule):
            x = 124 - pitch if hand == "L" else pitch
            return (14 * (x // 12) + (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12)[x % 12]
                    if rule == "classic" else x)

        rng = random.Random(213)
        for _ in range(100):
            rows = []
            for _ in range(4):
                on = rng.randrange(4)
                rows.append((on, on + rng.randrange(1, 4), rng.randrange(54, 70),
                             rng.choice(("L", "R")), rng.choice((None, -5, -1, 1, 3, 5))))
            rng.shuffle(rows)
            observed = sum(r[-1] is not None for r in rows)
            votes = [Counter({abs(target): 1}) if target is not None
                     and (target < 0) == (hand == "L") else Counter()
                     for _, _, _, hand, target in rows]
            for rule in ("bem", "classic", "relaxed"):
                expected = []
                for hand in ("R", "L"):
                    notes = sorted((on, off, coordinate(pitch, h, rule), i)
                                   for i, (on, off, pitch, h, _) in enumerate(rows) if h == hand)
                    expected.append(exhaustive(notes, votes, rule))
                out = masked_reference_bound(rows, rule)
                self.assertEqual(out["observed"], observed)
                if None in expected:
                    self.assertEqual((out["status"], out["matches"]), ("infeasible", None))
                else:
                    hits = sum(x[0] for x in expected)
                    self.assertEqual((out["status"], out["matches"], out["upper_bound"]),
                                     ("exact", hits, hits / observed if observed else None))

    def test_product_oracle(self):
        rng = random.Random(73)
        for _ in range(40):
            notes = []
            for i in range(4):
                on = rng.randrange(4)
                notes.append((on, on + rng.randint(1, 3), rng.randrange(12), i))
            labels = [[str(rng.randint(1, 5)) for _ in notes] for _ in range(3)]
            refs = [[int(f) for f in row] for row in labels]
            for rule in ("bem", "classic", "relaxed"):
                paths = []
                for path in itertools.product(range(1, 6), repeat=4):
                    maxima = ((0,10,12,14,15), (0,0,5,7,10), (0,0,0,4,7),
                              (0,0,0,0,5), (0,0,0,0,0))
                    for j, k in itertools.combinations(range(4), 2):
                        a, b, x, _ = notes[j]
                        c, d, y, _ = notes[k]
                        if a >= d or c >= b:
                            continue
                        f, g = path[j], path[k]
                        lo, hi = sorted((f, g))
                        limit = (4 + 3*(hi-lo) if rule == "classic" else
                                 maxima[lo-1][hi-1] + 2*(rule == "relaxed"))
                        if (x-y)*(f-g) <= 0 or abs(x-y) > limit or (
                                rule != "classic" and (lo,hi) == (2,5)
                                and abs(x-y) < 2):
                            break
                    else:
                        paths.append(path)
                for soft, hard in ((10000, 10000), (0, 0), (1, 10000)):
                    expected = min((errors(path, refs, soft, hard) for path in paths),
                                   default=None)
                    self.assertEqual(press_oracle(notes, labels, rule, soft, hard), expected)

    def test_free_switch_reduction_preserves_logical_budget(self):
        from unittest.mock import patch

        # The old product DP is still selected by a non-integer state cap.
        # Compare the exact same integer penalties and logical cap, including
        # each point of partial-reference budget overflow.
        fixtures = [
            ([(0, 2, 60, 0), (0, 1, 64, 1), (1, 2, 62, 2)],
             [["1", "3", "2"], ["2", "4", "3"], ["1", "3", "2"]]),
            ([(2, 4, 60, 0), (0, 3, 64, 1), (1, 2, 62, 2)],
             [["-1_2", "2", "3"], ["-5", "1", "2"], ["-1_2", "2", "3"]]),
            ([(0, 1, 60, 0), (0, 1, 60, 1)],
             [["1", "2"], ["3", "4"]]),
        ]
        def outcome(notes, labels, rule, cap):
            stats = {"peak_states": 7}
            try:
                value = press_oracle(notes, labels, rule, 0, 0,
                                     max_states=cap, stats=stats)
                return ("ok", value, stats)
            except ResourceLimit as exc:
                return ("limit", str(exc), stats)

        for notes, labels in fixtures:
            for rule in ("bem", "classic", "relaxed"):
                for cap in range(41):
                    self.assertEqual(outcome(notes, labels, rule, cap),
                                     outcome(notes, labels, rule, float(cap)))
                self.assertEqual(outcome(notes, labels, rule, 100000),
                                 outcome(notes, labels, rule, 100000.0))
        # Force the newly reduced route rather than a coincidentally correct
        # return from the older reference-level frontier.
        notes, labels = fixtures[0]
        expected = outcome(notes, labels, "bem", 100000.0)
        with patch("oracle.reference_frontier", side_effect=AssertionError("product route")):
            self.assertEqual(outcome(notes, labels, "bem", 100000), expected)
        self.assertEqual(press_oracle([], [], "bem", 0, 0), 0)
        self.assertIsNone(press_oracle([(0, 1, 60, 0)], [], "bem", 0, 0))
        with self.assertRaises(IndexError):
            press_oracle([(0, 1, 60, 1)], [["1"]], "bem", 0, 0)

    def test_finite_switch_and_limit(self):
        notes = [(i, i+1, 0, i) for i in range(6)]
        # Force a fixed path by testing the evaluator's finite switch boundary.
        self.assertEqual(errors([1,1,1,2,2,2], [[1]*6,[2]*6], 1, 1), 1)
        self.assertEqual(errors([1,1,1,2,2,2], [[1]*6,[2]*6], 10000, 10000), 3)
        self.assertEqual(errors([1]*10001+[2]*10001,
                                [[1]*20002,[2]*20002], 10000, 10000), 10000)
        with self.assertRaises(ResourceLimit):
            press_oracle(notes, [["1"]*6, ["2"]*6], "bem", 1, 1, max_states=1)

    def test_oracle_optimal_switch(self):
        notes = [(i//2, i//2+1, 4*(i%2), i) for i in range(8)]
        refs = [[1,3]*2+[3,1]*2, [3,1]*2+[1,3]*2]
        labels = [[str(f) for f in row] for row in refs]
        paths = itertools.product([(a,b) for a in range(1,6)
                                   for b in range(a+1,6)], repeat=4)
        paths = [tuple(f for pair in path for f in pair) for path in paths]
        for penalty, expected in ((1,1),(10000,2)):
            self.assertEqual(min(errors(path, refs, penalty, penalty)
                                 for path in paths), expected)
            self.assertEqual(press_oracle(notes, labels, "bem", penalty, penalty),
                             expected)

    def test_frontier_limit_propagates(self):
        notes = [(0,1,0,0),(0,1,4,1)]
        stats = {}
        with self.assertRaises(ResourceLimit):
            press_oracle(notes, [["1","3"]], "bem", 1, 10000,
                         max_states=2, stats=stats)
        self.assertEqual(stats["peak_states"], 3)
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp)/"ref"
            ref.write_text("1 0 1 C4 80 64 0 1\n2 0 1 E4 80 64 0 3\n")
            row = audit([ref], max_states=2)["bem"]
            self.assertEqual(row["general"], 1)
            for name in ("highest","soft","recombination"):
                self.assertIsNone(row[name])
                self.assertEqual(row["resources"][name]["status"], "resource_limit")

    def test_mixed_hand_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = ["1 1 2 C4 80 64 0 ", "2 0 2 C3 80 64 1 ",
                    "3 0 2 E4 80 64 0 ", "4 1 2 E3 80 64 1 "]
            refs = [root/"a", root/"b"]
            for p, labels in zip(refs, [("1_2","-5","3","-3"), ("2","-4","4","-2")]):
                p.write_text("".join(r+f+"\n" for r,f in zip(rows,labels)))
            bounds = audit(refs)["bem"]
            best = dict.fromkeys(("general","highest","soft","recombination"), 0)
            pred = root/"pred"
            for a,b,c,d in itertools.product(range(1,6), repeat=4):
                # E4 below C4 in finger order is forbidden; left hand reflected.
                if not a < c or not b > d:
                    continue
                # C/E distance is four half-white-key units.
                pred.write_text("".join(r+str(f)+"\n" for r,f in zip(rows,(a,-b,c,-d))))
                for name,value in evaluate(pred,refs).items():
                    best[name] = max(best[name],value)
            for name,value in best.items():
                self.assertEqual(bounds[name],value)

    def test_bounds_and_hand(self):
        self.assertEqual(position("C4", "0"), 70)
        self.assertEqual(position("C4", "0", "bem"), 60)
        self.assertEqual(position("D5", "0", "bem") - position("C4", "0", "bem"), 14)
        # Parncutt semitone boundaries are distinct from classic lattice units.
        self.assertIsNone(conflict(60, 1, 75, 5, "bem"))
        self.assertEqual(conflict(60, 1, 76, 5, "bem"), "span")
        self.assertEqual(conflict(60, 2, 61, 5, "bem"), "span")
        self.assertIsNone(conflict(60, 2, 62, 5, "bem"))
        self.assertEqual(conflict(70, 1, 87, 5, "classic"), "span")
        self.assertGreater(position("C3", "1"), position("E3", "1"))
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            a.write_text("1 0 1 C3 80 64 1 -5\n")
            b.write_text("1 0 1 C3 80 64 1 -4\n")
            row = audit([a, b])["bem"]
            self.assertEqual(row["individual"], [1, 1])
            self.assertEqual(row["general"], .5)
            b.write_text("1 0 1 C3 80 64 1 -4_-3\n")
            self.assertEqual(audit([b])["bem"]["general"], 0)
            self.assertEqual(audit([b])["bem"]["highest"], 1)
            a.write_text("1 0 1 C4 80 64 0 1\n2 0 1 E5 80 64 0 5\n")
            row = audit([a])
            self.assertIsNone(row["bem"]["general"])
            self.assertEqual(row["bem"]["press_conflicts"], [{"span": 1}])
            self.assertEqual(row["relaxed"]["general"], 1)
            self.assertIsNone(row["classic"]["general"])
            a.write_text("1 0 1 C4 80 64 0 1\n2 0 1 D#5 80 64 0 5\n")
            self.assertEqual(audit([a])["bem"]["general"], 1)
            self.assertIsNone(audit([a])["classic"]["general"])

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_pinned_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pitch, fingers in [("E4", "13"), ("D5", "15"), ("E4", "11"),
                                    ("G4", "41"), ("G4", "12"), ("C5", "15")]:
                ref = root/"ref"
                ref.write_text(f"1 0 2 C4 80 64 0 {fingers[0]}\n"
                               f"2 1 2 {pitch} 80 64 0 {fingers[1]}\n")
                result = audit([ref])
                xml = ET.fromstring(score(read(ref)[0]))
                for note, f in zip(xml.findall(".//note"), fingers):
                    tech = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                    ET.SubElement(tech, "fingering").text = f
                ET.ElementTree(xml).write(root/"in.xml")
                for rule in ("classic", "bem"):
                    out = root/f"{pitch}-{fingers}-{rule}.xml"
                    cmd = [os.environ["BCNO_BIN"], root/"in.xml", out]
                    cmd.append("--classic" if rule == "classic" else "--strict")
                    proc = subprocess.run(cmd, capture_output=True)
                    self.assertEqual(proc.returncode == 0, result[rule]["general"] == 1)
                    self.assertEqual(proc.returncode == 0, not result[rule]["press_conflicts"][0])

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_relaxation_report_is_minimal_and_exact(self):
        # The only nonzero weight never fires at this tempo, so the objective is
        # exactly 4 per released note plus 1 per excess semitone.
        rng = random.Random(9)
        relaxed = 0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"w").write_text("BEM-1-semitone-v2 0 0 0 0 0 1 0 0 0\n")
            for case in range(60):
                notes = sorted({(on, rng.randrange(60, 84)): on + rng.randint(1, 3)
                                for on in (rng.randrange(3) for _ in range(5))}.items())
                first = notes[0][0][0]
                notes = [(on - first, off - first, pitch) for (on, pitch), off in notes]
                left = case % 2

                def hand(p):  # The left hand is the right hand reflected.
                    return 124 - p if left else p
                names = "C C# D D# E F F# G G# A A# B".split()
                keys = [(str(i), on, off, names[hand(p) % 12] + str(hand(p)//12 - 1), str(left))
                        for i, (on, off, p) in enumerate(notes)]
                (root/"in.xml").write_bytes(score(keys))
                out, report = root/f"{case}.xml", root/f"{case}.json"
                subprocess.run([os.environ["BCNO_BIN"], root/"in.xml", out, "--weights", root/"w",
                                "--relaxation-report", report], check=True, capture_output=True)
                path = [int(n.text) for n in ET.parse(out).findall(".//fingering")]
                data = json.loads(report.read_text())
                for key, file in (("input", root/"in.xml"), ("output", out)):
                    value = 0xcbf29ce484222325
                    for byte in file.read_bytes():
                        value = (value ^ byte) * 0x100000001b3 % 2**64
                    self.assertEqual(data[key], f"fnv1a64:{value:016x}")
                # The score lists the same broken limits, or none at all.
                mark = re.findall(r"<!--bcno-apf-relaxation-v1 (.*?) -->", out.read_text())
                keys = ("ticks_per_quarter", "released", "stretched")
                expected = [{k: data[k] for k in keys}] if data["released"] or data["stretched"] else []
                self.assertEqual([json.loads(m) for m in mark], expected)
                second = 2 * data["ticks_per_quarter"]
                actual = (sorted((r["onset_tick"]//second, hand(r["pitch"]), r["release_tick"]//second)
                                 for r in data["released"]),
                          sorted((r["onset_tick"]//second, *sorted(map(hand, r["pitches"])), r["excess_semitones"])
                                 for r in data["stretched"]))
                self.assertEqual(actual, path_breaks(notes, path))

                def penalty(found):
                    return 4 * len(found[0]) + sum(s[3] for s in found[1])
                options = (path_breaks(notes, p)
                           for p in itertools.product(range(1, 6), repeat=len(notes)))
                self.assertEqual(penalty(actual), min(penalty(o) for o in options if o))
                relaxed += bool(penalty(actual))
        self.assertGreater(relaxed, 10)

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_history_model_minimizes_an_independent_sequence_cost(self):
        # Random tables, so any wrong index changes the optimum. BEM's own terms
        # are switched off as in the test above; broken limits cost 10 units each
        # step (weight sum 1, scaled by 10).
        rng = random.Random(21)
        black = {1, 3, 6, 8, 10}
        pair = [rng.randint(-300, 900) for _ in range(5*5*2*2*49)]
        triple = [rng.randint(-300, 900) for _ in range(5*5*5*49)]

        def history_cost(notes, path):
            total = 0
            for i in range(1, len(notes)):
                p, q = notes[i-1][2], notes[i][2]
                step = max(-24, min(24, q - p)) + 24
                row = (path[i-1] - 1)*5 + path[i] - 1
                colour = 2*(p % 12 in black) + (q % 12 in black)
                total += pair[(row*4 + colour)*49 + step]
                if i > 1:
                    step = max(-24, min(24, q - notes[i-2][2])) + 24
                    total += triple[((path[i-2] - 1)*25 + row)*49 + step]
            return total

        seen = Counter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"w").write_text("BEM-1-semitone-v2 0 0 0 0 0 1 0 0 0\n")
            (root/"m").write_text("BEM-1-history-v1\n" + "\n".join(
                " ".join(map(str, t)) for t in (pair, triple)) + "\n")
            for case in range(60):
                left = case % 2
                notes = sorted({(on, rng.randrange(52, 78)): on + rng.randint(1, 3)
                                for on in (rng.randrange(4) for _ in range(5))}.items())
                first = notes[0][0][0]
                notes = [(on - first, off - first, p) for (on, p), off in notes]
                names = "C C# D D# E F F# G G# A A# B".split()
                midi = [124 - n[2] if left else n[2] for n in notes]
                keys = [(str(i), n[0], n[1], names[m % 12] + str(m//12 - 1), str(left))
                        for i, (n, m) in enumerate(zip(notes, midi))]
                (root/"in.xml").write_bytes(score(keys))
                out = root/f"{case}.xml"
                subprocess.run([os.environ["BCNO_BIN"], root/"in.xml", out, "--weights", root/"w",
                                "--history-model", root/"m"], check=True, capture_output=True)
                path = tuple(int(n.text) for n in ET.parse(out).findall(".//fingering"))
                costs = {}
                for p in itertools.product(range(1, 6), repeat=len(notes)):
                    broken = path_breaks(notes, p)
                    if broken is not None:
                        penalty = 4*len(broken[0]) + sum(s[3] for s in broken[1])
                        costs[p] = (penalty, history_cost(notes, p) + 10*penalty)
                feasible = [c for penalty, c in costs.values() if penalty == 0]
                # Relaxed paths count only when no path keeps every limit.
                best = min(feasible or [c for _, c in costs.values()])
                self.assertEqual(costs[path][1], best, (case, notes, path))
                self.assertEqual(costs[path][0] == 0, bool(feasible))
                seen["relaxed" if not feasible else "strict"] += 1
                seen["left" if left else "right"] += 1
                seen["chord"] += len({n[0] for n in notes}) < len(notes)
                seen["held"] += any(a[1] > b[0] > a[0] for a, b in itertools.combinations(notes, 2))
        self.assertTrue(all(seen[k] >= 8 for k in
                            ("relaxed", "strict", "left", "right", "chord", "held")), seen)

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_full_objective_matches_independent_enumeration(self):
        # Every weight is nonzero; 120 ms steps make the speed and repetition
        # terms fire. Odd cases are left hand; half of the cases add a model.
        rng = random.Random(33)
        names = "C C# D D# E F F# G G# A A# B".split()
        pair = [rng.randint(-300, 900) for _ in range(5*5*2*2*49)]
        triple = [rng.randint(-300, 900) for _ in range(5*5*5*49)]
        black = (1, 3, 6, 8, 10)
        seen = Counter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"m").write_text("BEM-1-history-v1\n" + "\n".join(
                " ".join(map(str, t)) for t in (pair, triple)) + "\n")
            for case in range(80):
                left, learned, line = case % 2, case % 4 > 1, case % 8 > 3
                weights = [rng.randint(1, 30) for _ in range(9)]
                (root/"w").write_text("BEM-1-semitone-v2 " + " ".join(map(str, weights)) + "\n")
                starts = range(4) if line else [rng.randrange(3) for _ in range(4)]
                notes = sorted({(on, rng.randrange(56, 76)): on + (1 if line else rng.randint(1, 3))
                                for on in starts}.items())
                first = notes[0][0][0]
                notes = [(on - first, off - first, p) for (on, p), off in notes]
                midi = [124 - n[2] if left else n[2] for n in notes]
                keys = [(str(i), round(.12*n[0], 2), round(.12*n[1], 2),
                         names[m % 12] + str(m//12 - 1), str(left))
                        for i, (n, m) in enumerate(zip(notes, midi))]
                (root/"in.xml").write_bytes(score(keys))
                out = root/f"{case}.xml"
                subprocess.run([os.environ["BCNO_BIN"], root/"in.xml", out, "--weights", root/"w",
                                *(["--history-model", root/"m"] if learned else [])],
                               check=True, capture_output=True)
                path = tuple(int(n.text) for n in ET.parse(out).findall(".//fingering"))
                costs = {}
                for p in itertools.product(range(1, 6), repeat=len(notes)):
                    broken = path_breaks(notes, p)
                    if broken is None:
                        continue
                    penalty = 4*len(broken[0]) + sum(s[3] for s in broken[1])
                    value = bem_cost(notes, p, weights, 120) + sum(weights)*penalty
                    if learned:
                        value *= 10
                        for i in range(1, len(notes)):
                            a, b = notes[i-1][2], notes[i][2]
                            row = (p[i-1] - 1)*5 + p[i] - 1
                            colour = 2*(a % 12 in black) + (b % 12 in black)
                            value += pair[(row*4 + colour)*49 + max(-24, min(24, b - a)) + 24]
                            if i > 1:
                                d = max(-24, min(24, b - notes[i-2][2])) + 24
                                value += triple[((p[i-2] - 1)*25 + row)*49 + d]
                    costs[p] = (penalty > 0, value)
                feasible = [v for bad, v in costs.values() if not bad]
                self.assertEqual(costs[path], (not feasible, min(
                    feasible or [v for _, v in costs.values()])), (case, notes, weights, path))
                seen["line" if line else "mixed"] += 1
                seen["strict" if feasible else "relaxed"] += 1
        self.assertGreater(min(seen.values()), 4)

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            val = report(fixture(Path(tmp)))["validation"]
            self.assertEqual(val["coverage"]["bem"]["feasible_pieces"], 2)
            self.assertEqual(val["notes"], 6)
            self.assertIsNone(val["pieces"]["wide"]["bem"]["general"])
