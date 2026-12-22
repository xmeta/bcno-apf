import itertools
import os
import subprocess
import xml.etree.ElementTree as ET
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from predict import score
from pig import read
from oracle import audit, position, report, solve
from test_develop import fixture


def exhaustive(notes, votes, rule):
    # All paths and all interval pairs. Independent table from SPANS.
    maxima = ((0,10,12,14,15), (0,0,5,7,9), (0,0,0,4,7),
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
            if abs(d) > (4 + 3*(hi-lo) if rule == "classic" else limit):
                break
        else:
            hits = sum(votes[n[3]][f] for n, f in zip(notes, path))
            best = min(best or (-hits, path), (-hits, path))
    if best is None:
        return None
    return -best[0], {n[3]: f for n, f in zip(notes, best[1])}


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

    def test_bounds_and_hand(self):
        self.assertEqual(position("C4", "0"), 70)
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
            a.write_text("1 0 1 C4 80 64 0 1\n2 0 1 D5 80 64 0 5\n")
            row = audit([a])
            self.assertIsNone(row["bem"]["general"])
            self.assertEqual(row["bem"]["press_conflicts"], [{"span": 1}])
            self.assertEqual(row["relaxed"]["general"], 1)
            self.assertEqual(row["classic"]["general"], 1)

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
                    if rule == "classic":
                        cmd.append("--classic")
                    proc = subprocess.run(cmd, capture_output=True)
                    self.assertEqual(proc.returncode == 0, result[rule]["general"] == 1)
                    self.assertEqual(proc.returncode == 0, not result[rule]["press_conflicts"][0])

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            val = report(fixture(Path(tmp)))["validation"]
            self.assertEqual(val["coverage"]["bem"]["feasible_pieces"], 2)
            self.assertEqual(val["notes"], 6)
            self.assertIsNone(val["pieces"]["wide"]["bem"]["general"])
