import gzip
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest("needs torch") from error

import fourth_test

HEAD = "note_idx,onset,offset,pitch,velocity,hand,finger,tier,ambiguity,candidates,confidence\n"


def write(folder, notes, scores=None):
    folder.mkdir(parents=True)
    with gzip.open(folder/"fingering.csv.gz", "wt", encoding="utf-8") as f:
        f.write(HEAD + "".join(f"{i},{on},{off},{p},64,{h},{n},{tier},{doubt},,1\n"
                               for i, (on, off, p, h, n, tier, doubt) in enumerate(notes)))
    if scores:
        with gzip.open(folder/"score_alignment.csv.gz", "wt", encoding="utf-8") as f:
            f.write("note_idx,onset,offset,pitch,status,score_id,score_onset_quarter\n"
                    + "".join(f"{i},0,1,60,{status},{key},0\n" for i, (status, key) in enumerate(scores)))


class FourthTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_only_fingers_read_from_the_motion_are_scored(self):
        write(self.root/"p", [(0, 1, 60, "R", 1, "A", ""), (1, 2, 62, "R", 2, "B", ""),
                              (2, 3, 64, "R", 3, "C", "no_candidate"), (3, 4, 40, "L", 5, "A", "x")])
        self.assertEqual(fourth_test.read(self.root/"p"),
                         [(0, 1, 60, 0, 1), (1, 2, 62, 0, 2), (2, 3, 64, 0, 0), (3, 4, 40, 1, 0)])

    def test_the_same_key_twice_in_one_millisecond_is_one_attack(self):
        write(self.root/"p", [(0, 1, 60, "R", 1, "A", ""), (0, 2, 60, "R", 1, "A", ""),
                              (3, 4, 62, "R", 1, "A", ""), (3, 4, 62, "R", 2, "A", "")])
        self.assertEqual(fourth_test.read(self.root/"p"), [(0, 2, 60, 0, 1), (3, 4, 62, 0, 0)])

    def test_two_pianists_are_compared_on_the_notes_both_have(self):
        notes = [(0, 1, 60, "R", 1, "A", ""), (1, 2, 62, "R", 2, "A", ""), (2, 3, 64, "R", 3, "C", "")]
        write(self.root/"a", notes, [("match", "n1"), ("match", "n2"), ("match", "n3")])
        notes[1] = (1, 2, 62, "R", 3, "A", "")
        write(self.root/"b", notes, [("match", "n1"), ("match", "n2"), ("match", "n3")])
        write(self.root/"c", notes, [("dropped", "n1"), ("match", "n2"), ("unmatched", "")])
        found = [(self.root/k, dict(work="w", sha256=dict(alignment=""))) for k in "abc"]
        self.assertEqual(fourth_test.pianists(found), {"w": dict(performances=3, pairs=4, same=2)})

    def test_the_committed_list_has_the_works_and_no_player_or_path(self):
        text = fourth_test.CORPUS.read_text(encoding="utf-8")
        rows = json.loads(text)["performances"]
        self.assertEqual({r["work"] for r in rows}, set(fourth_test.WORKS))
        self.assertEqual(len({r["name"] for r in rows}), len(rows))
        self.assertNotIn("data/", text)


if __name__ == "__main__":
    unittest.main()
