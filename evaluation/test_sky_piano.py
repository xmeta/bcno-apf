import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

BIN = os.getenv("BCNO_BIN")
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import sky_piano

HEAD = "onset,offset,pitch,hand,finger,finger_name,distance_mm\n"


@unittest.skipUnless(HAS_TORCH, "needs torch")
class SkyPianoTest(unittest.TestCase):
    def rows(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"x.csv"
            path.write_text(HEAD + text)
            return sky_piano.read(path)

    def test_only_accepted_labels_count(self):
        rows = self.rows("1.0,1.5,64,R,2,RIF,\n0.5,0.9,40,L,5,LLF,\n"
                         "1.0,1.5,43,,,LMF,\n1.0,1.2,66,,,,\n")
        self.assertEqual(rows, [(.5, .9, 40, 1, 5), (1., 1.5, 43, 1, 0), (1., 1.5, 64, 0, 2),
                                (1., 1.2, 66, 0, 0)])

    @unittest.skipUnless(BIN, "needs BCNO_BIN")
    def test_a_note_listed_twice_does_not_lose_the_passage(self):
        rows = self.rows("0.0,0.4,60,R,1,RTF,\n0.0,0.4,60,R,1,RTF,\n"
                         "0.5,0.9,62,R,2,RIF,\n0.5,0.9,40,L,3,LMF,\n")
        found = sky_piano.given(BIN, rows, [])
        self.assertEqual(len(found), 4)
        self.assertEqual(found[0], found[1])
        self.assertEqual([f < 0 for f in found], [False, False, True, False])
        self.assertTrue(all(found))


if __name__ == "__main__":
    unittest.main()
