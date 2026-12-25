import unittest

import legato


class MidiTest(unittest.TestCase):
    def test_varlen(self):
        self.assertEqual(legato.varlen(0), b"\x00")
        self.assertEqual(legato.varlen(127), b"\x7f")
        self.assertEqual(legato.varlen(128), b"\x81\x00")
        self.assertEqual(legato.varlen(480), b"\x83\x60")

    def test_overlap_stops_at_the_same_key(self):
        notes = [(0.0, 0.25, 60), (0.25, 0.5, 60), (0.25, 0.5, 62)]
        data = legato.midi(notes, 0.08)
        self.assertEqual(data[:4], b"MThd")
        self.assertEqual(int.from_bytes(data[12:14], "big"), legato.PPQN)
        track = data[22:]
        # The first C4 ends at the second C4 (240 ticks), not 77 ticks later.
        ends = []
        at, i = 0, 7
        while True:
            delta = 0
            while True:
                delta = delta << 7 | track[i] & 0x7F
                i += 1
                if track[i - 1] < 0x80:
                    break
            at += delta
            if track[i] == 0xFF:
                break
            status, pitch = track[i], track[i + 1]
            i += 3
            if status == 0x80:
                ends.append((pitch, at))
        self.assertEqual(sorted(ends), [(60, 240), (60, 557), (62, 557)])


if __name__ == "__main__":
    unittest.main()
