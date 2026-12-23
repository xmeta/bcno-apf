import io
import unittest
import zipfile

from scores import Unreadable, read, unpack


def note(step, octave, duration, *extra, chord=False, fingering=(), staff=1, voice=1, alter=0):
    marks = "".join(f"<fingering {a}>{f}</fingering>" for f, a in
                    ((x, "") if isinstance(x, int | str) else x for x in fingering))
    return (f"<note>{'<chord/>' if chord else ''}<pitch><step>{step}</step><alter>{alter}</alter>"
            f"<octave>{octave}</octave></pitch><duration>{duration}</duration>{''.join(extra)}"
            f"<voice>{voice}</voice><staff>{staff}</staff>"
            f"<notations><technical>{marks}</technical></notations></note>")


def score(*measures, staves=2, parts=1):
    head = f"<attributes><divisions>2</divisions><staves>{staves}</staves></attributes>"
    body = "".join(f"<measure>{head if i == 0 else ''}{m}</measure>" for i, m in enumerate(measures))
    return ("<score-partwise>" + f"<part>{body}</part>" * parts + "</score-partwise>").encode()


BACK = "<backup><duration>4</duration></backup>"


class ScoreTests(unittest.TestCase):
    def test_hands_chords_and_time(self):
        rows = read(score(
            note("C", 4, 2, fingering=[1]) + note("E", 4, 2, chord=True, fingering=[3])
            + note("F", 4, 2, alter=1) + BACK + note("C", 3, 4, staff=2, fingering=[5]),
            note("G", 4, 4)))
        self.assertEqual(rows, [(0, .5, 60, 0, 1), (0, .5, 64, 0, 3), (0, 1, 48, 1, 5),
                                (.5, 1, 66, 0, 0), (1, 2, 67, 0, 0)])

    def test_tie_is_one_press(self):
        start, stop = '<tie type="start"/>', '<tie type="stop"/>'
        rows = read(score(note("C", 4, 4, start, fingering=[2]),
                          note("C", 4, 2, stop, start, fingering=[4]) + note("C", 4, 2, stop),
                          note("C", 4, 4, fingering=[1])))
        self.assertEqual(rows, [(0, 2, 60, 0, 2), (2, 3, 60, 0, 1)])

    def test_grace_and_rest(self):
        grace = "<note><grace/><pitch><step>D</step><octave>4</octave></pitch></note>"
        rest = "<note><rest/><duration>2</duration></note>"
        self.assertEqual(read(score(rest + grace + note("C", 4, 2))), [(.5, 1, 60, 0, 0)])

    def test_uncertain_fingering(self):
        for marks, expected in (
                ([4, (5, 'substitution="yes"')], 4), ([2, (3, 'alternate="yes"')], 2),
                ([1, 2], 0), ([3, 3], 3), ([6], 0), (["1-2"], 0), ([0], 0), ([], 0)):
            self.assertEqual(read(score(note("C", 4, 4, fingering=marks)))[0][4], expected)

    def test_two_voices_on_one_key(self):
        def both(a, b):
            return read(score(note("C", 4, 2, fingering=a) + "<backup><duration>2</duration></backup>"
                              + note("C", 4, 4, voice=2, fingering=b)))
        self.assertEqual(both([1], []), [(0, 1, 60, 0, 1)])
        self.assertEqual(both([], [2]), [(0, 1, 60, 0, 2)])
        self.assertEqual(both([1], [2]), [(0, 1, 60, 0, 0)])

    def test_refused(self):
        for data in (
                b"<score-timewise/>", b"<score", score(note("C", 4, 4), parts=2),
                score(note("C", 4, 4), staves=1), score(note("C", 9, 4)),
                score(note("C", 4, 4, alter=".5")), score(BACK),
                score(note("C", 4, 4) + BACK + note("C", 4, 4, staff=2)),
                b'<!DOCTYPE a [<!ENTITY b "c">]>' + score(note("C", 4, 4)),
                score(note("C", 4, 4)).replace(b"<divisions>2</divisions>", b"")):
            with self.assertRaises(Unreadable):
                read(data)

    def test_compressed(self):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("META-INF/container.xml",
                       '<container><rootfiles><rootfile full-path="s.xml"/></rootfiles></container>')
            z.writestr("s.xml", score(note("C", 4, 4)))
        self.assertEqual(len(read(unpack(out.getvalue()))), 1)


if __name__ == "__main__":
    unittest.main()
