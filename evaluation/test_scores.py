import io
import struct
import unittest
import zipfile
from unittest import mock

import scores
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

    def test_ties_are_matched_or_refused(self):
        start, stop = '<tie type="start"/>', '<tie type="stop"/>'
        low = dict(staff=2)
        for measures in (
                [note("C", 4, 4, start), note("C", 4, 4, stop, voice=2)],
                [note("C", 4, 4, stop)], [note("C", 4, 4, start)],
                [note("C", 4, 4, start), note("C", 4, 4, stop, **low)],
                [note("C", 4, 2, start) + note("D", 4, 2), note("C", 4, 4, stop)],
                [note("C", 4, 4, start) + BACK + note("C", 4, 4, start, voice=2),
                 note("C", 4, 4, stop)]):
            with self.assertRaises(Unreadable):
                read(score(*measures))

    def test_chord_context(self):
        # The longer chord member sets the length of the measure.
        rows = read(score(note("C", 4, 2) + note("E", 4, 4, chord=True), note("G", 4, 4)))
        self.assertEqual(rows, [(0, .5, 60, 0, 0), (0, 1, 64, 0, 0), (1, 2, 67, 0, 0)])
        rest = "<note><rest/><duration>2</duration></note>"
        member = note("E", 4, 4, chord=True)
        grace = "<note><grace/><pitch><step>D</step><octave>4</octave></pitch></note>"
        for measures in ([member], [note("C", 4, 4) + grace + member],
                         [note("C", 4, 4) + BACK + member], [rest + member],
                         [note("C", 4, 4), member],
                         [note("C", 4, 2) + "<forward><duration>2</duration></forward>" + member]):
            with self.assertRaises(Unreadable):
                read(score(*measures))

    def test_cue_takes_time(self):
        cue = "<note><cue/><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration></note>"
        self.assertEqual(read(score(cue + note("C", 4, 2))), [(.5, 1, 60, 0, 0)])

    def test_cue_and_chord(self):
        cue = "<cue/>"
        rows = read(score(note("C", 4, 2, cue) + note("E", 4, 2, chord=True) + note("G", 4, 2)))
        self.assertEqual(rows, [(0, .5, 64, 0, 0), (.5, 1, 67, 0, 0)])
        rows = read(score(note("C", 4, 2) + note("E", 4, 2, cue, chord=True) + note("G", 4, 2)))
        self.assertEqual(rows, [(0, .5, 60, 0, 0), (.5, 1, 67, 0, 0)])

    def test_malformed_durations(self):
        for bad in ("", " ", "x", "nan", "inf", "1/0", "-2"):
            with self.assertRaises(Unreadable, msg=bad):
                read(score(note("C", 4, bad)))

    def test_encodings_and_size(self):
        text = score(note("C", 4, 4)).decode()
        entity = '<!DOCTYPE a [<!ENTITY b "c">]>' + text
        for encoding in ("utf-8", "utf-8-sig", "utf-16"):
            self.assertEqual(len(read(text.encode(encoding))), 1)
        for encoding in ("utf-8", "utf-16", "utf-16-be", "utf-16-le"):
            with self.assertRaises(Unreadable):
                read(entity.encode(encoding))
        with mock.patch.object(scores, "MAX_XML", 100), self.assertRaises(Unreadable):
            read(text.encode())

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

    def test_key_struck_while_down(self):
        with self.assertRaises(Unreadable):
            read(score(note("C", 4, 4) + "<backup><duration>2</duration></backup>"
                       + note("C", 4, 2, voice=2)))
        self.assertEqual(len(read(score(note("C", 4, 2) + note("C", 4, 2, voice=2)))), 2)

    def test_refused(self):
        for data in (
                b"<score-timewise/>", b"<score", score(note("C", 4, 4), parts=2),
                score(note("C", 4, 4), staves=1), score(note("C", 9, 4)),
                score(note("C", 4, 4, alter=".5")), score(BACK),
                score(note("C", 4, 4) + BACK + note("C", 4, 4, staff=2)),
                score(note("C", 4, 4)).replace(b"<divisions>2</divisions>", b"")):
            with self.assertRaises(Unreadable):
                read(data)

    def test_archive_format_failures_are_unreadable(self):
        # Metadata only: no musical note content.
        container = (b'<container><rootfiles><rootfile full-path="score.xml"/>'
                     b'</rootfiles></container>')
        empty = (b'<score-partwise><part><measure><attributes><staves>2</staves>'
                 b'</attributes></measure></part></score-partwise>')

        def archive(compression=zipfile.ZIP_STORED):
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w", compression=compression) as z:
                z.writestr("META-INF/container.xml", container)
                z.writestr("score.xml", empty)
            return bytearray(out.getvalue())

        self.assertEqual(read(unpack(archive())), [])
        with self.assertRaisesRegex(Unreadable, "invalid MXL archive"):
            unpack(b"not an archive")
        crc = archive()
        crc[crc.index(empty)] ^= 1
        with self.assertRaisesRegex(Unreadable, "invalid MXL archive"):
            unpack(crc)
        for kind in ("unsupported", "encrypted"):
            damaged = archive()
            local = damaged.index(b"PK\x03\x04")
            central = damaged.index(b"PK\x01\x02")
            if kind == "unsupported":
                struct.pack_into("<H", damaged, local + 8, 99)
                struct.pack_into("<H", damaged, central + 10, 99)
            else:
                struct.pack_into("<H", damaged, local + 6, 1)
                struct.pack_into("<H", damaged, central + 8, 1)
            with self.assertRaisesRegex(Unreadable, kind):
                unpack(damaged)
        for method, offset in ((zipfile.ZIP_DEFLATED, 0), (zipfile.ZIP_BZIP2, 0),
                               (zipfile.ZIP_LZMA, 4)):
            with self.subTest(method=method):
                compressed = archive(method)
                self.assertEqual(read(unpack(compressed)), [])
                name_size, extra_size = struct.unpack_from("<HH", compressed, 26)
                pos = 30 + name_size + extra_size + offset
                if method == zipfile.ZIP_DEFLATED:
                    compressed[pos] = 0xff
                else:
                    compressed[pos] ^= 0xff
                with self.assertRaisesRegex(Unreadable, "invalid MXL archive"):
                    unpack(compressed)
        # Do not silently convert unforeseen exceptions into score refusals.
        archive_bytes = archive()
        with mock.patch.object(zipfile, "ZipFile", side_effect=RuntimeError("unexpected")):
            with self.assertRaisesRegex(RuntimeError, "unexpected"):
                unpack(archive_bytes)
        with mock.patch.object(zipfile.ZipFile, "open", side_effect=OSError("unrelated I/O")):
            with self.assertRaisesRegex(OSError, "unrelated I/O"):
                unpack(archive_bytes)

    def test_compressed(self):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("META-INF/container.xml",
                       '<container><rootfiles><rootfile full-path="s.xml"/></rootfiles></container>')
            z.writestr("s.xml", score(note("C", 4, 4)))
        self.assertEqual(len(read(unpack(out.getvalue()))), 1)


if __name__ == "__main__":
    unittest.main()
