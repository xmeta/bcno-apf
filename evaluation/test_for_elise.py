import io
import json
import pickle
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("requires numpy") from error

import for_elise


def deflated(data):
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    return z.compress(data) + z.flush()


class Member(unittest.TestCase):
    def test_deflated_member_must_match_size_and_crc(self):
        data = b"motion" * 100
        packed = deflated(data)
        self.assertEqual(for_elise.inflate(packed, zipfile.ZIP_DEFLATED, len(data),
                                           zlib.crc32(data)), data)
        with self.assertRaises(ValueError):
            for_elise.inflate(packed, zipfile.ZIP_DEFLATED, len(data), zlib.crc32(data) ^ 1)
        with self.assertRaises(ValueError):  # more than the directory says: not read out
            for_elise.inflate(packed, zipfile.ZIP_DEFLATED, len(data) - 1, zlib.crc32(data))
        with self.assertRaises(ValueError):
            for_elise.inflate(data, zipfile.ZIP_STORED, len(data) + 1, zlib.crc32(data))

    def test_ranges_are_bounded(self):
        with self.assertRaises(ValueError):
            for_elise.get(0, for_elise.MAX_MEMBER + 1)
        with self.assertRaises(ValueError):
            for_elise.get(for_elise.SIZE, 1)

    def test_response_is_not_read_past_its_bound(self):
        with self.assertRaises(ValueError):
            for_elise.bounded_read(io.BytesIO(b"x" * 11), 10)
        self.assertEqual(for_elise.bounded_read(io.BytesIO(b"x" * 10), 10), b"x" * 10)

    def test_member_needs_a_local_header(self):
        m = dict(offset=0, compressed=4, method=zipfile.ZIP_STORED, size=4, crc=0)
        with mock.patch.object(for_elise, "get", return_value=b"\0" * 30):
            with self.assertRaises(ValueError):
                for_elise.member(m)


def info(name, method=zipfile.ZIP_DEFLATED, size=10):
    i = zipfile.ZipInfo(name)
    i.compress_type, i.compress_size, i.file_size, i.CRC, i.header_offset = method, size, size, 7, 0
    return i


class Names(unittest.TestCase):
    def listing(self, names):
        with mock.patch.object(for_elise, "PIECES", len({n.split("/")[1] for n in names})):
            return for_elise.pieces_of([info(n) for n in names])

    def test_pieces_are_read_from_checked_names(self):
        found = self.listing(["dataset/001/motion.pkl", "dataset/001/midi.mid",
                              "dataset/001/mesh.obj"])
        self.assertEqual(sorted(found["001"]), ["midi.mid", "motion.pkl"])

    def test_unexpected_names_are_refused(self):
        for bad in ("dataset/../motion.pkl", "dataset/1/motion.pkl", "dataset/001/x/motion.pkl",
                    "dataset/0010/motion.pkl"):
            with self.assertRaises(ValueError, msg=bad):
                self.listing([bad, bad.replace("motion.pkl", "midi.mid")])

    def test_duplicates_and_missing_members_are_refused(self):
        with self.assertRaises(ValueError):
            self.listing(["dataset/001/motion.pkl", "dataset/001/motion.pkl",
                          "dataset/001/midi.mid"])
        with self.assertRaises(ValueError):
            self.listing(["dataset/001/motion.pkl"])

    def test_oversized_or_unknown_members_are_refused(self):
        with self.assertRaises(ValueError):
            for_elise.entry(info("a", size=for_elise.MAX_MEMBER + 1))
        with self.assertRaises(ValueError):
            for_elise.entry(info("a", method=zipfile.ZIP_BZIP2))


class Conversion(unittest.TestCase):
    def motion(self, frames=4, joints=21):
        hand = {"joints": np.zeros((frames, joints, 3), "f4"), "mesh": np.ones(3)}
        return pickle.dumps({"left": hand, "right": hand})

    def test_converts_in_a_child_process(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"001.part.npz"
            for_elise.isolated_convert(self.motion(), target)
            with np.load(target, allow_pickle=False) as data:
                self.assertEqual(data["left"].shape, (4, 21, 3))

    def test_refuses_anything_but_arrays(self):
        class Call:
            def __reduce__(self):
                return (print, ("ran",))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Exception):
                for_elise.isolated_convert(pickle.dumps({"left": Call()}), Path(d)/"x.npz")

    def test_refuses_bad_joints(self):
        with self.assertRaises(ValueError):
            for_elise.joints({"left": {"joints": np.zeros((4, 3, 3))},
                              "right": {"joints": np.zeros((4, 3, 3))}})
        bad = np.zeros((4, 21, 3))
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            for_elise.joints({"left": {"joints": bad}, "right": {"joints": bad}})


class Provenance(unittest.TestCase):
    def test_reuse_needs_a_matching_record(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            members = {"motion.pkl": {"crc": 1}, "midi.mid": {"crc": 2}}
            (dest/"001.mid").write_bytes(b"midi")
            (dest/"001.npz").write_bytes(b"npz")
            self.assertIsNone(for_elise.provenance(dest, "001", members))
            files = {n: for_elise.file_sha256(dest/n) for n in ("001.mid", "001.npz")}
            (dest/"001.json").write_text(json.dumps(dict(
                revision=for_elise.REVISION, members=members, files=files)))
            self.assertIsNotNone(for_elise.provenance(dest, "001", members))
            changed = {**members, "midi.mid": {"crc": 3}}
            self.assertIsNone(for_elise.provenance(dest, "001", changed))
            (dest/"001.npz").write_bytes(b"other")
            self.assertIsNone(for_elise.provenance(dest, "001", members))


class Reuse(unittest.TestCase):
    def test_counts_notes_that_share_a_sounding_finger(self):
        rows = [
            (0, 1, 60, 0, 1), (0, 1, 64, 0, 1),  # chord, same finger: both count
            (2, 3, 60, 0, 2), (3, 4, 62, 0, 2),  # one after the other: none
            (5, 9, 60, 0, 3), (6, 7, 62, 0, 3),  # held note under a later one: both
            (5, 9, 50, 1, 3),                    # other hand: none
            (6, 7, 63, 0, 0),                    # unlabelled: none
        ]
        self.assertEqual(for_elise.reused_fingers(rows), 4)

    def test_nested_notes_all_count(self):
        rows = [(0, 5, 60, 0, 1), (1, 10, 62, 0, 1), (6, 7, 64, 0, 1)]
        self.assertEqual(for_elise.reused_fingers(rows), 3)


if __name__ == "__main__":
    unittest.main()
