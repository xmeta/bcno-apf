import hashlib
import io
import json
import os
import pickle
import struct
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


def inflated(chunks, method, size, crc):
    out = io.BytesIO()
    digest = for_elise.inflate(chunks, method, size, crc, out)
    return out.getvalue(), digest


class Member(unittest.TestCase):
    def test_deflated_member_must_match_size_and_crc(self):
        data = b"motion" * 100
        packed = deflated(data)
        crc = zlib.crc32(data)
        pieces = [packed[:3], packed[3:9], packed[9:]]
        got, digest = inflated(pieces, zipfile.ZIP_DEFLATED, len(data), crc)
        self.assertEqual(got, data)
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        with self.assertRaises(ValueError):
            inflated([packed], zipfile.ZIP_DEFLATED, len(data), crc ^ 1)
        with self.assertRaises(ValueError):  # more than the directory says: not read out
            inflated([packed], zipfile.ZIP_DEFLATED, len(data) - 1, crc)
        with self.assertRaises(ValueError):  # cut short
            inflated([packed[:-3]], zipfile.ZIP_DEFLATED, len(data), crc)
        with self.assertRaises(ValueError):  # trailing data
            inflated([packed, b"more"], zipfile.ZIP_DEFLATED, len(data), crc)
        with self.assertRaises(ValueError):
            inflated([data], zipfile.ZIP_STORED, len(data) + 1, crc)

    def test_output_is_held_in_bounded_blocks(self):
        data = bytes(range(256)) * 4096
        packed = deflated(data)
        sizes = []

        class Out(io.BytesIO):
            def write(self, block):
                sizes.append(len(block))
                return super().write(block)

        with mock.patch.object(for_elise, "CHUNK", 1000):
            for_elise.inflate([packed], zipfile.ZIP_DEFLATED, len(data), zlib.crc32(data), Out())
        self.assertLessEqual(max(sizes), 1000)
        self.assertEqual(sum(sizes), len(data))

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
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(for_elise, "get", return_value=b"\0" * 30):
            with self.assertRaises(ValueError):
                for_elise.member(m, Path(d)/"x")

    def test_member_is_streamed_in_chunks_to_its_file(self):
        data = b"midi" * 1000
        packed = deflated(data)
        archive = b"PK\x03\x04" + b"\0" * 22 + struct.pack("<HH", 2, 0) + b"ab" + packed
        asked = []

        def get(start, size):
            asked.append(size)
            return archive[start:start + size]

        m = dict(offset=0, compressed=len(packed), method=zipfile.ZIP_DEFLATED,
                 size=len(data), crc=zlib.crc32(data))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(for_elise, "get", get), \
                mock.patch.object(for_elise, "CHUNK", 16):
            target = Path(d)/"001.mid"
            self.assertEqual(for_elise.member(m, target), hashlib.sha256(data).hexdigest())
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["001.mid"])
        self.assertLessEqual(max(asked[1:]), 16)

    def test_workers_fit_the_memory_budget(self):
        n = for_elise.workers(5)
        self.assertGreaterEqual(n, 1)
        self.assertLessEqual(n * (for_elise.CONVERT_MEMORY + 2 * for_elise.CHUNK),
                             for_elise.MEMORY_BUDGET)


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
            source, target = Path(d)/"001.motion.pkl", Path(d)/"001.part.npz"
            source.write_bytes(self.motion())
            for_elise.isolated_convert(source, target)
            with np.load(target, allow_pickle=False) as data:
                self.assertEqual(data["left"].shape, (4, 21, 3))

    def test_relative_paths_are_resolved(self):
        with tempfile.TemporaryDirectory() as d:
            here = os.getcwd()
            os.chdir(d)
            try:
                Path("dest").mkdir()
                Path("dest/001.motion.pkl").write_bytes(self.motion())
                for_elise.isolated_convert(Path("dest/001.motion.pkl"), Path("dest/001.part.npz"))
                self.assertTrue(Path("dest/001.part.npz").exists())
                self.assertEqual(sorted(p.name for p in Path("dest").iterdir()),
                                 ["001.motion.pkl", "001.part.npz"])
            finally:
                os.chdir(here)

    def test_refuses_anything_but_arrays(self):
        class Call:
            def __reduce__(self):
                return (print, ("ran",))
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/"x.pkl"
            source.write_bytes(pickle.dumps({"left": Call()}))
            with self.assertRaises(ValueError):
                for_elise.isolated_convert(source, Path(d)/"x.npz")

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
