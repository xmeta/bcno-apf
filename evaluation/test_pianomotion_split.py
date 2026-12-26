import tempfile
import unittest
import zipfile
from pathlib import Path
from pianomotion_split import audit


class SplitAuditTests(unittest.TestCase):
    def test_overlap_and_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, row in (("train","a x"),("valid","b y"),("test","c z")):
                (root / (split+".txt")).write_text(row+"\n")
            with zipfile.ZipFile(root/"midi.zip","w") as z:
                for path, data in (("a/x",b"same"),("b/y",b"other"),("c/z",b"same")):
                    z.writestr("midi/"+path+".mid",data)
            self.assertEqual(audit(root)["prospective_excluded_train"],1)
            self.assertEqual(audit(root)["prospective_excluded_valid"],0)
            with zipfile.ZipFile(root/"midi.zip","a") as z:
                z.writestr("extra.mid",b"x")
            with self.assertRaisesRegex(ValueError,"membership"):
                audit(root)

    def test_record_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split in ("train","valid","test"):
                (root/(split+".txt")).write_text("a x\n")
            with self.assertRaisesRegex(ValueError,"record overlap"):
                audit(root)

    def test_overlap_matrix(self):
        cases = [
            (([b"a"],[b"b"],[b"c"]), (0,0,0), (0,0)),
            (([b"a"],[b"a"],[b"c"]), (1,0,0), (1,0)),
            (([b"a"],[b"b"],[b"b"]), (0,0,1), (0,1)),
            (([b"a",b"a",b"b"],[b"a",b"b"],[b"a"]), (2,1,1), (3,1)),
        ]
        for groups, overlaps, exclusions in cases:
            with self.subTest(groups=groups), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                with zipfile.ZipFile(root/"midi.zip","w") as z:
                    for split, data in zip(("train","valid","test"),groups):
                        rows=[]
                        for i, content in enumerate(data):
                            rows.append(f"{split} r{i}")
                            z.writestr(f"midi/{split}/r{i}.mid",content)
                        (root/(split+".txt")).write_text("\n".join(rows),encoding="utf-8")
                result=audit(root)
                self.assertEqual(tuple(result["identical_hash_overlap"].values()),overlaps)
                self.assertEqual((result["prospective_excluded_train"],result["prospective_excluded_valid"]),exclusions)

    def test_empty_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split in ("train","valid","test"):
                (root/(split+".txt")).write_text("",encoding="utf-8")
            with zipfile.ZipFile(root/"midi.zip","w"):
                pass
            with self.assertRaisesRegex(ValueError,"empty split"):
                audit(root)

    def test_invalid_inputs(self):
        import warnings
        for case in ("empty_train","empty_valid","empty_test","malformed","duplicate_row","missing_member","duplicate_member"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                for split in ("train","valid","test"):
                    row=f"{split} r0"
                    if case=="empty_"+split:
                        row=""
                    elif split=="train" and case=="malformed":
                        row="train ../r0"
                    elif split=="train" and case=="duplicate_row":
                        row=row+"\n"+row
                    (root/(split+".txt")).write_text(row,encoding="utf-8")
                with zipfile.ZipFile(root/"midi.zip","w") as z:
                    for split in ("train","valid","test"):
                        if case=="missing_member" and split=="train":
                            continue
                        z.writestr(f"midi/{split}/r0.mid",split.encode())
                    if case=="duplicate_member":
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore",UserWarning)
                            z.writestr("midi/train/r0.mid",b"duplicate")
                with self.assertRaises(ValueError):
                    audit(root)
