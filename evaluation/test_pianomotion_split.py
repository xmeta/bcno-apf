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
            self.assertEqual(audit(root)["excluded_train"],1)
            self.assertEqual(audit(root)["excluded_valid"],0)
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
