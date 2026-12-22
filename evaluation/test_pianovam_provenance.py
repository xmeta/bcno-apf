import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from pianovam import audit, export_training
from pianovam_provenance import verify_windows
from test_pianovam import make_corpus


class ProvenanceTests(unittest.TestCase):
    def test_real_export_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_corpus(root)
            dest = root/"output"
            with patch("pianovam.verify_upstream"):
                manifest = export_training(root, dest)
            report = audit(root)
            self.assertEqual(verify_windows(root,dest,report,manifest),94)
            self.assertEqual({r["recording"] for r in manifest["windows"]},
                             {str(i) for i in range(12,106)})
            for key in ("source_sha256", "license"):
                bad = copy.deepcopy(manifest)
                del bad[key]
                with self.assertRaisesRegex(ValueError,"source hashes or license"):
                    verify_windows(root,dest,report,bad)
            bad = copy.deepcopy(manifest)
            bad["source_sha256"]["metadata.json"] = "bad"
            with self.assertRaisesRegex(ValueError,"source hashes"):
                verify_windows(root,dest,report,bad)
            bad = copy.deepcopy(manifest)
            bad["windows"][0]["recording"] = "0"
            with self.assertRaisesRegex(ValueError,"manifest window"):
                verify_windows(root,dest,report,bad)
            path = dest/manifest["windows"][0]["file"]
            data = path.read_bytes()
            (dest/"extra.xml").write_bytes(data)
            with self.assertRaisesRegex(ValueError,"inventory"):
                verify_windows(root,dest,report,manifest)
            (dest/"extra.xml").unlink()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"bytes"):
                verify_windows(root,dest,report,manifest)
            path.write_bytes(data)
            source = root/"Fingering/12.tsv"
            source.write_text(source.read_text().replace("R\t1","R\t2"))
            with self.assertRaisesRegex(ValueError,"source changed"):
                verify_windows(root,dest,report,manifest)
            with self.assertRaisesRegex(ValueError,"source hashes"):
                verify_windows(root,dest,audit(root),manifest)


class PartialTests(unittest.TestCase):
    def test_deletion_only(self):
        from pianovam_provenance import verify_partial_xml
        note = b"<note><pitch>60</pitch><notations><technical><fingering>1</fingering></technical></notations></note>"
        original = b"<score>"+note+note+b"</score>"
        partial = original.replace(b"<fingering>1</fingering>",b"",1)
        self.assertEqual(verify_partial_xml(original,partial),(2,1))
        for changed in (partial.replace(b">60<",b">61<",1),
                        partial.replace(b">1<",b">2<"),
                        partial.replace(note,b""),
                        partial.replace(b"<fingering>1</fingering>",b"")):
            with self.assertRaises(ValueError):
                verify_partial_xml(original,changed)


    def test_retained_position(self):
        from pianovam_provenance import verify_partial_xml
        original = b"<score><note><notations><technical><fingering>1</fingering><other/></technical><technical/></notations></note></score>"
        moved = original.replace(b"<fingering>1</fingering><other/>", b"<other/><fingering>1</fingering>")
        with self.assertRaisesRegex(ValueError,"retained fingering changed"):
            verify_partial_xml(original,moved)

    def test_real_rust_export(self):
        import os
        import subprocess
        import xml.etree.ElementTree as ET
        from decimal import Decimal
        from pianovam import segment_xml
        from pianovam_provenance import verify_partial_xml
        binary = os.environ.get("BCNO_BIN")
        if not binary:
            self.skipTest("BCNO_BIN not configured")
        rows = [((Decimal(a),Decimal(b),Decimal(b),pitch,80),finger)
                for a,b,pitch,finger in [(0,2,60,1),(0,1,64,1),(0,2,48,-5),(1,2,67,3)]]
        tree = ET.fromstring(segment_xml(rows))
        ET.SubElement(tree.findall(".//note")[0].find("notations"),"articulations")
        original = ET.tostring(tree)
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"src.xml", Path(tmp)/"dst.xml"
            src.write_bytes(original)
            subprocess.run([binary,"export-partial-context",str(src),str(dst)],check=True,capture_output=True)
            self.assertEqual(verify_partial_xml(original,dst.read_bytes()),(4,3))
