import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from pianovam_provenance import verify_windows, REVISION
import hashlib


class ProvenanceTests(unittest.TestCase):
    def test_bytes_and_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            data = b"synthetic"
            name = "window-000000.xml"
            (d/name).write_bytes(data)
            report = dict(training_windows={"windows": 1}, splits={"r": {"role": "train"}}, sha256={})
            manifest = dict(revision=REVISION, counts=report["training_windows"],
                            windows=[dict(file=name, recording="r", notes=1, sha256=hashlib.sha256(data).hexdigest())])
            with patch("pianovam_provenance.read", return_value=[]), patch("pianovam_provenance.align"), patch("pianovam_provenance.labelled_segments", return_value=[[1]]), patch("pianovam_provenance.segment_xml", return_value=data):
                self.assertEqual(verify_windows(d,d,report,manifest),1)
                (d/"extra.xml").write_bytes(data)
                with self.assertRaisesRegex(ValueError,"inventory"):
                    verify_windows(d,d,report,manifest)
                (d/"extra.xml").unlink()
                (d/name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"bytes"):
                    verify_windows(d,d,report,manifest)
                manifest["windows"][0]["recording"]="other"
                with self.assertRaisesRegex(ValueError,"manifest window"):
                    verify_windows(d,d,report,manifest)
