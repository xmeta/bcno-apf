import hashlib
import tempfile
import unittest
from pathlib import Path
from motion_provenance import select_windows

class SelectionTests(unittest.TestCase):
    def test_selection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "a.xml"
            p.write_bytes(b"example")
            row = dict(file=p.name, sha256=hashlib.sha256(b"example").hexdigest())
            self.assertEqual(select_windows(root, [row], [p]), [row])
            for rows, paths in [([row,row],[p]),([row],[p,p]),([row],[]),([row],[root/"b.xml"])]:
                with self.assertRaises(ValueError):
                    select_windows(root, rows, paths)
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                select_windows(root, [row], [p])
