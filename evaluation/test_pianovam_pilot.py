import hashlib
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pianovam_pilot import pilot


class PilotTests(unittest.TestCase):
    def test_pilot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root/"binary"
            binary.write_bytes(b"binary")
            rows = []
            for i in range(5):
                name = f"window-{i}.xml"
                (root/name).write_bytes(b"xml")
                rows.append(dict(file=name, notes=1, sha256=hashlib.sha256(b"xml").hexdigest()))
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps(dict(windows=rows)))
            calls = []
            def run(args, **kwargs):
                model = Path(args[2])
                self.assertFalse(model.exists())
                self.assertEqual(Path(args[3]).read_bytes(),b"xml")
                calls.append(model)
                i = len(calls)
                if i == 4:
                    raise subprocess.TimeoutExpired(args,1)
                if i == 1:
                    model.write_bytes(b"model")
                    d = dict(scores=1,model_version="BEM-2-context-v1",initial_objective=2,final_objective=1,quantized_objective=1)
                    return subprocess.CompletedProcess(args,0,stderr=("CONTEXT "+json.dumps(d)).encode())
                return subprocess.CompletedProcess(args,0 if i==5 else 1,stderr=b"no feasible training path" if i==2 else b"other")
            with patch("pianovam_pilot.subprocess.run",side_effect=run):
                result = pilot(root,binary,5)
            self.assertEqual([r["status"] for r in result["results"]],["success","infeasible","failed","timeout","exit_zero"])
            self.assertEqual([r["file"] for r in result["results"]],sorted([r["file"] for r in rows],key=lambda n:hashlib.sha256(n.encode()).hexdigest()))
            self.assertFalse(calls[0].parent.exists())
            for count,timeout in [(0,1),(1,0),(1,float("nan"))]:
                with self.assertRaises(ValueError):
                    pilot(root,binary,count,timeout)
            for bad in [[],rows+rows,[dict(rows[0],file="../bad.xml")],[dict(rows[0],sha256="bad")]]:
                manifest.write_text(json.dumps(dict(windows=bad)))
                with self.assertRaises(ValueError):
                    pilot(root,binary)
