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

    def test_check_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root/"binary"
            binary.write_bytes(b"binary")
            rows = []
            for i in range(4):
                name = f"window-{i}.xml"
                (root/name).write_bytes(b"xml")
                rows.append(dict(file=name, notes=1, sha256=hashlib.sha256(b"xml").hexdigest()))
            (root/"manifest.json").write_text(json.dumps(dict(windows=rows)))
            outcomes = [(0,b"CONTEXT_CHECK feasible",b""),(1,b"",b"free hand 1: no feasible training path"),(1,b"",b"reference 1 hand 2: no feasible training path"),(1,b"",b"free hand 2: training transition limit reached")]
            def run(args, **kwargs):
                self.assertEqual(args[1],"check-context")
                code, stdout, stderr = outcomes.pop(0)
                return subprocess.CompletedProcess(args,code,stdout,stderr)
            with patch("pianovam_pilot.subprocess.run",side_effect=run):
                result = pilot(root,binary,4,check_only=True)
            self.assertEqual(result["mode"],"check")
            self.assertEqual([r["status"] for r in result["results"]],["feasible","free_infeasible","reference_infeasible","resource_limit"])

    def test_summary(self):
        from pianovam_pilot import summarize
        rows = [dict(recording="a",status="feasible",notes=2),
                dict(recording="a",status="timeout",notes=3),
                dict(recording="b",status="feasible",notes=4)]
        s = summarize(rows)
        self.assertEqual(s["by_status"],{"feasible":{"windows":2,"notes":6},"timeout":{"windows":1,"notes":3}})
        self.assertEqual(s["by_recording"]["a"]["timeout"],{"windows":1,"notes":3})
        self.assertEqual(s["by_recording"]["b"]["feasible"],{"windows":1,"notes":4})

    def test_failure_event(self):
        from pianovam_pilot import failure_event
        prefix = "free hand 1: no feasible training path"
        self.assertEqual(failure_event(prefix+"; start=3 end=5 onset=12 prior_states=10 candidates=0\n"),
                         dict(start=3,end=5,onset=12,prior_states=10,candidates=0))
        for bad in (prefix, prefix+"; start=3 end=3 onset=12 prior_states=10 candidates=0", prefix+"; start=3 end=5 onset=12 prior_states=0 candidates=0"):
            self.assertIsNone(failure_event(bad))

    def test_rejection_counts(self):
        from pianovam_pilot import failure_event
        prefix = "free hand 1: no feasible training path; start=1 end=2 onset=1 prior_states=5 candidates=1"
        self.assertEqual(failure_event(prefix+" occupied=1 geometry=4"),
                         dict(start=1,end=2,onset=1,prior_states=5,candidates=1,occupied=1,geometry=4))
        self.assertIsNone(failure_event(prefix+" occupied=1 geometry=3"))
        self.assertIsNone(failure_event(prefix+" occupied=-1 geometry=6"))
        self.assertIsNotNone(failure_event(prefix))
