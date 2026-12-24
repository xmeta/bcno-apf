import unittest
import os
from decimal import Decimal
from pianovam_human import windows

class HumanWindows(unittest.TestCase):
    def test_human_override_and_unknown_boundary(self):
        keys=[(Decimal(i),Decimal(i+1),Decimal(i+1),60+i,80) for i in range(4)]
        notes=[(k,None) for k in keys]
        auto=list(zip(keys,[1,None,-2,3]))
        human=[(keys[0],-5),(keys[2],4)]
        result=list(windows(notes,auto,human))
        self.assertEqual(result,[([(keys[0],-5)],[-5]), ([(keys[2],4),(keys[3],3)],[4,None])])

    def test_evaluator(self):
        import subprocess
        import xml.etree.ElementTree as ET
        from unittest.mock import patch
        from pathlib import Path
        from pianovam_human import evaluate_window
        keys=[(Decimal(i),Decimal(i+1),Decimal(i+1),60+i,80) for i in range(3)]
        segment=list(zip(keys,[-1,2,3]))
        def fake(cmd, **kwargs):
            root=ET.parse(cmd[1])
            for note, finger in zip(root.findall(".//note"),["1","2","4"]):
                ET.SubElement(ET.SubElement(ET.SubElement(note,"notations"),"technical"),"fingering").text=finger
            root.write(cmd[2])
        with patch("pianovam_human.subprocess.run",side_effect=fake):
            self.assertEqual(evaluate_window(segment,[-1,2,None],Path("fake"),None,1)["correct"],2)
        for error,status in [(subprocess.TimeoutExpired("fake",1),"timeout"),(subprocess.CalledProcessError(1,"fake"),"nonzero_exit")]:
            with patch("pianovam_human.subprocess.run",side_effect=error):
                self.assertEqual(evaluate_window(segment,[-1,2,None],Path("fake"),None,1)["status"],status)
        for mode in ("missing","duplicate","wrong_pitch"):
            def bad(cmd, **kwargs):
                fake(cmd, **kwargs)
                root=ET.parse(cmd[2])
                notes=root.findall(".//note")
                if mode=="missing":
                    notes[0].attrib.pop("id")
                elif mode=="duplicate":
                    notes[1].set("id","n0")
                else:
                    notes[0].find("pitch/step").text="D"
                root.write(cmd[2])
            with patch("pianovam_human.subprocess.run",side_effect=bad):
                self.assertEqual(evaluate_window(segment,[-1,2,None],Path("fake"),None,1)["status"],"invalid_output")

    def test_evaluator_generated_score_integrity(self):
        import xml.etree.ElementTree as ET
        from pathlib import Path
        from unittest.mock import patch
        from pianovam_human import evaluate_window

        segment = [((Decimal("0"), Decimal(".1"), Decimal(".1"), 60, 80), 1),
                   ((Decimal("1"), Decimal("1.1"), Decimal("1.1"), 62, 80), 1)]
        for mode in ("valid", "cursor", "divisions", "rewrite_input", "relaxation", "unknown_relaxation"):
            with self.subTest(mode=mode):
                def fake(cmd, **kwargs):
                    tree = ET.parse(cmd[1])
                    if mode == "cursor":
                        tree.find(".//forward/duration").text = "100"
                    elif mode == "divisions":
                        tree.find(".//divisions").text = "480"
                    elif mode == "rewrite_input":
                        tree.find(".//note/staff").text = "2"
                        tree.write(cmd[1])
                    for note in tree.findall(".//note"):
                        technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                        ET.SubElement(technical, "fingering").text = "1"
                    ET.indent(tree)
                    tree.write(cmd[2], encoding="utf-8")
                    if mode in ("relaxation", "unknown_relaxation"):
                        version = "v1" if mode == "relaxation" else "v2"
                        prefix = f"<!--bcno-apf-relaxation-{version} fake-->\n"
                        Path(cmd[2]).write_bytes(prefix.encode() + Path(cmd[2]).read_bytes())
                with patch("pianovam_human.subprocess.run", side_effect=fake):
                    result = evaluate_window(segment, [1, 1], Path("fake"), None, 1)
                self.assertEqual((result["status"], result["correct"]),
                                 ("ok", 2) if mode == "valid" else ("invalid_output", 0))

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_native_human_generated_score_integrity(self):
        from pianovam_human import evaluate_window

        segment = [((Decimal("0"), Decimal(".1"), Decimal(".1"), 60, 80), 1),
                   ((Decimal("1"), Decimal("1.1"), Decimal("1.1"), 48, 80), -1)]
        result = evaluate_window(segment, [1, -1], os.environ["BCNO_BIN"], None, 30)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["correct"], 2)

    def test_denominators(self):
        from pianovam_human import summarize
        rows=[dict(labels=3,models={"a":dict(status="ok",correct=2,seconds=1)}),
              dict(labels=2,models={"a":dict(status="timeout",correct=0,seconds=1)})]
        result=summarize(rows,["a"],6)["a"]
        self.assertEqual(result["predicted_labels"],3)
        self.assertEqual(result["retained_labels"],5)
        self.assertEqual(result["conditional_accuracy"],2/3)
        self.assertEqual(result["all_label_accuracy"],2/6)
