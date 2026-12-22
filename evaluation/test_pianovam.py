import unittest
from decimal import Decimal
from pianovam import align


class AlignmentTests(unittest.TestCase):
    def test_masks_and_order(self):
        a,b = (Decimal("0"),1), (Decimal("1"),2)
        self.assertEqual(align([(a,None),(b,None)], [(b,-2),(a,None)]), [(a,None),(b,-2)])
        self.assertEqual(align([(a,None),(b,None)], [(b,3)], subset=True), [(a,None),(b,3)])

    def test_reject_invalid(self):
        for notes, labels in [([(1,None)], [(2,1)]), ([(1,None)], []),
                              ([(1,None),(1,None)], [(1,1)]),
                              ([(1,None)], [(1,1),(1,2)])]:
            with self.assertRaises(ValueError):
                align(notes, labels)

class ParserTests(unittest.TestCase):
    def test_parser(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from pianovam import read
        header = "onset\tkey_offset\tframe_offset\tnote\tvelocity\thand\tfinger\n"
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"a.tsv"
            p.write_text(header+"0\t1\t2\t60\t80\tL\t3\n1\t2\t2\t62\t90\tNoinfo\tNoinfo\n", encoding="utf-8")
            self.assertEqual([v for _,v in read(p, True)], [-3,None])
            for row in ("NaN\t1\t2\t60\t80\tL\t3", "0\t1\t2\t60\t80\tL\t0", "0\t1\t2\t60\t80\tNoinfo\t3", "0\t1\t2\t60"):
                p.write_text(header+row+"\n",encoding="utf-8")
                with self.assertRaises(ValueError):
                    read(p, True)
            p.write_text("wrong\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                read(p, True)


def make_corpus(root):
    import json
    for folder in ("TSV","Fingering","Fingering_GT"):
        (root/folder).mkdir()
    records = {}
    header = "onset\tkey_offset\tframe_offset\tnote\tvelocity"
    note = "0\t1\t1\t60\t80"
    for i in range(107):
        k = str(i)
        records[k] = dict(record_time=k, split="train", composer="C", piece="held" if i in (0,11) else k, performance_method="Solo")
        (root/"TSV"/(k+".tsv")).write_text(header+"\n"+note+"\n")
        if i < 106:
            (root/"Fingering"/(k+".tsv")).write_text(header+"\thand\tfinger\n"+note+"\tR\t1\n")
        if i < 11:
            (root/"Fingering_GT"/(k+".tsv")).write_text(header+"\thand\tfinger\n"+note+"\tR\t1\n")
    (root/"metadata.json").write_text(json.dumps(records))
    return records


class AuditTests(unittest.TestCase):
    def test_inventory_and_held_composition(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from pianovam import audit
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = make_corpus(root)
            result = audit(root)
            self.assertEqual(result["counts"]["train_recordings"],94)
            self.assertEqual(len(result["splits"]),107)
            self.assertEqual(result["splits"]["11"]["role"],"excluded")
            self.assertEqual(result["splits"]["106"]["role"],"missing_auto")
            self.assertTrue(result["splits"]["0"]["human"])
            self.assertEqual(result["splits"]["12"]["role"],"train")
            self.assertEqual(result["counts"]["human_auto_correct"],11)
            self.assertEqual(result["counts"]["excluded_recordings"],12)
            self.assertEqual(result["inventory_verification"],"count-only")
            self.assertFalse(result["provenance_verified"])
            self.assertIn("TSV/106.tsv",result["sha256"])
            self.assertEqual(result["splits"]["106"]["notes"],1)
            self.assertEqual(result["splits"]["11"]["reasons"],["held_composition"])
            self.assertEqual(result["counts"]["missing_auto_notes"],1)
            for r in records.values():
                r["split"] = "valid"
            (root/"metadata.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError,"empty labelled training"):
                audit(root)
            (root/"Fingering"/"0.tsv").unlink()
            with self.assertRaises(ValueError):
                audit(root)

class ProvenanceTests(unittest.TestCase):
    def test_manifest(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from pianovam import verify_manifest, REVISION
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"abc"
            (root/"metadata.json").write_bytes(data)
            report = {"sha256":{"metadata.json":hashlib.sha256(data).hexdigest()}}
            item = dict(rfilename="metadata.json",size=3,blobId=hashlib.sha1(b"blob 3\0"+data).hexdigest())
            manifest = dict(sha=REVISION,siblings=[item])
            verify_manifest(root,report,manifest)
            item["blobId"] = "bad"
            with self.assertRaises(ValueError):
                verify_manifest(root,report,manifest)
            manifest["siblings"] = []
            with self.assertRaises(ValueError):
                verify_manifest(root,report,manifest)

class PerformerTests(unittest.TestCase):
    def test_overlap(self):
        from pianovam import performer_overlap
        records = {"a":dict(split="train",P1_name=" A "),
                   "b":dict(split="train",P1_name="B"),
                   "c":dict(split="train"),
                   "d":dict(split="test",P1_name="a")}
        splits = {k:dict(role="train" if k!="d" else "excluded",human=False,labelled=3) for k in records}
        result = performer_overlap(records,splits)
        self.assertEqual(result["overlap_recordings"],1)
        self.assertEqual(result["disjoint_recordings"],1)
        self.assertEqual(result["unknown_recordings"],1)
        self.assertEqual(result["shared_identities"],1)
        self.assertEqual(result["overlap_labelled"],3)

class SegmentTests(unittest.TestCase):
    def test_no_bridge_or_partial_chord(self):
        from pianovam import labelled_segments
        def row(a,b,n,label):
            return ((Decimal(a),Decimal(b),Decimal(b),n,80),label)
        a = row(0,1,60,1)
        b = row(1,4,62,2)
        c = row(2,3,64,None)
        d = row(2,3,65,3)
        e = row(3,5,67,4)
        f = row(5,6,69,5)
        self.assertEqual(list(labelled_segments([f,d,a,c,b,e])),[[a],[f]])
        self.assertEqual(list(labelled_segments([c,d])),[])

    def test_window_metrics(self):
        from pianovam import window_metrics, labelled_segments
        a = ((Decimal(0),Decimal(10),Decimal(10),60,80),1)
        b = ((Decimal(1),Decimal(2),Decimal(2),62,80),2)
        c = ((Decimal(3),Decimal(4),Decimal(4),64,80),None)
        d = ((Decimal(10),Decimal(11),Decimal(11),65,80),3)
        self.assertEqual(list(labelled_segments([a,b,c,d])),[[d]])
        self.assertEqual(window_metrics([a,b,c,d]),dict(notes=4,labelled=3,retained=1,windows=1,longest=1))
        self.assertEqual(list(labelled_segments([])),[])
        self.assertEqual(list(labelled_segments([a,b])),[[a,b]])

    def test_segment_xml(self):
        import xml.etree.ElementTree as ET
        from pianovam import segment_xml
        rows = [((Decimal("1.25"),Decimal("1.5"),Decimal("2"),61,80),-3),
                ((Decimal("1.25"),Decimal("1.75"),Decimal("2"),72,80),1)]
        notes = ET.fromstring(segment_xml(rows)).findall(".//note")
        self.assertEqual([n.findtext("staff") for n in notes],["2","1"])
        self.assertEqual([n.findtext("duration") for n in notes],["250000","500000"])
        self.assertEqual([n.findtext("notations/technical/fingering") for n in notes],["3","1"])
        self.assertEqual(notes[0].findtext("pitch/alter"),"1")
        with self.assertRaises(ValueError):
            segment_xml([(rows[0][0],None)])

class ExportTests(unittest.TestCase):
    def test_publication_and_failure(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from pianovam import export_training
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"output"
            report = {"training_windows":{"retained":1}}
            with patch("pianovam.audit",return_value=report), patch("pianovam.verify_upstream"), patch("pianovam._export_windows",side_effect=ValueError("conversion")):
                with self.assertRaises(ValueError):
                    export_training(root,dest)
                self.assertFalse(dest.exists())
            def fake(root,stage,report):
                (stage/"window.xml").write_bytes(b"test")
                (stage/"manifest.json").write_text("{}")
                return report
            with patch("pianovam.audit",return_value=report), patch("pianovam.verify_upstream"), patch("pianovam._export_windows",side_effect=fake):
                self.assertEqual(export_training(root,dest),report)
                self.assertEqual((dest/"window.xml").read_bytes(),b"test")
                with self.assertRaises(ValueError):
                    export_training(root,dest)

    def test_real_export(self):
        import hashlib, json, os
        import xml.etree.ElementTree as ET
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from pianovam import export_training
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_corpus(root)
            dest = root/"output"
            with patch("pianovam.verify_upstream",side_effect=ValueError("upstream")):
                with self.assertRaisesRegex(ValueError,"upstream"):
                    export_training(root,dest)
            self.assertFalse(dest.exists())
            rename = os.rename
            calls = []
            def fail_second(src,dst):
                calls.append(dst)
                if len(calls)==2:
                    raise OSError("publication failure")
                return rename(src,dst)
            with patch("pianovam.verify_upstream"), patch("os.rename",side_effect=fail_second):
                with self.assertRaisesRegex(OSError,"publication failure"):
                    export_training(root,dest)
            self.assertFalse(dest.exists())
            with patch("pianovam.verify_upstream"):
                result = export_training(root,dest)
            self.assertEqual(result["counts"]["retained"],94)
            self.assertEqual(len(result["windows"]),94)
            self.assertEqual({x["recording"] for x in result["windows"]},{str(i) for i in range(12,106)})
            self.assertEqual(json.loads((dest/"manifest.json").read_text()),result)
            for entry in result["windows"]:
                data = (dest/entry["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(),entry["sha256"])
                self.assertEqual(ET.fromstring(data).findtext(".//fingering"),"1")
            def mutate(root,report):
                p = root/"Fingering/12.tsv"
                p.write_text(p.read_text().replace("R\t1","R\t2"))
            with patch("pianovam.verify_upstream",side_effect=mutate):
                with self.assertRaisesRegex(ValueError,"source changed"):
                    export_training(root,root/"changed")
            self.assertFalse((root/"changed").exists())
