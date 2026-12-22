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
