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
