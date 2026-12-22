import unittest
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
