import itertools
import unittest
from elise_matching import optimal_match


def oracle(a, b, tolerance):
    best = (0, 0)
    count = 1
    for k in range(1, min(len(a),len(b))+1):
        for x in itertools.combinations(range(len(a)), k):
            for y in itertools.combinations(range(len(b)), k):
                offsets = [abs(a[i]-b[j]) for i,j in zip(x,y)]
                if all(d < tolerance for d in offsets):
                    score = (k,-sum(offsets))
                    if score > best:
                        best, count = score, 1
                    elif score == best:
                        count += 1
    return best, count


class MatchingTests(unittest.TestCase):
    def test_exhaustive(self):
        seqs = [s for n in range(5)
                for s in itertools.combinations_with_replacement(range(4), n)]
        for a in seqs:
            for b in seqs:
                for tolerance in (1,2,4):
                    pairs, count = optimal_match(a,b,tolerance,audit=True)
                    self.assertEqual(pairs, optimal_match(a,b,tolerance))
                    self.assertEqual(pairs, sorted(set(pairs)))
                    self.assertTrue(all(i<k and j<l for (i,j),(k,l) in zip(pairs,pairs[1:])))
                    offsets = [abs(a[i]-b[j]) for i,j in pairs]
                    self.assertTrue(all(d<tolerance for d in offsets))
                    self.assertEqual(((len(pairs),-sum(offsets)),count),oracle(a,b,tolerance))

    def test_nearest(self):
        self.assertEqual(optimal_match([100000,130000],[125000]),[(1,0)])

    def test_invalid(self):
        for a,b,t,c in [([2,1],[],1,10),([True],[],1,10),
                        ([],[],0,10),([1],[1],1,3)]:
            with self.assertRaises(ValueError):
                optimal_match(a,b,t,c)
