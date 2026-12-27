"""Small deterministic tests for replay, arithmetic-route accounting and provenance."""
import unittest
from campaign import read,replay,digest,code,arena
from certify import product_hits,values
class Unit(unittest.TestCase):
    def setUp(self):
        self.puzzle=([3,4],[3,11,33],40,48)
        self.good=[['/',0,0,2],['*',0,1,1],['-',1,2,1],['*',1,0,0]]
    def test_initial_and_in_place_coverage(self):
        _,seq=replay(self.puzzle,self.good)
        self.assertEqual(seq,[1,12,11,33])
    def test_malformed_programs_rejected(self):
        for x in [['/',0,1,0],['-',0,1,0],['+',2,1,1],['*',1,0,48],['+',-1,1,1],['?',0,0,2]]:
            with self.subTest(op=x):
                with self.assertRaises((AssertionError,ValueError)):
                    replay(self.puzzle,[x]+self.good)
        with self.assertRaises(AssertionError):
            replay(self.puzzle,self.good[:-1])
        with self.assertRaises(AssertionError):
            replay(self.puzzle,self.good+[['*',0,0,0]])
    def test_route_survival(self):
        rules=['R 0 0 0 -1 0 0 1'.split(),'M 3 4 0 -1 0 -1 1'.split(),'H 3 4 0 -1 -1 0 3'.split()]
        ops,_=replay(self.puzzle,self.good)
        self.assertEqual(product_hits(ops,rules,self.puzzle[1]),2)
        ops.remove(('-',12,1,11))
        self.assertEqual(product_hits(ops,rules,self.puzzle[1]),0)
    def test_commutative_normalization(self):
        a,b=replay(self.puzzle,self.good)
        flipped=[['/',0,0,2],['*',1,0,1],['-',1,2,1],['*',0,1,0]]
        c,d=replay(self.puzzle,flipped)
        self.assertEqual(b,d);self.assertEqual(values(a,c),1)
        self.assertNotEqual(digest(self.good),digest(flipped))
        self.assertEqual(code([['+',1,1,2]]),'[["+",1,1,2]]')
    def test_optimizer_rejects_external_submissions(self):
        with self.assertRaises(PermissionError):
            read(arena/'research/sota_repos/zikuanqi-santa/submission.csv')
if __name__=='__main__':unittest.main()

