import unittest

from cfr import KuhnPoker, GameTree, CFRSolver, exploitability
from cfr.cfr import regret_matching


class TestCFR(unittest.TestCase):
    def test_regret_matching(self):
        self.assertEqual(regret_matching([0.0, 0.0]), [0.5, 0.5])
        self.assertEqual(regret_matching([2.0, 0.0, -1.0]), [1.0, 0.0, 0.0])
        s = regret_matching([1.0, 3.0])
        self.assertAlmostEqual(s[0], 0.25)
        self.assertAlmostEqual(s[1], 0.75)

    def test_average_strategy_is_distribution(self):
        tree = GameTree(KuhnPoker())
        solver = CFRSolver(tree)
        before = solver.average_strategy()
        for I, s in enumerate(before):
            self.assertAlmostEqual(sum(s), 1.0)
        solver.train(200)
        after = solver.average_strategy()
        for s in after:
            self.assertAlmostEqual(sum(s), 1.0)
            self.assertTrue(all(x >= 0.0 for x in s))

    def test_cfr_plus_regrets_non_negative(self):
        tree = GameTree(KuhnPoker())
        solver = CFRSolver(tree, variant="cfr+")
        solver.train(300)
        for r in solver.regret:
            self.assertTrue(all(x >= 0.0 for x in r))

    def test_cfr_plus_converges_faster_on_kuhn(self):
        a = CFRSolver(GameTree(KuhnPoker()), variant="cfr")
        b = CFRSolver(GameTree(KuhnPoker()), variant="cfr+")
        a.train(1000)
        b.train(1000)
        ea = exploitability(a.tree, a.average_strategy())
        eb = exploitability(b.tree, b.average_strategy())
        self.assertLess(eb, ea)
        self.assertLess(eb, 0.005)
        self.assertGreaterEqual(ea, 0.0)


if __name__ == "__main__":
    unittest.main()
