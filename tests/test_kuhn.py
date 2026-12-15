import unittest

from cfr import KuhnPoker, GameTree, CFRSolver, exploitability, expected_value


class TestKuhn(unittest.TestCase):
    def setUp(self):
        self.game = KuhnPoker()
        self.tree = GameTree(self.game)

    def test_tree_shape(self):
        root = self.tree.nodes[self.tree.root]
        self.assertEqual(root.kind, 1)  # chance root
        self.assertEqual(len(root.children), 6)
        self.assertAlmostEqual(sum(root.probs), 1.0)
        self.assertEqual(len(self.tree.infoset_keys), 12)

    def test_payoffs(self):
        g = self.game
        self.assertEqual(g.payoff((2, 0, "bb")), 2)    # K beats J, two bets
        self.assertEqual(g.payoff((0, 2, "bb")), -2)
        self.assertEqual(g.payoff((1, 0, "pp")), 1)    # Q beats J, one ante
        self.assertEqual(g.payoff((0, 1, "pbp")), -1)  # player 0 folds
        self.assertEqual(g.payoff((0, 2, "bp")), 1)    # player 1 folds

    def test_cfr_converges(self):
        solver = CFRSolver(self.tree, variant="cfr")
        solver.train(5000)
        avg = solver.average_strategy()
        expl = exploitability(self.tree, avg)
        value = expected_value(self.tree, avg)
        self.assertLess(expl, 0.02)
        self.assertAlmostEqual(value, -1.0 / 18.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
