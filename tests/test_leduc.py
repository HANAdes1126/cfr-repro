import unittest

from cfr import LeducHoldem, GameTree, CFRSolver, exploitability


class TestLeduc(unittest.TestCase):
    def setUp(self):
        self.game = LeducHoldem()
        self.tree = GameTree(self.game)

    def test_tree_shape(self):
        root = self.tree.nodes[self.tree.root]
        self.assertEqual(root.kind, 1)
        self.assertEqual(len(root.children), 30)
        self.assertAlmostEqual(sum(root.probs), 1.0)
        self.assertEqual(len(self.tree.infoset_keys), 288)

    def test_actions(self):
        g = self.game
        self.assertEqual(g.actions((0, 1, None, "")), ("c", "r"))
        self.assertEqual(g.actions((0, 1, None, "r")), ("f", "c", "r"))
        self.assertEqual(g.actions((0, 1, None, "rr")), ("f", "c"))

    def test_round1_close_deals_public_card(self):
        g = self.game
        state = (0, 1, None, "cc")
        self.assertFalse(g.is_terminal(state))
        self.assertTrue(g.is_chance(state))
        outcomes = g.chance_outcomes(state)
        self.assertEqual(len(outcomes), 4)
        for next_state, prob in outcomes:
            self.assertAlmostEqual(prob, 0.25)
            self.assertIsNotNone(next_state[2])

    def test_payoffs(self):
        g = self.game
        # player 0 bets 2, player 1 folds: player 0 wins player 1's ante
        self.assertEqual(g.payoff((0, 2, None, "rf")), 1)
        # player 0 checks, player 1 bets, player 0 folds
        self.assertEqual(g.payoff((0, 2, None, "crf")), -1)
        # pair with the public card beats a higher private card
        self.assertEqual(g.payoff((2, 0, 0, "cccc")), -1)
        # K high beats J high, one bet each
        self.assertEqual(g.payoff((2, 0, 1, "cccc")), 1)
        # equal ranks split the pot
        self.assertEqual(g.payoff((0, 3, 1, "cccc")), 0)
        # round 2: bet 4, raise to 8, call -> each player has spent 9
        self.assertEqual(g.payoff((2, 0, 1, "ccrrc")), 9)

    def test_cfr_runs(self):
        solver = CFRSolver(self.tree, variant="cfr")
        solver.train(10)
        expl10 = exploitability(self.tree, solver.average_strategy())
        solver.train(90)
        expl100 = exploitability(self.tree, solver.average_strategy())
        self.assertLess(expl100, expl10)
        self.assertLess(expl100, 0.5)


if __name__ == "__main__":
    unittest.main()
