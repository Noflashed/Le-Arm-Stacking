"""Regression checks for the CAD-based 40 mm foam cube experiment."""
import unittest
from argparse import Namespace
from stack import run


def trial(blocks=2, riser=0, offset=0):
    return run(Namespace(edge=40, grams=3, softness=8, blocks=blocks, riser=riser,
                         offset=offset, release=1, view=False))


class StackingTest(unittest.TestCase):
    def test_stock(self):
        self.assertTrue(trial())

    def test_raised(self):
        self.assertTrue(trial(3, 60))

    def test_missed_pick(self):
        self.assertFalse(trial(offset=14))


if __name__ == "__main__":
    unittest.main()
