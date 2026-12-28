"""Verify the widened network's layout independently of a checkpoint."""
import unittest

import numpy as np

from transfer import combine_output, combine_recurrent


class TransferTest(unittest.TestCase):
    def test_each_gate_keeps_its_own_state(self):
        rng = np.random.default_rng(42)
        units = 3
        for directions, shared in ((1, False), (2, False), (2, True)):
            with self.subTest(directions=directions, shared=shared):
                inputs = directions * units
                weights = rng.normal(size=(2, 4 * units, inputs)).astype("<f2")
                biases = rng.normal(size=(2, 4 * units)).astype("<f2")
                x, y = rng.normal(size=(2, inputs))
                if shared:
                    y = x
                    combined = x
                elif directions == 1:
                    combined = np.concatenate([x, y])
                else:
                    combined = np.concatenate([x[:units], y[:units], x[units:], y[units:]])
                matrix = combine_recurrent(*weights, shared)
                bias = combine_recurrent(*biases, False)
                gates = (matrix @ combined + bias).reshape(4, 2, units)
                for i, state in enumerate((x, y)):
                    expected = weights[i] @ state + biases[i]
                    np.testing.assert_allclose(gates[:, i].ravel(), expected)

    def test_one_blank_and_both_directions_per_label(self):
        rng = np.random.default_rng(31)
        weights = rng.normal(size=(2, 4, 6)).astype("<f2")
        biases = rng.normal(size=(2, 4)).astype("<f2")
        x, y = rng.normal(size=(2, 6))
        greek = np.array([False, True, False, True])
        combined = np.concatenate([x[:3], y[:3], x[3:], y[3:]])
        logits = combine_output(*weights, greek) @ combined + combine_output(*biases, greek)
        expected = np.where(greek, weights[1] @ y + biases[1], weights[0] @ x + biases[0])
        np.testing.assert_allclose(logits, expected)


if __name__ == "__main__":
    unittest.main()
