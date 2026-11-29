"""The ideal plucked string (helpers/strings.py)."""
import unittest

import numpy as np

from helpers.strings import displacement, pluck_amplitudes, triangle


class PluckedString(unittest.TestCase):
    def test_modes_add_up_to_the_plucked_shape(self):
        """At t = 0 the modes rebuild the triangle the string was pulled into."""
        x = np.linspace(0, 1, 201)
        for p in (0.2, 0.5, 0.85):
            shape = displacement(pluck_amplitudes(p, 400), x, 0)
            self.assertLess(np.abs(shape - triangle(p, x)).max(), 0.01, p)

    def test_middle_of_a_middle_pluck_moves_in_a_triangle_wave(self):
        """The fact the Takagi chart rests on: plucked and watched at the middle, the
        string's middle goes 1, 0.5, 0, -0.5, -1 ... at a steady speed."""
        amps = pluck_amplitudes(0.5, 400)
        t = np.linspace(0, 1, 9)
        moved = np.array([displacement(amps, 0.5, ti) for ti in t])
        wave = 1 - 4 * np.abs(t - np.round(t))
        self.assertLess(np.abs(moved - wave).max(), 0.002)

    def test_pluck_at_a_node_leaves_the_mode_silent(self):
        amps = pluck_amplitudes(0.5, 6)
        self.assertTrue(all(abs(amps[k]) < 1e-12 for k in (1, 3, 5)))   # modes 2, 4, 6

    def test_shape_repeats_after_one_fundamental_cycle(self):
        amps = pluck_amplitudes(0.2, 8)
        x = np.linspace(0, 1, 50)
        for t in (0.13, 0.5, 0.77):
            self.assertTrue(np.allclose(displacement(amps, x, t),
                                        displacement(amps, x, t + 1)))


if __name__ == "__main__":
    unittest.main()
