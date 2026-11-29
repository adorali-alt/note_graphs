"""The hearing model (helpers/hearing.py) and loudness (helpers/loudness.py): the numbers
the charts quote, checked once here instead of by hand."""
import unittest

from helpers import loudness
from helpers.hearing import (LOW_MODELS, MEASURED_FROM_HZ, chord_roughness, roughest_hz,
                             roughness, total_roughness, zone_of)
from helpers.interval_data import HARMONICS
from helpers.strings import LOW_E_HZ

E5 = [LOW_E_HZ * r for r in (1, 1.5, 2)]
E_MAJOR = [LOW_E_HZ * r for r in (1, 1.5, 2, 2.5)]


class LowFrequencyModels(unittest.TestCase):
    def test_all_models_agree_where_measured(self):
        for f in (MEASURED_FROM_HZ, 220, 1000):
            values = {round(roughest_hz(f, m), 9) for m in LOW_MODELS}
            self.assertEqual(len(values), 1, f)
            self.assertAlmostEqual(roughness(f, f + 30, "erb"), roughness(f, f + 30))

    def test_models_join_smoothly_at_the_measured_edge(self):
        for m in LOW_MODELS:
            below = roughest_hz(MEASURED_FROM_HZ - 1e-6, m)
            self.assertAlmostEqual(below, roughest_hz(MEASURED_FROM_HZ), places=4)

    def test_bracket_at_the_low_e_string(self):
        self.assertEqual([round(roughest_hz(82.4, m), 1) for m in LOW_MODELS],
                         [19.0, 17.4, 19.7])

    def test_chord_roughness_and_its_range(self):
        cases = {"E5": (E5, 3.92, 3.81, 3.97), "E major": (E_MAJOR, 7.44, 7.31, 7.50)}
        for name, (freqs, default, lo, hi) in cases.items():
            totals = [chord_roughness(freqs, HARMONICS, low=m)[0] for m in LOW_MODELS]
            self.assertAlmostEqual(totals[0], default, places=2, msg=name)
            self.assertAlmostEqual(min(totals), lo, places=2, msg=name)
            self.assertAlmostEqual(max(totals), hi, places=2, msg=name)

    def test_more_notes_make_more_pairs(self):
        self.assertEqual(chord_roughness(E5, HARMONICS)[1], 3)
        self.assertEqual(chord_roughness(E_MAJOR, HARMONICS)[1], 6)


class Loudness(unittest.TestCase):
    def test_table_is_complete_and_ordered(self):
        for table in (loudness.ALPHA_F, loudness.L_U, loudness.T_F):
            self.assertEqual(len(table), len(loudness.FREQS))
        self.assertEqual(len(loudness.FREQS), 29)
        self.assertEqual(loudness.FREQS, sorted(loudness.FREQS))

    def test_one_kilohertz_is_its_own_reference(self):
        for phon in (20, 40, 60, 80):
            self.assertAlmostEqual(loudness.spl_at_phon(phon, 1000), phon, delta=0.1)

    def test_inverse_round_trips(self):
        for hz in (31.5, 82.4, 207.7, 1000, 4000):
            for phon in (30, 60, 85):
                spl = loudness.spl_at_phon(phon, hz)
                self.assertAlmostEqual(loudness.phon_at_spl(spl, hz), phon, places=3)

    def test_low_tones_need_more_level(self):
        """ISO 226's 60-phon contour: about 82 dB at the low E string's 82 Hz."""
        self.assertAlmostEqual(loudness.spl_at_phon(60, 82.4), 81.6, delta=0.1)

    def test_loudness_shrinks_low_register_roughness(self):
        plain = chord_roughness(E5, HARMONICS)[0]
        weighted = chord_roughness(E5, HARMONICS, level=70)[0]
        self.assertAlmostEqual(weighted, 3.00, places=2)
        self.assertLess(weighted, plain)
        high = [f * 4 for f in E5]
        self.assertGreater(chord_roughness(high, HARMONICS, level=70)[0],
                           chord_roughness(high, HARMONICS)[0])


class LoudnessInTheIntervalCharts(unittest.TestCase):
    """What the loudness-weighted harmonic and beating charts show."""
    def test_pair_strength_is_its_quieter_harmonic(self):
        from helpers.hearing import HarmonicPair
        from helpers.loudness import relative_loudness
        p = HarmonicPair(2, 3, 220, 330, level=70)
        self.assertAlmostEqual(p.strength, min(relative_loudness(1 / 2, 440, 70),
                                               relative_loudness(1 / 3, 990, 70)))
        self.assertEqual(HarmonicPair(2, 3, 220, 330).strength, 1 / 3)

    def test_low_fundamentals_lose_their_share(self):
        """Minor second at A2: 28% of its roughness from the fundamentals, 7% weighted."""
        from generators.plot_harmonics import register_row
        for level, share in ((None, 0.28), (70, 0.07)):
            row = register_row(110, 16 / 15, 6, level)
            self.assertAlmostEqual(row["by_harmonic"][0] / row["total"], share, delta=0.01)

    def test_minor_second_peaks_mid_range_when_weighted(self):
        m2 = lambda f, level: total_roughness(f, f * 16 / 15, 6, level=level)
        self.assertGreater(m2(55, None), m2(440, None))
        self.assertLess(m2(55, 70), m2(440, 70))

    def test_fifths_still_roughen_going_down(self):
        p5 = lambda f: total_roughness(f, f * 1.5, 6, level=70)
        self.assertGreater(p5(110), p5(440))
        self.assertGreater(p5(440), p5(1760))


class EqualTemperedThird(unittest.TestCase):
    def test_shared_harmonics_beat_slowly(self):
        """What the major chord chart says about G sharp on a guitar."""
        third = LOW_E_HZ * 2 ** (16 / 12)
        fifth = LOW_E_HZ * 2 ** (7 / 12)
        tenth = (5 * LOW_E_HZ, 2 * third)
        fifteenth = (5 * fifth, 3 * third)
        self.assertAlmostEqual(tenth[1] - tenth[0], 3.27, places=2)
        self.assertAlmostEqual(fifteenth[1] - fifteenth[0], 5.60, places=2)
        for a, b in (tenth, fifteenth):
            self.assertEqual(zone_of(a, b).name, "slow beats")

    def test_default_total_roughness_is_unchanged(self):
        """The new options leave the existing charts' numbers alone."""
        self.assertAlmostEqual(total_roughness(220, 330, 6),
                               total_roughness(220, 330, 6, low="sethares", level=None))


if __name__ == "__main__":
    unittest.main()
