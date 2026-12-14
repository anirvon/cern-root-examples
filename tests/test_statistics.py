"""Regression tests for the counting statistics examples."""

#___________________________________________________________________________
# Test setup

import io
import math
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from unittest.mock import patch

from statistics_sigma import poisson_sig as stats


class CountingTests(unittest.TestCase):
    #___________________________________________________________________________
    # Limits, likelihood ties and intervals

    def test_zero_candidates(self):
        lo, hi = stats.fc_interval(0, 0.22, 0.95)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 2.8725, places=4)
        self.assertAlmostEqual(stats.neyman_upper(0, 0.22, 0.95), -math.log(0.05) - 0.22)
        self.assertAlmostEqual(stats.cls_upper(0, 0.22, 0.95), -math.log(0.05))

    def test_tied_likelihood_ratios_at_zero_signal(self):
        # For b = 2, the counts 0, 1 and 2 all have their maximum likelihood at s = 0.
        for count in (0, 1, 2):
            self.assertTrue(stats.fc_contains(count, 0.0, 2.0, 0.5))
        lo, hi = stats.fc_interval(0, 2.0, 0.5)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0, delta=1e-8)

        # With background uncertainty the three best fits below are also at zero.
        prior = stats.BackgroundPrior(3.0, 0.1)
        for count in (0, 1, 2):
            self.assertEqual(prior.best(count)[0], 0.0)
            self.assertTrue(prior.fc_contains(count, 0.0, 0.01))

    def test_uncertain_background(self):
        prior = stats.BackgroundPrior(0.22, 0.044)
        lo, hi = stats.fc_interval(0, 0.22, 0.95, prior)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 2.8741, places=4)

    def test_narrow_acceptance_region(self):
        # Test the signal values directly. A scan can step over this small accepted region.
        for signal, accepted in ((1.630, False), (1.635, True), (1.640, False)):
            with self.subTest(signal=signal):
                self.assertEqual(stats.fc_contains(1, signal, 10, 0.95), accepted)

    def test_fc_regions_and_outer_limits(self):
        # The last three cases have a narrow second component above a rejected gap.
        cases = (
            (0, 2, 0.5, None, [(0.0, 0.0)]),
            (5, 0.5, 0.95, None, [(1.470149568, 10.759644772)]),
            (1, 10, 0.95, None, [(0.0, 1.346140134), (1.630862963, 1.638973007)]),
            (1, 10, 0.95, stats.BackgroundPrior(10, 0.1), [(0.0, 1.345603906), (1.628533310, 1.638312132)]),
            (0, 10, 0.95, stats.BackgroundPrior(10, 3), [(0.0, 1.309892502), (1.524629332, 1.533527765)]),
        )
        for count, background, cl, prior, expected in cases:
            with self.subTest(count=count, background=background, prior=prior):
                regions = stats.fc_regions(count, background, cl, prior)
                self.assertEqual(len(regions), len(expected))
                for (low, high), (left, right) in zip(regions, expected):
                    self.assertAlmostEqual(low, left, places=6)
                    self.assertAlmostEqual(high, right, places=6)
                low, high = stats.fc_interval(count, background, cl, prior)
                self.assertAlmostEqual(low, expected[0][0], places=6)
                self.assertAlmostEqual(high, expected[-1][1], places=6)
                self.assertAlmostEqual(stats.fc_upper(count, background, cl, prior), expected[-1][1], places=6)

    def test_published_feldman_cousins_intervals(self):
        # Feldman & Cousins, Phys. Rev. D 57, 3873 (1998), tables II to IX: (CL, n, b, lower, upper).
        # For n below b, only cells that the paper's adjustment of the upper limit leaves unchanged.
        published = (
            (0.6827, 0, 0.0, 0.00, 1.29),
            (0.6827, 5, 2.0, 0.97, 5.81),
            (0.6827, 12, 10.0, 0.12, 6.29),
            (0.90, 0, 0.0, 0.00, 2.44),
            (0.90, 3, 0.5, 0.60, 6.92),
            (0.90, 10, 6.0, 0.22, 10.50),
            (0.95, 0, 0.0, 0.00, 3.09),
            (0.95, 5, 0.5, 1.47, 10.76),
            (0.95, 20, 15.0, 0.00, 15.33),
            (0.99, 0, 0.0, 0.00, 4.74),
            (0.99, 6, 1.0, 0.79, 14.27),
            (0.99, 13, 6.0, 0.10, 18.92),
        )
        # In these two cells the accepted signal values have a gap below the published upper limit.
        disconnected = ((0.90, 1, 11.0, 0.00, 1.01), (0.95, 1, 10.0, 0.00, 1.64))
        for cl, count, background, lower, upper in published + disconnected:
            with self.subTest(cl=cl, count=count, background=background):
                low, high = stats.fc_interval(count, background, cl)
                self.assertAlmostEqual(low, lower, delta=0.01)
                self.assertAlmostEqual(high, upper, delta=0.01)
        for cl, count, background, lower, upper in disconnected:
            with self.subTest(cl=cl, count=count, background=background):
                self.assertEqual(len(stats.fc_regions(count, background, cl)), 2)

    def test_large_deficit_outside_background_grid(self):
        prior = stats.BackgroundPrior(100.0, 1.0)
        # The first count on the finite grid is 10 at signal one and 11 at signal two.
        for count in (0, 9, 10, 11):
            for signal, accepted in ((0, True), (1, True), (2, False)):
                with self.subTest(count=count, signal=signal):
                    self.assertEqual(stats.fc_contains(count, signal, 100, 0.95), accepted)
                    self.assertEqual(prior.fc_contains(count, signal, 0.95), accepted)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_sample_interval_content(self):
        import numpy as np

        # [0, 1] contains three samples. The equally short interval [1, 2] contains four.
        summary = stats.sample_summary(np.array([2, 1, 0, 2, 1, 9]), 0.5, np)
        self.assertEqual((summary["lo"], summary["hi"]), (1, 2))
        self.assertAlmostEqual(summary["content"], 4 / 6)
        self.assertEqual(stats.most_probable(np.array([1, 2, 2]), np), 2)

        # Rounding 0.14 * 100 must not widen the interval to 15 observations.
        summary = stats.sample_summary(np.arange(100), 0.14, np)
        self.assertEqual((summary["lo"], summary["hi"], summary["content"]), (0, 13, 0.14))

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_weighted_interval_ties(self):
        import numpy as np

        for weights, bounds in (((0.2, 0.5, 0.3), (1, 2)), ((0.2, 0.6, 0.2), (0, 1))):
            with self.subTest(weights=weights):
                low, high, content = stats.shortest_weighted(np.arange(3), np.array(weights), 0.7, np)
                self.assertEqual((low, high), bounds)
                self.assertAlmostEqual(content, 0.8)

    #___________________________________________________________________________
    # Deficits and the on/off test

    def test_signed_deficit_and_zero_background(self):
        self.assertAlmostEqual(stats.z_likelihood_ratio(0, 2.0), -2.0)
        self.assertLess(stats.z_poisson_signed(0, 2.0), 0.0)
        self.assertEqual(stats.z_poisson_signed(0, 0.0), 0.0)
        self.assertEqual(stats.z_poisson_signed(1, 0.0), math.inf)

    def test_on_off_binomial_tail(self):
        probability = 1.0 / 11.0  # alpha / (1 + alpha), with alpha = 0.1
        # Counts 3 and 12 are on opposite sides of the mean, 52/11.
        for count in (3, 12):
            with self.subTest(count=count):
                expected = math.fsum(math.comb(52, n) * probability**n * (1 - probability) ** (52 - n) for n in range(count, 53))
                log_p = stats.log_binom_sf(count, 52, probability)
                self.assertAlmostEqual(math.exp(log_p), expected, places=12)
                if count == 12:
                    self.assertAlmostEqual(stats.z_from_log_p(log_p), 2.87, places=2)

        # Compare the smallest nonzero tail on the log scale so that zero cannot pass.
        self.assertEqual(stats.log_binom_sf(0, 52, probability), 0.0)
        self.assertAlmostEqual(stats.log_binom_sf(52, 52, probability), 52 * math.log(probability), places=12)
        self.assertEqual(stats.log_binom_sf(53, 52, probability), -math.inf)


class CommandLineTests(unittest.TestCase):
    #___________________________________________________________________________
    # Command-line inputs and errors

    def run_command(self, command):
        with redirect_stdout(io.StringIO()) as output:
            stats.main(command.split())
        return output.getvalue()

    def test_script_help(self):
        result = subprocess.run([sys.executable, stats.__file__, "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("poisson_sig.py", result.stdout)
        for command in ("limit", "onoff", "discovery", "bins", "xsec", "xsec-clean", "twoprop"):
            self.assertIn(command, result.stdout.split())

    def test_disconnected_fc_output(self):
        text = self.run_command("1 10 --method fc")
        rows = [line.split("|") for line in text.splitlines() if line.startswith("| Feldman-Cousins")]
        self.assertEqual(len(rows), 1, text)
        self.assertEqual([cell.strip() for cell in rows[0][2:5]], ["0.0000", "1.6390", "upper limit: s = 0 allowed"])
        self.assertIn("between 1.3461 and 1.6309 fail the acceptance test", text)

        # Check the output for two gaps. The second gap disappears at four decimal places.
        regions = [(0.0, 0.5), (0.8, 1.00001), (1.00002, 1.5)]
        with patch.object(stats, "fc_regions", return_value=regions):
            text = self.run_command("1 10 --method fc")
        self.assertEqual(text.count("| Feldman-Cousins"), 1)
        self.assertIn("between 0.5000 and 0.8000, and between 1.00001 and 1.00002", text)

    def test_percentages_and_fractions(self):
        parser = stats.build_parser()
        for text, expected in (("95", 0.95), ("0.95", 0.95), (".95", 0.95), ("95%", 0.95), ("1%", 0.01), ("0.5%", 0.005)):
            with self.subTest(text=text):
                args = parser.parse_args(["limit", "0", "0.22", "--cl", text, "--power", text])
                self.assertAlmostEqual(args.cl, expected)
                self.assertAlmostEqual(args.power, expected)

    def test_argument_errors(self):
        parser = stats.build_parser()
        clean = "xsec-clean --dn-in 1 --dn-out 1 --n-in 2 --n-out 1"
        valid = parser.parse_args(f"{clean} --sigma-trig 0 --pint 0 --seed 0".split())
        self.assertEqual((valid.sigma_trig, valid.pint, valid.seed), (0, 0, 0))
        commands = (
            "limit 0 1 --cl 95%%",
            "limit 0 1 --power 1%%",
            "limit 0 1 --bkg-err 10%%",
            "bins --demo 100 --seed -1",
            "twoprop 1 2 1 3 --mc --events 99",
            f"{clean} --sigma-trig 1 --pint 0.5 --events 99",
            "twoprop 1 2 1 3 --mc --seed -1",
            f"{clean} --sigma-trig -1 --pint 0",
            f"{clean} --sigma-trig 1 --pint -0.01",
            f"{clean} --sigma-trig 1 --pint 1",
        )
        for command in commands:
            with self.subTest(command=command), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    stats.main(command.split())
                self.assertEqual(error.exception.code, 2)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_bins_demo_with_eleven_events(self):
        text = self.run_command("bins --demo 11 --seed 0")
        self.assertIn("Generated 2 signal and 9 background events", text)
        table = (line.split("|") for line in text.splitlines() if line.startswith("|"))
        rows = [row for row in table if row[1].strip().isdigit()]
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(int(row[3]) for row in rows), 11)
        for row in rows:
            self.assertAlmostEqual(float(row[4]), 0.9 * 11 / 50)

    @unittest.skipUnless(find_spec("numpy") and find_spec("scipy"), "requires NumPy and SciPy")
    def test_tiny_proportion_interval(self):
        # The exact mean coincides with the single selected outcome.
        centered = self.run_command("twoprop 1 2 1 3 --interval 1e-14")
        self.assertNotIn("mean outside interval", centered)
        self.assertIn("+0.000% +0.000%", centered)

        # The shortest interval is a single point. The mean is outside it in both orders.
        for counts, offset in (("1 3 1 6", "+16.667%"), ("1 6 1 3", "-16.667%")):
            with self.subTest(counts=counts):
                text = self.run_command(f"twoprop {counts} --interval 1e-14")
                self.assertIn("mean outside interval", text)
                self.assertRegex(text, r"interval width\s*\|\s*0\.000%")
                self.assertIn("holds 19.379%", text)
                self.assertIn(f"{offset} {offset}", text)
                self.assertNotRegex(text, r"[+-]{2}\d")

    def test_invalid_cross_section_inputs(self):
        common = ["--sigma-trig", "1", "--dn-in", "1", "--dn-out", "1", "--n-out", "1"]
        cases = (
            ("xsec --norm 1 --n-in 1 --pbin 1", "nonzero denominator"),
            ("xsec-clean --pint 0.1 --n-in 0", "positive"),
        )
        for command, message in cases:
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, message):
                stats.main(command.split() + common)

    #___________________________________________________________________________
    # Cross sections and probability sampling

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_cross_section_central_values(self):
        trigger, total_in, total_out, bin_in, bin_out = 50, 100000, 20000, 40, 6
        norm, width, probability = 0.8, 0.1, 0.1
        common = f"--sigma-trig {trigger} --n-in {total_in} --n-out {total_out} --dn-in {bin_in} --dn-out {bin_out} --events 100"
        standard = trigger * (bin_in - norm * bin_out) / ((total_in - norm * total_out) * width)
        corrected = trigger * (bin_in / total_in - probability * bin_out / total_out) / (1 - probability)
        cases = ((f"xsec --norm {norm} --pbin {width}", standard), (f"xsec-clean --pint {probability}", corrected))
        for command, expected in cases:
            with self.subTest(command=command):
                output = self.run_command(f"{command} {common}")
                rows = [line.split("|") for line in output.splitlines() if "value with central inputs" in line]
                self.assertEqual(len(rows), 1, output)
                # Both commands print the central value with five significant digits.
                self.assertEqual(float(rows[0][2]), float(f"{expected:.5g}"))

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_probability_rejection_and_clipping(self):
        import numpy as np

        command = "xsec-clean --sigma-trig 1 --pint 0.5 --pint-err 0.5 --n-in 1e5 --n-out 1e5 --dn-in 10 --dn-out 30 --events 256 --seed 0"
        # A request for 100 trials can leave fewer than 100 usable values.
        with self.assertRaisesRegex(SystemExit, "at least 100 usable samples"):
            self.run_command(command.replace("--events 256", "--events 100"))

        # Replay the draws once. Some physical probabilities also yield negative cross sections.
        rng = np.random.default_rng(0)
        trigger = rng.normal(1, 0, 256)
        probability = rng.normal(0.5, 0.5, 256)
        n_in, n_out, dn_in, dn_out = (rng.poisson(n, 256) for n in (1e5, 1e5, 10, 30))
        values = trigger / (1 - probability) * (dn_in / n_in - probability * dn_out / n_out)
        valid = (probability >= 0) & (probability < 1)
        self.assertTrue(np.any(~valid) and np.any(values[valid] < 0))
        for legacy in (False, True):
            for clip in (False, True):
                with self.subTest(legacy=legacy, clip=clip), patch.object(stats, "sample_summary", wraps=stats.sample_summary) as summary:
                    flags = (" --legacy-pint" if legacy else "") + (" --clip" if clip else "")
                    text = self.run_command(command + flags)
                    self.assertIn("Legacy probability draws" if legacy else "Rejected probability draws", text)
                    self.assertIn(f"{np.count_nonzero(~valid)}/256 ({100 * np.mean(~valid):g}%)", text)
                    expected = values if legacy else values[valid]
                    np.testing.assert_allclose(summary.call_args.args[0], np.maximum(expected, 0) if clip else expected)


if __name__ == "__main__":
    unittest.main()
