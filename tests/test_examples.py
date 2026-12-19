"""Run the ROOT examples in temporary directories after make builds them."""

import math
import os
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

import ROOT

PROJECT = Path(__file__).resolve().parents[1]


class RootExamples(unittest.TestCase):
    #___________________________________________________________________________
    # Test setup and program execution

    @classmethod
    def setUpClass(cls):
        ROOT.gROOT.SetBatch(True)
        plotting = PROJECT / "plotting/includes/Plotting.h"
        if not ROOT.gInterpreter.Declare(f'#include "{plotting.as_posix()}"'):
            raise RuntimeError(f"Cannot load {plotting}")
        macro = PROJECT / "statistics_sigma/counting_statistics.C"
        if ROOT.gROOT.LoadMacro(str(macro)) != 0:
            raise RuntimeError(f"Cannot load {macro}")

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(work.name)
        existing = {ROOT.addressof(canvas) for canvas in ROOT.gROOT.GetListOfCanvases()}
        self.addCleanup(self.close_test_canvases, existing)
        ROOT.gRandom.SetSeed(42)

    def close_test_canvases(self, existing):
        # Close() removes the canvas from the ROOT list. Iterate over a copy.
        for canvas in list(ROOT.gROOT.GetListOfCanvases()):
            if ROOT.addressof(canvas) not in existing:
                canvas.Close()

    def run_program(self, executable, *args, expected=0):
        command = [PROJECT / executable, *args]
        if executable.endswith(".py"):
            command.insert(0, sys.executable)
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, expected, result.stderr + result.stdout)
        return result.stdout

    #___________________________________________________________________________
    # Histogram binning and vector data

    def test_histograms(self):
        self.run_program("histogram-binning/histogram_tests")
        with ROOT.TFile.Open("histogram.root") as source:
            histogram = source.Get("h1")
            self.assertEqual(histogram.GetEntries(), 10000)
            edges = [histogram.GetBinLowEdge(i) for i in range(1, histogram.GetNbinsX() + 2)]
            self.assertEqual(edges, [0, *range(5, 96, 10)])
        edges = self.run_program("histogram-binning/logBinning").splitlines()
        self.assertEqual(len(edges), 22)
        for i, edge in enumerate(edges):
            self.assertAlmostEqual(math.log10(float(edge)), -1 + 4 * i / 21, places=5)

    def test_tree_round_trip(self):
        self.run_program("vector-of-vectors/generate_vectorofvectors")
        text = self.run_program("vector-of-vectors/read_vectorofvectors")
        self.assertEqual(text.count("example_vec_double size = 100"), 100)
        self.assertEqual(text.count("example_vecOfVec_double outer size = 100"), 100)

        # Each entry has one scalar and 100 groups of one vector value followed by 100 row values.
        random = ROOT.TRandom3(1)
        draws = array("d", [0.0]) * (1 + 100 * 101)
        with ROOT.TFile.Open("example_saved_VoV.root") as source:
            tree = source.Get("tree")
            self.assertEqual(tree.GetEntries(), 100)
            for entry in range(100):
                with self.subTest(entry=entry):
                    self.assertGreater(tree.GetEntry(entry), 0)
                    values = tree.example_vec_double
                    rows = tree.example_vecOfVec_double
                    self.assertEqual(len(values), 100)
                    self.assertEqual(len(rows), 100)
                    self.assertEqual([len(row) for row in rows], [100] * 100)

                    random.RndmArray(len(draws), draws)
                    self.assertEqual(tree.example_double, draws[0])
                    for j in (0, 50, 99):
                        start = 1 + j * 101
                        self.assertEqual(values[j], draws[start])
                        for k in (0, 50, 99):
                            self.assertEqual(rows[j][k], draws[start + 1 + k])
                    self.assertIn(f"Entry {entry:4d}: example_double = {draws[0]:.6f}", text)
                    self.assertIn(f"first vector value = {draws[1]:.6f}, first nested value = {draws[2]:.6f}", text)

        with ROOT.TFile.Open("example_saved_VoV.root", "RECREATE"):
            pass
        self.run_program("vector-of-vectors/read_vectorofvectors", expected=1)

    #___________________________________________________________________________
    # Linear solvers

    def test_solver_arguments(self):
        solver = "linear-solvers/linear_solvers"
        for args in (("0",), ("abc",), ("1", "true", "42", "extra")):
            with self.subTest(args=args):
                self.run_program(solver, *args, expected=2)
        self.assertIn("Successful matched solutions: 3", self.run_program(solver, "3", "false", "42"))

    def test_solver_seed(self):
        solver = "linear-solvers/linear_solvers"
        # A random system can fail a numerical check. The replay must give the same result.
        automatic = subprocess.run([PROJECT / solver, "3", "true"], check=False, capture_output=True, text=True, timeout=90)
        self.assertIn(automatic.returncode, (0, 1), automatic.stderr + automatic.stdout)
        self.assertIn("Random tests performed: 3", automatic.stdout)
        seed = automatic.stdout.splitlines()[0].removeprefix("Random seed = ")
        self.assertTrue(1 <= int(seed) <= 4294967295)
        replay = self.run_program(solver, "3", "true", seed, expected=automatic.returncode)
        self.assertEqual(automatic.stdout.partition("Real time =")[0], replay.partition("Real time =")[0])
        self.assertNotIn("Random seed = 0", self.run_program(solver, "1", "false", "0"))
        self.assertIn("Random seed = 4294967295", self.run_program(solver, "1", "true", "4294967295"))

    def test_solver_diagnostics(self):
        solver = "linear-solvers/linear_solvers"
        detailed = self.run_program(solver, "1", "true", "42")
        quiet = self.run_program(solver, "1", "false", "42")
        for label in ("Before Gaussian elimination", "After Gaussian elimination"):
            self.assertIn(label, detailed)
            self.assertNotIn(label, quiet)
        self.assertIn("Random seed = 42", quiet)
        for method in ("Gaussian elimination", "ROOT SVD"):
            for number in range(1, 4):
                self.assertIn(f"{method}  Equation {number} ", detailed)
                self.assertNotIn(f"{method}  Equation {number} ", quiet)

    def test_solver_rank(self):
        source = PROJECT / "linear-solvers/linear_solvers.cc"
        self.assertTrue(ROOT.gInterpreter.Declare(f'#include "{source.as_posix()}"'))
        self.assertTrue(ROOT.gInterpreter.Declare("""
            bool CheckSolverRank(double secondZ)
            {
                // z = 2, z = secondZ, y = x + 3
                const AugmentedMatrix matrix = {{{0, 0, 1, 2}, {0, 0, 1, secondZ}, {-1, 1, 0, 3}}};
                const SolveStatus expected = secondZ == 2 ? SolveStatus::Dependent : SolveStatus::Inconsistent;
                const Solution gaussian = GaussianElimination(matrix, false);
                const Solution svd = ROOTEquationSolver(matrix, false);
                return gaussian.status == expected && svd.status == expected && !SolutionsAgree(gaussian, svd);
            }
        """))
        with self.subTest(case="infinitely many solutions"):
            self.assertTrue(ROOT.CheckSolverRank(2))
        with self.subTest(case="no solution"):
            self.assertTrue(ROOT.CheckSolverRank(4))

    def test_solver_equation_tolerance(self):
        # Some rows in this sequence have large terms that cancel.
        output = self.run_program("linear-solvers/linear_solvers", "1000", "true", "42")
        self.assertNotIn("Before Gaussian elimination", output)
        self.assertIn("Successful matched solutions: 1000", output)
        self.assertIn("Success percentage = 100.00000%", output)
        # The old absolute tolerance rejected 11 systems in this sequence.
        output = self.run_program("linear-solvers/linear_solvers", "1000000", "false", "42")
        self.assertIn("Random tests performed: 1000000. Successful matched solutions: 1000000", output)

    #___________________________________________________________________________
    # Plot exports and example files

    def test_plot_exports(self):
        self.run_program("plotting/make_sample")
        samples = Path("data_samples")
        self.run_program("plotting/Print_AMS", samples / "layers.root")
        layers = list(Path("plots").glob("hist_layer_*.png"))
        self.assertEqual(len(layers), 20)
        self.assertTrue(all(path.stat().st_size > 0 for path in layers))
        for name, keys in (("protons.root", 1), ("protons_extended.root", 3)):
            with self.subTest(name=name):
                self.check_proton_export(samples / name, keys)

    def check_proton_export(self, input_file, keys):
        # Each run must write the PNG again.
        png = Path("plots/proton_y_pT.png")
        png.unlink(missing_ok=True)
        self.run_program("plotting/print_proton_y_pT.py", input_file)
        self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        with ROOT.TFile.Open(str(input_file)) as source:
            self.assertEqual(source.GetNkeys(), keys)
            histogram = source.Get("proton_y_pT")
            self.assertTrue(histogram and histogram.InheritsFrom("TH2"))
            self.assertEqual((histogram.GetNbinsX(), histogram.GetNbinsY()), (30, 30))

    def check_histogram_plot(self, histogram, log_x, log_y, expected_bins, bounds):
        # The plotting helpers use local canvases. Save the last paint before the canvas goes out of scope.
        capture = ROOT.TExec("capture", 'gPad->Write("plotted", TObject::kOverwrite);')
        histogram.GetListOfFunctions().Add(capture)
        ROOT.SetOwnership(capture, False)
        with ROOT.TFile.Open("captured.root", "RECREATE"):
            if histogram.GetDimension() == 1:
                ROOT.UtilitiesPlotting.Print1DHist(histogram, "", "", False, 2, log_y, 1, 100)
            else:
                ROOT.UtilitiesPlotting.Print2DHist(histogram, "", "", False, 2, 3, log_x, log_y, False)

        with ROOT.TFile.Open("captured.root") as source:
            canvas = source.Get("plotted")
            self.assertTrue(canvas)
            try:
                self.assertEqual(bool(canvas.GetLogx()), log_x)
                self.assertEqual(bool(canvas.GetLogy()), log_y)
                objects = canvas.GetListOfPrimitives()
                plotted = objects.FindObject(histogram.GetName())
                self.assertEqual((plotted.GetNbinsX(), plotted.GetNbinsY()), expected_bins)
                self.assertAlmostEqual(plotted.Integral(), histogram.Integral())

                xmin, xmax, ymin, ymax = bounds
                expected = [(xmin, ymin, xmax, ymin), (xmin, ymin, xmin, ymax), (xmin, ymax, xmax, ymax), (xmax, ymin, xmax, ymax)]
                lines = [obj for obj in objects if obj.InheritsFrom("TLine")]
                self.assertEqual(len(lines), 4)
                for line, edge in zip(lines, expected):
                    coordinates = (line.GetX1(), line.GetY1(), line.GetX2(), line.GetY2())
                    for actual, target in zip(coordinates, edge):
                        self.assertAlmostEqual(actual, target)
            finally:
                canvas.Close()

    def test_plot_1d_borders(self):
        for log_y in (False, True):
            with self.subTest(log_y=log_y):
                histogram = ROOT.TH1F("spectrum", "", 12, 1, 13)
                histogram.SetDirectory(0)
                histogram.Fill(4, 8)
                self.check_histogram_plot(histogram, False, log_y, (6, 1), (1, 13, 1, 100))
                self.assertEqual(histogram.GetNbinsX(), 12)

    def test_plot_2d_binning_and_borders(self):
        for log_x in (False, True):
            for log_y in (False, True):
                with self.subTest(log_x=log_x, log_y=log_y):
                    histogram = ROOT.TH2D("map2d", "", 12, 1, 13, 18, 2, 20)
                    histogram.SetDirectory(0)
                    for i in range(1, 13):
                        for j in range(1, 19):
                            histogram.SetBinContent(i, j, 1)
                    self.check_histogram_plot(histogram, log_x, log_y, (6, 6), (1, 13, 2, 20))
                    self.assertEqual((histogram.GetNbinsX(), histogram.GetNbinsY()), (12, 18))
                    self.assertEqual(histogram.Integral(), 216)

    def test_example_files(self):
        # The second run replaces the files of the first.
        self.run_program("plotting/make_sample")
        self.run_program("plotting/make_sample")
        samples = Path("data_samples")
        self.assertEqual(len(list(samples.iterdir())), 4)
        # With no arguments the program reads the canvas c from data_samples/comparison.root.
        for args in ((), (samples / "comparison.root", "c")):
            with self.subTest(args=args):
                listing = self.run_program("plotting/Print_canvas_primitives", *args)
                for name in ("model_a was found", "model_b", "samples was found", "ratio_a", "ratio_b"):
                    self.assertIn(name, listing)
        self.check_sample_ratios(samples / "comparison.root")

    def check_sample_ratios(self, path):
        with ROOT.TFile.Open(str(path)) as source:
            canvas = source.Get("c")
            try:
                top = canvas.GetPrimitive("pad0")
                bottom = canvas.GetPrimitive("pad1")
                first = top.GetPrimitive("samples").GetListOfGraphs().FindObject("sample_1")
                for suffix in ("a", "b"):
                    model = top.GetPrimitive(f"model_{suffix}")
                    ratio = bottom.GetPrimitive(f"ratio_{suffix}")
                    self.assertEqual((first.GetN(), model.GetN(), ratio.GetN()), (25, 25, 25))
                    for i in range(first.GetN()):
                        with self.subTest(model=suffix, point=i):
                            self.assertEqual(model.GetPointX(i), first.GetPointX(i))
                            self.assertEqual(ratio.GetPointX(i), first.GetPointX(i))
                            self.assertAlmostEqual(ratio.GetPointY(i), first.GetPointY(i) / model.GetPointY(i), places=12)
            finally:
                canvas.Close()

    #___________________________________________________________________________
    # ROOT statistics

    def test_interval(self):
        density = ROOT.TGraph()
        for weight in (1.0, 0.1234):
            density.SetPoint(0, 0, weight)
            density.SetPoint(1, 1, weight)
            (low, high), text = self.capture_macro_output(ROOT.calculateconfidenceinterval, density, 0, 1)
            self.assertEqual(low, 0)
            self.assertAlmostEqual(high, 0.683)
            self.assertIn("in-range weight = 68.3%", text)
        # An empty range prints an error and returns an empty vector.
        for end in (1, 0):
            with self.subTest(end=end):
                result, text = self.capture_macro_output(ROOT.calculateconfidenceinterval, density, 1, end)
                self.assertEqual(len(result), 0)
                self.assertIn("Error in <calculateconfidenceinterval>", text)

    def weighted_histogram(self, weights):
        histogram = ROOT.TH1D("weights", "", len(weights), 0.5, len(weights) + 0.5)
        histogram.SetDirectory(0)
        for index, weight in enumerate(weights, 1):
            histogram.SetBinContent(index, weight)
        return histogram

    def test_weighted_interval(self):
        # The graph calculation still uses equally spaced weights.
        cases = (
            ((2, 5, 11, 42, 24, 10, 6), 2.5, 5.5, 0.77),
            ((6830, 3170), 0.5, 1.5, 0.683),  # Exactly at the threshold.
            ((6829, 3171), 0.5, 2.5, 1.0),  # One fewer entry requires both bins.
            ((2, 5, 3), 1.5, 3.5, 0.8),  # Equal widths. Select the larger weight.
            ((2, 6, 2), 0.5, 2.5, 0.8),  # Equal widths and weights. Select the first.
            ((0, 4, 0, 6, 0), 1.5, 4.5, 1.0),  # Keep the gap between occupied bins.
        )
        for weights, low, high, fraction in cases:
            with self.subTest(weights=weights):
                interval = ROOT.counting_statistics_detail.shortestInterval(weights, 0.5, len(weights) + 0.5)
                self.assertEqual((interval.low, interval.high), (low, high))
                self.assertAlmostEqual(interval.fraction, fraction)

    def test_sample_interval(self):
        cases = (
            ((4, 9, 2, 3, 1), 1, 4, 4 / 5),  # Round up to four observations.
            (range(10000), 0, 6829, 0.683),  # Exactly 6,830 entries. Keep the first window on a tie.
            ((0, 1, 1, 1, 1, 1, 1, 1), 1, 1, 7 / 8),  # Include every observation tied at the endpoints.
        )
        for values, low, high, fraction in cases:
            with self.subTest(values=values):
                sample = ROOT.std.vector("double")(list(values))
                interval = ROOT.counting_statistics_detail.sampleInterval(sample)
                self.assertEqual((interval.low, interval.high), (low, high))
                self.assertAlmostEqual(interval.fraction, fraction)

    def test_local_peak_centroid(self):
        # Bin centers start at one. Only the peak and its immediate neighbors contribute.
        for weights, expected in (((2, 5, 11, 42, 24, 10, 6), 321 / 77), ((7, 3, 1), 1.3), ((1, 3, 7), 2.7)):
            with self.subTest(weights=weights):
                centroid = ROOT.counting_statistics_detail.localPeakCentroid(self.weighted_histogram(weights))
                self.assertAlmostEqual(centroid, expected)

    def test_macro_style(self):
        previous = ROOT.gROOT.GetStyle(ROOT.gStyle.GetName())
        palette = array("i", (previous.GetColorPalette(i) for i in range(previous.GetNumberOfColors())))
        style = ROOT.TStyle("sigBackPlain", "User style")
        colors = array("i", [2, 4, 3])
        style.SetPalette(len(colors), colors)
        style.cd()

        def check_style():
            self.assertEqual(ROOT.gStyle, style)
            self.assertEqual(ROOT.gROOT.GetStyle("sigBackPlain"), style)
            self.assertEqual([style.GetColorPalette(i) for i in range(style.GetNumberOfColors())], list(colors))

        try:
            ROOT.poisson(100, 12, 40, 0.1)
            check_style()
            ROOT.gROOT.FindObject("poisson").Close()
        finally:
            previous.cd()
            previous.SetPalette(len(palette), palette)
            ROOT.gROOT.GetListOfStyles().Remove(style)

    def test_macro_canvases(self):
        events = 10  # Most bins have zero counts.
        ROOT.counting_statistics(events)
        ROOT.poisson(10000, 12, 40, 0.1)
        ROOT.gROOT.FindObject("poisson").Close()
        ROOT.AcceptanceScaling()
        coverage = []
        empty = []
        for name in ("cl", "sb_histo", "ff", "poisson", "Scale"):
            with self.subTest(name=name), ROOT.TFile.Open(f"{name}.root") as source:
                canvas = source.GetListOfKeys().At(0).ReadObj()
                self.assertTrue(canvas.InheritsFrom("TCanvas"))
                self.assertTrue(Path(f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                if name == "Scale":
                    self.assertTrue(Path("Scale.pdf").read_bytes().startswith(b"%PDF"))
                else:
                    self.assertTrue(Path(f"{name}.eps").read_bytes().startswith(b"%!PS"))
                if name == "sb_histo":
                    combined = canvas.GetPrimitive("hsb")
                    overlay = canvas.GetPrimitive("hsb_overlay")
                    self.assertTrue(combined and overlay)
                    self.assertNotEqual(ROOT.addressof(combined), ROOT.addressof(overlay))
                    self.assertEqual(overlay.GetEntries(), combined.GetEntries())
                    empty = [i for i in range(combined.GetNbinsX()) if combined.GetBinContent(i + 1) == 0]
                if name in ("cl", "Scale"):
                    graph = next(item for item in canvas.GetListOfPrimitives() if item.InheritsFrom("TGraph"))
                    if name == "cl":
                        self.assertEqual(graph.GetN(), 50)
                        coverage = [graph.GetPointY(i) for i in range(graph.GetN())]
                        self.assertTrue(all(0 <= value <= 100 for value in coverage))
                    else:
                        self.check_acceptance_threshold(graph)
                canvas.Close()

        # For an empty bin the likelihood ratio gives Z = sqrt(2b), so the coverage is erf(sqrt(b)).
        self.assertTrue(coverage)
        self.assertGreaterEqual(len(empty), len(coverage) - events)
        background = 0.9 * events / len(coverage)
        for i in empty:
            self.assertAlmostEqual(coverage[i], 100 * math.erf(math.sqrt(background)), places=10)

    def check_acceptance_threshold(self, graph):
        def deviation(count, background):
            return math.sqrt(2 * (count * math.log(count / background) - count + background))

        self.assertEqual(graph.GetN(), 1000)
        # At scale one, two observed events are needed. Invert the plotted gain to recover each count.
        reference = 2 - 0.0281
        for scale in range(1, 1001):
            with self.subTest(scale=scale):
                self.assertEqual(graph.GetPointX(scale - 1), scale)
                background = scale * 0.0281
                count = background + reference * scale / graph.GetPointY(scale - 1)
                observed = round(count)
                self.assertAlmostEqual(observed, count, places=10)
                self.assertGreater(deviation(observed, background), 3)
                self.assertLessEqual(deviation(observed - 1, background), 3)

    def reference_interval(self, values):
        # Pair each possible first value with the last value needed to reach 68.3%.
        ordered = sorted(values)
        count = math.ceil(683 * len(ordered) / 1000)
        windows = zip(ordered, ordered[count - 1 :])
        return min(windows, key=lambda ends: ends[1] - ends[0])

    def test_cross_sections(self):
        events = 20000
        centroid, lower, upper = ROOT.dsigmaerror(50, 2, 0.1, 0.8, 1e5, 2e4, 40, 6, events)
        self.assertAlmostEqual(centroid, 0.21, delta=0.03)
        self.assertTrue(lower > 0 and upper > 0)

        # Replay both passes. Only the final sample determines the interval.
        random = ROOT.TRandom3(42)
        values = []
        for trial in range(2 * events):
            trigger = random.Gaus(50, 2)
            total_in, total_out, bin_in, bin_out = (random.PoissonD(n) for n in (1e5, 2e4, 40, 6))
            net = total_in - 0.8 * total_out
            if trial >= events and net != 0:
                values.append(max(0.0, trigger * (bin_in - 0.8 * bin_out) / (0.1 * net)))
        low, high = self.reference_interval(values)
        self.assertAlmostEqual(lower, centroid - low, places=12)
        self.assertAlmostEqual(upper, high - centroid, places=12)

        self.assertGreater(Path("dsigma.root").stat().st_size, 0)
        with ROOT.TFile.Open("dsigma.root") as source:
            canvas = source.Get("dsigma")
            histogram = canvas.GetPrimitive("hdsigma")
            peak = histogram.GetMaximumBin()
            # A restricted axis makes ROOT calculate the mean from the selected bin centers.
            histogram.GetXaxis().SetRange(peak - 1, peak + 1)
            center = histogram.GetMean()
            self.assertAlmostEqual(centroid, center, places=12)
            canvas.Close()
        mean, lower, upper = ROOT.cleandsigmaerror(50, 2, 0.1, 0.01, 1e5, 40, 2e4, 6, events)
        self.assertAlmostEqual(mean, 0.02056, delta=0.0003)
        self.assertTrue(lower < 0 < upper)
        # Invalid input prints an error and returns an empty vector.
        result, text = self.capture_macro_output(ROOT.dsigmaerror, 50, 2, 0.1, 1, 100, 100, 40, 6)
        self.assertEqual(len(result), 0)
        self.assertIn("Error in <dsigmaerror>", text)
        result, text = self.capture_macro_output(ROOT.cleandsigmaerror, 50, 2, 1, 0.01, 1e5, 40, 2e4, 6, 100)
        self.assertEqual(len(result), 0)
        self.assertIn("Error in <cleandsigmaerror>", text)

    def capture_macro_output(self, function, *args):
        ROOT.gSystem.RedirectOutput("macro.txt", "w")
        try:
            result = function(*args)
            ROOT.std.cout.flush()
        finally:
            ROOT.gInterpreter.ProcessLine("gSystem->RedirectOutput(nullptr);")
        return result, Path("macro.txt").read_text()

    def test_rejected_probability_draws(self):
        events = 1000
        # Replay the same draws with no outgoing bin counts. The cross section simplifies to a single ratio.
        rejected = 0
        values = []
        maximum = 5 * 40 / (1e5 * 0.5)
        for _ in range(events):
            trigger = ROOT.gRandom.Gaus(1, 0)
            probability = ROOT.gRandom.Gaus(0.5, 0.5)
            total_in, total_out, bin_in, _ = (ROOT.gRandom.PoissonD(n) for n in (1e5, 2e4, 40, 0))
            if not 0 <= probability < 1:
                rejected += 1
            elif total_in and total_out:
                values.append(trigger * bin_in / (total_in * (1 - probability)))

        ROOT.gRandom.SetSeed(42)
        result, text = self.capture_macro_output(ROOT.cleandsigmaerror, 1, 0, 0.5, 0.5, 1e5, 40, 2e4, 0, events)
        self.assertGreater(rejected, 0)
        self.assertIn(f"Rejected probability draws = {rejected}/{events} ({100 * rejected / events:g}%)", text)
        # Overflow values contribute to the interval. The histogram mean excludes them.
        regular = [value for value in values if value < maximum]
        self.assertLess(len(regular), len(values))
        mean = sum(regular) / len(regular)
        low, high = self.reference_interval(values)
        inside = sum(low <= value <= high for value in values)
        self.assertIn(f"fraction inside = {100 * inside / len(values):g}%", text)
        self.assertAlmostEqual(result[0], mean, places=12)
        self.assertAlmostEqual(result[1], low - mean, places=12)
        self.assertAlmostEqual(result[2], high - mean, places=12)

    def test_difference_interval(self):
        events = 1000
        random = ROOT.TRandom3(42)
        values = [random.Binomial(16, 4 / 16) / 16 - random.Binomial(32, 5 / 32) / 32 for _ in range(events)]
        low, high = self.reference_interval(values)
        inside = sum(low <= value <= high for value in values)
        _, text = self.capture_macro_output(ROOT.significancetwopercentages, 4, 16, 5, 32, events)
        self.assertIn(f"[{100 * low:g}%, {100 * high:g}%], fraction inside = {100 * inside / events:g}%", text)

    def test_difference_edges_and_ties(self):
        for first, second, below, equal, above in ((0, 1, 100, 0, 0), (1, 1, 0, 100, 0), (1, 0, 0, 0, 100)):
            with self.subTest(difference=first - second):
                _, text = self.capture_macro_output(ROOT.significancetwopercentages, first, 1, second, 1, 100)
                self.assertIn(f"Below zero = {below}%, equal to zero = {equal}%, above zero = {above}%", text)
                value = 100 * (first - second)
                self.assertIn(f"[{value}%, {value}%], fraction inside = 100%", text)
                self.assertIn("peak / width = undefined", text)
                canvas = ROOT.gROOT.FindObject("diff")
                histogram = canvas.GetPrimitive("hdiff")
                self.assertEqual(histogram.Integral(), 100)
                target = histogram.GetNbinsX() if above else histogram.FindBin(first - second)
                self.assertEqual(histogram.GetBinContent(target), 100)
                canvas.Close()
