// ROOT 6 macro for signal and background examples.

// This ROOT 6 macro is a substantial rewrite of the original code by Philip von Doetinchem.
// It retains his signal and background model, cross section formulas, and method for calculating sensitivity gain.
//
// All seven functions have been revised, and the interval calculations have been redesigned.
// For N grid points, the original three nested loops required O(N^3) graph evaluations.
// The revised code evaluates the graph once per point and uses a sliding window to find the interval in O(N) time.
//
// The Monte Carlo routines sort M unbinned values in O(M log M) time. A linear scan then finds
// the shortest interval that contains at least 68.3% of the values.
//
// The likelihood ratio calculation now handles zero observed counts.
// Gaussian coverage now uses std::erf() in place of numerical integration.
// The peak centroid now includes both neighboring bins when available.
// The cross section routines skip trials with invalid interaction probabilities or zero denominators.
// The comparison of two percentages counts exact ties separately.

// ROOT calls counting_statistics(int events) directly. This file has no main() function.
// From statistics_sigma/, run root -l -b -q 'counting_statistics.C(10000)'.
// To call the other functions, enter .L counting_statistics.C at the ROOT prompt.

#include <Math/GaussIntegrator.h>
#include <Math/WrappedTF1.h>
#include <TArrayI.h>
#include <TAxis.h>
#include <TCanvas.h>
#include <TColor.h>
#include <TError.h>
#include <TF1.h>
#include <TGraph.h>
#include <TH1.h>
#include <TH1D.h>
#include <TLine.h>
#include <TRandom.h>
#include <TStyle.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <vector>


namespace counting_statistics_detail
{
    //___________________________________________________________________________
    // Save the global palette before TStyle resets it. An unnamed style leaves all registered styles intact.
    struct PlotStyle
    {
        TStyle *previous = gStyle;
        TArrayI palette = TColor::GetPalette();
        TStyle plain;

        PlotStyle()
        {
            plain.SetCanvasBorderMode(0);
            plain.SetPadBorderMode(0);
            plain.SetPadColor(0);
            plain.SetCanvasColor(0);
            plain.SetTitleColor(1);
            plain.SetStatColor(0);
            plain.SetTitleFillColor(0);
            plain.SetPalette(1);
            plain.cd();
        }

        ~PlotStyle()
        {
            previous->cd();
            TColor::SetPalette(palette.GetSize(), palette.GetArray());
        }
    };


    //___________________________________________________________________________
    // The likelihood ratio measures both excesses and deficits. At zero counts, n * log(n / b) tends to zero.
    double deviation(double observed, double background)
    {
        if (observed == 0.0)
        {
            return std::sqrt(2.0 * background);
        }
        const double halfDeviance = observed * std::log(observed / background) - (observed - background);
        return std::sqrt(2.0 * std::max(0.0, halfDeviance));
    }


    //___________________________________________________________________________
    double gaussianCoverage(double z)
    {
        return std::erf(z / std::sqrt(2.0));
    }


    //___________________________________________________________________________
    // Keep each canvas open in ROOT. Draw copies so that local histograms can go out of scope.
    TCanvas *makeCanvas(const char *name, int x = 800, int y = 10)
    {
        auto *canvas = new TCanvas(name, name, x, y, 800, 800);
        canvas->SetLeftMargin(0.12);
        canvas->SetRightMargin(0.05);
        return canvas;
    }


    //___________________________________________________________________________
    void drawLine(double start, double end, double height, int style = 1)
    {
        TLine line(start, height, end, height);
        line.SetLineWidth(2);
        line.SetLineStyle(style);
        line.DrawClone();
    }


    //___________________________________________________________________________
    void drawHistogram(TH1D &histogram, const char *xTitle)
    {
        histogram.GetXaxis()->SetTitle(xTitle);
        histogram.GetYaxis()->SetTitle("entries");
        histogram.GetYaxis()->SetTitleOffset(1.6);
        histogram.SetStats(false);
        histogram.SetLineWidth(2);
        histogram.SetLineColor(4);
        histogram.DrawCopy("", "");
    }


    //___________________________________________________________________________
    void reportFlowFractions(const TH1D &histogram, const char *label)
    {
        const double below = histogram.GetBinContent(0);
        const double above = histogram.GetBinContent(histogram.GetNbinsX() + 1);
        if (below > 0 || above > 0)
        {
            std::cout << label << " outside the plot: underflow = " << 100 * below << "%, overflow = " << 100 * above << "%\n";
        }
    }


    //___________________________________________________________________________
    // GetEntries includes underflow and overflow. Skipped trials never reached Fill.
    // Print the report only if a trial was skipped or fell outside the range.
    void reportTrials(const char *pass, const TH1D &histogram, int events)
    {
        const int skipped = events - static_cast<int>(histogram.GetEntries());
        const int below = static_cast<int>(histogram.GetBinContent(0));
        const int above = static_cast<int>(histogram.GetBinContent(histogram.GetNbinsX() + 1));
        if (skipped > 0 || below + above > 0)
        {
            std::cout << pass << " pass: " << events << " trials, " << skipped << " skipped, " << below + above << " outside the range"
                << " (" << below << " below, " << above << " at or above the upper edge).\n";
        }
    }


    //___________________________________________________________________________
    void drawDensities()
    {
        auto *canvas = makeCanvas("cff", 0, 200);
        TF1 total("ff", "10*TMath::Gaus(x,3,0.3,true)+9", 0, 10);
        TF1 signal("fs", "10*TMath::Gaus(x,3,0.3,true)", 0, 10);
        TF1 background("fb", "9", 0, 10);

        ROOT::Math::WrappedTF1 density(total);
        ROOT::Math::GaussIntegrator integrator;
        integrator.SetFunction(density);
        integrator.SetRelTolerance(0.001);
        std::cout << "Integrated probability = " << integrator.Integral(0, 10) << "%\n";

        total.SetLineWidth(2);
        total.SetTitle("");
        total.SetMinimum(0);
        auto *curve = total.DrawCopy();
        curve->GetYaxis()->SetTitle("probability [%]");
        curve->GetYaxis()->SetTitleOffset(1.6);
        signal.SetLineWidth(2);
        signal.SetLineColor(2);
        signal.DrawCopy("same");
        background.SetLineWidth(2);
        background.SetLineColor(4);
        background.DrawCopy("same");

        canvas->SaveAs("ff.png");
        canvas->SaveAs("ff.eps");
        canvas->SaveAs("ff.root");
    }


    //___________________________________________________________________________
    struct Interval
    {
        double low;
        double high;
        double fraction;
    };


    //___________________________________________________________________________
    // For equal bin widths, each edge of the window advances at most once per bin.
    // Prefer more weight for equal widths. Keep the first interval if the weights also match.
    // The caller checks that the total weight is positive.
    Interval shortestInterval(const std::vector<double> &weights, double start, double end)
    {
        long double total = 0.0L;
        for (double weight : weights)
        {
            total += weight;
        }

        // Multiply before dividing so exactly 6,830 out of 10,000 counts meet the 68.3% threshold.
        const long double target = 683.0L * total / 1000.0L;
        std::size_t left = 0;
        std::size_t bestLeft = 0;
        std::size_t bestWidth = weights.size();
        long double sum = 0.0L;
        long double bestSum = 0.0L;
        for (std::size_t right = 0; right < weights.size(); ++right)
        {
            sum += weights[right];
            while (left < right && sum - weights[left] >= target)
            {
                sum -= weights[left++];
            }
            const std::size_t width = right - left + 1;
            if (sum >= target && (width < bestWidth || (width == bestWidth && sum > bestSum)))
            {
                bestLeft = left;
                bestWidth = width;
                bestSum = sum;
            }
        }
        const double step = (end - start) / static_cast<double>(weights.size());
        const std::size_t upper = bestLeft + bestWidth;
        const double low = start + static_cast<double>(bestLeft) * step;
        const double high = upper == weights.size() ? end : start + static_cast<double>(upper) * step;
        return {low, high, static_cast<double>(bestSum / total)};
    }


    //___________________________________________________________________________
    // Find the shortest interval that contains at least 68.3% of a nonempty sample.
    // For equal widths, keep the first interval in the sorted sample.
    Interval sampleInterval(std::vector<double> &values)
    {
        std::sort(values.begin(), values.end());
        const std::size_t n = values.size();
        // Round up with integers so that exactly 6,830 of 10,000 values suffice.
        const std::size_t m = (683ULL * n + 999) / 1000;
        double low = values.front();
        double high = values[m - 1];
        for (std::size_t i = 1; i + m <= n; ++i)
        {
            if (values[i + m - 1] - values[i] < high - low)
            {
                low = values[i];
                high = values[i + m - 1];
            }
        }

        // Count all values equal to either endpoint, including those outside the selected window.
        const auto inside = std::upper_bound(values.begin(), values.end(), high) - std::lower_bound(values.begin(), values.end(), low);
        return {low, high, static_cast<double>(inside) / static_cast<double>(n)};
    }


    //___________________________________________________________________________
    void reportSampleInterval(const Interval &interval, bool percentAxis = false)
    {
        const double scale = percentAxis ? 100.0 : 1.0;
        const char *unit = percentAxis ? "%" : "";
        std::cout << "Shortest interval (target 68.3%) = [" << scale * interval.low << unit << ", " << scale * interval.high << unit
            << "], fraction inside = " << 100.0 * interval.fraction << "%\n";
    }


    //___________________________________________________________________________
    // Weight the center of the fullest bin and each available neighbor by its count.
    double localPeakCentroid(const TH1D &histogram)
    {
        const int peak = histogram.GetMaximumBin();
        const int first = std::max(1, peak - 1);
        const int last = std::min(histogram.GetNbinsX(), peak + 1);
        double weightedSum = 0;
        for (int bin = first; bin <= last; ++bin)
        {
            weightedSum += histogram.GetBinCenter(bin) * histogram.GetBinContent(bin);
        }
        return weightedSum / histogram.Integral(first, last);
    }


    //___________________________________________________________________________
    bool nonnegative(std::initializer_list<double> values)
    {
        for (double value : values)
        {
            if (!std::isfinite(value) || value < 0)
            {
                return false;
            }
        }
        return true;
    }


    //___________________________________________________________________________
    struct Counts
    {
        double totalIn;
        double totalOut;
        double binIn;
        double binOut;

        Counts sample() const
        {
            return {gRandom->PoissonD(totalIn), gRandom->PoissonD(totalOut), gRandom->PoissonD(binIn), gRandom->PoissonD(binOut)};
        }
    };


    //___________________________________________________________________________
    void fillCrossSections(
        TH1D &histogram,
        double trigger,
        double triggerError,
        double binWidth,
        double normalization,
        const Counts &counts,
        int events,
        std::vector<double> *values = nullptr)
    {
        for (int i = 0; i < events; ++i)
        {
            const double crossSection = gRandom->Gaus(trigger, triggerError);
            const Counts sample = counts.sample();
            const double denominator = sample.totalIn - normalization * sample.totalOut;
            if (denominator == 0)
            {
                continue;
            }
            const double value = crossSection / denominator * (sample.binIn - normalization * sample.binOut) / binWidth;
            if (std::isfinite(value))
            {
                const double clipped = std::max(0.0, value);
                histogram.Fill(clipped);
                if (values)
                {
                    values->push_back(clipped);
                }
            }
        }
    }

} // namespace counting_statistics_detail


//___________________________________________________________________________
void counting_statistics(int events)
{
    using namespace counting_statistics_detail;
    if (events <= 0)
    {
        Error("counting_statistics", "The number of events must be positive.");
        return;
    }
    PlotStyle style;
    TH1D background("hb", "", 50, 0, 10);
    TH1D signal("hs", "", 50, 0, 10);
    TH1D total("hsb", "", 50, 0, 10);

    // Draw a signal at indices 0, 10, 20 and so on. Draw a uniform background for all other events.
    for (int i = 0; i < events; ++i)
    {
        const bool isSignal = i % 10 == 0;
        const double value = isSignal ? gRandom->Gaus(3, 0.3) : gRandom->Uniform(0, 10);
        (isSignal ? signal : background).Fill(value);
        total.Fill(value);
    }

    // Use the 90% background expectation of the model. For 11 events the loop generates 9 background events, but the model predicts 9.9.
    const double expected = 0.9 * events / total.GetNbinsX();
    TGraph confidence;
    for (int bin = 1; bin <= total.GetNbinsX(); ++bin)
    {
        const double z = deviation(total.GetBinContent(bin), expected);
        confidence.SetPoint(bin - 1, total.GetBinCenter(bin), 100.0 * gaussianCoverage(z));
    }

    // Mark the central Gaussian probabilities for one and five standard deviations.
    auto *levels = makeCanvas("csig", 0);
    confidence.SetTitle("");
    confidence.GetYaxis()->SetTitle("confidence level [%]");
    confidence.GetYaxis()->SetTitleOffset(1.6);
    confidence.SetLineWidth(2);
    confidence.SetMinimum(0);
    confidence.SetMaximum(110);
    confidence.GetXaxis()->SetRangeUser(0, 10);
    confidence.DrawClone("AL");
    for (double z : {1.0, 5.0})
    {
        drawLine(0, 10, 100.0 * gaussianCoverage(z), 2);
    }

    levels->SaveAs("cl.png");
    levels->SaveAs("cl.eps");
    levels->SaveAs("cl.root");

    // Draw the combined counts on top of the signal and the background error bars.
    auto *counts = makeCanvas("c");
    total.GetYaxis()->SetTitle("counts");
    total.GetYaxis()->SetTitleOffset(1.6);
    total.SetStats(false);
    total.SetLineWidth(2);
    total.SetMinimum(0);
    total.DrawCopy("", "");
    background.SetBinErrorOption(TH1::kPoisson);
    background.SetLineWidth(2);
    background.SetLineColor(4);
    background.DrawCopy("sameE1", "");
    signal.SetLineWidth(2);
    signal.SetLineColor(2);
    signal.DrawCopy("same", "");
    // Give the overlay its own copy so the saved canvas can release each histogram exactly once.
    total.DrawCopy("same", "_overlay");

    counts->SaveAs("sb_histo.png");
    counts->SaveAs("sb_histo.eps");
    counts->SaveAs("sb_histo.root");
    drawDensities();

    // Compare the two-event example with a fixed Gaussian deviation.
    const double z = deviation(2, 0.01 / 0.45);
    std::cout << "Two events on a background of 0.01 / 0.45 give |Z| = " << z << ", Gaussian coverage = " << gaussianCoverage(z) << '\n';
    std::cout << "Gaussian coverage at Z = 2.581 is " << gaussianCoverage(2.581) << '\n';
}


//___________________________________________________________________________
void poisson(int events, int NObserved, int Nbkg, double scale)
{
    using namespace counting_statistics_detail;
    if (events <= 0 || NObserved <= 0 || Nbkg < 0 || !(scale > 0))
    {
        Error("poisson", "Use positive events, observed count and scale, and a nonnegative control count.");
        return;
    }
    const double upper = 2.0 * NObserved;
    const double binCount = upper / scale;
    if (binCount < 1 || binCount > std::numeric_limits<int>::max() - 2)
    {
        Error("poisson", "Choose a scale that gives a valid number of bins.");
        return;
    }
    const int bins = static_cast<int>(binCount);
    PlotStyle style;
    TH1D background("hb", "", bins, 0, upper);
    TH1D signal("hs", "", bins, 0, upper);
    TH1D total("hsb", "", bins, 0, upper);

    // Subtract the scaled control count and clip negative signal estimates to zero.
    for (int i = 0; i < events; ++i)
    {
        const double count = gRandom->PoissonD(NObserved);
        const double estimate = scale * gRandom->PoissonD(Nbkg);
        background.Fill(estimate);
        signal.Fill(std::max(0.0, count - estimate));
        total.Fill(count);
    }

    for (TH1D *histogram : {&background, &signal, &total})
    {
        histogram->Scale(1.0 / events);
        histogram->SetLineWidth(2);
    }

    // The normalized flow bins give the fractions outside the plotted range.
    reportFlowFractions(background, "Background");
    reportFlowFractions(signal, "Clipped signal");
    reportFlowFractions(total, "Total");

    auto *canvas = makeCanvas("poisson");
    background.SetMinimum(0);
    drawHistogram(background, "counts");
    signal.SetLineColor(2);
    signal.DrawCopy("same", "");
    total.DrawCopy("same", "");

    canvas->SaveAs("poisson.png");
    canvas->SaveAs("poisson.eps");
    canvas->SaveAs("poisson.root");

    if (signal.GetRMS() > 0)
    {
        std::cout << "Clipped signal mean / RMS = " << signal.GetMean() / signal.GetRMS() << '\n';
    }
    else
    {
        std::cout << "The clipped signal RMS is zero. The ratio is undefined.\n";
    }
}


//___________________________________________________________________________
std::vector<double> calculateconfidenceinterval(TGraph &G, double start, double end)
{
    if (G.GetN() == 0 || !std::isfinite(end - start) || start >= end)
    {
        Error("calculateconfidenceinterval", "Supply a nonempty graph and a range with start < end.");
        return {};
    }
    constexpr int bins = 1000;
    const double step = (end - start) / bins;
    std::vector<double> weights(bins);
    long double total = 0.0L;
    for (int i = 0; i < bins; ++i)
    {
        weights[i] = G.Eval(start + (i + 0.5) * step);
        if (!std::isfinite(weights[i]) || weights[i] < 0)
        {
            Error("calculateconfidenceinterval", "Graph weights must be finite and nonnegative.");
            return {};
        }
        total += weights[i];
    }
    if (total <= 0)
    {
        Error("calculateconfidenceinterval", "The graph has no positive total weight in the range.");
        return {};
    }
    const auto interval = counting_statistics_detail::shortestInterval(weights, start, end);
    std::cout << "Shortest interval (target 68.3%) = [" << interval.low << ", " << interval.high
        << "), in-range weight = " << 100.0 * interval.fraction << "%\n";
    return {interval.low, interval.high};
}


//___________________________________________________________________________
std::vector<double> dsigmaerror(
    double sigmatrig,
    double sigmatrigerror,
    double pbin,
    double normalization,
    double Nin,
    double Nout,
    double dnin,
    double dnout,
    int events = 100000)
{
    using namespace counting_statistics_detail;
    const Counts counts{Nin, Nout, dnin, dnout};
    const double denominator = Nin - normalization * Nout;
    if (!nonnegative({sigmatrig, sigmatrigerror, normalization, Nin, Nout, dnin, dnout}))
    {
        Error("dsigmaerror", "Use nonnegative counts, trigger cross section, uncertainty and normalization.");
        return {};
    }
    if (events <= 0 || !(pbin > 0) || denominator == 0)
    {
        Error("dsigmaerror", "Use positive events and bin width and a nonzero net total.");
        return {};
    }
    const double nominal = sigmatrig / denominator * (dnin - normalization * dnout) / pbin;
    if (nominal <= 0 || !std::isfinite(5 * nominal))
    {
        Error("dsigmaerror", "The nominal cross section must be positive. It sets the histogram range.");
        return {};
    }
    const int bins = static_cast<int>(std::clamp(3.0 * (dnin + dnout), 1.0, 100.0));

    // Use a first sample to select a narrower range for the final histogram.
    TH1D pilot("hdsigmafirst", "", bins, 0, 5.0 * nominal);
    fillCrossSections(pilot, sigmatrig, sigmatrigerror, pbin, normalization, counts, events);
    reportTrials("Pilot", pilot, events);
    const double low = std::max(0.0, pilot.GetMean() - 5 * pilot.GetRMS());
    const double high = pilot.GetMean() + 5 * pilot.GetRMS();
    if (high <= low)
    {
        Error("dsigmaerror", "The first sample has no spread. Check the counts and the number of events.");
        return {};
    }

    // Use twice as many bins in the range determined by the pilot sample.
    TH1D histogram("hdsigma", "", 2 * bins, low, high);
    std::vector<double> values;
    values.reserve(events);
    fillCrossSections(histogram, sigmatrig, sigmatrigerror, pbin, normalization, counts, events, &values);
    reportTrials("Final", histogram, events);
    if (histogram.Integral() <= 0)
    {
        Error("dsigmaerror", "No simulated value lies inside the histogram range.");
        return {};
    }
    // Use all valid values from the final pass for the interval, including values outside the plot.
    const auto interval = sampleInterval(values);
    const double centroid = localPeakCentroid(histogram);
    const double mean = histogram.GetMean();
    const double rms = histogram.GetRMS();

    auto *canvas = makeCanvas("dsigma");
    canvas->SetLogy();
    drawHistogram(histogram, "d#sigma");
    drawLine(mean - rms, mean + rms, 10);
    drawLine(interval.low, interval.high, 100);

    canvas->SaveAs("dsigma.png");
    canvas->SaveAs("dsigma.eps");
    canvas->SaveAs("dsigma.root");

    std::cout << "Nominal = " << nominal << ", mean = " << mean << ", RMS = " << rms << ", local peak centroid = " << centroid << '\n';
    reportSampleInterval(interval);
    return {centroid, centroid - interval.low, interval.high - centroid};
}


//___________________________________________________________________________
std::vector<double> cleandsigmaerror(
    double sigmatrig,
    double sigmatrigerror,
    double pint,
    double pinterror,
    double Nin,
    double dnin,
    double Nout,
    double dnout,
    int events = 100000)
{
    using namespace counting_statistics_detail;
    const Counts counts{Nin, Nout, dnin, dnout};
    if (!nonnegative({sigmatrig, sigmatrigerror, pinterror, Nin, Nout, dnin, dnout}))
    {
        Error("cleandsigmaerror", "Use nonnegative counts, trigger cross section and uncertainties.");
        return {};
    }
    if (events <= 0 || Nin == 0 || Nout == 0 || !(pint >= 0 && pint < 1))
    {
        Error("cleandsigmaerror", "Use positive events and totals and a probability in [0, 1).");
        return {};
    }

    // Keep the input order of the original interaction probability correction.
    const double nominal = sigmatrig / (1 - pint) * (dnin / Nin - pint * dnout / Nout);
    if (nominal <= 0 || !std::isfinite(5 * nominal))
    {
        Error("cleandsigmaerror", "The nominal cross section must be positive. It sets the histogram range.");
        return {};
    }
    const double binCount = 3.0 * (dnin + dnout);
    if (binCount > std::numeric_limits<int>::max() - 2)
    {
        Error("cleandsigmaerror", "The number of bins exceeds the ROOT histogram limit.");
        return {};
    }
    const int bins = static_cast<int>(std::max(1.0, binCount));
    TH1D histogram("hdsigma", "", bins, 0, 5.0 * nominal);

    // Draw the same four counts on every trial. Reject invalid probabilities without drawing a replacement.
    int rejected = 0;
    std::vector<double> values;
    values.reserve(events);
    for (int i = 0; i < events; ++i)
    {
        const double crossSection = gRandom->Gaus(sigmatrig, sigmatrigerror);
        const double p = gRandom->Gaus(pint, pinterror);
        const Counts sample = counts.sample();
        if (!(p >= 0 && p < 1))
        {
            ++rejected;
            continue;
        }
        if (sample.totalIn == 0 || sample.totalOut == 0)
        {
            continue;
        }
        const double value = crossSection / (1 - p) * (sample.binIn / sample.totalIn - p * sample.binOut / sample.totalOut);
        if (std::isfinite(value))
        {
            const double clipped = std::max(0.0, value);
            histogram.Fill(clipped);
            values.push_back(clipped);
        }
    }

    const double rejectedPercent = 100.0 * static_cast<double>(rejected) / static_cast<double>(events);
    std::cout << "Rejected probability draws = " << rejected << "/" << events << " (" << rejectedPercent << "%)\n";
    reportTrials("Valid probability", histogram, events - rejected);
    if (histogram.Integral() <= 0)
    {
        Error("cleandsigmaerror", "No simulated value lies inside the histogram range.");
        return {};
    }
    // Use all valid values for the interval. The mean still comes from the regular histogram bins.
    const auto interval = sampleInterval(values);
    reportSampleInterval(interval);
    const double mean = histogram.GetMean();
    return {mean, interval.low - mean, interval.high - mean};
}


//___________________________________________________________________________
void significancetwopercentages(double n1, double N1, double n2, double N2, int events = 1000000)
{
    using namespace counting_statistics_detail;
    for (double count : {n1, N1, n2, N2})
    {
        if (count < 0 || count > std::numeric_limits<int>::max() || std::floor(count) != count)
        {
            Error("significancetwopercentages", "Supply nonnegative integer counts in the range of int.");
            return;
        }
    }
    if (events <= 0 || N1 == 0 || N2 == 0 || n1 > N1 || n2 > N2)
    {
        Error("significancetwopercentages", "Use positive events and totals. Each count must be at most its total.");
        return;
    }

    TH1D difference("hdiff", "", 1000, -1, 1);
    const int trials1 = static_cast<int>(N1);
    const int trials2 = static_cast<int>(N2);
    // Compare the two ratios by cross multiplication so exact ties stay separate.
    int below = 0;
    int above = 0;
    std::vector<double> values;
    values.reserve(events);
    double sum = 0;
    for (int i = 0; i < events; ++i)
    {
        const long long first = gRandom->Binomial(trials1, n1 / N1);
        const long long second = gRandom->Binomial(trials2, n2 / N2);
        const long long numerator = first * trials2 - second * trials1;
        below += numerator < 0;
        above += numerator > 0;
        const double value = numerator / (N1 * N2);
        values.push_back(value);
        sum += value;
        // ROOT excludes the upper edge. Move +1 into the last bin only for the plot.
        difference.Fill(value == 1.0 ? 1.0 - std::numeric_limits<double>::epsilon() : value);
    }

    const auto interval = sampleInterval(values);
    auto *canvas = makeCanvas("diff");
    canvas->SetLogy();
    drawHistogram(difference, "difference");
    canvas->Update();

    const double mean = sum / events;
    const double mode = difference.GetBinCenter(difference.GetMaximumBin());
    const double width = interval.high - interval.low;
    std::cout << "Mean difference = " << mean * 100 << "%, lower offset = " << (interval.low - mean) * 100
        << "%, upper offset = " << (interval.high - mean) * 100 << "%\n";
    reportSampleInterval(interval, true);
    std::cout << "Interval width = " << width * 100 << "%\n"
        << "Peak bin center = " << mode * 100 << "%, peak / width = ";
    if (width > 0)
    {
        std::cout << mode / width << '\n';
    }
    else
    {
        std::cout << "undefined\n";
    }
    std::cout << "Below zero = " << 100.0 * below / events << "%, equal to zero = " << 100.0 * (events - below - above) / events
        << "%, above zero = " << 100.0 * above / events << "%\n";
}


//___________________________________________________________________________
void AcceptanceScaling()
{
    using namespace counting_statistics_detail;
    constexpr double initialBackground = 0.0281;
    constexpr double threshold = 3.0;
    double reference = 0;
    TGraph gain;
    // For background b, find the first integer n >= b with Z = sqrt(2 * (n * ln(n / b) - n + b)) > 3.
    // The gain compares the required excess per unit of acceptance with the excess at scale 1.
    for (int scale = 1; scale <= 1000; ++scale)
    {
        const double background = scale * initialBackground;
        int observed = static_cast<int>(std::ceil(background));
        while (deviation(observed, background) <= threshold)
        {
            ++observed;
        }
        const double signal = (observed - background) / scale;
        if (scale == 1)
        {
            reference = signal;
        }
        gain.SetPoint(scale - 1, scale, reference / signal);
    }

    auto *canvas = makeCanvas("CScale", 0);
    canvas->SetTopMargin(0.05);
    canvas->SetGrid();
    gain.SetTitle("");
    gain.GetYaxis()->SetTitle("sensitivity gain");
    gain.GetXaxis()->SetTitle("acceptance scale factor");
    gain.GetYaxis()->SetTitleOffset(1.6);
    gain.SetLineWidth(2);
    gain.DrawClone("AL");

    canvas->SaveAs("Scale.png");
    canvas->SaveAs("Scale.pdf");
    canvas->SaveAs("Scale.root");
}
