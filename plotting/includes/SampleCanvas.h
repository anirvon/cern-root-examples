// Write a two-pad canvas with simulated cross sections and their ratios to two models.
#pragma once

#include <Rtypes.h>
#include <TAxis.h>
#include <TCanvas.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TLegend.h>
#include <TMultiGraph.h>
#include <TPad.h>

#include <cmath>
#include <initializer_list>


//___________________________________________________________________________
inline bool writeSampleCanvas(TFile &output)
{
    // Print_canvas_primitives looks up pad0 and pad1 by name. Both pads use the same logarithmic energy axis.
    TCanvas canvas("c", "Simulated cross sections", 1200, 1200);
    TPad top("pad0", "Cross sections", 0, 0.4, 1, 1);
    TPad bottom("pad1", "Ratios", 0, 0, 1, 0.4);
    top.SetMargin(0.15, 0.05, 0, 0.066);
    bottom.SetMargin(0.15, 0.05, 0.30, 0);
    top.SetLogy();
    for (TPad *pad : {&top, &bottom})
    {
        pad->SetLogx();
        pad->SetGrid();
        pad->SetTicks();
        pad->Draw();
    }

    //___________________________________________________________________________
    // The multigraph owns the first sample. The upper pad refers directly to the two other local sample graphs.
    TMultiGraph samples("samples", ";T [GeV];#sigma_{prod} [mb]");
    auto *first = new TGraphErrors();
    samples.Add(first);
    TGraphErrors second, third;
    first->SetName("sample_1");
    second.SetName("sample_2");
    third.SetName("sample_3");
    first->SetMarkerStyle(34);
    second.SetMarkerStyle(21);
    third.SetMarkerStyle(20);
    first->SetMarkerColor(kViolet);
    second.SetMarkerColor(kBlue);
    third.SetMarkerColor(kCyan + 1);
    for (TGraphErrors *points : {first, &second, &third})
    {
        points->SetMarkerSize(3);
        points->SetLineColor(points->GetMarkerColor());
        points->SetLineWidth(3);
    }

    //___________________________________________________________________________
    // Match each ratio to its model with the same line style and color.
    TGraph modelA, modelB, ratioA, ratioB;
    modelA.SetName("model_a");
    modelB.SetName("model_b");
    ratioA.SetName("ratio_a");
    ratioB.SetName("ratio_b");
    for (TGraph *curve : {&modelA, &modelB, &ratioA, &ratioB})
    {
        const bool isA = curve == &modelA || curve == &ratioA;
        curve->SetLineWidth(3);
        curve->SetLineStyle(isA ? 9 : 7);
        curve->SetLineColor(isA ? kBlack : kRed);
    }

    //___________________________________________________________________________
    // All values and errors are synthetic. The three vertical errors are 7%, 13% and 8% of the common value at each energy.
    // After scaling the samples, these errors are about 7%, 15.85% and 6.67% of the plotted values.
    constexpr double low = 10;
    constexpr double high = 14000;
    for (int i = 0; i <= 100; ++i)
    {
        const double t = i / 100.0;
        const double energy = low * std::pow(high / low, t);
        const double value = 0.055 * std::pow(120.0, t) * (1 + 3.5 * t * (1 - t));
        if (i % 4 == 2)
        {
            const int point = first->GetN();
            const double a = value / (0.86 + 0.38 * std::exp(-12 * (t - 0.18) * (t - 0.18)));
            const double b = value / (1.08 - 0.33 * t);
            first->SetPoint(point, energy, value);
            first->SetPointError(point, 0, 0.07 * value);
            modelA.SetPoint(point, energy, a);
            modelB.SetPoint(point, energy, b);
            ratioA.SetPoint(point, energy, value / a);
            ratioB.SetPoint(point, energy, value / b);
        }
        if (i % 10 == 5)
        {
            const int point = second.GetN();
            second.SetPoint(point, energy, 0.82 * value);
            second.SetPointError(point, 0, 0.13 * value);
        }
        if (i % 25 == 12)
        {
            const int point = third.GetN();
            third.SetPoint(point, energy, 1.20 * value);
            third.SetPointError(point, 0, 0.08 * value);
        }
    }

    //___________________________________________________________________________
    // The ROOT option "C" joins the simulated points with smooth curves. It does not fit a function to the points.
    top.cd();
    samples.SetMinimum(0.04);
    samples.SetMaximum(10);
    samples.Draw("AP");
    samples.GetXaxis()->SetLimits(low, high);
    samples.GetXaxis()->SetTitleSize(0.06);
    samples.GetXaxis()->SetTitleOffset(0.9);
    samples.GetYaxis()->SetTitleSize(0.10);
    samples.GetYaxis()->SetTitleOffset(0.72);
    samples.GetYaxis()->SetLabelSize(0.06);
    second.Draw("P");
    modelA.Draw("C");
    third.Draw("P");
    modelB.Draw("C");
    TLegend legend(0.65, 0.12, 0.90, 0.55);
    legend.SetBorderSize(0);
    legend.AddEntry(first, "Simulation 1", "p");
    legend.AddEntry(&modelA, "Model A", "l");
    legend.AddEntry(&modelB, "Model B", "l");
    legend.AddEntry(&second, "Simulation 2", "pe");
    legend.AddEntry(&third, "Simulation 3", "pe");
    legend.Draw();

    //___________________________________________________________________________
    // Divide the first sample by each model at the same energies.
    bottom.cd();
    ratioA.SetTitle(";T [GeV];Ratio");
    ratioA.SetMinimum(0.7);
    ratioA.SetMaximum(1.39);
    ratioA.GetXaxis()->SetLimits(low, high);
    ratioA.GetXaxis()->SetTitleSize(0.15);
    ratioA.GetXaxis()->SetTitleOffset(0.9);
    ratioA.GetXaxis()->SetLabelSize(0.086);
    ratioA.GetXaxis()->SetLabelOffset(0.014);
    ratioA.GetYaxis()->SetTitleSize(0.14);
    ratioA.GetYaxis()->SetTitleOffset(0.55);
    ratioA.GetYaxis()->SetLabelSize(0.08);
    ratioA.GetYaxis()->CenterTitle();
    ratioA.Draw("AC");
    ratioB.Draw("C");
    TLegend ratios(0.52, 0.68, 0.93, 0.96);
    ratios.SetBorderSize(0);
    ratios.SetTextSize(0.095);
    ratios.AddEntry(&ratioA, "Sim. 1 / Model A", "l");
    ratios.AddEntry(&ratioB, "Sim. 1 / Model B", "l");
    ratios.Draw();

    canvas.Update();
    return output.WriteObject(&canvas, "c") > 0 && !output.TestBit(TFile::kWriteError);
}
