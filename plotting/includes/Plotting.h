#pragma once

#include <TAxis.h>
#include <TCanvas.h>
#include <TH1.h>
#include <TH2D.h>
#include <TLine.h>
#include <TStyle.h>
#include <TVirtualPad.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>


namespace UtilitiesPlotting
{
    //___________________________________________________________________________
    inline void RedrawBorderXY(bool isXLinear = true, bool isYLinear = false)
    {
        gPad->Update();
        gPad->RedrawAxis();

        // ROOT stores the limits of a logarithmic axis as base-10 logarithms.
        const double xmin = isXLinear ? gPad->GetUxmin() : std::pow(10.0, gPad->GetUxmin());
        const double xmax = isXLinear ? gPad->GetUxmax() : std::pow(10.0, gPad->GetUxmax());
        const double ymin = isYLinear ? gPad->GetUymin() : std::pow(10.0, gPad->GetUymin());
        const double ymax = isYLinear ? gPad->GetUymax() : std::pow(10.0, gPad->GetUymax());

        TLine line;
        line.SetLineWidth(3);
        line.DrawLine(xmin, ymin, xmax, ymin); // Bottom edge
        line.DrawLine(xmin, ymin, xmin, ymax); // Left edge
        line.DrawLine(xmin, ymax, xmax, ymax); // Top edge
        line.DrawLine(xmax, ymin, xmax, ymax); // Right edge
    }


    //___________________________________________________________________________
    inline void Print1DHist(
        const TH1 *h1,
        const std::string &filepath,
        const std::string &name,
        bool titleOn = false,
        int RebinX = 1,
        bool logY = true,
        double y_axis_min = 1,
        double y_axis_max = 0,
        double x_axis_min = 0,
        double x_axis_max = 0,
        const std::string &YAxisTitle = "Counts")
    {
        if (!h1)
        {
            std::cerr << "[WARNING] Print1DHist received a null histogram." << std::endl;
            return;
        }
        if (h1->GetDimension() != 1)
        {
            std::cerr << "[WARNING] Print1DHist expected one dimension. Received " << h1->GetDimension() << "." << std::endl;
            return;
        }

        // Clone the histogram to preserve its numeric type and attached functions.
        std::unique_ptr<TH1> h(static_cast<TH1 *>(h1->Clone()));
        h->SetDirectory(nullptr);

        TCanvas c1("c1", "c1", 1600, 1600);
        gStyle->SetOptStat("e"); // Show the number of entries in the statistics box.
        c1.SetGridx(1);
        c1.SetGridy(1);
        c1.SetLogy(logY);
        c1.SetTopMargin(titleOn ? 0.08 : 0.04); // Leave more space for the title.
        c1.SetBottomMargin(0.1);
        c1.SetRightMargin(0.05);
        c1.SetLeftMargin(0.1);

        if (titleOn)
        {
            gStyle->SetTitleX(0.5);
            gStyle->SetTitleAlign(23);
            gStyle->SetTitleBorderSize(0);
        }

        h->GetYaxis()->SetTitle(YAxisTitle.c_str());
        h->GetXaxis()->SetTitleOffset(1.3);
        h->GetYaxis()->SetTitleOffset(1.3);
        if (RebinX > 1)
        {
            h->Rebin(RebinX);
        }

        h->SetLineWidth(3);
        h->SetMinimum(y_axis_min);
        if (y_axis_max > 0)
        {
            h->SetMaximum(y_axis_max);
        }
        if (x_axis_max != x_axis_min)
        {
            h->SetAxisRange(x_axis_min, x_axis_max, "X");
        }

        h->Draw(); // Use "HIST CP" for a smooth curve with markers.
        RedrawBorderXY(true, !logY);
        c1.Update();

        const std::string filename = filepath + name + h->GetName() + ".png";
        c1.SaveAs(filename.c_str());
    }


    //___________________________________________________________________________
    inline void Print2DHist(
        const TH2D *h1,
        const std::string &filepath,
        const std::string &name,
        bool titleOn = false,
        int RebinX = 1,
        int RebinY = 1,
        bool IsLogX = true,
        bool IsLogY = true,
        bool IsLogZ = true,
        double x_axis_min = 0,
        double x_axis_max = 0,
        double y_axis_min = 0,
        double y_axis_max = 0,
        double z_axis_min = 0,
        double z_axis_max = 0,
        const std::string &ZAxisTitle = "Counts",
        bool printText = false)
    {
        if (!h1)
        {
            std::cerr << "[WARNING] Print2DHist received a null histogram." << std::endl;
            return;
        }

        std::unique_ptr<TH2D> h(static_cast<TH2D *>(h1->Clone()));
        h->SetDirectory(nullptr);

        TCanvas c1("c1", "c1", 1600, 1600);
        gStyle->SetOptStat(0); // Hide the statistics box.
        c1.SetGridx(1);
        c1.SetGridy(1);
        c1.SetLogx(IsLogX);
        c1.SetLogy(IsLogY);
        c1.SetLogz(IsLogZ);
        c1.SetTopMargin(titleOn ? 0.08 : 0.03); // Leave more space for the title.
        c1.SetBottomMargin(0.10);
        c1.SetRightMargin(0.15);
        c1.SetLeftMargin(0.1);

        if (titleOn)
        {
            gStyle->SetTitleX(0.5);
            gStyle->SetTitleAlign(23);
            gStyle->SetTitleBorderSize(0);
        }

        h->GetXaxis()->SetTitleOffset(1.3);
        h->GetYaxis()->SetTitleOffset(1.3);
        h->GetZaxis()->SetTitle(ZAxisTitle.c_str());
        if (RebinX > 1)
        {
            h->RebinX(RebinX);
        }
        if (RebinY > 1)
        {
            h->RebinY(RebinY);
        }

        if (x_axis_max != x_axis_min)
        {
            h->SetAxisRange(x_axis_min, x_axis_max, "X");
        }
        if (y_axis_max != y_axis_min)
        {
            h->SetAxisRange(y_axis_min, y_axis_max, "Y");
        }
        if (z_axis_min != z_axis_max)
        {
            h->SetMinimum(z_axis_min);
            h->SetMaximum(z_axis_max);
        }

        if (printText)
        {
            gStyle->SetPaintTextFormat("4.2f"); // Use "5.3f" for three decimal places.
            h->SetMarkerSize(1.4);
            h->Draw("colz TEXT01"); // Use "colz TEXT89" to rotate the text by 89 degrees.
        }
        else
        {
            h->Draw("colz"); // Use "colz TEXT" to show horizontal bin values.
        }
        RedrawBorderXY(!IsLogX, !IsLogY);
        c1.Update();

        const std::string filename = filepath + name + h->GetName() + ".png";
        c1.SaveAs(filename.c_str());
    }
} // namespace UtilitiesPlotting
