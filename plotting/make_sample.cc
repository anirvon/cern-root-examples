/**
Generate synthetic ROOT files for the plotting examples.
Run ./make_sample from the plotting directory to create or replace the four files in data_samples/.
*/

#include "includes/SampleCanvas.h"

#include <TFile.h>
#include <TH1D.h>
#include <TH1F.h>
#include <TH2D.h>
#include <TROOT.h>
#include <TRandom3.h>
#include <TString.h>

#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <string>
#include <system_error>


namespace
{
    constexpr int nLayers = 20;


    //___________________________________________________________________________
    bool writeLayers()
    {
        constexpr int fillsPerLayer = 100000;
        TRandom3 random(42);
        for (int i = 0; i < nLayers; ++i)
        {
            // The first and last four layers measure x. The middle layers measure y.
            // Layers 0, 6, 12 and 18 have 400 bins. All other layers have 500 bins.
            const char *axis = (i < 4 || i >= nLayers - 4) ? "x" : "y";
            const int bins = i % 6 == 0 ? 400 : 500;
            TH1F layer(Form("layer_%02d_%s", i, axis), Form("Simulated layer %d;%s;Counts", i, axis), bins, -100, 100);
            for (int j = 0; j < fillsPerLayer; ++j)
            {
                const double position = random.Uniform(-48 - i, 48 + i);
                layer.Fill(position + random.Gaus(0, 5 + 0.2 * i));
            }
            if (layer.Write() <= 0)
            {
                std::cerr << "Cannot write " << layer.GetName() << " to layers.root.\n";
                return false;
            }
        }
        return true;
    }


    //___________________________________________________________________________
    bool writeProtons(bool extended)
    {
        TRandom3 random(extended ? 44 : 43);
        TH2D protons("proton_y_pT", "Simulated protons;y_{cm};p_{T} (GeV/c);Counts", 30, -2, 4, 30, 0, 3);
        TH1D multiplicity("multiplicity", "Simulated events;Protons per event;Events", 15, 0, 15);
        TH2D momentum("momentum_pT", "Simulated protons;p_{lab} (GeV/c);p_{T} (GeV/c);Counts", 10, 150, 160, 30, 0, 3);

        for (int i = 0; i < 50000; ++i)
        {
            const int count = random.Poisson(3);
            if (extended)
            {
                multiplicity.Fill(count);
            }

            for (int j = 0; j < count; ++j)
            {
                const double y = random.Gaus(1, 1);
                const double pT = random.Exp(0.18) + random.Exp(0.18) + random.Exp(0.18);
                protons.Fill(y, pT);

                // The extra map illustrates the file layout. Its laboratory momentum is independent of y and pT.
                // Keep this draw in both samples so the random sequence for later protons stays the same.
                const double pLab = random.Gaus(155, 1.2);
                if (extended)
                {
                    momentum.Fill(pLab, pT);
                }
            }
        }
        return protons.Write() > 0 && (!extended || (multiplicity.Write() > 0 && momentum.Write() > 0));
    }
} // namespace


//___________________________________________________________________________
int main(int argc, char* argv[])
{
    if (argc != 1)
    {
        std::cerr << "Usage: " << argv[0] << " (no arguments)\n";
        return 2;
    }

    gROOT->SetBatch(true);
    std::error_code error;
    std::filesystem::create_directories("data_samples", error);
    if (error)
    {
        std::cerr << "Cannot create data_samples/ (" << error.message() << ").\n";
        return 1;
    }

    for (const std::string name : {"layers.root", "protons.root", "protons_extended.root", "comparison.root"})
    {
        // Keep the directory name out of the file and use reproducible ROOT metadata.
        const std::string path = "data_samples/" + name + "?reproducible=" + name;
        TFile output(path.c_str(), "RECREATE", "Synthetic plotting example");
        if (output.IsZombie() || !output.IsOpen())
        {
            std::cerr << "Cannot create data_samples/" << name << ".\n";
            return 1;
        }

        bool written = false;
        if (name == "layers.root")
        {
            written = writeLayers();
        }
        else if (name == "comparison.root")
        {
            written = writeSampleCanvas(output);
        }
        else
        {
            written = writeProtons(name == "protons_extended.root");
        }

        output.Close();
        if (!written || output.TestBit(TFile::kWriteError))
        {
            std::cerr << "Cannot complete data_samples/" << name << ".\n";
            return 1;
        }
    }
    return 0;
}
