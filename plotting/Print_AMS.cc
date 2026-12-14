/**
Export one PNG per x or y projection for 20 detector layers.
Read the histograms layer_00_x, layer_04_y and so on from the input file.

Run this example from the plotting directory.
./Print_AMS data_samples/layers.root
*/

#include "includes/Plotting.h"

#include <TFile.h>
#include <TH1.h>
#include <TROOT.h>
#include <TString.h>

#include <array>
#include <filesystem>
#include <iostream>
#include <memory>
#include <system_error>


//___________________________________________________________________________
int main(int argc, char* argv[])
{
    // Check that the user supplied an input file.
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <input.root>\n";
        return 1;
    }

    //___________________________________________________________________________
    // Open the input ROOT file in batch mode.
    gROOT->SetBatch(true);
    std::unique_ptr<TFile> fInfile(TFile::Open(argv[1], "READ"));
    if (!fInfile || fInfile->IsZombie() || !fInfile->IsOpen())
    {
        std::cerr << "Cannot open " << argv[1] << ".\n";
        return 2;
    }
    std::cout << "Opened " << fInfile->GetName() << " in READ mode." << std::endl;

    //___________________________________________________________________________
    // Create the output directory if necessary.
    std::error_code error;
    std::filesystem::create_directories("plots", error);
    if (error)
    {
        std::cerr << "Cannot create plots/ (" << error.message() << ").\n";
        return 2;
    }

    //___________________________________________________________________________
    // Read the available projections for each of the 20 TRD layers.
    constexpr std::array<const char *, 2> vLayerXY = {"x", "y"};
    bool complete = true;
    for (int i = 0; i < 20; ++i)
    {
        bool found = false;
        for (int j = 0; j < static_cast<int>(vLayerXY.size()); ++j)
        {
            const TString name = TString::Format("layer_%02d_%s", i, vLayerXY[j]);
            if (!fInfile->GetKey(name))
            {
                continue; // Some files have only one projection per layer.
            }
            found = true;

            // Both TH1F and TH1D can store a projection.
            TH1 *hist_trd = nullptr;
            fInfile->GetObject(name, hist_trd);
            if (!hist_trd || hist_trd->GetDimension() != 1)
            {
                std::cerr << "Expected a one-dimensional histogram for " << name << " in " << argv[1] << ".\n";
                complete = false;
                continue;
            }

            std::cout << hist_trd->GetName() << " found. Printing..." << std::endl;
            UtilitiesPlotting::Print1DHist(hist_trd, "plots/", "hist_", true, 2);
        }
        if (!found)
        {
            std::cerr << "No histogram for layer " << i << " in " << argv[1] << ".\n";
            complete = false;
        }
    }
    return complete ? 0 : 3;
}
