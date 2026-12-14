// Create and save a ROOT histogram with variable bin widths.

#include <TFile.h>
#include <TH1D.h>
#include <TRandom.h>

#include <iostream>
#include <vector>



//__________________________________________________________________________________________________________________________
int main()
{
    // Create the histogram with variable bin widths
    TFile file("histogram.root", "RECREATE");
    if (file.IsZombie())
    {
        std::cerr << "Cannot create histogram.root.\n";
        return 1;
    }

    /// Define the bin edges
    // The first bin has width 5. Each subsequent bin has width 10.
    //std::vector<double> binEdges = {0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95};

    std::vector<double> binEdges{0, 5}; // First and second bin edges
    constexpr int bin_width = 10;
    for (int edge = 15; edge <= 95; edge = edge + bin_width) // Subsequent bin edges, increasing by bin_width each time
    {
        binEdges.push_back(edge);
    }


    // Number of bins is one less than the number of edges
    const int nBins = static_cast<int>(binEdges.size()) - 1;
    TH1D h1("h1", "Variable Bin Width Histogram", nBins, binEdges.data());

    for (int i = 0; i < 10000; ++i)
    {
        h1.Fill(gRandom->Gaus(20, 5));
    }

    file.Write();
    std::cout << "Saved histogram h1 to histogram.root.\n";
    return 0;
}
