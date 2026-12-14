/**
Code sample from:
https://gist.github.com/jiafulow/8877081e032158471578

Can also visit:
https://root-forum.cern.ch/t/error-in-ttree-branch-with-a-vector-of-vectors/14883
*/

#include <TFile.h>
#include <TInterpreter.h>
#include <TRandom.h>
#include <TTree.h>

#include <cstdio>
#include <iostream>
#include <vector>


//___________________________________________________________________________
// Write a scalar, a vector and a vector of vectors to a ROOT tree.
int main(int argc, char *argv[])
{
    /// Read: https://root.cern/doc/v608/classTCling.html#afb2e638008b92f684fc08b9b0bca91d8
    gInterpreter->GenerateDictionary("vector<vector<double>>");

    constexpr char fileName[] = "example_saved_VoV.root";
    TFile file(fileName, "RECREATE");
    if (file.IsZombie())
    {
        std::cerr << "Cannot create " << fileName << ".\n";
        return 1;
    }

    constexpr int nSamples = 100;
    double example_double = 0.0;
    std::vector<double> example_vec_double(nSamples);
    std::vector<std::vector<double>> example_vecOfVec_double(nSamples, std::vector<double>(nSamples));

    // The file owns the tree.
    TTree *tree = new TTree("tree", "tree");
    tree->Branch("example_double",          &example_double);
    tree->Branch("example_vec_double",      &example_vec_double);
    tree->Branch("example_vecOfVec_double", &example_vecOfVec_double);

    gRandom->SetSeed(1);
    for (int i = 0; i < nSamples; ++i)
    {
        example_double = gRandom->Rndm();
        for (int j = 0; j < nSamples; ++j)
        {
            example_vec_double[j] = gRandom->Rndm();
            for (int k = 0; k < nSamples; ++k)
            {
                example_vecOfVec_double[j][k] = gRandom->Rndm();
            }
        }

        tree->Fill();

        const double percentage = 100.0 * static_cast<double>(i + 1) / static_cast<double>(nSamples);
        std::printf("\r%5d/%5d (%5.1f%%)", i + 1, nSamples, percentage);
        std::fflush(stdout);
    }

    tree->Write();
    file.Close();
    std::printf("\n\nWrote %d entries to %s.\n", nSamples, fileName);
    return 0;
}
