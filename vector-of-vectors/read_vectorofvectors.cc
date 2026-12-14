#include <TFile.h>
#include <TInterpreter.h>
#include <TString.h>
#include <TTree.h>

#include <iostream>
#include <vector>


//___________________________________________________________________________
// Read a scalar, a vector and a vector of vectors from a ROOT tree.
int main(int argc, char *argv[])
{
    // Make the nested STL container type known to ROOT.
    gInterpreter->GenerateDictionary("vector<vector<double>>");

    TFile file("example_saved_VoV.root", "READ");
    if (file.IsZombie())
    {
        std::cerr << "Cannot open example_saved_VoV.root. Run the generator first.\n";
        return 1;
    }

    TTree *tree = dynamic_cast<TTree *>(file.Get("tree"));
    if (!tree)
    {
        std::cerr << "Cannot find a TTree named 'tree' in example_saved_VoV.root.\n";
        return 1;
    }

    double example_double = 0.0;
    std::vector<double> *example_vec_double = nullptr;
    std::vector<std::vector<double>> *example_vecOfVec_double = nullptr;

    // Use the tree and branch types from generate_vectorofvectors.cc.
    tree->SetBranchAddress("example_double",          &example_double);
    tree->SetBranchAddress("example_vec_double",      &example_vec_double);
    tree->SetBranchAddress("example_vecOfVec_double", &example_vecOfVec_double);

    const Long64_t nEntries = tree->GetEntries();
    std::cout << "\nReading " << nEntries << " entries in file " << file.GetName() << ": \n\n";


    for (Long64_t iEntry = 0; iEntry < nEntries; ++iEntry)
    {
        tree->GetEntry(iEntry);

        std::cout << "Entry "                                  << Form("%4lld", static_cast<long long>(iEntry))
                  << ": example_double = "                     << Form("%.6f", example_double)
                  << ", example_vec_double size = "            << example_vec_double->size()
                  << ", example_vecOfVec_double outer size = " << example_vecOfVec_double->size();
        std::cout << ", first vector value = " << Form("%.6f", example_vec_double->at(0));
        std::cout << ", first nested value = " << Form("%.6f", example_vecOfVec_double->at(0).at(0));
        std::cout << std::endl;
    }

    return 0;
}
