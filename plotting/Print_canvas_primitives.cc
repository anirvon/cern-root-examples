/**
List the objects on a ROOT canvas and inspect the graphs on its pads.
By default, read canvas c from data_samples/comparison.root.

./Print_canvas_primitives
./Print_canvas_primitives data_samples/comparison.root c
*/

#include <TCanvas.h>
#include <TFile.h>
#include <TGraph.h>
#include <TList.h>
#include <TMultiGraph.h>
#include <TPad.h>
#include <TROOT.h>

#include <iostream>
#include <memory>


//___________________________________________________________________________
int main(int argc, char* argv[])
{
    if (argc > 3)
    {
        std::cerr << "Usage: " << argv[0] << " [file.root [canvas-name]]\n";
        return 1;
    }

    // Open the two-pad sample unless the user specifies a different input.
    gROOT->SetBatch(true);
    const char *fileName = argc > 1 ? argv[1] : "data_samples/comparison.root";
    const char *canvasName = argc > 2 ? argv[2] : "c";
    std::unique_ptr<TFile> f(TFile::Open(fileName, "READ"));
    if (!f || f->IsZombie() || !f->IsOpen())
    {
        std::cerr << "Cannot open " << fileName << ".\n";
        return 1;
    }
    std::cout << "Opened " << f->GetName() << " in READ mode." << std::endl;

    TCanvas *c = nullptr;
    f->GetObject(canvasName, c);
    if (!c || !c->GetListOfPrimitives())
    {
        std::cerr << "Cannot read canvas " << canvasName << " from " << fileName << ".\n";
        return 2;
    }

    //___________________________________________________________________________
    // c->Print("canvas.ps");                         // Save the canvas as a PostScript file.
    // TList *primitives = c->GetListOfPrimitives();  // You can loop over the objects in this list.
    // https://root.cern.ch/doc/master/classTList.html
    std::cout << "\n\nListing all objects in canvas...\n";
    c->GetListOfPrimitives()->ls();

    //___________________________________________________________________________
    // The two-pad example stores the graphs on the top pad and the ratios on the bottom pad.
    // https://root-forum.cern.ch/t/error-fitting-histo-from-a-canvas/15097/4
    TPad *pad0 = dynamic_cast<TPad *>(c->FindObject("pad0"));
    TPad *pad1 = dynamic_cast<TPad *>(c->FindObject("pad1"));

    if (pad0)
    {
        std::cout << "\n\nListing objects in the top pad...\n";
        pad0->GetListOfPrimitives()->ls();

        std::cout << "\n\nFinding TGraph model_a in the top pad...\n";
        TGraph *model_a = dynamic_cast<TGraph *>(pad0->GetPrimitive("model_a"));
        if (model_a == nullptr)
        {
            std::cerr << "WARNING: model_a was not found.\n";
        }
        else
        {
            std::cout << "INFO: model_a was found.\n";
        }

        std::cout << "\n\nFinding TMultiGraph samples in the top pad...\n";
        TMultiGraph *samples = dynamic_cast<TMultiGraph *>(pad0->GetPrimitive("samples"));
        if (samples == nullptr)
        {
            std::cerr << "WARNING: samples was not found.\n";
        }
        else
        {
            std::cout << "INFO: samples was found.\n";
        }
    }
    else
    {
        std::cerr << "WARNING: pad0 was not found.\n";
    }

    if (pad1)
    {
        std::cout << "\n\nListing objects in the bottom pad...\n";
        pad1->GetListOfPrimitives()->ls();
    }
    else
    {
        std::cerr << "WARNING: pad1 was not found.\n";
    }

    std::cout << "\nExiting...\n";
    return 0;
}
