#!/usr/bin/env python3

'''
Read a proton rapidity and transverse momentum histogram from a ROOT file.
Save the plot as plots/proton_y_pT.png.

Run this example from the plotting directory.
python3 print_proton_y_pT.py data_samples/protons.root
'''


import os
import sys

import ROOT

# Check that a filename was provided
if len(sys.argv) != 2:
    print(f"Usage: python3 {sys.argv[0]} <root_file_name>", file=sys.stderr)
    sys.exit(1)

# Read the ROOT file name from the command line
root_file_name = sys.argv[1]

# Run without opening a window
ROOT.gROOT.SetBatch(True)

# Open the ROOT file. Some versions of PyROOT raise OSError if the file cannot be opened.
try:
    root_file = ROOT.TFile.Open(root_file_name, "READ")
except OSError:
    root_file = None
if not root_file or root_file.IsZombie():
    print(f"Cannot open file '{root_file_name}'.", file=sys.stderr)
    sys.exit(1)

# Create a TCanvas for drawing
canvas = ROOT.TCanvas("canvas", "", 1200, 1200)

ROOT.gStyle.SetOptStat(0)    # Hide the statistics box
canvas.SetTopMargin(0.04)
canvas.SetBottomMargin(0.10)
canvas.SetRightMargin(0.15)
canvas.SetLeftMargin(0.12)

# Retrieve the histogram from the file
hist = root_file.Get("proton_y_pT")
if not hist or not hist.InheritsFrom("TH2"):
    print(f"Cannot find a TH2 histogram 'proton_y_pT' in '{root_file_name}'.", file=sys.stderr)
    sys.exit(1)

# Leave more space at the top for the histogram title
if hist.GetTitle():
    canvas.SetTopMargin(0.08)

# Set the rapidity and transverse momentum ranges
hist.GetXaxis().SetRangeUser(-2.0, 3.0)
hist.GetYaxis().SetRangeUser(0, 1.6)

hist.Draw("COLZ")

hist.GetXaxis().SetTitleOffset(1.4)
hist.GetYaxis().SetTitleOffset(1.6)
hist.GetZaxis().SetTitleOffset(1.3)

# Set the axis title for the counts
hist.GetZaxis().SetTitle("Counts")

# Switch to a logarithmic scale
canvas.SetLogz(1)

os.makedirs("plots", exist_ok=True)
output_filename = "plots/proton_y_pT.png"
canvas.SaveAs(output_filename)
