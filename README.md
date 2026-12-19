# CERN ROOT examples

These C++ and Python examples show how to use ROOT 6 for data analysis.
Use the [sample ROOT files](plotting/data_samples/) to run the plotting examples immediately after the build.
All sample data are synthetic. The other examples generate their own data or use values from the command line.

| Directory | Example |
| --- | --- |
| [Histogram binning](histogram-binning/) | Fill a histogram with unequal bin widths and calculate logarithmic bin edges. |
| [Vector of vectors](vector-of-vectors/) | Write a vector of vectors to a `TTree` and read it back. |
| [Plotting](plotting/) | Export histograms with C++ and PyROOT and list the objects on a saved canvas. |
| [Linear solvers](linear-solvers/) | Compare Gaussian elimination with singular value decomposition in ROOT. |
| [Counting statistics](statistics_sigma/) | Calculate Poisson limits and significance in Python and compare them with a ROOT macro. |

## Build and run the C++ examples

Use GNU Make and a ROOT 6 installation built for C++17 or later.
Activate ROOT in the same environment as your compiler. In WSL, use the Linux installation of ROOT.
Check the version and build all eight programs from the repository root.

```bash
root-config --version
make
cd histogram-binning
./histogram_tests
./logBinning
```

For a parallel build, use `make -j4` or `make -j8` to run up to four or eight jobs at a time.
Each C++ example directory has its own Makefile. You can copy a directory and run `make` in it without the rest of the repository.
Run each example from its own directory. The guide in each directory lists the commands and output files.
Use `make clean` in the repository root to remove the programs. This leaves generated data and plots in place.

## Run the ROOT statistics macro

[counting_statistics.C](statistics_sigma/counting_statistics.C) is a ROOT 6 macro. It has no `main()` function.
The example Makefiles build programs from `.cc` files. ROOT runs the `.C` macro directly.
To call `counting_statistics(10000)`, run this command from the repository root.

```bash
root -l -b -q 'statistics_sigma/counting_statistics.C(10000)'
```

ROOT writes the plots to the current directory. See the [statistics guide](statistics_sigma/README.md#run-the-root-macro) to call the other functions.

## Run the Python statistics script

From the repository root, run these commands with Python 3.10 or later.
Both commands use only the standard library.

```bash
python3 statistics_sigma/poisson_sig.py 0 0.22 --method fc
python3 statistics_sigma/poisson_sig.py onoff 12 40 --alpha 0.1
```

The [statistics guide](statistics_sigma/README.md) explains the optional packages, the ROOT macro and the limits of the approximations.

## Run the tests

Use Python 3.10 or later and ROOT 6.28 or later for the full test suite.
Use the same ROOT installation for C++ and PyROOT. The tests use [Python context managers for ROOT files](https://root.cern/doc/v628/release-notes.html).
Activate ROOT and a compatible Python environment. Run these commands from the repository root.

```bash
root-config --version
python3 -c "import ROOT; print(ROOT.gROOT.GetVersion())"
python3 -m pip install -r statistics_sigma/requirements.txt
make -j8 check
```

Check that the two ROOT version numbers agree. The requirements file installs NumPy and SciPy for the statistics tests
and Matplotlib for the optional Python plots. The tests use temporary directories for the data files, dictionaries and plots.
If NumPy or SciPy is missing, the test runner skips the tests that need it. Check the summary for skipped tests.

To run only the Python statistics tests without ROOT, use this command.

```bash
python3 -m unittest discover -s tests -p 'test_statistics.py' -v
```

The examples were tested on Ubuntu in WSL with ROOT 6.30.02 and 6.30.06, GNU Make 4.3 and Python 3.10.
The plot tests need PNG support. Some ROOT builds use external image libraries.
If ROOT cannot load `libASImage.so`, run `ldd "$(root-config --libdir)/libASImage.so"` to find the missing libraries.
On Ubuntu 22.04, the `libafterimage0` package supplies `libAfterImage.so.0` and `libAfterBase.so.0`.

## License

The [MIT License](LICENSE) applies to Anirvan Shukla’s original contributions.
The [vector generator](vector-of-vectors/README.md) credits a third-party example that has no stated license.
