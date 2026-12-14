# Histogram bin edges

Set up ROOT 6 so that `root-config` is on your path. Use a compatible C++ compiler and GNU Make.

```sh
make
./histogram_tests
./logBinning
```

`histogram_tests` writes a `TH1D` named `h1` to `histogram.root`. It replaces an existing file with that name.
The first bin goes from 0 to 5. Nine more bins have a width of 10. The program fills the histogram with 10,000 Gaussian samples.
If the program cannot create the file, it prints an error message and returns 1.

`logBinning` prints the 22 edges of 21 logarithmic bins from 0.1 to 1000. It does not change the histogram.
To change the range or the number of bins, edit `StartValue`, `StopValue` and `nLogBins` in [logBinning.cc](logBinning.cc) and run `make` again.
Use positive limits with `StopValue` greater than `StartValue` and a positive bin count.
Run `make clean` to remove the executables.
