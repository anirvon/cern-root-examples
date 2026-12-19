# Counting statistics with ROOT and Python

Use [counting_statistics.C](counting_statistics.C) to study simulated counts and cross sections in ROOT 6.
Use [poisson_sig.py](poisson_sig.py) to calculate limits and compare the approximations with exact counting tests.
The macro uses the Gauss integrator in MathCore. It does not need GSL or MathMore.

## Run the ROOT macro

The uppercase `.C` identifies a ROOT macro in this project. ROOT calls `counting_statistics(int events)` directly.
The file has no `main()` function. You can run it without `make`.

Start in the repository root with ROOT 6 on your path.

```bash
cd statistics_sigma
root -l
```

At the ROOT prompt, load the macro once. Call the functions that you need.

```text
root [0] .L counting_statistics.C
root [1] gRandom->SetSeed(42)
root [2] poisson(100000, 12, 40, 0.1)
root [3] cleandsigmaerror(50, 2, 0.1, 0.01, 1e5, 40, 2e4, 6)
root [4] .q
```

Omit the final semicolon to see a return value. Use the same seed and call order to repeat a simulation.
The macro saves each canvas in the current directory. It replaces files with the same names.
For invalid input, the macro prints a ROOT error. Functions that return a vector give an empty vector on error.

From `statistics_sigma/`, run `counting_statistics` directly in batch mode.

```bash
root -l -b -q 'counting_statistics.C(10000)'
```

To call another function in batch mode, load the macro first.

```bash
root -l -b -q -e '.L counting_statistics.C' -e 'poisson(100000, 12, 40, 0.1)'
```

## ROOT functions

| Example call | Result |
| --- | --- |
| `counting_statistics(10000)` | Draw 50 bins with a Gaussian signal and a uniform background. Save `cl`, `sb_histo` and `ff` in PNG, EPS and ROOT formats. |
| `poisson(100000, 12, 40, 0.1)` | Simulate the observed count and a control count. Print the ratio of the signal mean to its RMS. Save `poisson` in PNG, EPS and ROOT formats. |
| `calculateconfidenceinterval(graph, 0, 10)` | Sample a nonnegative `TGraph` at 1,000 equal bin centers. Return the left and right edges of the shortest interval with at least 68.3% of the weight. |
| `dsigmaerror(50, 2, 0.1, 0.8, 1e5, 2e4, 40, 6)` | Estimate the differential cross section and its errors. Save `dsigma` in PNG, EPS and ROOT formats. |
| `cleandsigmaerror(50, 2, 0.1, 0.01, 1e5, 40, 2e4, 6)` | Apply an interaction probability correction. Return the mean and two signed offsets. |
| `significancetwopercentages(30, 200, 18, 210, 100000)` | Simulate two binomial fractions. Show their difference and count results below, equal to and above zero. |
| `AcceptanceScaling()` | Calculate the sensitivity gain for acceptance factors from 1 to 1,000. Save `Scale` in PNG, PDF and ROOT formats. |

### Cross sections

The two functions take the trigger cross section and its standard uncertainty first.
The last argument sets the number of trials. The default is 100,000.
**Check the order of the four counts.** It differs between the two functions.

```cpp
dsigmaerror(sigmatrig, sigmatrigerror, pbin, normalization, Nin, Nout, dnin, dnout, events)
cleandsigmaerror(sigmatrig, sigmatrigerror, pint, pinterror, Nin, dnin, Nout, dnout, events)
```

- `Nin` and `Nout` are the total counts with the target in and out. `dnin` and `dnout` are the counts in one bin.
- `dsigmaerror` calculates `sigmatrig × (dnin − normalization × dnout) / ((Nin − normalization × Nout) × pbin)`.
    It calculates the local peak centroid from the bin with the most entries and its immediate neighbors.
    Each bin center has a weight equal to its count. At an edge, only one neighbor contributes.
    The function returns `{centroid, centroid − low, high − centroid}`.
- `cleandsigmaerror` calculates `sigmatrig × (dnin / Nin − pint × dnout / Nout) / (1 − pint)`.
    It returns `{mean, low − mean, high − mean}`. Use positive totals and an interaction probability `0 ≤ pint < 1`.

The macro samples the counts independently from Poisson distributions. It uses Gaussian distributions for the trigger cross section
and the interaction probability. Each function needs a positive nominal cross section to set the histogram range.
The functions skip trials with zero denominators or nonfinite results. They set negative cross sections to zero.

`cleandsigmaerror` rejects each probability draw outside `0 ≤ p < 1`. It reports the rejected count and its percentage of all trials.
It does not replace rejected draws. The retained probabilities follow a truncated Gaussian distribution.
Near either boundary, the mean and standard deviation of the retained draws can differ from the input values.
The macro prints a trial report only if it skips trials or some values fall outside the histogram range.
`dsigmaerror` reports the pilot and final samples separately.

### Shortest intervals

`dsigmaerror`, `cleandsigmaerror` and `significancetwopercentages` sort the valid simulated values.
They include values outside the plot range. `dsigmaerror` uses only the final sample.
For `N` values, the functions select the shortest interval that contains at least `ceil(683 × N / 1000)` values.
If two intervals have the same minimum width, the functions use the first one in the sorted sample.

Both endpoints count. For example, the shortest interval for `0, 1, 1, 1, 1, 1, 1, 1` is `[1, 1]`.
It contains seven of eight values (87.5%). The macro reports this fraction even when the width is zero.
The fraction describes the sample. It does not guarantee 68.3% confidence coverage for an unknown parameter.

`calculateconfidenceinterval` uses a graph. It evaluates the graph at 1,000 bin centers and selects consecutive bins
with at least 68.3% of the total weight. It returns the bin edges and excludes the upper edge.

### How to interpret the results

- `counting_statistics` assigns events 1, 11, 21 and so on to a Gaussian signal with mean 3 and standard deviation 0.3.
    The background is uniform from 0 to 10. The model uses `b = 0.9 × events / 50` per bin.
    For 11 events the loop generates 9 background events. The model expects 9.9 in total.
    For an observed count n and expected background b, the macro uses the unsigned value
    `Z = √(2 × (n ln(n/b) − n + b))`. At n = 0 it uses `√(2b)`.
    The confidence level is the Gaussian probability between −Z and +Z. A deficit can give a high value.
    Use `bins` for signed results and exact Poisson tails.
- `AcceptanceScaling` uses `b = 0.0281 × scale` for each integer scale from 1 to 1,000.
    Start at the first integer at or above b. Find the smallest count n for which the formula above gives `Z > 3`.
    The required excess per unit of acceptance is `(n − b) / scale`. Divide the value at scale 1 by the value at the selected scale to get the gain.
    The approximation can overstate the significance at low counts. Compare it with `discovery`.
- `poisson` subtracts the control count times the exposure ratio and sets negative signals to zero.
    Use a positive observed count `NObserved` and a nonnegative control count `Nbkg`.
    The integer part of `2 × NObserved / scale` sets the bin count. Choose a positive scale that gives at least one bin.
    The plot covers `0 ≤ count < 2 × NObserved`. The macro reports any underflow and overflow fractions for each histogram.
    With the default ROOT settings, the clipped signal mean and RMS exclude these entries. The macro reports an undefined ratio if the RMS is zero.
    The ratio of the mean to the RMS is about 2.29 for the example. Use `onoff` to test for an excess.
    The exact binomial test gives 2.87σ for the same inputs.
- The interval endpoints come from the simulated values. The local peak centroid still depends on the histogram bins.
    For the `dsigmaerror` example above, the standard deviation of the centroid was about 0.0038 across 20 seeds
    with 100,000 trials per pass. This is about 10% of each reported error.
    With the default ROOT settings, the mean in `cleandsigmaerror` excludes values outside the histogram range.
    The Python cross-section commands keep negative values unless you specify `--clip`.

## Check a Feldman–Cousins upper limit

For zero candidates and a known background of 0.22, use the ROOT class directly.
You do not need to load the macro.

```text
root [0] TFeldmanCousins fc(0.95);
root [1] fc.CalculateUpperLimit(0, 0.22)
(double) 2.8750000
```

With ROOT 6.30.06 the scan gives 2.875 at 95% confidence. The Python command
`python3 poisson_sig.py 0 0.22 --method fc` gives 2.8725.
For zero signal, the Python calculation includes all counts tied at the maximum likelihood ratio.

With uncertain background, Python ranks counts on a finite grid. The grid extends at least eight Poisson standard deviations
beyond the range of the means used in the numerical integration, down to a minimum count of zero.
The program also ranks the observed count if it lies outside the grid. A large deficit can still qualify.

The adaptive search can miss a gap or a region narrower than `1e-10 × max(1, s)`, where `s` is the signal mean.
For 230 of the 1,680 entries in [Tables II–IX](https://arxiv.org/pdf/physics/9711021), the calculated upper limit is more than 0.01 below the published value.
The authors increased selected upper limits to prevent them from rising as the background increased.

### Disconnected signal regions

The command `python3 poisson_sig.py 1 10 --cl 95% --method fc` shows the outer limits 0.0000 and 1.6390 in one row.
A note lists each excluded gap, here the range between 1.3461 and 1.6309.
Use `fc_regions(n, b, cl)` for the individual accepted ranges or `fc_interval(n, b, cl)` for the outer limits.

## Python script

Use Python 3.10 or later. You can run the script without ROOT.
To install all optional packages in an active Python environment, run `python3 -m pip install -r requirements.txt` from this directory.
See the [test instructions](../README.md#run-the-tests) to run the Python tests alone or the full suite with PyROOT.

### How to run

Run these commands in the same directory.

```bash
python3 poisson_sig.py 0 0.22        # 0 events observed, background 0.22
python3 poisson_sig.py -h            # list the subcommands
python3 poisson_sig.py onoff -h      # the arguments of one subcommand
```

- The first word picks a subcommand. A command that starts with a number runs `limit`, so `python3 poisson_sig.py 0 0.22` is `python3 poisson_sig.py limit 0 0.22`.
- The commands `limit`, `onoff`, `discovery` and `bins --counts` use the standard library. Install NumPy for `xsec`, `xsec-clean` and `bins --demo`. Install NumPy and SciPy for `twoprop`. Install Matplotlib for `--plot`.
- To run the script from the repository root, use `python3 statistics_sigma/poisson_sig.py 0 0.22`.
- Monte Carlo runs use a fixed seed (`--seed 1`), so they repeat exactly. Plots are written only with `--plot FILE`, for example `--plot cl.png`.
- For `--cl`, `--power` and `--interval`, the inputs `0.95`, `95` and `95%` are equivalent. Use `1%` for a fraction of 0.01.

### Subcommands

| Subcommand | Macro function | What it gives |
| --- | --- | --- |
| `limit` | none (ROOT's `TFeldmanCousins`) | limits on the signal, significance of an excess, signal needed for 1–5σ |
| `onoff` | `poisson` | significance when the background is counted in a control region |
| `discovery` | `AcceptanceScaling` | events needed for a Zσ excess, and the gain from a larger acceptance |
| `bins` | `counting_statistics` | significance of each bin of a histogram |
| `xsec` | `dsigmaerror` | differential cross section with Monte Carlo errors |
| `xsec-clean` | `cleandsigmaerror` | the same with the interaction-probability correction |
| `twoprop` | `significancetwopercentages` | difference of two percentages, and a test of whether they differ |

Use these commands to compare the Python and ROOT results.

```bash
# poisson(100000, 12, 40, 0.1)
python3 poisson_sig.py onoff 12 40 --alpha 0.1
# dsigmaerror(50, 2, 0.1, 0.8, 1e5, 2e4, 40, 6)
python3 poisson_sig.py xsec --sigma-trig 50 --sigma-trig-err 2 --pbin 0.1 --norm 0.8 --n-in 1e5 --n-out 2e4 --dn-in 40 --dn-out 6
# cleandsigmaerror(50, 2, 0.1, 0.01, 1e5, 40, 2e4, 6)
python3 poisson_sig.py xsec-clean --sigma-trig 50 --sigma-trig-err 2 --pint 0.1 --pint-err 0.01 --n-in 1e5 --n-out 2e4 --dn-in 40 --dn-out 6
# significancetwopercentages(30, 200, 18, 210)
python3 poisson_sig.py twoprop 30 200 18 210
# AcceptanceScaling()
python3 poisson_sig.py discovery 0.0281 --z 3 --plot Scale.png
# counting_statistics(10000)
python3 poisson_sig.py bins --demo 10000 --plot cl.png
```

The Python commands use named options. For example, `--n-in` sets `totalIn` and `--dn-in` sets `binIn`. You can give the options in any order.

### `limit`

```bash
python3 poisson_sig.py N_OBS BACKGROUND [options]
```

`N_OBS` is the number of events observed (signal candidates, background included). `BACKGROUND` is the expected number of background events.

| Option | What it does | Default |
| --- | --- | --- |
| `--cl 0.9`, `--cl 90` or `--cl 90%` | confidence level of the limits | 0.95 |
| `--method fc` | show one method only: `fc`, `neyman` or `cls` | `all` |
| `--sensitivity` | add the average upper limit of background-only experiments | off |
| `--bkg-err 0.05` or `--bkg-err 20%` | Gaussian uncertainty of the background, absolute or relative | none |
| `--power 0.9` | the second "chance" column of the last table | 0.95 |
| `--plot reach.png` | save a picture of the last table (see below) | none |

The command `python3 poisson_sig.py 0 0.22` gives these tables. The example omits the notes below the tables.

```
Poisson counting experiment, background known exactly
+------------------------+-------+
| Input                  | Value |
+------------------------+-------+
| observed events  n     |     0 |
| expected background  b |  0.22 |
| confidence level  CL   |   95% |
+------------------------+-------+

Limits at 95% CL on the signal s = true mean number of signal events (background not included)
+----------------------------------+---------+---------+-------------------------------------+
| Method                           | s lower | s upper | Meaning                             |
+----------------------------------+---------+---------+-------------------------------------+
| Feldman-Cousins (recommended)    |  0.0000 |  2.8725 | upper limit: s = 0 allowed          |
| Classical Neyman, bkg subtracted |       - |  2.7757 | upper limit only (one-sided method) |
| CLs = Bayesian, flat prior       |       - |  2.9957 | upper limit only (one-sided method) |
+----------------------------------+---------+---------+-------------------------------------+

Significance of an excess over background
+-------------------------------+--------------------------+
| Quantity                      | Value                    |
+-------------------------------+--------------------------+
| p-value  P(N >= 0 | b = 0.22) | 1.0000                   |
| significance                  | none (n <= b, no excess) |
+-------------------------------+--------------------------+

Signal needed for a 1-5 sigma excess over b = 0.22
+------------------------+----------------------------------------+-----------------------------------------+
|                        |     To claim it, you must observe      |       A true signal s does so in        |
| Goal                   |    Events |                which gives | 50% of experiments | 95% of experiments |
+------------------------+-----------+----------------------------+--------------------+--------------------+
| 1 sigma (p < 0.159)    | 2 or more |    p = 0.0209 (2.03 sigma) |         s = 1.4583 |         s = 4.5239 |
| 2 sigma (p < 0.0228)   | 2 or more |    p = 0.0209 (2.03 sigma) |         s = 1.4583 |         s = 4.5239 |
| 3 sigma (p < 0.00135)  | 4 or more | p = 8.191e-05 (3.77 sigma) |         s = 3.4521 |         s = 7.5337 |
| 4 sigma (p < 3.17e-05) | 5 or more | p = 3.577e-06 (4.49 sigma) |         s = 4.4509 |         s = 8.9335 |
| 5 sigma (p < 2.87e-07) | 6 or more | p = 1.305e-07 (5.15 sigma) |         s = 5.4502 |        s = 10.2930 |
+------------------------+-----------+----------------------------+--------------------+--------------------+
```

### How to read the tables

The signal s is a mean number of events. It excludes the background.
For zero observed events and a known background of 0.22, the 95% Feldman–Cousins interval runs from 0 to 2.8725.
With a large excess, both edges can be positive. The Neyman and CLs results in this program give only the upper edge.
Use `--sensitivity` to show the average upper limit for experiments with background alone.

The p-value is the probability of observing at least n events if the background is the only source of events.
The significance Z gives the same upper tail probability for a standard normal distribution.
The two-sided confidence level is the probability between −Z and +Z in that distribution.
For example, the probability between −1 and +1 is about 68.27%.

| Goal | p must be below | As odds |
| --- | --- | --- |
| 1σ | 0.159 | 1 in 6 |
| 2σ | 0.0228 | 1 in 44 |
| 3σ | 0.00135 | 1 in 741 |
| 4σ | 3.17 × 10⁻⁵ | 1 in 31,600 |
| 5σ | 2.87 × 10⁻⁷ | 1 in 3.5 million |

At a background of 0.22, the probability of five or more events is 3.58 × 10⁻⁶.
The probability of six or more events is 1.31 × 10⁻⁷. Therefore, six is the smallest count that meets the 5σ threshold.
Because counts are integers, one count can meet more than one threshold. Two events meet both the 1σ and 2σ thresholds here.

The last two columns give the signal mean necessary to reach that count in a specified fraction of experiments.
For the 5σ row, a signal mean of 5.45 gives six or more events in 50% of experiments.
A signal mean of 10.29 gives six or more events in 95% of experiments.
Use `--power` to change the second probability.
Use `--plot reach.png` to plot these probabilities against the signal mean. Goals that require the same count share a curve.

### Other subcommands

- `onoff N_ON N_OFF --alpha A` estimates the background as A × N_OFF. A is the ratio of the two exposures.
    Use the exact binomial test for an excess. The signal-to-error row uses the unclipped signal.
- `discovery B` calculates the count for an excess above the threshold at background B.
    Use `--z` to change the default threshold of 3σ and `--scales` to select acceptance factors.
    The table compares the exact result with the likelihood ratio approximation.
- `bins --counts 4 9 21 --bkg 5` calculates Z in each bin. Supply one background for all bins or one value per bin.
    Use `--demo EVENTS` to simulate the distribution in `counting_statistics`. For 11 events, the program generates two signal events and nine background events.
    It uses the model expectation of 9.9 background events across the 50 bins.
- `xsec` and `xsec-clean` use 100,000 samples by default. Use `--events` to specify at least 100 samples.
    If fewer than 100 usable samples remain, the calculation stops. Increase `--events` and check the input uncertainties.
    Use a finite, nonnegative trigger cross section. Use `--interval` to change the default target of approximately 68.27%.
    The program counts every draw at either endpoint and reports the actual fraction inside the shortest interval.
- `xsec-clean` requires `0 ≤ --pint < 1`. It rejects sampled probabilities outside that range without drawing replacements.
    It reports rejected probabilities separately from nonfinite cross sections.
    Add `--legacy-pint` to reproduce the earlier sampling rule, which keeps finite results even when a sampled probability is outside the range.
    Both modes use the same draws for the same seed and inputs. The independent `--clip` option sets negative cross sections to zero.
- `twoprop n1 N1 n2 N2` calculates the distribution of the difference of two proportions.
    Use `--mc` for Monte Carlo sampling. The program also uses sampling when the number of outcome pairs exceeds 4,000,000.
    The offsets are the lower and upper endpoints minus the mean. The program flags a mean outside the interval.
    Use Fisher’s exact test to test equality of the fractions. The simulated fraction below zero answers a different question.
