# Compare Gaussian elimination with ROOT SVD

Use ROOT 6, a C++17 compiler, and GNU Make. Put `root-config` on your path.

```sh
make
./linear_solvers
./linear_solvers 3 true
./linear_solvers 3 true 42
```

The program solves three equations for `x`, `y`, and `z`.

```text
z = m1*x + b1
z = m2*y + b2
y = m3*x + b3
```

By default, the program generates 1,000 sets of slopes and intercepts.
The program prints the seed it passes to ROOT's `TRandom3`.
To repeat a run, use the same test count, a detail flag and the printed seed, as in `./linear_solvers 3 true 42`.
Use a decimal seed from 1 to 4294967295. If you omit the seed or use 0, the program selects a new nonzero seed.

The first argument sets the number of tests. Use a positive decimal integer up to `INT_MAX`.
For 1 to 10 tests, the program shows details by default. Set the second argument to `false` to hide them or `true` to show them.
For more than 10 tests, the program hides the details.

The detailed output shows the augmented matrix before and after Gaussian elimination.
Each row starts with the coefficients of `x`, `y` and `z`. The value after the vertical bar is the right side of the equation.
The program prints both sides of each numbered equation for each method. It prints the coordinates for each unique solution.
If a comparison fails, the program reports the reason and the input values even when the details are off.

## Check the results

The comparison uses the coordinates only if each method finds a unique solution.
For example, the equations `z = 2`, `z = 2` and `y = x + 3` have infinitely many solutions.
Change the second equation to `z = 4` and the system has no solution.

Both methods check each original equation. For a row `a*x + b*y + c*z = d`, the program uses this limit.

```text
|a*x + b*y + c*z - d| <= 1e-9 + 1e-12 * (|d| + |a*x| + |b*y| + |c*z|)
```

Large terms can cancel. The second term in the limit accounts for their size.
Gaussian elimination still uses an absolute pivot threshold of 1e-9. ROOT SVD uses its singular values to check the rank.
For each pair of finite coordinates `a` and `b`, the program checks `|a - b| <= 1e-4 * max(1, |a|, |b|)`.
The rank tests can disagree for a nearly singular system. Use the printed seed to repeat a failed comparison.
The program reports elapsed time and CPU time in seconds. It returns 0 if all comparisons pass and 1 if a comparison fails.
It returns 2 for more than three arguments or a test count below one. Use decimal integers without suffixes.

Run `make clean` to remove the executable.
