/**
Compare Gaussian elimination with the singular value decomposition (SVD) in ROOT.
Use three equations in x, y and z from the XZ, YZ and XY projections.

    XZ    z = m1*x + b1
    YZ    z = m2*y + b2
    XY    y = m3*x + b3

A unique solution gives the coordinates of one point. Dependent equations can
have infinitely many solutions. Inconsistent equations have no solution.

To check a system by hand, use the equations above or the following calculator.
https://www.wolframalpha.com/input?i=systems+of+equations+calculator
*/

#include <RtypesCore.h>
#include <TDecompSVD.h>
#include <TMatrixD.h>
#include <TRandom3.h>
#include <TStopwatch.h>
#include <TVectorD.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>


namespace
{

constexpr int dimensions = 3;
constexpr double pivotTolerance = 1e-9;
constexpr double absoluteTolerance = 1e-9;
constexpr double relativeTolerance = 1e-12;
constexpr double coordinateTolerance = 1e-4;

using AugmentedMatrix = std::array<std::array<double, dimensions + 1>, dimensions>;
using Coordinates = std::array<double, dimensions>;

enum class SolveStatus
{
    Unique,
    Dependent,
    Inconsistent,
    Failed
};

struct Solution
{
    SolveStatus status;
    Coordinates point{}; // Use the coordinates only when the solution is unique.
};


//___________________________________________________________________________
bool WithinTolerance(double a, double b, double tolerance)
{
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance;
}


//___________________________________________________________________________
void PrintMatrix(const char *heading, const AugmentedMatrix &matrix)
{
    std::puts(heading);
    for (const auto &row : matrix)
    {
        std::printf("  %16.10g %16.10g %16.10g | %16.10g\n", row[0], row[1], row[2], row[3]);
    }
}


//___________________________________________________________________________
// Substitute the solution into each of the three original equations.
bool ValidateSolution(const AugmentedMatrix &matrix, const Coordinates &point, const char *method, bool fullRank, bool debug)
{
    for (int equation = 0; equation < dimensions; ++equation)
    {
        const auto &row = matrix[equation];
        const double expected = row[dimensions];
        double sum = 0.0;
        double scale = std::abs(expected);
        for (int col = 0; col < dimensions; ++col)
        {
            const double term = row[col] * point[col];
            sum += term;
            scale += std::abs(term);
        }

        // Large terms can cancel. Include their magnitudes in the tolerance for this row.
        const double tolerance = absoluteTolerance + relativeTolerance * scale;
        if (debug)
        {
            std::printf("%s  Equation %d   Left side = %.12g, right side = %.12g\n", method, equation + 1, sum, expected);
        }
        if (!WithinTolerance(sum, expected, tolerance))
        {
            if (debug || fullRank)
            {
                std::printf("%s  Equation %d failed. Left = %.17g, right = %.17g, tolerance = %g.\n", method, equation + 1, sum, expected, tolerance);
            }
            return false;
        }
    }
    return true;
}


//___________________________________________________________________________
// Reduce a copy of the augmented matrix to upper triangular form.
Solution GaussianElimination(const AugmentedMatrix &original, bool debug)
{
    AugmentedMatrix matrix = original;
    if (debug)
    {
        PrintMatrix("Before Gaussian elimination", matrix);
    }

    int rank = 0;
    for (int col = 0; col < dimensions; ++col)
    {
        // Find the largest remaining pivot in this column.
        int pivot = rank;
        for (int row = rank + 1; row < dimensions; ++row)
        {
            if (std::abs(matrix[row][col]) > std::abs(matrix[pivot][col]))
            {
                pivot = row;
            }
        }

        // If the column has no usable pivot, keep the same row for the next column.
        if (std::abs(matrix[pivot][col]) < pivotTolerance)
        {
            continue;
        }
        std::swap(matrix[rank], matrix[pivot]);

        // Scale the pivot row so that the pivot is one.
        for (int j = col + 1; j <= dimensions; ++j)
        {
            matrix[rank][j] /= matrix[rank][col];
        }
        matrix[rank][col] = 1.0;

        // Eliminate the terms below the pivot.
        for (int row = rank + 1; row < dimensions; ++row)
        {
            const double factor = matrix[row][col];
            for (int j = col; j <= dimensions; ++j)
            {
                matrix[row][j] -= factor * matrix[rank][j];
            }
        }
        ++rank;
    }

    if (debug)
    {
        PrintMatrix("After Gaussian elimination", matrix);
    }
    if (rank < dimensions)
    {
        // A row of zero coefficients with a nonzero right side is a contradiction.
        for (int row = rank; row < dimensions; ++row)
        {
            if (!WithinTolerance(matrix[row][dimensions], 0.0, pivotTolerance))
            {
                if (debug)
                {
                    std::printf("Reduced row %d requires 0 = %.17g.\n", row + 1, matrix[row][dimensions]);
                }
                return {SolveStatus::Inconsistent};
            }
        }
        if (debug)
        {
            std::printf("Matrix rank = %d of %d.\n", rank, dimensions);
        }
        return {SolveStatus::Dependent};
    }

    // Use back substitution. Each diagonal element is now 1.
    Coordinates point{};
    for (int row = dimensions - 1; row >= 0; --row)
    {
        point[row] = matrix[row][dimensions];
        for (int col = row + 1; col < dimensions; ++col)
        {
            point[row] -= matrix[row][col] * point[col];
        }
    }
    if (!ValidateSolution(original, point, "Gaussian elimination", true, debug))
    {
        return {SolveStatus::Failed};
    }
    return {SolveStatus::Unique, point};
}


//___________________________________________________________________________
// Use ROOT's TDecompSVD to solve the same system by singular value decomposition.
Solution ROOTEquationSolver(const AugmentedMatrix &matrix, bool debug)
{
    TMatrixD coefficients(dimensions, dimensions);
    TVectorD constants(dimensions);
    for (int row = 0; row < dimensions; ++row)
    {
        for (int col = 0; col < dimensions; ++col)
        {
            coefficients(row, col) = matrix[row][col];
        }
        constants(row) = matrix[row][dimensions];
    }

    TDecompSVD svd(coefficients);
    Bool_t success = false;
    const TVectorD point = svd.Solve(constants, success);
    if (!success)
    {
        std::puts("ROOT TDecompSVD::Solve reported a failure.");
        return {SolveStatus::Failed};
    }

    // SVD can return a least-squares result even when the system has no unique solution.
    const TVectorD &singularValues = svd.GetSig();
    const bool fullRank = singularValues(dimensions - 1) > singularValues(0) * svd.GetTol();
    const Coordinates coordinates{point(0), point(1), point(2)};
    const bool valid = ValidateSolution(matrix, coordinates, "ROOT SVD", fullRank, debug);
    if (!fullRank)
    {
        // The least-squares result satisfies dependent equations. It cannot satisfy inconsistent equations.
        return {valid ? SolveStatus::Dependent : SolveStatus::Inconsistent};
    }
    if (!valid)
    {
        return {SolveStatus::Failed};
    }
    return {SolveStatus::Unique, coordinates};
}


//___________________________________________________________________________
bool SolutionsAgree(const Solution &first, const Solution &second)
{
    if (first.status != SolveStatus::Unique || second.status != SolveStatus::Unique)
    {
        return false;
    }
    for (int i = 0; i < dimensions; ++i)
    {
        // Rounding errors grow with the size of a coordinate. Scale the tolerance for coordinates above one.
        const double scale = std::max({1.0, std::abs(first.point[i]), std::abs(second.point[i])});
        if (!WithinTolerance(first.point[i], second.point[i], coordinateTolerance * scale))
        {
            std::printf("Coordinate %c failed. Gaussian = %.17g, SVD = %.17g, tolerance = %g.\n",
                        "xyz"[i], first.point[i], second.point[i], coordinateTolerance * scale);
            return false;
        }
    }
    return true;
}


//___________________________________________________________________________
void PrintSolution(const char *method, const Solution &solution)
{
    if (solution.status == SolveStatus::Unique)
    {
        const auto &[x, y, z] = solution.point;
        std::printf("%s (x, y, z) = (%.12g, %.12g, %.12g)\n", method, x, y, z);
    }
    else if (solution.status == SolveStatus::Dependent)
    {
        std::printf("%s found infinitely many solutions.\n", method);
    }
    else if (solution.status == SolveStatus::Inconsistent)
    {
        std::printf("%s found no solution. The equations are inconsistent.\n", method);
    }
    else
    {
        std::printf("%s failed to find a valid solution.\n", method);
    }
}


//___________________________________________________________________________
bool TestEquationSolvers(TRandom3 &random, bool debug)
{
    const double m1 = random.Uniform(-1000, 1000); // XZ projection slope
    const double b1 = random.Uniform(-1000, 1000); // XZ projection intercept
    const double m2 = random.Uniform(-1000, 1000); // YZ projection slope
    const double b2 = random.Uniform(-1000, 1000); // YZ projection intercept
    const double m3 = random.Uniform(-1000, 1000); // XY projection slope
    const double b3 = random.Uniform(-1000, 1000); // XY projection intercept

    // Each row contains the coefficients of x, y and z followed by the right side.
    const AugmentedMatrix matrix =
    {{
        {-m1,   0, 1, b1},  // z = m1*x + b1
        {  0, -m2, 1, b2},  // z = m2*y + b2
        {-m3,   1, 0, b3}   // y = m3*x + b3
    }};

    const Solution gaussian = GaussianElimination(matrix, debug);
    const Solution svd = ROOTEquationSolver(matrix, debug);
    const bool match = SolutionsAgree(gaussian, svd);
    if (debug || !match)
    {
        PrintSolution("Gaussian elimination", gaussian);
        PrintSolution("ROOT SVD", svd);
    }
    if (!match)
    {
        std::puts("Comparison failed for these projections.");
        std::printf("m1 = %.17g, b1 = %.17g\n", m1, b1);
        std::printf("m2 = %.17g, b2 = %.17g\n", m2, b2);
        std::printf("m3 = %.17g, b3 = %.17g\n", m3, b3);
    }
    return match;
}

} // namespace


//___________________________________________________________________________
int main(int argc, char *argv[])
{
    int tests = 1000;
    bool debug = true;
    UInt_t seed = 0;

    if (argc >= 2)
    {
        tests = std::atoi(argv[1]);
    }
    if (argc >= 3)
    {
        debug = std::string(argv[2]) == "true";
    }
    if (argc == 4)
    {
        seed = std::strtoul(argv[3], nullptr, 10);
    }
    if (argc > 4 || tests < 1)
    {
        std::fprintf(stderr, "Usage: %s [tests [true|false [seed]]]\n", argv[0]);
        return 2;
    }
    if (tests > 10)
    {
        debug = false;
    }

    // For a zero or omitted seed, draw a nonzero one so that the printed seed can reproduce the run.
    if (seed == 0)
    {
        seed = TRandom3(0).Integer(4294967295u) + 1;
    }
    std::printf("Random seed = %u\n", seed);
    TRandom3 random(seed);

    // Time the solver comparisons and count the tests in which both methods agree.
    TStopwatch timer;
    timer.Start();
    int matches = 0;
    for (int i = 0; i < tests; ++i)
    {
        const int number = i + 1;
        if (debug || number == 1 || number % 1000000 == 0 || number == tests)
        {
            std::printf("\nTest %d\n", number);
        }
        if (TestEquationSolvers(random, debug))
        {
            ++matches;
        }
        else
        {
            std::printf("Test %d failed. Repeat with seed %u.\n", number, seed);
        }
    }
    timer.Stop();

    std::printf("\nRandom tests performed: %d. Successful matched solutions: %d\n", tests, matches);
    const double percentage = 100.0 * static_cast<double>(matches) / static_cast<double>(tests);
    std::printf("Success percentage = %.5f%%\n", percentage);
    std::printf("Real time = %.2f s, CPU time = %.2f s\n", timer.RealTime(), timer.CpuTime());
    return matches == tests ? 0 : 1;
}
