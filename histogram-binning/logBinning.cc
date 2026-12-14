/**
Calculate bins for log binning
*/

#include <cmath>
#include <iostream>


int main(int argc, char* argv[])
{
    constexpr int nLogBins = 21;
    double StartValue = 0.1;
    double StopValue = 1000;

    const double logMin = std::log10(StartValue);
    const double logMax = std::log10(StopValue);
    const double logWidth = (logMax - logMin) / static_cast<double>(nLogBins);

    for (int i = 0; i <= nLogBins; ++i)
    {
        std::cout << std::pow(10.0, logMin + static_cast<double>(i) * logWidth) << std::endl;
    }
    return 0;
}
