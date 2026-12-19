#!/usr/bin/env python3
"""Counting statistics: limits, significance and Monte Carlo error propagation.

Python port of the ROOT macro counting_statistics.C, plus confidence limits
(Feldman-Cousins and others). Subcommands:

  limit       limits on a signal mean, the significance of an excess, and
              the signal needed for a 1-5 sigma excess; background known
              exactly or with an uncertainty (--bkg-err).
              This is the default subcommand:
                  python3 poisson_sig.py 0 0.22
  onoff       significance when the background is counted in a control
              region and scaled by alpha            (macro: poisson)
  discovery   counts needed for a Z-sigma excess, and the sensitivity gain
              from scaling the acceptance           (macro: AcceptanceScaling)
  bins        per-bin significance of a histogram over a background, and
              the macro's toy example               (macro: counting_statistics)
  xsec        Monte Carlo errors of a background-subtracted differential
              cross section                         (macro: dsigmaerror)
  xsec-clean  cross section with an interaction probability correction
                                                    (macro: cleandsigmaerror)
  twoprop     difference of two percentages         (macro: significancetwopercentages)

Run  python3 poisson_sig.py SUBCOMMAND -h  for the arguments of each.

Examples
  python3 poisson_sig.py 0 0.22 --cl 95%
  python3 poisson_sig.py bins --demo 11
  python3 poisson_sig.py xsec-clean --sigma-trig 50 --pint 0.1 --pint-err 0.01
                                    --n-in 1e5 --n-out 2e4 --dn-in 40 --dn-out 6

Conventions
  * Counts are observed totals, background included.
  * Z is one-sided: p = P(N >= n | background only) = 1 - Phi(Z).
  * The ROOT macro quotes Z as a two-sided Gaussian confidence level,
    erf(Z / sqrt 2): 1 sigma = 68.27 %, 3 sigma = 99.73 %. Tables show both.
  * "Likelihood ratio Z" is the macro's formula sqrt(2 (n ln(n/b) - (n - b))),
    an approximation that overstates Z when b is small.

Limit methods (limit --method)
  fc      Feldman & Cousins, Phys. Rev. D 57, 3873 (1998). Gives an upper
          limit for small n and a two-sided interval for an excess, and never
          an empty interval. The limit is computed for exactly this b. The
          paper's tables also force the upper limit not to rise with b, so
          for n well below b they can list a larger value (n = 0, b = 3,
          90% CL: 0.95 here; the largest value for any b >= 3 is 1.07).
          The command shows the outer limits and lists any gaps between
          accepted regions. Use fc_regions() for the separate regions or
          fc_interval() for the outer limits.
  neyman  Classical one-sided upper limit on s+b, minus b. Negative
          (unphysical) when n fluctuates well below b.
  cls     CLs = P(N<=n | s+b) / P(N<=n | b). For a single counting experiment
          this equals the Bayesian upper limit with a flat prior on s >= 0
          (Helene formula). Alias: bayes.
  all     All of the above (default).

Background uncertainty (limit --bkg-err 0.05, or --bkg-err 20%)
  The background becomes a Gaussian b +- sigma_b, truncated at b >= 0, and
  probabilities are averaged over it:
  fc      ordering by the b-averaged likelihood ratio: Conrad, Botner,
          Hallgren & Perez de los Heros, Phys. Rev. D 67, 012002 (2003).
  neyman  b-averaged P(N <= n): Cousins & Highland, NIM A 320 (1992) 331.
  cls     both probabilities b-averaged; still equal to the Bayesian limit,
          now with b integrated out.
  The significance uses the b-averaged p-value, and the likelihood ratio
  approximation becomes Cowan's formula with uncertainty (2012).
  Without --bkg-err, the background is known exactly.

Deliberate differences from the ROOT macro
  * Exact Poisson / binomial results replace toy Monte Carlo runs where they
    exist (onoff, twoprop, discovery).
  * Python selects the shortest closed interval from sorted samples or
    weighted outcomes. The default target is erf(1/sqrt(2)), about 68.27%.
    All samples at either endpoint count toward the reported fraction.
    For simulated data, ROOT sorts the samples and uses a target of 68.3%.
  * Python uses the most frequent value if it holds at least 5% of the
    samples. Otherwise it estimates a smoothed peak. The ROOT function
    dsigmaerror uses the count-weighted centroid of the fullest bin
    and its available neighbors. The twoprop table also shows the center
    of the fullest 0.2% bin for comparison with the macro.
  * Python and ROOT reject probability draws outside 0 <= p < 1 without
    replacing them. Use xsec-clean --legacy-pint to reproduce the earlier
    Gaussian sampling. This option keeps finite results even for invalid p.
  * Negative cross sections are kept (--clip restores the macro's clipping at
    0), and a deficit gets a negative Z instead of a positive one. In bins
    the exact Z of a deficit comes from its own tail, P(N <= n | b).
  * xsec and xsec-clean print the Monte Carlo precision of the most probable
    value and of the interval, and round both to it.
  * Random numbers are seeded (--seed), so runs are reproducible.

limit, onoff, discovery and bins --counts need only the standard library.
The Monte Carlo parts need numpy, twoprop needs scipy, and --plot matplotlib.
"""

import argparse
import math
import sys
from statistics import NormalDist

INF = math.inf
ONE_SIGMA = math.erf(1.0 / math.sqrt(2.0))      # 0.6827, two-sided 1 sigma


# ---------------------------------------------------------------------------
# Poisson probabilities, in log space so that nothing underflows
# ---------------------------------------------------------------------------

def log_pois(n, lam):
    """log P(N = n | lam)."""
    if lam <= 0.0:
        return 0.0 if n == 0 else -INF
    return n * math.log(lam) - lam - math.lgamma(n + 1)


def _log_sum_down(n, lam):
    """log P(N <= n | lam), summed from n downwards. Requires n < lam."""
    rel = term = 1.0
    for k in range(n, 0, -1):
        term *= k / lam
        rel += term
        if term < 1e-17 * rel:
            break
    return log_pois(n, lam) + math.log(rel)


def _log_sum_up(n, lam):
    """log P(N >= n | lam), summed from n upwards. Requires n > lam."""
    rel = term = 1.0
    k = n
    while term >= 1e-17 * rel:
        k += 1
        term *= lam / k
        rel += term
    return log_pois(n, lam) + math.log(rel)


def log_pois_cdf(n, lam):
    """log P(N <= n | lam)."""
    if n < 0:
        return -INF
    if lam <= 0.0:
        return 0.0
    if n < lam:
        return _log_sum_down(n, lam)
    return math.log1p(-math.exp(_log_sum_up(n + 1, lam)))


def log_pois_sf(n, lam):
    """log P(N >= n | lam)."""
    if n <= 0:
        return 0.0
    if lam <= 0.0:
        return -INF
    if n > lam:
        return _log_sum_up(n, lam)
    return math.log1p(-math.exp(_log_sum_down(n - 1, lam)))


# ---------------------------------------------------------------------------
# Background uncertainty: Gaussian prior on b, truncated at b >= 0
# ---------------------------------------------------------------------------

def _gauss_legendre(k):
    """Gauss-Legendre nodes and weights on [-1, 1]."""
    nodes, weights = [], []
    for i in range(1, k + 1):
        x = math.cos(math.pi * (i - 0.25) / (k + 0.5))
        for _ in range(100):
            p_prev, p = 1.0, x
            for j in range(2, k + 1):
                p_prev, p = p, ((2 * j - 1) * x * p - (j - 1) * p_prev) / j
            dp = k * (x * p - p_prev) / (x * x - 1.0)
            step = p / dp
            x -= step
            if abs(step) < 1e-15:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return nodes, weights


def _golden_max(f, a, b, tol=1e-10):
    """Location of the maximum of a unimodal f on [a, b]."""
    a0 = a
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol * max(1.0, abs(b)):
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    x = 0.5 * (a + b)
    return a0 if f(a0) >= f(x) else x


class BackgroundPrior:
    """Background b +- sigma (Gaussian, truncated at b >= 0).

    Probabilities are averaged over b with Gauss-Legendre quadrature on
    [max(0, b - 8 sigma), b + 8 sigma]. The integrand is smooth there, so the
    quadrature converges fast; the weights are normalised to 1, which applies
    the truncation at 0.
    """

    NODES = 40

    def __init__(self, b, sigma):
        self.b, self.sigma = b, sigma
        lo, hi = max(0.0, b - 8.0 * sigma), b + 8.0 * sigma
        half = 0.5 * (hi - lo)
        xs, ws = _gauss_legendre(self.NODES)
        self.bk = [lo + half * (x + 1.0) for x in xs]
        dens = [w * math.exp(-0.5 * ((bk - b) / sigma) ** 2)
                for w, bk in zip(ws, self.bk)]
        total = sum(dens)
        self.lw = [math.log(d / total) for d in dens]
        self.b_min, self.b_max = min(self.bk), max(self.bk)
        self._best = {}

    def _mix(self, terms):
        """log of sum_k w_k exp(terms_k)."""
        vals = [lw + t for lw, t in zip(self.lw, terms)]
        top = max(vals)
        if top == -INF:
            return -INF
        return top + math.log(sum(math.exp(v - top) for v in vals))

    def log_pmf(self, n, s):
        """log P(N = n | s), averaged over b."""
        return self._mix([log_pois(n, s + bk) for bk in self.bk])

    def log_cdf(self, n, s):
        """log P(N <= n | s), averaged over b."""
        return self._mix([log_pois_cdf(n, s + bk) for bk in self.bk])

    def log_sf(self, n, s):
        """log P(N >= n | s), averaged over b."""
        return self._mix([log_pois_sf(n, s + bk) for bk in self.bk])

    def best(self, n):
        """(s >= 0 maximising the averaged P(n | s), that log probability).

        The averaged likelihood is log-concave in s (a convolution of
        log-concave functions), so a golden-section search finds the maximum.
        """
        if n not in self._best:
            s = 0.0 if n == 0 else _golden_max(lambda x: self.log_pmf(n, x),
                                                0.0, float(n))
            self._best[n] = (s, self.log_pmf(n, s))
        return self._best[n]

    def _log_pmf_grid(self, mu, first, last):
        """Reuse each quadrature mean and its logarithm across a range of counts."""
        means = [max(mu + bk, 1e-300) for bk in self.bk]
        terms = [(lw - mean, math.log(mean)) for lw, mean in zip(self.lw, means)]
        result = []
        for k in range(first, last + 1):
            values = [offset + k * log_mean for offset, log_mean in terms]
            top = max(values)
            result.append(top + math.log(math.fsum(math.exp(value - top)
                                                   for value in values))
                          - math.lgamma(k + 1))
        return result

    def fc_contains(self, n_obs, mu, cl):
        """Feldman-Cousins acceptance test with the b-averaged likelihood.

        Ordering by R(n) = P(n | mu) / P(n | s_best(n)), both averaged over b
        (Conrad et al., Phys. Rev. D 67, 012002 (2003)).
        The finite count grid extends eight Poisson standard deviations
        beyond the range of the quadrature means, with extra counts at each
        end. Include the observation explicitly if it lies outside the grid.
        """
        if mu == self.best(n_obs)[0]:
            return True     # Include all outcomes tied at the maximum likelihood ratio.
        lam_lo, lam_hi = mu + self.b_min, mu + self.b_max
        n_lo = max(0, math.floor(lam_lo - 8.0 * math.sqrt(lam_lo) - 5.0))
        n_hi = math.ceil(lam_hi + 8.0 * math.sqrt(lam_hi) + 10.0)
        rows = []
        # A large deficit can have a high rank even outside the probability grid.
        if not n_lo <= n_obs <= n_hi:
            lp = self.log_pmf(n_obs, mu)
            rows.append((lp - self.best(n_obs)[1], n_obs, math.exp(lp)))
        for n, lp in enumerate(self._log_pmf_grid(mu, n_lo, n_hi), n_lo):
            rows.append((lp - self.best(n)[1], n, math.exp(lp)))
        rows.sort(key=lambda r: -r[0])
        total = 0.0
        for _, n, p in rows:
            total += p
            if n == n_obs:
                return True
            if total >= cl:
                return False
        return False


# ---------------------------------------------------------------------------
# Binomial tail, for the exact on/off test
# ---------------------------------------------------------------------------

def log_binom_pmf(k, n, p):
    """log P(X = k), X ~ Binomial(n, p)."""
    if p <= 0.0:
        return 0.0 if k == 0 else -INF
    if p >= 1.0:
        return 0.0 if k == n else -INF
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def log_binom_sf(k, n, p):
    """log P(X >= k), X ~ Binomial(n, p)."""
    if k <= 0:
        return 0.0
    if k > n or p <= 0.0:
        return -INF
    if p >= 1.0:
        return 0.0
    if k > n * p:                       # upper tail, terms shrink upwards
        rel = term = 1.0
        ratio = p / (1.0 - p)
        for j in range(k, n):
            term *= (n - j) / (j + 1) * ratio
            rel += term
            if term < 1e-17 * rel:
                break
        return log_binom_pmf(k, n, p) + math.log(rel)
    rel = term = 1.0                    # 1 - lower tail, terms shrink downwards
    ratio = (1.0 - p) / p
    for j in range(k - 1, 0, -1):
        term *= j / (n - j + 1) * ratio
        rel += term
        if term < 1e-17 * rel:
            break
    return math.log1p(-math.exp(log_binom_pmf(k - 1, n, p) + math.log(rel)))


def _bisect(pred, a, b, rtol=1e-9):
    """Point where pred changes value between a and b (pred(a) != pred(b))."""
    pa = pred(a)
    for _ in range(200):
        if b - a <= rtol * max(1.0, abs(a), abs(b)):
            break
        m = 0.5 * (a + b)
        if pred(m) == pa:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def _bracket(n):
    """A signal value comfortably above any sensible upper limit for n events."""
    return n + 10.0 * math.sqrt(n + 1.0) + 10.0


# ---------------------------------------------------------------------------
# Limits on the signal mean s
# ---------------------------------------------------------------------------

def neyman_upper(n, b, cl, prior=None):
    """Classical upper limit: P(N <= n | s+b) = 1 - CL, solved for s.

    With a background prior the probability is averaged over b
    (Cousins & Highland, NIM A 320 (1992) 331).
    """
    log_alpha = math.log1p(-cl)
    if prior is None:
        hi = _bracket(n)
        while log_pois_cdf(n, hi) > log_alpha:
            hi *= 2.0
        lam_up = _bisect(lambda lam: log_pois_cdf(n, lam) > log_alpha, 0.0, hi)
        return lam_up - b

    def allowed(s):
        return prior.log_cdf(n, s) > log_alpha

    lo = -prior.b_min                   # keeps every s + b_k >= 0
    if not allowed(lo):
        return lo
    hi = _bracket(n)
    while allowed(hi):
        hi *= 2.0
    return _bisect(allowed, lo, hi)


def cls_upper(n, b, cl, prior=None):
    """CLs upper limit, identical to the flat-prior Bayesian limit here.

    With a background prior both probabilities are averaged over b, which is
    the Bayesian limit with b integrated out.
    """
    log_alpha = math.log1p(-cl)
    if prior is None:
        def log_cdf(s):
            return log_pois_cdf(n, s + b)
    else:
        def log_cdf(s):
            return prior.log_cdf(n, s)
    ref = log_cdf(0.0)

    def allowed(s):
        return log_cdf(s) - ref > log_alpha

    hi = _bracket(n)
    while allowed(hi):
        hi *= 2.0
    return _bisect(allowed, 0.0, hi)


def fc_contains(n_obs, mu, b, cl):
    """True if n_obs is in the Feldman-Cousins acceptance region for signal mu.

    Values of N are added in decreasing order of the likelihood ratio
    R(n) = P(n | mu+b) / P(n | mu_best+b), mu_best = max(0, n-b), until their
    total probability reaches CL. R is unimodal in n, so the region grows
    outward from its peak, one side at a time.
    """
    if mu == 0.0 and n_obs <= b:
        return True     # All these counts have the same maximum likelihood ratio.
    lam = mu + b
    if lam <= 0.0:
        return n_obs == 0

    def rank(n):
        return log_pois(n, lam) - log_pois(n, max(n, b))

    n = math.floor(lam)
    lo = hi = n if rank(n) >= rank(n + 1) else n + 1
    if lo == n_obs:
        return True
    total = math.exp(log_pois(lo, lam))
    r_lo = rank(lo - 1) if lo > 0 else -INF
    r_hi = rank(hi + 1)
    while total < cl:
        if r_lo >= r_hi:
            lo -= 1
            if lo == n_obs:
                return True
            total += math.exp(log_pois(lo, lam))
            r_lo = rank(lo - 1) if lo > 0 else -INF
        else:
            hi += 1
            if hi == n_obs:
                return True
            total += math.exp(log_pois(hi, lam))
            r_hi = rank(hi + 1)
    return False


def _fc_search_bounds(n, cl, b_min, b_max, log_best):
    """Bound the signal range before looking for disconnected components."""
    # Let alpha = 1 - CL. Since E[2**N] <= exp(s + b_max), choosing
    # K = ceil((s + b_max + log(2/alpha)) / log(2)) gives P(N >= K) <= alpha/2.
    # Below K, each count ranked at or below the observation has probability <= R(n).
    # If K * R(n) < alpha/2, higher ranks already hold more than CL.
    log_half = math.log1p(-cl) - math.log(2.0)

    def excluded(signal, mean):
        count_bound = 1.0 + (signal + b_max - log_half) / math.log(2.0)
        return math.log(count_bound) + log_pois(n, mean) - log_best < log_half

    # Use the largest conditional probability at each end of the search range.
    # Above n + 1 the upper bound decreases even as the count bound grows.
    width = 5.0 * math.sqrt(n + 1) + 5.0
    low = max(0.0, n - b_max - width)
    high = max(0.0, n - b_min) + width
    while low > 0.0 and not excluded(low, low + b_max):
        low = max(0.0, low - width)
    while not excluded(high, high + b_min):
        high += width
    return low, high


def fc_regions(n, b, cl, prior=None):
    """Return the separate Feldman-Cousins signal ranges, in increasing order.

    Bound the probability of outcomes ranked above n throughout each candidate
    range. Subdivide any range whose status is uncertain, even when the two
    endpoints and the midpoint all give the same answer.
    """
    if not 0.0 < cl < 1.0:
        raise ValueError("The confidence level must be between zero and one.")
    b_min, b_max = (b, b) if prior is None else (prior.b_min, prior.b_max)

    def best(k):
        if prior is not None:
            return prior.best(k)
        return max(0.0, k - b), log_pois(k, max(k, b))

    mode, log_best = best(n)
    low, high = _fc_search_bounds(n, cl, b_min, b_max, log_best)
    # The Poisson tail bounds below limit each omitted tail to exp(-exponent).
    # Use the extremes of the background quadrature and retain n separately if needed.
    exponent = max(48.0, -math.log(cl) + 15.0)
    tail = math.exp(-exponent)
    first = max(0, math.floor(low + b_min - math.sqrt(2 * exponent * (low + b_min))))
    last = math.ceil(high + b_max + math.sqrt(2 * exponent * (high + b_max)) + exponent)
    counts = range(first, last + 1)
    peaks = [best(k)[1] for k in counts]

    def probabilities(signal):
        if prior is None:
            return [log_pois(k, signal + b) for k in counts]
        return prior._log_pmf_grid(signal, first, last)

    def classify(left, right, start, end):
        width = right - left
        small, large = left + b_min, left + b_max
        growth = math.log1p(width / large) if large else 0.0

        def bounds(k, log_start, log_end):
            # At fixed background the log probability changes by k log(1 + h/mean) - h.
            # Bound this change for every background node before averaging. The minimum
            # is at an endpoint. The maximum is at mean + h = k or the nearest endpoint.
            if prior is None:
                upper = (log_pois(k, k) if small < k < small + width
                         else max(log_start, log_end))
                return min(log_start, log_end), upper
            h = min(width, max(0.0, k - small))
            lower = log_start + min(0.0, k * growth - width)
            upper = log_start + k * math.log1p(h / small) - h
            # Adding an independent Poisson increment gives
            # P(k, right) >= exp(-width) * P(k, s).
            return lower, min(0.0, upper, log_end + width)

        if first <= n <= last:
            observed_low, observed_high = bounds(n, start[n - first], end[n - first])
        elif prior is None:
            observed_low, observed_high = bounds(n, log_pois(n, small),
                                                 log_pois(n, small + width))
        else:
            observed_low, observed_high = bounds(n, prior.log_pmf(n, left),
                                                 prior.log_pmf(n, right))

        # At high CL, bound the smaller complementary probability, which includes
        # the observation.
        complement = cl > 0.5
        target = 1.0 - cl if complement else cl
        certain = math.exp(observed_low) if complement else 0.0
        possible = 2 * tail + (math.exp(observed_high) if complement else 0.0)
        for k, peak, a, z in zip(counts, peaks, start, end):
            if k == n:
                continue
            lower, upper = bounds(k, a, z)
            above = lower - peak > observed_high - log_best
            below = upper - peak < observed_low - log_best
            included, excluded = (below, above) if complement else (above, below)
            if included:
                certain += math.exp(lower)
            if not excluded:
                possible += math.exp(upper)
        if certain > target:
            return complement
        if possible < target:
            return not complement
        return None

    # A tied best fit can be an isolated accepted point, including s = 0.
    pieces = [(mode, mode)]
    pending = [(low, high, probabilities(low), probabilities(high))]
    while pending:
        left, right, start, end = pending.pop()
        middle = 0.5 * (left + right)
        if right - left <= 1e-10 * max(1.0, middle):
            accepted = (fc_contains(n, middle, b, cl) if prior is None
                        else prior.fc_contains(n, middle, cl))
        else:
            accepted = classify(left, right, start, end)
        if accepted is None:
            mid = probabilities(middle)
            pending.extend(((middle, right, mid, end), (left, middle, start, mid)))
        elif accepted:
            pieces.append((left, right))

    regions = []
    for left, right in sorted(pieces):
        if regions and left <= regions[-1][1]:
            regions[-1] = (regions[-1][0], max(regions[-1][1], right))
        else:
            regions.append((left, right))
    return regions


def fc_interval(n, b, cl, prior=None):
    """Return the outer limits. Use fc_regions to see any gaps between them."""
    regions = fc_regions(n, b, cl, prior)
    return regions[0][0], regions[-1][1]


def fc_upper(n, b, cl, prior=None):
    return fc_interval(n, b, cl, prior)[1]


def sensitivity(upper, b, cl, prior=None):
    """Average upper limit over background-only experiments (FC 1998, sec. VI).

    With a background prior, n is drawn from the b-averaged distribution.
    """
    if prior is None and b == 0.0:
        return upper(0, b, cl)
    lo_b, hi_b = (b, b) if prior is None else (prior.b_min, prior.b_max)
    n_lo = max(0, math.floor(lo_b - 8.0 * math.sqrt(lo_b) - 5.0))
    n_hi = math.ceil(hi_b + 8.0 * math.sqrt(hi_b) + 10.0)
    acc = weight = 0.0
    for n in range(n_lo, n_hi + 1):
        w = math.exp(log_pois(n, b) if prior is None else prior.log_pmf(n, 0.0))
        if w < 1e-9:
            continue
        acc += w * upper(n, b, cl, prior)
        weight += w
    return acc / weight


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------

def z_from_log_p(log_p):
    """One-sided Gaussian significance Z for a p-value given as log(p)."""
    if log_p == -INF:
        return INF
    q = -math.expm1(log_p)             # 1 - p, accurate when p is near 1
    if q <= 0.0:
        return -INF
    p = math.exp(log_p)
    if p > 0.5:
        return NormalDist().inv_cdf(q)
    if p > 1e-300:
        return -NormalDist().inv_cdf(p)

    def above(z):                      # far tail: asymptotic log Phi(-z)
        return (-0.5 * z * z - math.log(z) - 0.5 * math.log(2.0 * math.pi)
                + math.log1p(-1.0 / (z * z))) > log_p

    return _bisect(above, 30.0, 1e6)


def z_poisson(n, b):
    """Exact one-sided Z from p = P(N >= n | b). -inf when n = 0."""
    return z_from_log_p(log_pois_sf(n, b))


def z_poisson_signed(n, b):
    """Exact Z of a count against b: positive for an excess, negative for a deficit.

    An excess uses p = P(N >= n | b) and a deficit p = P(N <= n | b), so each
    side is judged by its own tail. Z is 0 when that p is 0.5 or more.
    """
    if n > b:
        return max(0.0, z_from_log_p(log_pois_sf(n, b)))
    if n < b:
        z = z_from_log_p(log_pois_cdf(n, b))
        return -z if z > 0.0 else 0.0
    return 0.0


def z_likelihood_ratio(n, b):
    """Asymptotic Z = sqrt(2 (n ln(n/b) - (n - b))), negative for a deficit.

    This is the S formula of the ROOT macro, which leaves deficits positive.
    """
    if b <= 0.0:
        return INF if n > 0 else 0.0
    t = n * math.log(n / b) if n > 0 else 0.0
    z = math.sqrt(max(0.0, 2.0 * (t - (n - b))))
    return z if n >= b else -z


def z_lr_uncertain(n, b, sigma_b):
    """Asymptotic Z for n observed over b +- sigma_b, negative for a deficit.

    G. Cowan, "Discovery sensitivity for a counting experiment with background
    uncertainty" (2012). Reduces to z_likelihood_ratio as sigma_b -> 0.
    Requires b > 0.
    """
    s2 = sigma_b * sigma_b
    t1 = n * math.log(n * (b + s2) / (b * b + n * s2)) if n > 0 else 0.0
    t2 = b * b / s2 * math.log1p(s2 * (n - b) / (b * (b + s2)))
    z = math.sqrt(max(0.0, 2.0 * (t1 - t2)))
    return z if n >= b else -z


def z_li_ma(n_on, n_off, alpha):
    """Li & Ma (1983) eq. 17, negative when n_on < alpha * n_off."""
    tot = n_on + n_off
    if tot == 0:
        return 0.0
    t_on = n_on * math.log((1.0 + alpha) / alpha * n_on / tot) if n_on > 0 else 0.0
    t_off = n_off * math.log((1.0 + alpha) * n_off / tot) if n_off > 0 else 0.0
    z = math.sqrt(max(0.0, 2.0 * (t_on + t_off)))
    return z if n_on >= alpha * n_off else -z


def two_sided_p(z):
    """Gaussian probability outside +-z; erf(z/sqrt 2) is the macro's CL."""
    return math.erfc(z / math.sqrt(2.0))


def one_sided_p(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def min_count(b, z_thr, zfunc):
    """Smallest count n > b whose significance zfunc(n, b) exceeds z_thr."""
    floor_b = math.floor(b)
    n = max(floor_b + 1, math.floor(b + (z_thr - 2.0) * math.sqrt(b)))
    while n > floor_b + 1 and zfunc(n - 1, b) > z_thr:
        n -= 1
    while not zfunc(n, b) > z_thr:
        n += 1
    return n


def critical_count(b, z_thr, prior=None):
    """Smallest count whose background-only p-value is below that of z_thr sigma.

    With a background prior the p-value is averaged over b.
    """
    if prior is None:
        return min_count(b, z_thr, z_poisson)
    return min_count(b, z_thr, lambda n, _b: z_from_log_p(prior.log_sf(n, 0.0)))


def signal_for_power(n_crit, b, power, prior=None):
    """True signal mean s with P(N >= n_crit | s + b) = power (b-averaged with a prior)."""
    target = math.log(power)

    def short(s):                       # chance still below the target
        lp = log_pois_sf(n_crit, s + b) if prior is None else prior.log_sf(n_crit, s)
        return lp < target

    if not short(0.0):
        return 0.0
    hi = _bracket(n_crit)
    while short(hi):
        hi *= 2.0
    return _bisect(short, 0.0, hi)


# ---------------------------------------------------------------------------
# Samples and intervals (Monte Carlo subcommands)
# ---------------------------------------------------------------------------

def _numpy():
    try:
        import numpy
    except ImportError:
        raise SystemExit("this subcommand needs numpy:  pip install numpy")
    return numpy


def _scipy_stats():
    try:
        from scipy import stats
    except ImportError:
        raise SystemExit("this subcommand needs scipy:  pip install scipy")
    return stats


def _pyplot():
    try:
        import matplotlib
    except ImportError:
        raise SystemExit("--plot needs matplotlib:  pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def most_probable(x, np):
    """Most probable value (mode) of samples, stable between random seeds.

    * If one exact value holds >= 5% of the samples (a discrete distribution,
      or the spike --clip makes at 0), that value is the mode.
    * Otherwise a Gaussian kernel density estimate (Silverman bandwidth)
      locates the peak, and a cubic fit to the log of the counts within
      +-0.75 sigma of it estimates the maximum if enough samples are
      available.
    """
    n = x.size
    values, counts = np.unique(x, return_counts=True)
    k = int(np.argmax(counts))
    if counts[k] >= 0.05 * n:
        return float(values[k])

    q25, q50, q75 = np.quantile(x, [0.25, 0.5, 0.75])
    spread = (q75 - q25) / 1.349 if q75 > q25 else float(x.std())
    if not spread > 0.0:
        return float(q50)

    # 1. peak of a kernel density estimate, on a grid of bandwidth / 8
    h = 0.9 * spread * n ** -0.2
    lo, hi = np.quantile(x, [0.0005, 0.9995])
    lo, hi = lo - 4.0 * h, hi + 4.0 * h
    nbins = int(min(200000, max(50, math.ceil((hi - lo) / (h / 8.0)))))
    hist, edges = np.histogram(x, bins=nbins, range=(lo, hi))
    width = edges[1] - edges[0]
    half = math.ceil(4.0 * h / width)
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * width / h) ** 2)
    dens = np.convolve(hist, kernel, mode="same")
    j = int(np.argmax(dens))
    start = 0.5 * (edges[j] + edges[j + 1])

    # 2. cubic fit to log(counts) around it; maximum of the cubic
    w = 0.75 * spread
    hist, edges = np.histogram(x, bins=60, range=(start - w, start + w))
    ok = hist > 0
    if ok.sum() < 10 or hist.sum() < 1000:
        return float(start)
    t = (0.5 * (edges[1:] + edges[:-1])[ok] - start) / w
    peak = _cubic_peak(t, hist[ok], np)
    return float(start if peak is None else start + w * peak)


def _cubic_peak(t, y, np):
    """Maximum within [-1, 1] of a cubic fitted to log(y) at points t, or None."""
    c = np.polynomial.polynomial.polyfit(t, np.log(y), 3, w=np.sqrt(y))
    roots = np.roots([3.0 * c[3], 2.0 * c[2], c[1]])     # zeros of the slope
    best = [r.real for r in roots
            if abs(r.imag) < 1e-12 and -1.0 <= r.real <= 1.0
            and 2.0 * c[2] + 6.0 * c[3] * r.real < 0.0]
    return min(best, key=abs) if best else None


def sample_summary(x, cl, np):
    """Summarize the sorted draws and count every tie at either interval endpoint."""
    x = np.sort(x)
    n = x.size
    # A rounded product such as 0.14 * 100 can exceed the intended integer by one
    # floating-point step.
    m = max(1, math.ceil(math.nextafter(cl * n, -math.inf)))
    widths = x[m - 1:] - x[:n - m + 1]
    candidates = np.flatnonzero(widths == widths.min())
    first = np.searchsorted(x, x[candidates], side="left")
    last = np.searchsorted(x, x[candidates + m - 1], side="right")
    counts = last - first
    best = int(np.argmax(counts))
    i = int(candidates[best])
    return {"mean": float(x.mean()), "rms": float(x.std()),
            "median": float(np.median(x)), "mpv": most_probable(x, np),
            "lo": float(x[i]), "hi": float(x[i + m - 1]),
            "content": int(counts[best]) / n}


def shortest_weighted(values, weights, cl, np):
    """Shortest [values[i], values[j]] holding >= cl of the weight.

    values must be sorted and weights normalised to 1. Of several intervals
    of the same length, the one holding the most weight is taken.
    Returns (lo, hi, content).
    """
    # A single outcome can satisfy the target. A fixed subtraction can make a tiny
    # target negative.
    tolerance = 4 * np.finfo(float).eps
    k = int(np.argmax(weights))
    if weights[k] >= cl * (1.0 - tolerance):
        return float(values[k]), float(values[k]), float(weights[k])

    # prefix[i] is the weight strictly before i. Find the first right endpoint for
    # each left endpoint.
    prefix = np.empty(weights.size + 1, dtype=np.longdouble)
    prefix[0] = 0
    np.cumsum(weights, dtype=prefix.dtype, out=prefix[1:])
    target = cl * prefix[-1] * (1.0 - tolerance)
    right = np.searchsorted(prefix[1:], prefix[:-1] + target)
    stop = np.searchsorted(right, values.size)
    widths = values[right[:stop]] - values[:stop]
    starts = np.flatnonzero(widths == widths.min())
    mass = prefix[right[starts] + 1] - prefix[starts]
    best = np.flatnonzero(mass >= mass.max() * (1.0 - tolerance))[0]
    i = starts[best]
    return float(values[i]), float(values[right[i]]), float(mass[best] / prefix[-1])


def mode_weighted(values, weights, h, spread, np):
    """Most probable value of a discrete distribution of RMS `spread`.

    values must be sorted and weights normalised to 1. A value holding >= 5%
    of the weight is the mode. Otherwise the possible values form an uneven
    lattice, on which the fullest histogram bin depends on where the bin
    edges fall. The weights are then smoothed with a Gaussian kernel of width
    h, and a cubic fit to the log of that curve within +-0.75 spread of its
    peak gives the maximum.
    """
    k = int(np.argmax(weights))
    if weights[k] >= 0.05:
        return float(values[k])
    lo, hi = float(values[0]) - 4.0 * h, float(values[-1]) + 4.0 * h
    nbins = int(min(2_000_000, math.ceil((hi - lo) / (h / 10.0))))
    hist, edges = np.histogram(values, bins=nbins, range=(lo, hi), weights=weights)
    width = edges[1] - edges[0]
    half = math.ceil(4.0 * h / width)
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * width / h) ** 2)
    dens = np.convolve(hist, kernel, mode="same")
    centres = 0.5 * (edges[1:] + edges[:-1])
    start = float(centres[int(np.argmax(dens))])
    w = 0.75 * spread
    near = (np.abs(centres - start) <= w) & (dens > 0.0)
    if near.sum() < 8:
        return start
    peak = _cubic_peak((centres[near] - start) / w, dens[near], np)
    return float(start if peak is None else start + w * peak)


def mc_precision(x, cl, np, batches=8):
    """Rough seed-to-seed scatter of (most probable value, interval edges).

    The scatter between `batches` equal parts of the samples is scaled to the
    full sample: by batches**-1/2 for the most probable value, which is a
    fit, and by batches**-1/3 for the shortest interval, whose position
    converges that slowly. Compared with runs of different seeds this is
    right to a factor of about 1.5. Returns (0, 0) for too few samples.
    """
    if x.size < 1000 * batches:
        return 0.0, 0.0
    parts = [sample_summary(part, cl, np) for part in np.array_split(x, batches)]

    def scatter(key):
        return float(np.std([p[key] for p in parts], ddof=1))

    return (scatter("mpv") / math.sqrt(batches),
            max(scatter("lo"), scatter("hi")) / batches ** (1.0 / 3.0))


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def ascii_table(headers, rows, align, groups=None):
    """Bordered table; align is one character per column, 'l' or 'r'.

    groups, if given, is a list of (label, number of columns) covering all
    columns. The labels form an extra header row that spans those columns.
    """
    widths = [max(len(cell) for cell in col) for col in zip(headers, *rows)]

    def spans():
        start = 0
        for label, count in groups:
            yield label, start, count
            start += count

    if groups:                          # widen a group's last column to fit
        for label, start, count in spans():
            inner = sum(widths[start:start + count]) + 3 * (count - 1)
            widths[start + count - 1] += max(0, len(label) - inner)
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells):
        parts = [f" {c:>{w}} " if a == "r" else f" {c:<{w}} "
                 for c, w, a in zip(cells, widths, align)]
        return "|" + "|".join(parts) + "|"

    top = [rule]
    if groups:
        inner = [sum(widths[s:s + c]) + 3 * (c - 1) for _, s, c in spans()]
        top = ["+" + "+".join("-" * (w + 2) for w in inner) + "+",
               "|" + "|".join(f" {label:^{w}} " for (label, _, _), w
                              in zip(spans(), inner)) + "|"]
    return "\n".join(top + [line(headers), rule] + [line(r) for r in rows] + [rule])


def _pct(cl):
    return f"{100.0 * cl:.4g}%"


def _with_errors(centre, lo, hi):
    """'centre  -a +b' for an interval [lo, hi], flagged if centre is outside."""
    low = "-0" if lo == centre else f"{lo - centre:+.3g}"
    text = f"{centre:.4g}  {low} {hi - centre:+.3g}"
    return text if lo <= centre <= hi else text + "  (outside interval)"


def _mc_value(value, prec):
    """value with one digit beyond its Monte Carlo precision prec."""
    if not prec > 0.0:
        return f"{value:.5g}"
    return f"{value:.{max(0, 1 - round(math.log10(prec)))}f}"


def _mc_note(prec):
    """'  (MC precision +-0.0008)': one digit, never an exponent."""
    if not prec > 0.0:
        return ""
    digit, exponent = f"{prec:.0e}".split("e")
    exponent = int(exponent)
    return f"  (MC precision +-{float(digit) * 10.0 ** exponent:.{max(0, -exponent)}f})"


def _small_counts(pairs):
    """'small count(s) (name = value, ...)' for the counts below 5, or ''."""
    small = [f"{name} = {value:g}" for name, value in pairs if value < 5]
    if not small:
        return ""
    return f"small count{'s' if len(small) > 1 else ''} ({', '.join(small)})"


def _fmt_p(p):
    if p == 0.0:
        return "0"
    return f"{p:.4f}" if p >= 1e-3 else f"{p:.3e}"


def _fmt_cl_from_p(p):
    """1 - p as a percentage with enough digits to show p."""
    if p <= 0.0:
        return "100%"
    if p < 1e-10:
        return f"1 - {p:.3e}"
    decimals = max(1, math.ceil(-math.log10(p)))
    return f"{100.0 * (1.0 - p):.{decimals}f}%"


def _fmt_z(z):
    if z == INF:
        return "inf"
    if z == -INF:
        return "-"
    return f"{z:.2f}"


def _level(z):
    if z >= 5.0:
        return "  (discovery)"
    if z >= 3.0:
        return "  (evidence)"
    return ""


def _z_row(label, z, p=None):
    """Method | Z | p-value | one-sided CL | two-sided CL."""
    if p is None:
        p = one_sided_p(z) if math.isfinite(z) else (0.0 if z > 0 else 1.0)
    if z > 0:
        return [label, _fmt_z(z), _fmt_p(p), _fmt_cl_from_p(p),
                _fmt_cl_from_p(two_sided_p(z))]
    return [label, _fmt_z(z), _fmt_p(p), "-", "-"]


def _saved(path):
    print(f"\nplot written to {path}")


# ---------------------------------------------------------------------------
# limit
# ---------------------------------------------------------------------------

LABELS = {
    "fc": "Feldman-Cousins (recommended)",
    "neyman": "Classical Neyman, bkg subtracted",
    "cls": "CLs = Bayesian, flat prior",
}
UPPER = {"fc": fc_upper, "neyman": neyman_upper, "cls": cls_upper}


def _plot_reach(path, b, prior, crit, chances, bkg_text):
    """Chance of observing the events each goal needs, against the true signal.

    Where a curve crosses a dashed line is the value in the table's
    'A true signal s does so in' columns.
    """
    plt = _pyplot()
    goals = {}                          # count needed -> goals that need it
    for z_thr, n_crit in crit.items():
        goals.setdefault(n_crit, []).append(z_thr)
    s_max = 1.2 * max(signal_for_power(n, b, max(chances), prior) for n in goals)
    xs = [s_max * i / 400 for i in range(401)]

    def chance(n_crit, s):
        lp = log_pois_sf(n_crit, s + b) if prior is None else prior.log_sf(n_crit, s)
        return 100.0 * math.exp(lp)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for n_crit, zs in sorted(goals.items()):
        name = f"{zs[0]} sigma" if len(zs) == 1 else f"{zs[0]}-{zs[-1]} sigma"
        curve, = ax.plot(xs, [chance(n_crit, s) for s in xs], lw=2,
                         label=f"{name}: observe {n_crit} or more")
        for c in chances:
            s_c = signal_for_power(n_crit, b, c, prior)
            ax.plot([s_c], [100.0 * c], "o", color=curve.get_color())
            ax.annotate(f"{s_c:.2f}", (s_c, 100.0 * c), textcoords="offset points",
                        xytext=(4, -12), fontsize=8, color=curve.get_color())
    for c in chances:
        ax.axhline(100.0 * c, color="gray", ls="--", lw=1)
        ax.text(0.01 * s_max, 100.0 * c + 1.5, f"{_pct(c)} of experiments",
                fontsize=8, color="gray")
    ax.set_xlim(0.0, s_max)
    ax.set_ylim(0.0, 102.0)
    ax.set_xlabel("true signal s (mean number of signal events, background not included)")
    ax.set_ylabel("chance to observe the events needed [%]")
    ax.set_title(f"Chance to reach each goal, {bkg_text}")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    _saved(path)


def cmd_limit(args):
    n, b, cl = args.n_obs, args.background, args.cl
    sigma_b = 0.0
    if args.bkg_err is not None:
        value, relative = args.bkg_err
        sigma_b = value * b if relative else value
    prior = BackgroundPrior(b, sigma_b) if sigma_b > 0.0 else None
    if args.method == "all":
        methods = ["fc", "neyman", "cls"]
    else:
        methods = ["cls" if args.method == "bayes" else args.method]

    inputs = [["observed events  n", str(n)],
              ["expected background  b", f"{b:g}"]]
    if prior is None:
        print("Poisson counting experiment, background known exactly")
    else:
        print("Poisson counting experiment, background with Gaussian uncertainty")
        inputs.append(["background uncertainty  sigma_b",
                       f"{sigma_b:.4g}  (Gaussian, b >= 0)"])
    inputs.append(["confidence level  CL", _pct(cl)])
    print(ascii_table(["Input", "Value"], inputs, "lr"))

    # p-value of background only; also decides how one-sided rows read
    if prior is None:
        log_p = log_pois_sf(n, b)
        bkg_text = f"b = {b:g}"
    else:
        log_p = prior.log_sf(n, 0.0)
        bkg_text = f"b = {b:g} +- {sigma_b:.4g}"
    p = math.exp(log_p)
    rejected = p < 1.0 - cl         # background only is rejected at this CL
    # chance that background alone gives n or fewer: below 0.5, n is a
    # downward fluctuation and the limits are stronger than the average one
    p_low = math.exp(log_pois_cdf(n, b) if prior is None
                     else prior.log_cdf(n, 0.0))

    headers = ["Method", "s lower", "s upper", "Meaning"]
    align = "lrrl"
    if args.sensitivity:
        headers.append("Average s upper")
        align += "r"
    rows, notes = [], []
    for m in methods:
        if m == "fc":
            regions = fc_regions(n, b, cl, prior)
            lo, hi = regions[0][0], regions[-1][1]
            lower = f"{lo:.4f}"
            meaning = ("interval: s = 0 excluded" if lo > 0.0
                       else "upper limit: s = 0 allowed")
            if len(regions) > 1:
                gaps = []
                for left, right in zip(regions, regions[1:]):
                    start, end = f"{left[1]:.4f}", f"{right[0]:.4f}"
                    if start == end:    # Rounding hides a narrow gap.
                        start, end = str(left[1]), str(right[0])
                    gaps.append(f"between {start} and {end}")
                notes.append(f"Signal values {', and '.join(gaps)} fail the "
                             "acceptance test. As in the Feldman-Cousins tables, "
                             "the interval runs from the lowest to the highest "
                             "accepted value.")
        else:                       # Neyman and CLs never give a lower edge
            hi = UPPER[m](n, b, cl, prior)
            lower = "-"
            meaning = ("unphysical (negative limit)" if hi <= 0.0
                       else "upper limit only (one-sided method)")
        row = [LABELS[m], lower, f"{hi:.4f}", meaning]
        if args.sensitivity:
            row.append(f"{sensitivity(UPPER[m], b, cl, prior):.4f}")
        rows.append(row)
        if m == "neyman" and hi <= 0.0:
            notes.append("The classical upper limit is negative (unphysical): "
                         "n is far below b.")
    if rejected and any(m != "fc" for m in methods):
        notes.append(f"Background only is rejected at {_pct(cl)} CL (see the "
                     "significance), so s = 0 is excluded. Neyman and CLs only "
                     "give upper limits; quote the Feldman-Cousins interval"
                     + ("." if "fc" in methods else " (--method fc)."))
    if prior is not None:
        notes.append("With the background uncertainty, Feldman-Cousins ranks by "
                     "the b-averaged likelihood (Conrad et al. 2003), Neyman "
                     "averages over b (Cousins-Highland), and CLs = Bayesian "
                     "with b integrated out.")
    if args.sensitivity:
        notes.append("Average s upper = upper limit averaged over experiments "
                     "with this background and no signal (the sensitivity).")
    elif p_low < 0.5:
        few = "no events" if n == 0 else f"{n} or fewer events"
        notes.append(f"Only {100.0 * p_low:.2g}% of background-only experiments "
                     f"would count {few}, so these limits are stronger than "
                     "the average one. Add --sensitivity to show the average "
                     "limit.")

    print(f"\nLimits at {_pct(cl)} CL on the signal s = true mean number of "
          "signal events (background not included)")
    print(ascii_table(headers, rows, align))
    for note in notes:
        print(f"note: {note}")

    rows = [[f"p-value  P(N >= {n} | {bkg_text})", _fmt_p(p)]]
    notes = []
    if prior is None and b == 0.0 and n > 0:
        rows.append(["significance", "infinite (b = 0)"])
    elif n <= b:
        rows.append(["significance", "none (n <= b, no excess)"])
    elif p >= 0.5:                  # n barely above b: Z would be <= 0
        rows.append(["significance", "none (p >= 0.5, Z would be <= 0)"])
    else:
        z = z_from_log_p(log_p)
        rows += [
            ["significance Z, one-sided", f"{z:.2f} sigma{_level(z)}"],
            ["CL, one-sided  (1 - p)", _fmt_cl_from_p(p)],
            ["CL, two-sided  (1 - 2p)", _fmt_cl_from_p(two_sided_p(z))],
        ]
        if prior is not None:
            rows.append(["Z ignoring the uncertainty", f"{_fmt_z(z_poisson(n, b))} sigma"])
            notes.append("The p-value averages P(N >= n | b) over the background "
                         "uncertainty (Cousins-Highland).")
        approx = []                 # (row label, Z, note text if it is off)
        if b > 0.0:
            if prior is None:
                approx.append(("approx: likelihood ratio (macro)",
                               z_likelihood_ratio(n, b),
                               "The ROOT likelihood ratio differs from the exact "
                               "Z by {pct}%. This asymptotic approximation "
                               "works best for large counts. For small counts, "
                               "use the exact Poisson tail shown above."))
            else:
                approx.append(("approx: likelihood ratio (Cowan)",
                               z_lr_uncertain(n, b, sigma_b),
                               "Cowan's 2012 likelihood ratio differs from the "
                               "background-averaged Z by {pct}%. This asymptotic "
                               "approximation needs large counts. The result "
                               "above averages the Poisson tail over the "
                               "background uncertainty, which can matter for "
                               "small counts."))
        naive = "(n-b)/sqrt(b)" if prior is None else "(n-b)/sqrt(b+sigma_b^2)"
        approx.append((f"approx: {naive}",
                       (n - b) / math.sqrt(b + sigma_b * sigma_b),
                       naive + " is {pct}% off the exact Z here: it treats "
                       "the counts as Gaussian, which fails for small counts."))
        for label, za, note in approx:
            text = f"{za:.2f} sigma"
            if label.startswith("approx: likelihood"):
                text += f"  ({_fmt_cl_from_p(two_sided_p(za))} two-sided)"
            rows.append([label, text])
            off = abs(za - z)
            if math.isfinite(z) and off > 0.1 and off > 0.05 * abs(z):
                notes.append(note.format(pct=f"{100.0 * off / abs(z):.0f}"))

    print("\nSignificance of an excess over background")
    print(ascii_table(["Quantity", "Value"], rows, "ll"))
    for note in notes:
        print(f"note: {note}")

    # --- signal needed for a 1-5 sigma excess --------------------------------
    chances = sorted({0.5, args.power})
    headers = (["Goal", "Events", "which gives"]
               + [f"{_pct(c)} of experiments" for c in chances])
    groups = [("", 1), ("To claim it, you must observe", 2),
              ("A true signal s does so in", len(chances))]
    rows, crit = [], {}
    for z_thr in (1, 2, 3, 4, 5):
        n_crit = crit[z_thr] = critical_count(b, z_thr, prior)
        lp = log_pois_sf(n_crit, b) if prior is None else prior.log_sf(n_crit, 0.0)
        rows.append([f"{z_thr} sigma (p < {one_sided_p(z_thr):.3g})",
                     f"{n_crit} or more",
                     f"p = {_fmt_p(math.exp(lp))} ({_fmt_z(z_from_log_p(lp))} sigma)"]
                    + [f"s = {signal_for_power(n_crit, b, c, prior):.4f}" for c in chances])
    print(f"\nSignal needed for a 1-5 sigma excess over {bkg_text}")
    print(ascii_table(headers, rows, "l" + "r" * (len(headers) - 1), groups))
    print("note: Read a row left to right: to claim the Goal you must observe "
          "that many events; a true signal s (mean number of signal events, "
          "background not included) gets you that many or more in the "
          "fraction of experiments shown.")
    print("note: p = chance that background alone gives that many events or "
          "more. A Z-sigma claim needs p below the value in Goal (the one-sided "
          "Gaussian tail: 1 sigma = 0.159, 5 sigma = 2.87e-07).")
    print("note: Counts are whole numbers, so the count needed overshoots the "
          "goal, and neighbouring goals can need the same count. 50% of "
          "experiments is the usual 'discovery potential'; set the other "
          "column with --power.")
    if args.plot:
        _plot_reach(args.plot, b, prior, crit, chances, bkg_text)


# ---------------------------------------------------------------------------
# onoff  (macro: poisson)
# ---------------------------------------------------------------------------

def cmd_onoff(args):
    n_on, n_off, alpha = args.n_on, args.n_off, args.alpha
    b = alpha * n_off
    s = n_on - b
    s_err = math.sqrt(n_on + alpha * alpha * n_off)

    print("On/off counting experiment, background counted in a control region")
    print(ascii_table(["Input", "Value"], [
        ["on-region counts  n_on", str(n_on)],
        ["off-region counts  n_off", str(n_off)],
        ["exposure ratio on/off  alpha", f"{alpha:g}"],
        ["background in on region  alpha*n_off",
         f"{b:.4g} +- {alpha * math.sqrt(n_off):.4g}"],
        ["signal  n_on - alpha*n_off", f"{s:.4g} +- {s_err:.4g}"],
    ], "lr"))

    log_p_bi = log_binom_sf(n_on, n_on + n_off, alpha / (1.0 + alpha))
    log_p_b = log_pois_sf(n_on, b)
    rows = [
        _z_row("Exact binomial test Z_Bi (recommended)",
               z_from_log_p(log_p_bi), math.exp(log_p_bi)),
        _z_row("Li & Ma 1983, eq. 17", z_li_ma(n_on, n_off, alpha)),
        _z_row("signal / its error  (macro's poisson())",
               s / s_err if s_err > 0 else 0.0),
        _z_row("Poisson, background taken as exact",
               z_from_log_p(log_p_b), math.exp(log_p_b)),
    ]
    print("\nSignificance of an excess over background")
    print(ascii_table(["Method", "Z (sigma)", "p-value", "CL one-sided",
                       "CL two-sided"], rows, "lrrrr"))
    print("note: Z_Bi conditions on n_on + n_off and is exact (Cousins, Linnemann "
          "& Tucker, NIM A 595 (2008) 480).")
    print("note: the macro estimates signal/error with toy Monte Carlo and "
          "clips negative signal at 0; this row is the exact, unclipped value.")
    print("note: the last row ignores the uncertainty of the off-region count, "
          "so it overstates Z.")
    small = _small_counts((("n_on", n_on), ("n_off", n_off)))
    if small:
        print(f"note: {small}. The +- values in the input table are sqrt(N) "
              "errors, which understate the uncertainty of a small count "
              "(0 +- 0 for a count of 0). Z_Bi does not use them.")


# ---------------------------------------------------------------------------
# discovery  (macro: AcceptanceScaling)
# ---------------------------------------------------------------------------

def cmd_discovery(args):
    b0, z_thr = args.background, args.z
    scales = sorted(set(args.scales))

    def needed(scale, zfunc):
        bb = b0 * scale
        n = min_count(bb, z_thr, zfunc)
        return n, n - bb

    s1_ex = needed(1.0, z_poisson)[1]
    s1_lr = needed(1.0, z_likelihood_ratio)[1]

    print(f"Counts needed for Z > {z_thr:g} sigma (one-sided), and the gain "
          "from scaling the acceptance")
    print(ascii_table(["Input", "Value"], [
        ["background at scale 1", f"{b0:g}"],
        ["threshold Z", f"{z_thr:g} sigma"],
        ["  as one-sided CL", _fmt_cl_from_p(one_sided_p(z_thr))],
        ["  as two-sided CL (ROOT macro)", _fmt_cl_from_p(two_sided_p(z_thr))],
    ], "lr"))

    rows = []
    for sc in scales:
        n_ex, s_ex = needed(sc, z_poisson)
        n_lr, s_lr = needed(sc, z_likelihood_ratio)
        rows.append([f"{sc:g}", f"{b0 * sc:.4g}", str(n_ex), f"{s_ex:.4g}",
                     f"{s1_ex * sc / s_ex:.3f}", str(n_lr),
                     f"{s1_lr * sc / s_lr:.3f}"])
    print()
    print(ascii_table(["Acceptance scale", "Background", "n needed",
                       "Signal needed", "Gain", "n (LR, macro)",
                       "Gain (LR, macro)"], rows, "rrrrrrr"))
    print("note: scaling the acceptance scales signal and background together. "
          "Gain = how much weaker a signal flux is detectable than at scale 1.")
    print("note: 'LR, macro' uses the likelihood ratio formula of the ROOT "
          "macro instead of the exact Poisson probability.")

    if args.plot:
        top = max(1, int(max(scales)))
        xs = list(range(1, top + 1))
        g_ex = [s1_ex * x / needed(x, z_poisson)[1] for x in xs]
        g_lr = [s1_lr * x / needed(x, z_likelihood_ratio)[1] for x in xs]
        plt = _pyplot()
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(xs, g_ex, lw=2, label="exact Poisson")
        ax.plot(xs, g_lr, lw=1.5, ls="--", label="likelihood ratio (macro)")
        ax.set_xlabel("acceptance scale factor")
        ax.set_ylabel("sensitivity gain")
        ax.set_title(f"b = {b0:g} at scale 1, Z > {z_thr:g}")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot)
        plt.close(fig)
        _saved(args.plot)


# ---------------------------------------------------------------------------
# bins  (macro: counting_statistics)
# ---------------------------------------------------------------------------

def cmd_bins(args):
    parts = None
    if args.demo is not None:
        np = _numpy()
        rng = np.random.default_rng(args.seed)
        events = args.demo
        n_sig = (events + 9) // 10              # macro: every 10th event
        edges = np.linspace(0.0, 10.0, 51)
        h_s = np.histogram(rng.normal(3.0, 0.3, n_sig), edges)[0]
        h_b = np.histogram(rng.uniform(0.0, 10.0, events - n_sig), edges)[0]
        counts = [int(c) for c in h_s + h_b]
        bkg = [events * 0.9 / 50] * 50          # macro: events * 0.9 / nbins
        xs = [float(c) for c in 0.5 * (edges[1:] + edges[:-1])]
        parts = (h_s.tolist(), h_b.tolist())
        print(f"Toy example of counting_statistics({events}) with seed {args.seed}. Generated "
              f"{n_sig} signal and {events - n_sig} background events.")
        print("The model assumes 10% Gaussian signal (3 +- 0.3) and 90% uniform "
              "background from 0 to 10.")
        print(f"Expected background per bin = 0.9 x {events} / 50 = {bkg[0]:g}. "
              "The generated signal count rounds up to a whole event.")
    else:
        if not args.bkg:
            raise SystemExit("poisson_sig.py bins: error: --counts needs --bkg")
        counts = args.counts
        if len(args.bkg) == 1:
            bkg = args.bkg * len(counts)
        elif len(args.bkg) == len(counts):
            bkg = args.bkg
        else:
            raise SystemExit("poisson_sig.py bins: error: give one --bkg value "
                             "or one per bin")
        xs = list(range(1, len(counts) + 1))
        print("Per-bin significance over the expected background")

    z_ex = [z_poisson_signed(n, b) for n, b in zip(counts, bkg)]
    z_lr = [z_likelihood_ratio(n, b) for n, b in zip(counts, bkg)]

    def cl2(z):
        return _fmt_cl_from_p(two_sided_p(z)) if z > 0 else "-"

    rows = []
    for i, (x, n, b, ze, zl) in enumerate(zip(xs, counts, bkg, z_ex, z_lr), 1):
        rows.append([str(i), f"{x:g}", str(n), f"{b:.4g}", _fmt_z(ze),
                     _fmt_z(zl), cl2(ze), cl2(zl)])
    print(ascii_table(["Bin", "x", "n", "b", "Z exact", "Z (LR, macro)",
                       "CL two-sided", "CL two-sided (LR)"], rows, "rrrrrrrr"))
    print("note: Z exact uses P(N >= n | b) for an excess and P(N <= n | b) for "
          "a deficit (negative Z), and is 0 when that probability is 0.5 or "
          "more. The macro's formula gives deficits a positive Z.")

    if args.plot:
        plt = _pyplot()
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 9), sharex=True)
        top.step(xs, counts, where="mid", color="k", lw=2, label="observed")
        if parts:
            top.step(xs, parts[1], where="mid", color="tab:blue", lw=1.5,
                     label="background (toy)")
            top.step(xs, parts[0], where="mid", color="tab:red", lw=1.5,
                     label="signal (toy)")
        top.plot(xs, bkg, ls="--", color="tab:blue", label="expected background")
        top.set_ylabel("counts")
        top.set_ylim(bottom=0)
        top.legend()

        def cl_pct(zs):
            return [100.0 * (1.0 - two_sided_p(z)) if z > 0 else 0.0 for z in zs]

        bottom.plot(xs, cl_pct(z_ex), lw=2, label="exact Poisson")
        bottom.plot(xs, cl_pct(z_lr), lw=1.5, ls="--",
                    label="likelihood ratio (macro)")
        for k in (1, 5):
            bottom.axhline(100.0 * (1.0 - two_sided_p(k)), color="gray", ls=":")
        bottom.set_ylim(0, 110)
        bottom.set_xlabel("x" if parts else "bin")
        bottom.set_ylabel("confidence level [%], two-sided")
        bottom.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(args.plot)
        plt.close(fig)
        _saved(args.plot)


# ---------------------------------------------------------------------------
# xsec, xsec-clean  (macro: dsigmaerror, cleandsigmaerror)
# ---------------------------------------------------------------------------

def _xsec_formula(args, clean, sig, n_in, n_out, dn_in, dn_out, pint):
    if clean:
        return sig / (1.0 - pint) * (dn_in / n_in - pint * dn_out / n_out)
    return sig / (n_in - args.norm * n_out) * (dn_in - args.norm * dn_out) / args.pbin


def _cmd_xsec(args, clean):
    if not math.isfinite(args.sigma_trig) or args.sigma_trig < 0:
        raise SystemExit("the trigger cross section must be finite and nonnegative")
    if clean and not 0.0 <= args.pint < 1.0:
        raise SystemExit("xsec-clean requires 0 <= --pint < 1")
    if clean and (args.n_in == 0.0 or args.n_out == 0.0):
        raise SystemExit("xsec-clean requires positive --n-in and --n-out")
    if not clean and args.n_in == args.norm * args.n_out:
        raise SystemExit("xsec requires a nonzero denominator N_in - norm * N_out")
    nominal = _xsec_formula(args, clean, args.sigma_trig, args.n_in, args.n_out,
                            args.dn_in, args.dn_out, args.pint if clean else None)
    if not math.isfinite(nominal):
        raise SystemExit("the cross section is not finite for the central inputs")

    np = _numpy()
    rng = np.random.default_rng(args.seed)
    events = args.events
    sig = rng.normal(args.sigma_trig, args.sigma_trig_err, events)
    pint = rng.normal(args.pint, args.pint_err, events) if clean else None
    n_in = rng.poisson(args.n_in, events).astype(float)
    n_out = rng.poisson(args.n_out, events).astype(float)
    dn_in = rng.poisson(args.dn_in, events).astype(float)
    dn_out = rng.poisson(args.dn_out, events).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = _xsec_formula(args, clean, sig, n_in, n_out, dn_in, dn_out, pint)

    # Keep the draw order identical in both modes. Reject invalid probabilities
    # without resampling.
    keep = np.isfinite(x)
    rejected = 0
    if clean:
        valid = (pint >= 0.0) & (pint < 1.0)
        outside = events - int(valid.sum())
        if not args.legacy_pint:
            rejected = outside
            keep &= valid

    x = x[keep]
    dropped = events - rejected - x.size
    if x.size < 100:
        reason = (f"Rejected probability draws = {rejected}/{events} "
                  f"({100 * rejected / events:g}%). " if clean else "")
        raise SystemExit(f"{reason}Usable samples = {x.size}/{events}. "
                         "Increase --events to get at least 100 usable samples.")
    below = float((x < 0).mean())
    if args.clip:
        x = np.maximum(x, 0.0)
    r = sample_summary(x, args.interval, np)

    if clean:
        print("Differential cross section with interaction-probability "
              "correction (macro: cleandsigmaerror)")
        print("  dsigma = sigma_trig / (1 - p_int) * (dN_in/N_in - p_int * dN_out/N_out)")
        inputs = [["sigma_trig", f"{args.sigma_trig:g} +- {args.sigma_trig_err:g}"],
                  ["p_int", f"{args.pint:g} +- {args.pint_err:g}"]]
    else:
        print("Differential cross section, Monte Carlo error propagation "
              "(macro: dsigmaerror)")
        print("  dsigma = sigma_trig / (N_in - norm*N_out) * (dN_in - norm*dN_out) / pbin")
        inputs = [["sigma_trig", f"{args.sigma_trig:g} +- {args.sigma_trig_err:g}"],
                  ["pbin", f"{args.pbin:g}"], ["norm", f"{args.norm:g}"]]
    inputs += [["N_in", f"{args.n_in:g}"], ["N_out", f"{args.n_out:g}"],
               ["dN_in", f"{args.dn_in:g}"], ["dN_out", f"{args.dn_out:g}"],
               ["Monte Carlo samples", f"{events}  (seed {args.seed})"]]
    if clean:
        label = ("Legacy probability draws outside [0, 1)" if args.legacy_pint
                 else "Rejected probability draws")
        inputs.append([label, f"{outside}/{events} ({100 * outside / events:g}%)"])
    print(ascii_table(["Input", "Value"], inputs, "lr"))
    if clean and args.legacy_pint:
        print("Legacy sampling keeps probabilities outside [0, 1) when the "
              "cross section is finite.")

    lo, hi, mpv, mean = r["lo"], r["hi"], r["mpv"], r["mean"]
    p_mpv, p_edge = mc_precision(x, args.interval, np)
    rows = [
        ["value with central inputs", f"{nominal:.5g}"],
        ["mean +- RMS", f"{mean:.5g} +- {r['rms']:.4g}"],
        ["median", f"{r['median']:.5g}"],
        ["most probable value (MPV)", _mc_value(mpv, p_mpv) + _mc_note(p_mpv)],
        [f"shortest {_pct(args.interval)} interval",
         f"[{_mc_value(lo, p_edge)}, {_mc_value(hi, p_edge)}]" + _mc_note(p_edge)],
        ["fraction inside, including endpoint ties", _pct(r["content"])],
        ["MPV with errors", _with_errors(mpv, lo, hi)],
        ["mean with errors  (cleandsigmaerror)", _with_errors(mean, lo, hi)],
        ["samples below 0", f"{100.0 * below:.2f}%"
                            + ("  (set to 0 by --clip)" if args.clip else "")],
        ["nonfinite cross sections dropped", str(dropped)],
        ["samples used", str(x.size)],
    ]
    print("\nResult")
    print(ascii_table(["Quantity", "Value"], rows, "ll"))
    if p_mpv > 0.0 or p_edge > 0.0:
        print("note: MC precision = expected change between random seeds, "
              "estimated from 8 parts of the samples. More --events reduce it, "
              "slowly for the interval (as events^-1/3).")
    small = _small_counts((("N_in", args.n_in), ("N_out", args.n_out),
                           ("dN_in", args.dn_in), ("dN_out", args.dn_out)))
    if small:
        print(f"note: {small}. The samples are Poisson draws around the "
              "observed counts, which understates the uncertainty of a small "
              "count: an observed 0 stays 0 in every sample.")

    if args.plot:
        plt = _pyplot()
        fig, ax = plt.subplots(figsize=(7, 6))
        span = (max(float(x.min()), mean - 5 * r["rms"]),
                min(float(x.max()), mean + 5 * r["rms"]))
        if span[1] <= span[0]:
            span = (span[0] - 0.5, span[0] + 0.5)
        ax.hist(x, bins=200, range=span, histtype="step", lw=1.5, color="tab:blue")
        ax.set_yscale("log")
        ax.axvline(lo, color="k", ls="--",
                   label=f"shortest {_pct(args.interval)} interval")
        ax.axvline(hi, color="k", ls="--")
        ax.axvline(mean - r["rms"], color="gray", ls=":", label="mean +- RMS")
        ax.axvline(mean + r["rms"], color="gray", ls=":")
        ax.axvline(mpv, color="tab:red", label="most probable value")
        ax.set_xlabel("dsigma")
        ax.set_ylabel("entries")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot)
        plt.close(fig)
        _saved(args.plot)


def cmd_xsec(args):
    _cmd_xsec(args, clean=False)


def cmd_xsec_clean(args):
    _cmd_xsec(args, clean=True)


# ---------------------------------------------------------------------------
# twoprop  (macro: significancetwopercentages)
# ---------------------------------------------------------------------------

def cmd_twoprop(args):
    np = _numpy()
    stats = _scipy_stats()
    n1, N1, n2, N2 = args.n1, args.N1, args.n2, args.N2
    for n, N, k in ((n1, N1, 1), (n2, N2, 2)):
        if N == 0 or n > N:
            raise SystemExit(f"poisson_sig.py twoprop: error: need 0 <= n{k} <= N{k} "
                             f"and N{k} > 0")
    p1, p2 = n1 / N1, n2 / N2

    # Distribution of the difference when both samples are redrawn around the
    # observed fractions (the macro's model). The difference is
    # (k1*N2 - k2*N1) / (N1*N2), so integer numerators identify equal values.
    if not args.mc and (N1 + 1) * (N2 + 1) <= 4_000_000:
        k1, k2 = np.arange(N1 + 1), np.arange(N2 + 1)
        w = np.outer(stats.binom.pmf(k1, N1, p1), stats.binom.pmf(k2, N2, p2)).ravel()
        num = (k1[:, None] * N2 - k2[None, :] * N1).ravel()
        keep = w > 0
        numerators, inverse = np.unique(num[keep], return_inverse=True)
        weights = np.bincount(inverse, weights=w[keep])
        samples = 0
        how = "exact (all outcome pairs)"
    else:
        rng = np.random.default_rng(args.seed)
        num = (rng.binomial(N1, p1, args.events) * N2
               - rng.binomial(N2, p2, args.events) * N1)
        numerators, counts = np.unique(num, return_counts=True)
        weights = counts.astype(float)
        samples = args.events
        how = f"Monte Carlo, {args.events} samples (seed {args.seed})"
    weights = weights / weights.sum()
    values = numerators / (N1 * N2)

    # The exact resampling mean is the observed difference. Use the same denominator
    # as the interval edges.
    if samples:
        mean = float(np.average(numerators, weights=counts)) / (N1 * N2)
    else:
        mean = (n1 * N2 - n2 * N1) / (N1 * N2)
    rms = math.sqrt(max(0.0, float(np.dot((values - mean) ** 2, weights))))
    # Integer numerators give exact width comparisons, even when two tied intervals
    # cross zero.
    lower, upper, content = shortest_weighted(numerators, weights, args.interval, np)
    lo, hi = lower / (N1 * N2), upper / (N1 * N2)
    hist, edges = np.histogram(values, bins=1000, range=(-1.0, 1.0), weights=weights)
    k = int(np.argmax(hist))
    mop = 0.5 * (edges[k] + edges[k + 1])   # the macro's most probable value
    h = 1.0 / min(N1, N2)               # washes out the lattice k1/N1 - k2/N2
    if samples:                         # Monte Carlo: and the sampling noise
        h = max(h, 0.9 * rms * samples ** -0.2)
    mode = mode_weighted(values, weights, h, rms, np)
    width = hi - lo
    below = float(weights[numerators < 0].sum())
    equal = float(weights[numerators == 0].sum())
    above = float(weights[numerators > 0].sum())

    _, p_fisher = stats.fisher_exact([[n1, N1 - n1], [n2, N2 - n2]])
    p_fisher = min(1.0, float(p_fisher))
    z_fisher = z_from_log_p(math.log(p_fisher / 2.0)) if p_fisher > 0 else INF
    z_fisher = math.copysign(z_fisher, p1 - p2)     # same sign as the z-test
    pool = (n1 + n2) / (N1 + N2)
    se = math.sqrt(pool * (1.0 - pool) * (1.0 / N1 + 1.0 / N2))
    z_pool = (p1 - p2) / se if se > 0 else (0.0 if p1 == p2 else INF)

    def pc(v):
        return f"{round(100.0 * v, 3) + 0.0:.3f}%"      # + 0.0: no '-0.000%'

    def signed_pc(v):
        return f"{round(100.0 * v, 3) + 0.0:+.3f}%"

    offsets = f"{signed_pc(lo - mean)} {signed_pc(hi - mean)}"
    if not lo <= mean <= hi:
        offsets += "  (mean outside interval)"

    print("Difference of two percentages (macro: significancetwopercentages)")
    print(ascii_table(["Input", "Value"], [
        ["sample 1  n1 / N1", f"{n1} / {N1} = {pc(p1)}"],
        ["sample 2  n2 / N2", f"{n2} / {N2} = {pc(p2)}"],
        ["difference", pc(p1 - p2)],
    ], "lr"))

    print(f"\nDifference when both samples are redrawn around the observed "
          f"fractions; {how}")
    print(ascii_table(["Quantity", "Value"], [
        ["mean +- RMS", f"{pc(mean)} +- {pc(rms)}"],
        ["most probable value", pc(mode)],
        ["fullest 0.2% bin  (macro's MOP)", pc(mop)],
        [f"shortest {_pct(args.interval)} interval",
         f"[{pc(lo)}, {pc(hi)}]  (holds {pc(content)})"],
        ["offsets from mean (low, high)", offsets],
        ["interval width", pc(width)],
        ["most probable value / width", f"{mode / width:.3f}" if width > 0 else "-"],
        ["P(difference < 0)", pc(below)],
        ["P(difference = 0)", pc(equal)],
        ["P(difference > 0)", pc(above)],
    ], "ll"))

    print("\nTest of 'both fractions are equal'")
    print(ascii_table(["Test", "Z", "p-value (two-sided)"], [
        ["Fisher exact test (recommended)", _fmt_z(z_fisher), _fmt_p(p_fisher)],
        ["pooled two-proportion z-test", _fmt_z(z_pool),
         _fmt_p(two_sided_p(abs(z_pool)) if math.isfinite(z_pool) else 0.0)],
    ], "lrr"))
    print("note: P(difference < 0) comes from resampling around the observed "
          "fractions. It is not a p-value; use the tests for that.")
    print("note: the macro's most probable value is the fullest 0.2% bin, which "
          "depends on where the bin edges fall on the lattice of possible "
          "differences. The most probable value here is the peak of the "
          "smoothed distribution, or the most likely single value if one "
          "holds 5% or more.")

    if args.plot:
        plt = _pyplot()
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.hist(100.0 * values, bins=100.0 * edges, weights=weights,
                histtype="step", lw=1.5, color="tab:blue")
        support = values[weights > 1e-9]
        pad = 0.05 * (support.max() - support.min() + 1e-3)
        ax.set_xlim(100.0 * (support.min() - pad), 100.0 * (support.max() + pad))
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 3.0 * hist.max())  # exact tails go far below any MC
        ax.axvline(100.0 * lo, color="k", ls="--",
                   label=f"shortest {_pct(args.interval)} interval")
        ax.axvline(100.0 * hi, color="k", ls="--")
        ax.axvline(100.0 * mean, color="tab:red", label="mean")
        ax.axvline(0.0, color="gray", ls=":")
        ax.set_xlabel("difference [%]")
        ax.set_ylabel("probability per 0.2% bin")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot)
        plt.close(fig)
        _saved(args.plot)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _nonneg_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}")
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def _pos_int(text):
    value = _nonneg_int(text)
    if value == 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def _sample_count(text):
    value = _nonneg_int(text)
    if value < 100:
        raise argparse.ArgumentTypeError("must be >= 100")
    return value


def _nonneg_float(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    if not (value >= 0.0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return value


def _pos_float(text):
    value = _nonneg_float(text)
    if value == 0.0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def _interaction_probability(text):
    value = _nonneg_float(text)
    if value >= 1.0:
        raise argparse.ArgumentTypeError("use a probability in the range 0 <= p < 1")
    return value


def _confidence_level(text):
    text = text.strip()
    try:
        value = float(text.removesuffix("%"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    if text.endswith("%") or value > 1.0:
        value /= 100.0
    if not 0.0 < value <= 1.0 - 1e-12:
        raise argparse.ArgumentTypeError("use a value such as 0.95, 95 or 95%")
    return value


def _uncertainty(text):
    """'0.05' -> (0.05, absolute); '20%' -> (0.2, relative to b)."""
    text = text.strip()
    relative = text.endswith("%")
    try:
        value = float(text.removesuffix("%"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    if not (value >= 0.0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return (value / 100.0 if relative else value), relative


COMMANDS =("limit", "onoff", "discovery", "bins", "xsec", "xsec-clean", "twoprop")
RAW = argparse.RawDescriptionHelpFormatter


def _mc_options(p, events):
    p.add_argument("--events", type=_sample_count, default=events,
                   help=f"Monte Carlo samples, at least 100 (default {events})")
    p.add_argument("--seed", type=_nonneg_int, default=1,
                   help="nonnegative random seed (default 1)")
    p.add_argument("--interval", type=_confidence_level, default=ONE_SIGMA,
                   help="shortest interval target, e.g. 95%% "
                        "(default 0.6827 = 1 sigma)")
    p.add_argument("--plot", metavar="FILE", help="save a plot, e.g. out.png")


def _xsec_options(p, clean):
    p.add_argument("--sigma-trig", type=_nonneg_float, required=True,
                   help="nonnegative trigger cross section (macro: sigmatrig)")
    p.add_argument("--sigma-trig-err", type=_nonneg_float, default=0.0,
                   help="its Gaussian uncertainty (macro: sigmatrigerror)")
    if clean:
        p.add_argument("--pint", type=_interaction_probability, required=True,
                       help="interaction probability, 0 <= pint < 1 "
                            "(macro: pint)")
        p.add_argument("--pint-err", type=_nonneg_float, default=0.0,
                       help="its Gaussian uncertainty (macro: pinterror)")
        p.add_argument("--legacy-pint", action="store_true",
                       help="keep finite results from probability draws outside "
                            "[0, 1) for earlier runs")
    else:
        p.add_argument("--pbin", type=_pos_float, required=True,
                       help="bin width the result is divided by (macro: pbin)")
        p.add_argument("--norm", type=_nonneg_float, required=True,
                       help="normalization of the target-out counts "
                            "(macro: normalization)")
    p.add_argument("--n-in", type=_nonneg_float, required=True,
                   help="total counts, target in (macro: Nin)")
    p.add_argument("--n-out", type=_nonneg_float, required=True,
                   help="total counts, target out (macro: Nout)")
    p.add_argument("--dn-in", type=_nonneg_float, required=True,
                   help="counts in the bin, target in (macro: dnin)")
    p.add_argument("--dn-out", type=_nonneg_float, required=True,
                   help="counts in the bin, target out (macro: dnout)")
    p.add_argument("--clip", action="store_true",
                   help="set negative values to 0, as the ROOT macro does")
    _mc_options(p, 100000)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="poisson_sig.py",
        description="Counting statistics: limits, significance and Monte Carlo "
                    "error propagation. Python port of counting_statistics.C.",
        epilog="examples:\n"
               "  python3 poisson_sig.py 0 0.22                      limits, all methods\n"
               "  python3 poisson_sig.py 0 0.22 --cl 95%             explicit percentage\n"
               "  python3 poisson_sig.py onoff 12 40 --alpha 0.1     measured background\n"
               "  python3 poisson_sig.py discovery 0.0281            counts for 3 sigma\n"
               "  python3 poisson_sig.py bins --demo 10000           macro's counting_statistics toy\n"
               "  python3 poisson_sig.py twoprop 30 200 18 210       two percentages\n"
               "  python3 poisson_sig.py xsec-clean --sigma-trig 50 --pint 0.1 "
               "--pint-err 0.01 --n-in 1e5 --n-out 2e4 --dn-in 40 --dn-out 6\n"
               "\nRun 'python3 poisson_sig.py SUBCOMMAND -h' for each subcommand.",
        formatter_class=RAW)
    sub = parser.add_subparsers(dest="command", metavar="SUBCOMMAND")

    p = sub.add_parser(
        "limit", formatter_class=RAW,
        help="limits and significance over a background (default)",
        description="Limits on the signal mean, the significance of an excess, "
                    "and the signal needed for a 1-5 sigma excess, for a "
                    "Poisson count over a background that is known exactly or, "
                    "with --bkg-err, has a Gaussian uncertainty.",
        epilog="examples:\n"
               "  python3 poisson_sig.py 0 0.22                 95% CL limits, all methods\n"
               "  python3 poisson_sig.py 5 0.5 --cl 90%         excess, 90% CL intervals\n"
               "  python3 poisson_sig.py 0 3 --sensitivity      add expected limits\n"
               "  python3 poisson_sig.py 0 0.22 --method fc     Feldman-Cousins only\n"
               "  python3 poisson_sig.py 0 0.22 --bkg-err 0.05  background 0.22 +- 0.05\n"
               "  python3 poisson_sig.py 0 0.22 --bkg-err 20%   background 0.22 +- 20%\n"
               "  python3 poisson_sig.py 0 0.22 --power 0.9     90% chance column\n"
               "  python3 poisson_sig.py 0 0.22 --plot reach.png  picture of that table")
    p.add_argument("n_obs", type=_nonneg_int,
                   help="observed number of events (signal candidates, "
                        "background included)")
    p.add_argument("background", type=_nonneg_float,
                   help="expected number of background events")
    p.add_argument("--cl", type=_confidence_level, default=0.95,
                   help="confidence level, e.g. 0.95, 95 or 95%% (default 0.95)")
    p.add_argument("--method", default="all",
                   choices=["all", "fc", "neyman", "cls", "bayes"],
                   help="which method(s) to show (default all; "
                        "fc = Feldman-Cousins is the recommended one)")
    p.add_argument("--sensitivity", action="store_true",
                   help="add a column with the average upper limit expected "
                        "with background only")
    p.add_argument("--bkg-err", type=_uncertainty, metavar="SIGMA",
                   help="Gaussian uncertainty of the background (truncated at "
                        "0), absolute such as 0.05 or relative such as 20%%")
    p.add_argument("--power", type=_confidence_level, default=0.95,
                   help="chance of reaching each Z in the 'signal needed' "
                        "table, shown next to 0.5 (default 0.95)")
    p.add_argument("--plot", metavar="FILE",
                   help="save the chance of reaching each 1-5 sigma goal "
                        "against the true signal, e.g. reach.png")
    p.set_defaults(func=cmd_limit)

    p = sub.add_parser(
        "onoff", formatter_class=RAW,
        help="significance with background counted in a control region",
        description="Significance of an excess when the background is counted "
                    "in an off (control) region. Expected background in the on "
                    "region = alpha * n_off. Port of the macro's poisson(), "
                    "whose 'scale' is alpha.",
        epilog="example:\n  python3 poisson_sig.py onoff 12 40 --alpha 0.1")
    p.add_argument("n_on", type=_nonneg_int, help="counts in the on (signal) region")
    p.add_argument("n_off", type=_nonneg_int, help="counts in the off (control) region")
    p.add_argument("--alpha", type=_pos_float, required=True,
                   help="on/off exposure ratio (macro: scale)")
    p.set_defaults(func=cmd_onoff)

    p = sub.add_parser(
        "discovery", formatter_class=RAW,
        help="counts needed for a Z-sigma excess vs acceptance",
        description="Smallest count giving Z > threshold for a given background, "
                    "and the sensitivity gain when the acceptance (signal and "
                    "background together) is scaled. Port of the macro's "
                    "AcceptanceScaling(), which used b = 0.0281 and Z > 3.",
        epilog="example:\n  python3 poisson_sig.py discovery 0.0281 --z 3 --plot scale.png")
    p.add_argument("background", type=_nonneg_float,
                   help="expected background at acceptance scale 1")
    p.add_argument("--z", type=_pos_float, default=3.0,
                   help="significance threshold in sigma (default 3)")
    p.add_argument("--scales", type=_pos_float, nargs="+",
                   default=[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000],
                   help="acceptance scale factors for the table")
    p.add_argument("--plot", metavar="FILE",
                   help="save gain vs scale (1 to the largest scale), e.g. scale.png")
    p.set_defaults(func=cmd_discovery)

    p = sub.add_parser(
        "bins", formatter_class=RAW,
        help="per-bin significance of a histogram",
        description="Significance and two-sided CL of each bin over an expected "
                    "background. Port of the macro's counting_statistics(); --demo reruns "
                    "its toy example.",
        epilog="examples:\n"
               "  python3 poisson_sig.py bins --counts 4 9 21 6 --bkg 5\n"
               "  python3 poisson_sig.py bins --demo 10000 --plot cl.png")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--counts", type=_nonneg_int, nargs="+",
                        help="observed counts per bin")
    source.add_argument("--demo", type=_pos_int, metavar="EVENTS",
                        help="generate the macro's toy histogram with EVENTS entries")
    p.add_argument("--bkg", type=_nonneg_float, nargs="+",
                   help="expected background: one value for all bins, or one per bin")
    p.add_argument("--seed", type=_nonneg_int, default=1,
                   help="nonnegative random seed for --demo (default 1)")
    p.add_argument("--plot", metavar="FILE", help="save a plot, e.g. cl.png")
    p.set_defaults(func=cmd_bins)

    p = sub.add_parser(
        "xsec", formatter_class=RAW,
        help="Monte Carlo errors of a differential cross section",
        description="dsigma = sigma_trig / (N_in - norm*N_out) * "
                    "(dN_in - norm*dN_out) / pbin, with Gaussian sigma_trig and "
                    "Poisson counts. Port of the macro's dsigmaerror().",
        epilog="example:\n  python3 poisson_sig.py xsec --sigma-trig 50 --sigma-trig-err 2 "
               "--pbin 0.1 --norm 0.8 --n-in 1e5 --n-out 2e4 --dn-in 40 --dn-out 6")
    _xsec_options(p, clean=False)
    p.set_defaults(func=cmd_xsec)

    p = sub.add_parser(
        "xsec-clean", formatter_class=RAW,
        help="the same with interaction-probability correction",
        description="dsigma = sigma_trig / (1 - p_int) * "
                    "(dN_in/N_in - p_int * dN_out/N_out), with Gaussian sigma_trig "
                    "and p_int and Poisson counts. Port of the macro's "
                    "cleandsigmaerror(). Discard probability draws outside "
                    "[0, 1) without replacement. Use --legacy-pint to reproduce "
                    "earlier sampling. The --clip option applies separately "
                    "to negative cross sections.",
        epilog="example:\n  python3 poisson_sig.py xsec-clean --sigma-trig 50 "
               "--sigma-trig-err 2 --pint 0.1 --pint-err 0.01 --n-in 1e5 "
               "--n-out 2e4 --dn-in 40 --dn-out 6 --interval 95%")
    _xsec_options(p, clean=True)
    p.set_defaults(func=cmd_xsec_clean)

    p = sub.add_parser(
        "twoprop", formatter_class=RAW,
        help="difference of two percentages",
        description="Difference of two fractions n1/N1 - n2/N2: its distribution "
                    "when both samples are redrawn around the observed fractions "
                    "(the macro's model), and tests of whether the fractions "
                    "differ. Use all outcome pairs if (N1 + 1) * (N2 + 1) is at "
                    "most 4,000,000. Above that limit the program uses Monte "
                    "Carlo sampling. Port of the macro's "
                    "significancetwopercentages().",
        epilog="example:\n  python3 poisson_sig.py twoprop 30 200 18 210 --plot diff.png")
    p.add_argument("n1", type=_nonneg_int, help="successes in sample 1")
    p.add_argument("N1", type=_pos_int, help="size of sample 1")
    p.add_argument("n2", type=_nonneg_int, help="successes in sample 2")
    p.add_argument("N2", type=_pos_int, help="size of sample 2")
    p.add_argument("--mc", action="store_true",
                   help="use Monte Carlo even when there are at most 4,000,000 "
                        "outcome pairs")
    _mc_options(p, 1000000)
    p.set_defaults(func=cmd_twoprop)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not argv:
        parser.print_help()
        return
    if argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv.insert(0, "limit")             # poisson_sig.py N B  ==  limit N B
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
