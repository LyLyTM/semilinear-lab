"""Census of the SemiLinearCache headline claims (arXiv:2612.50343).

The abstract reports: +1.25 ms per skip and zero extra peak allocated VRAM
on FLUX.1-dev; one frozen predictor across five backbones leads all metrics
on SD3.5-Large (up to 1.49x iso-quality speedup); wins 18/18 BD-Latency
comparisons on FLUX.1-dev and Wan2.1-1.3B; strong structural fidelity on
DiT-XL/2 and SANA-600M; open-loop extrapolation and direct step reduction
remain competitive on smoother or lightweight models.

It does not name the metrics, baselines, prompt/seed counts, absolute
latency or quality values, the iso-quality tolerance, BD-Latency margins,
how the 18 comparisons split across the two models, skip counts, hardware,
resolution, step counts, batch size, or confidence intervals.  This module
computes exactly (Fraction where rational) what the headline locks down and
which extreme scenarios remain compatible with it.  It does not run the
original system.
"""
from fractions import Fraction
import math

SPEEDUP = Fraction(149, 100)          # up to 1.49x iso-quality, SD3.5-Large
OVERHEAD_MS = Fraction(125, 100)      # 1.25 ms per skip, FLUX.1-dev
BD_WINS = 18
BD_TOTAL = 18
BACKBONES = 5


def time_remaining(speedup=SPEEDUP):
    """Fraction of baseline wall time left at the given speedup."""
    return Fraction(1, 1) / speedup


def time_saved_fraction(speedup=SPEEDUP):
    return 1 - time_remaining(speedup)


def absolute_times(baseline_seconds, speedup=SPEEDUP):
    """(new_seconds, saved_seconds) as Fractions for a baseline total."""
    base = Fraction(str(baseline_seconds))
    new = base / speedup
    return new, base - new


def min_skipped_compute_fraction(speedup=SPEEDUP):
    """Amdahl floor: even with zero overhead, reaching `speedup` requires
    skipping at least this fraction of baseline compute."""
    return time_saved_fraction(speedup)


def overhead_total_ms(skips, batch_rows=1):
    """Total predictor overhead if 1.25 ms is per skip per batch row and
    scales linearly with rows (batch size at measurement is unstated)."""
    return OVERHEAD_MS * skips * batch_rows


def overhead_share_of_step(step_ms):
    """Overhead as a fraction of one full step's compute."""
    return OVERHEAD_MS / Fraction(str(step_ms))


def net_saving_per_skip_ms(step_ms):
    """Gross saving from skipping one full step minus predictor overhead."""
    return Fraction(str(step_ms)) - OVERHEAD_MS


def overhead_share_of_total(skips, baseline_seconds, batch_rows=1):
    total_ms = Fraction(str(baseline_seconds)) * 1000
    return overhead_total_ms(skips, batch_rows) / total_ms


def sign_test_p(wins, total):
    """One-sided sign-test p-value P(X >= wins) under p=1/2, exact."""
    num = sum(math.comb(total, i) for i in range(wins, total + 1))
    return Fraction(num, 2 ** total)


def fragility(wins=BD_WINS, total=BD_TOTAL, alpha=0.05):
    """Smallest number of wins flipped to losses that pushes the one-sided
    sign-test p-value above alpha."""
    flips = 0
    while float(sign_test_p(wins - flips, total)) <= alpha:
        flips += 1
    return flips


def wilson_interval(wins, total, z=1.959964):
    phat = wins / total
    den = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / den
    half = z * math.sqrt(phat * (1 - phat) / total
                         + z * z / (4 * total * total)) / den
    return centre - half, centre + half


def split_scenarios(total=BD_TOTAL):
    """Possible (model_a, model_b) splits of the 18 comparisons; the
    abstract does not state the split, so per-model evidence ranges from
    17+1 to 9+9."""
    return [(a, total - a) for a in range(1, total)]


def mean_speedup_bounds(cells, best=SPEEDUP, floor=Fraction(9, 10)):
    """'Up to 1.49x' is a maximum over an unstated grid.  If the other
    cells sit at `floor` (e.g. 0.9x, slower than baseline), the grid mean
    can be this low while the headline stays true."""
    return (best + floor * (cells - 1)) / cells


def win_claim_coverage():
    """Backbones with an explicit win/lead claim vs qualitative wording."""
    explicit = 3   # SD3.5-Large leads; FLUX.1-dev + Wan2.1-1.3B BD wins
    qualitative = 2  # DiT-XL/2, SANA-600M: 'strong structural fidelity'
    return explicit, qualitative, BACKBONES
