"""Print census tables for the SemiLinearCache headline (arXiv:2612.50343)."""
from fractions import Fraction

import semilinear_lab as sl


def pct(fr):
    return f"{float(fr) * 100:.2f}%"


print("== 1.49x iso-quality speedup (SD3.5-Large, 'up to') ==")
print(f"time remaining {pct(sl.time_remaining())}, saved {pct(sl.time_saved_fraction())}")
for base in ["0.5", "1", "2", "5", "10"]:
    new, saved = sl.absolute_times(base)
    print(f"  baseline {base:>4}s -> {float(new):.3f}s (saves {float(saved):.3f}s)")
print(f"Amdahl floor: >= {pct(sl.min_skipped_compute_fraction())} of baseline "
      "compute must be skipped even at zero overhead")
for cells in [3, 5, 9, 18]:
    print(f"  'up to' over {cells} cells, others 0.9x -> grid mean "
          f"{float(sl.mean_speedup_bounds(cells)):.3f}x")

print("\n== Overhead 1.25 ms/skip (FLUX.1-dev) ==")
for skips in [5, 10, 20, 40]:
    print(f"  {skips:>2} skips -> {float(sl.overhead_total_ms(skips)):.2f} ms "
          f"(batch 8 rows, if per-row: {float(sl.overhead_total_ms(skips, 8)):.0f} ms)")
for step in [5, 10, 25, 50, 100, 200]:
    print(f"  step {step:>3} ms: overhead eats {pct(sl.overhead_share_of_step(step))} "
          f"of the skipped step, net saving {float(sl.net_saving_per_skip_ms(step)):.2f} ms")
for base in ["0.5", "2", "10"]:
    print(f"  20 skips on {base}s generation = {pct(sl.overhead_share_of_total(20, base))} of total")

print("\n== 18/18 BD-Latency wins (FLUX.1-dev + Wan2.1-1.3B) ==")
print(f"sign-test p (independent) = {float(sl.sign_test_p(18, 18)):.2e}")
lo, hi = sl.wilson_interval(18, 18)
print(f"Wilson 95% for win rate: [{lo:.3f}, {hi:.3f}]")
print(f"fragility: {sl.fragility()} flips cross p=0.05")
for a, b in [(9, 9), (12, 6), (17, 1)]:
    print(f"  split {a}+{b}: per-model sign p = "
          f"{float(sl.sign_test_p(a, a)):.4g} / {float(sl.sign_test_p(b, b)):.4g}")

print("\n== Coverage across five backbones ==")
e, q, t = sl.win_claim_coverage()
print(f"explicit lead/win claim {e}/{t}; qualitative 'strong fidelity' {q}/{t}; "
      "abstract concedes open-loop/step-reduction competitive on "
      "smoother/lightweight models")
print("BD-Latency margins, metric names, baselines, n prompts/seeds, "
      "iso-quality tolerance, absolute latency/quality/VRAM: not in abstract")
