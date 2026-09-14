"""
test_stage2.py
Stage 2 test - validates the LIF neuron model's dynamics against the
analytic LIF solution, then benchmarks it at the real FAFB v783 scale
(139,255 neurons) on CPU and, if available, your GPU.

Run:
    python test_stage2.py
"""
import math
import time
import torch

from brain.neuron import LIFNeurons, LIFParams


def run_correctness_tests():
    print("=" * 70)
    print("CORRECTNESS TESTS (single/small neuron populations)")
    print("=" * 70)

    # zero input -> never spikes, stays at rest
    p = LIFParams()
    n = LIFNeurons(5, p, device="cpu")
    total = sum(n.step(torch.zeros(5)).sum().item() for _ in range(100))
    assert total == 0
    print("[PASS] zero input -> no spikes")

    # analytic ISI check
    R_I, threshold, tau_m, dt, refractory = 2.0, 1.0, 20.0, 1.0, 2
    analytic_t_star = -tau_m * math.log(1 - threshold / R_I)
    p2 = LIFParams(tau_m=tau_m, v_threshold=threshold, refractory_steps=refractory, dt=dt)
    n2 = LIFNeurons(1, p2, device="cpu")
    current = torch.tensor([R_I])
    spike_steps = [t for t in range(300) if n2.step(current).item() > 0]
    assert len(spike_steps) >= 5
    first_spike_time = spike_steps[0] * dt
    assert abs(first_spike_time - analytic_t_star) < 3.0, \
        f"first spike at {first_spike_time}, analytic predicts {analytic_t_star:.2f}"
    isis = [b - a for a, b in zip(spike_steps[:-1], spike_steps[1:])]
    assert max(isis[1:]) - min(isis[1:]) <= 1, "firing should be periodic under constant current"
    print(f"[PASS] first-spike timing ({first_spike_time:.1f} steps) matches analytic "
          f"LIF solution ({analytic_t_star:.2f}), steady ISI={isis[-1]} steps")

    # subthreshold never spikes
    p3 = LIFParams(tau_m=20.0, v_threshold=1.0)
    n3 = LIFNeurons(1, p3, device="cpu")
    sub_current = torch.tensor([0.9])
    sub_spikes = sum(n3.step(sub_current).sum().item() for _ in range(500))
    assert sub_spikes == 0
    print(f"[PASS] subthreshold current never spikes (asymptotic V={n3.v.item():.4f})")

    # F-I curve monotonic
    rates = []
    for R_I_test in [1.05, 1.2, 1.5, 2.0, 3.0, 5.0]:
        p4 = LIFParams(tau_m=20.0, v_threshold=1.0, refractory_steps=2, dt=1.0)
        n4 = LIFNeurons(1, p4, device="cpu")
        c = torch.tensor([R_I_test])
        rate = sum(n4.step(c).item() for _ in range(500)) / 500.0
        rates.append(rate)
    assert all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1))
    print(f"[PASS] F-I curve monotonically increasing: {[f'{r:.3f}' for r in rates]}")

    print()


def run_benchmark(device):
    N = 139255  # real FAFB v783 neuron count
    params = LIFParams()
    neurons = LIFNeurons(N, params, device=device)
    torch.manual_seed(0)
    current = (torch.rand(N) * 1.5).to(device)

    n_steps = 200
    # warmup (esp. important for CUDA - first call includes kernel compilation/caching)
    for _ in range(5):
        neurons.step(current)
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    total_spikes = 0
    for _ in range(n_steps):
        total_spikes += neurons.step(current).sum().item()
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    print(f"  device={device:5s}  N={N:,} neurons  {n_steps} steps  "
          f"total={t1-t0:.3f}s  ({(t1-t0)/n_steps*1000:.3f} ms/step)  "
          f"spikes={int(total_spikes):,}")


if __name__ == "__main__":
    run_correctness_tests()

    print("=" * 70)
    print("PERFORMANCE BENCHMARK AT REAL BRAIN SCALE (139,255 neurons)")
    print("=" * 70)
    run_benchmark("cpu")
    if torch.cuda.is_available():
        run_benchmark("cuda")
    else:
        print("  CUDA not available - skipping GPU benchmark")

    print()
    print("STAGE 2 COMPLETE")
