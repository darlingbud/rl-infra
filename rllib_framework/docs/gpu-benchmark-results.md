# Mimic GPU Benchmark

- Baseline commit: `32013dda12714ed2a1848b4ef98b39f27e01283c`
- Device: NVIDIA GeForce RTX 4060 Laptop GPU
- PyTorch: 2.7.0+cu128
- Workload: 2000000 frames; warmup 3; 10 repetitions
- Fair comparison: baseline vs optimized public default uses full validation; trusted timings are reported separately and are not counted as default-path speedups.

| Operation | Batch | Selected / ratio | Baseline ms | Default ms | Trusted ms |
|---|---:|---|---:|---:|---:|
| reference_read | 8 | — | 0.3335 | 0.1375 | 0.0523 |
| reset_with_perturbation | 8 | 1 | 5.4274 | 4.8205 | 4.7652 |
| reset_with_perturbation | 8 | 8 | 8.2320 | 5.4616 | 5.4271 |
| advance | 8 | 0.0 | 0.9856 | 0.5470 | 0.4991 |
| reference_read | 128 | — | 0.3266 | 0.1123 | 0.0528 |
| reset_with_perturbation | 128 | 13 | 9.9252 | 5.5449 | 5.4423 |
| reset_with_perturbation | 128 | 128 | 47.9758 | 5.6254 | 7.5139 |
| advance | 128 | 0.0 | 0.9641 | 0.6285 | 0.5330 |

Full measurement data: `gpu-benchmark-results.json`.

## Scope and caveats

These are isolated CUDA-event timings, not simulator or training throughput.
The JSON also records wall time including device completion. The timed advance
workload has no actions, rewards, tracking similarities, or final observations;
it does not measure the cost of the complete collection path. Only one trajectory
is used. Small repetition counts and laptop GPU clock variation limit precision;
trusted mode is not guaranteed faster in every sample. Do not extrapolate these
numbers to larger batches, multi-trajectory workloads or real Isaac Lab training.

Vectorized perturbations preserve ranges and rotation conventions but change RNG
draw ordering compared with the old implementation. Public validation remains
synchronous by default; callers may explicitly choose the documented trusted path.
Tensor terminal observations are cloned to preserve pre-reset snapshot ownership.
The benchmark requires enough frames that sampled episodes do not finish during
warmup and timed advance calls; an early completion is reported as an error rather
than silently timing an inactive episode.
