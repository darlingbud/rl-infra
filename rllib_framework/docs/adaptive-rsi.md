# Adaptive reference-start sampling

`rl_infra.motion.AdaptiveRSISampler` owns the independent RSI curriculum and
random generator. `MimicEpisode` in `rl_infra.task` uses it for episode starts and can
feed back each transition's `TaskResult.tracking_similarity` through the
`tracking_similarities` argument to `advance()`.

The sampler uses a unified pool of trajectory-local buckets over valid start
frames `0..T-2`. It samples a bucket first, then samples a frame uniformly from
that bucket. Defaults are adaptive mode, 5 frames per bucket, EMA alpha 0.005,
base temperature 1.0, and a 0.15 uniform probability mix. Uniform mode samples
all buckets equally. Adaptive mode combines softmax difficulty probabilities
with the uniform mix; its softmax temperature is
`base_temperature / log(1 + bucket_count)`.

When an episode ends and every executed step supplied a tracking similarity,
`MimicEpisode` divides their sum by the smaller of the remaining trajectory steps
at the episode start and the configured maximum episode steps. Steps skipped
after an early failure contribute no score. The episode updates only its start
bucket; episodes for the same bucket in one update batch are averaged before
the EMA update. If any step omitted its similarity, that episode does not
update the sampler.

The standalone sampler `state_dict()` contains difficulties, RNG state,
trajectory-content/order fingerprint, and `bin_frames`. Restore rejects a
different trajectory content/order or a different bucket width. This is
sampler-level persistence only; it is not an RLlib checkpoint integration.
The YAML defaults are in `configs/task/mimic.yaml`; `motion.paths` must be
populated with trajectories for a concrete run.

The sampler, reference-motion query, and task episode tests provide independent
behavior evidence. No simulator, RLlib EnvRunner, or training-loop integration
is claimed here.
