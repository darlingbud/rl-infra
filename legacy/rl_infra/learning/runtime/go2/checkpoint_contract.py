"""Versioned Go2 training-checkpoint and fresh-episode restore semantics."""

CHECKPOINT_FORMAT = "go2-shared-v2"
TASK_SEMANTICS_VERSION = "go2_reference_tracking_v1"
RESUME_PHYSICS_SEMANTICS = {
    "episode_state": "discarded; recovery starts fresh episodes",
    "solver_state": "not restored",
    "learning_state": "restored",
    "sampler_and_rng": "restored before fresh-episode reset",
    "disturbance_schedule": "episode-local timers/pulses reset; schedule identity and RNG restored",
}
