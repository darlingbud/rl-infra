# OhMyAMP integration provenance

The opt-in `amp_multi_turn` implementation is adapted from the user-provided
`OhMyAMP_MultiTurn/ohmyamp` source tree. Only its custom command, MDP terms,
AMP feature layout, and AMP-PPO hooks are retained. IsaacLab supplies common
MDP terms and manager execution; the repository supplies the discriminator
network and Go2 asset snapshot.

`rl_infra/backends/isaaclab/multi_turn/actuator.py` and the CoM/force-burst
helpers in `events.py` are adapted from `unitree_rl_lab`, licensed under
Apache-2.0; the original license is included as `LICENSE.unitree`.
Modifications remove unused actuator variants, long embedded explanations,
and machine-specific dependencies. Configuration values live in grouped YAML.

Exact input-source SHA-256 values are recorded in
`assets/motions/amp_multi_turn/motion_manifest.json`. The source tree is needed
only to rebuild or independently audit the imported reference data, never to train.

Imported Unitree source files (SHA-256 of the working-tree bytes):

- `assets/robots/unitree.py`: `08441904a331bc67c47f01a4ad132bad5f69faba74960a4d867a53fbea10d342`
- `assets/robots/unitree_actuators.py`: `96fa850770b45bd17fa2465e7b9a9e042163e767e948c83e6dd583b47afd0b58`
- `tasks/mimic/mdp/events.py`: `3f55245b5e0c40a4aa16f34f89a736b3b02d46b6bae89870d3c51ae1a923656b`
