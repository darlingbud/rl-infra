# Archived: retired grouped/initialization DR contract.
"""Capability-driven gravity restoration, independent from Sim2Real DR."""
from collections import deque


class GravityCurriculum:
    def __init__(self, config):
        self.config = dict(config)
        self.levels = [float(value) for value in config["levels"]]
        self.stage = 0
        self.window = deque(maxlen=int(config["window_iterations"]))

    @property
    def level(self):
        return self.levels[self.stage]

    @property
    def complete(self):
        return self.stage == len(self.levels) - 1

    def passes(self, metrics):
        c = self.config
        return (
            metrics["foot_rms_m"] <= float(c["foot_rms_max_m"])
            and metrics["worst_foot_error_m"] <= float(c["worst_foot_error_max_m"])
            and metrics["failure_fraction"] <= float(c["failure_fraction_max"])
            and metrics["action_saturation_fraction"] <= float(c["action_saturation_fraction_max"])
        )

    def observe(self, metrics):
        if self.complete:
            return False
        self.window.append(self.passes(metrics))
        if len(self.window) < self.window.maxlen or not all(self.window):
            return False
        self.stage += 1
        self.window.clear()
        return True

    def state_dict(self):
        return {"stage": self.stage, "window": list(self.window)}

    def load_state_dict(self, state):
        stage = int(state["stage"])
        if not 0 <= stage < len(self.levels):
            raise ValueError("Invalid gravity curriculum stage")
        self.stage = stage
        self.window.clear()
        self.window.extend(bool(value) for value in state.get("window", []))
