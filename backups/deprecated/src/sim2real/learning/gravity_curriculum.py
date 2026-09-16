# Archived: retired grouped/initialization DR contract.
"""RSL adapter for the motion-feasibility gravity curriculum."""
import json
from pathlib import Path

from omegaconf import OmegaConf

from sim2real.curricula.gravity import GravityCurriculum


class GravityCurriculumController:
    def __init__(self, env, config, directory):
        self.env = env.unwrapped
        self.config = OmegaConf.to_container(config, resolve=True)
        self.course = GravityCurriculum(self.config)
        self.events = Path(directory) / "gravity_curriculum_events.jsonl"
        self.apply()

    def apply(self):
        self.env.set_gravity_level(self.course.level)

    def state_dict(self):
        return self.course.state_dict()

    def load_state_dict(self, state):
        self.course.load_state_dict(state)
        self.apply()

    @staticmethod
    def metrics(raw):
        if raw.get("Episode/completed_count", 0) <= 0:
            return None
        return {
            "foot_rms_m": raw["Tracking/foot_position_rms_m"],
            "worst_foot_error_m": raw["Episode/worst_foot_error_m"],
            "failure_fraction": raw["Termination/failure_episode_fraction"],
            "action_saturation_fraction": raw["Control/squash_saturation_fraction"],
        }

    def after_training_iteration(self, *, runner, iteration, obs, **_):
        raw = getattr(runner, "capability_metrics", {})
        metrics = self.metrics(raw)
        upgraded = metrics is not None and self.course.observe(metrics)
        progress = sum(self.course.window) / self.course.window.maxlen
        if runner.writer:
            runner.writer.add_scalar("MotionCurriculum/gravity_level", self.course.level, iteration)
            runner.writer.add_scalar("MotionCurriculum/gravity_m_s2", 9.81 * self.course.level, iteration)
            runner.writer.add_scalar("MotionCurriculum/stage", self.course.stage, iteration)
            runner.writer.add_scalar("MotionCurriculum/pass_window_progress", progress, iteration)
            runner.writer.add_scalar("MotionCurriculum/completed", float(self.course.complete), iteration)
        if upgraded:
            previous = self.course.levels[self.course.stage - 1]
            self.apply()
            event = {"iteration": iteration, "previous_level": previous,
                     "new_level": self.course.level, "metrics": metrics}
            with self.events.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
            print("GRAVITY_CURRICULUM " + json.dumps(event), flush=True)
        return obs
