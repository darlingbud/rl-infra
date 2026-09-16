from pathlib import Path
import subprocess
import unittest

from sim2real.cli.reward_visualize import payload
from sim2real.config.runtime import compose_experiment


ROOT=Path(__file__).resolve().parents[2]


class RewardVisualizerTests(unittest.TestCase):
    def test_payload_uses_resolved_experiment_without_writes(self):
        experiment=compose_experiment(ROOT,['motion.bundle=assets/motions/kuabu_freebase_dynamics_velocity_v1'])
        result=payload(experiment)
        self.assertEqual(result['experiment'],'default')
        self.assertEqual(result['reward']['kind'],'zest')
        self.assertEqual(len(result['reward']['terms']),14)
        self.assertNotIn('joint_limits',result['reward']['terms'])
        self.assertEqual(result['control_dt'],.02)
        self.assertEqual(result['termination']['foot_position_error_m'],.15)
        self.assertEqual(result['motion']['bundle'],'assets/motions/kuabu_freebase_dynamics_velocity_v1')

    def test_browser_script_parses_on_project_node_runtime(self):
        page=(ROOT/'tools/reward_visualizer/reward_visualizer.html').read_text()
        for section in page.split('<script>')[1:]:
            script=section.split('</script>')[0]
            result=subprocess.run(['node','-e','new Function(require("fs").readFileSync(0,"utf8"))'],
                                  input=script,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__ == '__main__':
    unittest.main()
