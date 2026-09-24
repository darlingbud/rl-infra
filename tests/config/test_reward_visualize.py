from pathlib import Path
import subprocess
import unittest

from sim2real.cli.reward_visualize import payload
from sim2real.config.runtime import compose_experiment


ROOT=Path(__file__).resolve().parents[2]


def node_can_load_modules():
    """本机 node 是否真的能跑（PATH 里的 node 可能是编辑器注入的 shim，缺 require/fs）。

    只有真能加载模块时才值得解析 HTML 内联脚本；否则会把它当成代码错误。
    """
    try:
        probe=subprocess.run(['node','-e','require("fs");process.stdout.write("ok")'],
                             text=True,capture_output=True)
    except OSError:
        return False
    return probe.returncode==0 and probe.stdout=='ok'


class RewardVisualizerTests(unittest.TestCase):
    def test_payload_uses_resolved_experiment_without_writes(self):
        experiment=compose_experiment(ROOT,['motion.bundle=assets/motions/kuabu_freebase_dynamics_velocity_v1'])
        result=payload(experiment)
        self.assertEqual(result['experiment'],'default')
        self.assertEqual(result['reward']['kind'],'zest')
        # 逐名对照解析后的实验，而不是写死数量：奖励项增减时失败信息直接给出差异，
        # 也让"payload 用的确实是解析结果"这件事一直被守住（payload 无任何过滤）。
        # 当前为 15 项（base_position … survival）；joint_velocity 等默认关闭的项仍在列表里，
        # 关闭体现在参数上，不体现在列表里。joint_limits 是更早的旧项，不应再出现。
        expected=list(experiment.config.reward.terms)
        self.assertEqual(list(result['reward']['terms']),expected)
        self.assertNotIn('joint_limits',result['reward']['terms'])
        self.assertEqual(result['control_dt'],.02)
        self.assertEqual(result['termination']['foot_position_error_m'],.08)
        # base_height_error_m 已是任务里正式定义的终止条件（0.25 m），不再是需要排除的旧键；
        # 之前那条 assertNotIn 是它还没进配置时写下的，属于过时断言。
        self.assertAlmostEqual(result['termination']['base_height_error_m'],.25)
        self.assertAlmostEqual(result['termination']['base_orientation_error_rad'],0.3490658503988659)
        passing = experiment.config.randomization.capability.passing
        self.assertEqual(passing.error_gates.foot_position_max_m.threshold,.04)
        self.assertEqual(passing.error_gates.base_position_error_m.threshold,.05)
        self.assertAlmostEqual(passing.error_gates.base_orientation_error_rad.threshold,0.17453292519943295)
        self.assertEqual(passing.error_gates.foot_position_max_m.fraction_min,.95)
        self.assertEqual(passing.error_gates.base_position_error_m.fraction_min,.95)
        self.assertEqual(result['motion']['bundle'],'assets/motions/kuabu_freebase_dynamics_velocity_v1')

    def test_browser_script_parses_on_project_node_runtime(self):
        if not node_can_load_modules():
            self.skipTest('本机 node 不可用或为编辑器 shim，无法执行内联脚本解析检查')
        page=(ROOT/'tools/reward_visualizer/reward_visualizer.html').read_text()
        for section in page.split('<script>')[1:]:
            script=section.split('</script>')[0]
            result=subprocess.run(['node','-e','new Function(require("fs").readFileSync(0,"utf8"))'],
                                  input=script,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__ == '__main__':
    unittest.main()
