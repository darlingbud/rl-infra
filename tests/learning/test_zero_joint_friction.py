"""Check explicit importer overrides without starting Isaac Sim."""
import ast
from pathlib import Path


def test_both_actuators_explicitly_disable_dynamic_and_viscous_friction():
    root=Path(__file__).resolve().parents[2]
    tree=ast.parse((root/'src/sim2real/backends/isaaclab/joint_env.py').read_text())
    calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
           and isinstance(node.func,ast.Name)
           and node.func.id in ('IdealPDActuatorCfg','Go2ActuatorCfg')]
    assert len(calls)==2
    for call in calls:
        kw={k.arg:k.value for k in call.keywords}
        for name in ('dynamic_friction','viscous_friction'):
            assert ast.literal_eval(kw[name])==0.
        assert ast.unparse(kw['friction'])=='c.robot.joint_friction'
