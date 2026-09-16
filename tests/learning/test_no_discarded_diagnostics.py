"""Static hot-path guard: output-filtered metrics must not be computed first."""
import ast
from pathlib import Path
from sim2real.learning.metrics import compact_metrics


def test_environment_does_not_compute_discarded_literal_metrics():
    path = Path(__file__).resolve().parents[2]/'src/sim2real/backends/isaaclab/joint_env.py'
    tree = ast.parse(path.read_text())
    metrics = set()
    for node in ast.walk(tree):
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
            and node.func.attr in ('add','set','set_vector') and node.args
            and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str)):
            name = node.args[0].value
            if '/' in name:
                metrics.add(name)
    assert metrics
    assert set(compact_metrics(dict.fromkeys(metrics,0))) == metrics
