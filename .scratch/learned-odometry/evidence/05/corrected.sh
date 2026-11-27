set -eu
base=/home/donquiheto/work/rl-infra/runs/issue05
mkdir -p "$base/pre-ownership-fix"
cp -an "$base"/issue05-off "$base"/issue05-on "$base"/*evaluation.json "$base/pre-ownership-fix/"
for name in issue05-off issue05-on issue05-off-resume issue05-on-resume issue05-off-frozen-eval2 issue05-on-frozen-eval2 issue05-off-loss-probe issue05-on-loss-probe; do
 if [ -d runs/supermimic_go2_warp54_mimic_odometry_smoke/$name ]; then mv runs/supermimic_go2_warp54_mimic_odometry_smoke/$name "$base/pre-ownership-fix/$name-local"; fi
done
bash .scratch/learned-odometry/evidence/05/run.sh
bash .scratch/learned-odometry/evidence/05/resume.sh
for arm in off on; do
 PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python .scratch/learned-odometry/evidence/05/evaluate.py "$arm" > "$base/$arm-corrected-evaluation.log" 2>&1
 PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python .scratch/learned-odometry/evidence/05/loss_probe.py "$arm" > "$base/$arm-corrected-loss.log" 2>&1
done
PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python .scratch/learned-odometry/evidence/05/summarize.py
