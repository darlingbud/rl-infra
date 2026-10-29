"""Build a human-readable symlink view; never rename or edit training logs."""
import hashlib
import json
from pathlib import Path
import re
import sys


def build_view(selected, jobs):
    selected, jobs = Path(selected).resolve(), Path(jobs).resolve()
    selected.relative_to(jobs)  # Reject paths escaping the worker job directory.
    scope = 'all' if selected == jobs else hashlib.sha256(str(selected).encode()).hexdigest()[:16]
    view = jobs.parent / 'tensorboard-runs' / scope
    view.mkdir(parents=True, exist_ok=True)
    for assignment in sorted(selected.rglob('assignment.json')):
        attempt = assignment.parent
        try:
            attempt.resolve().relative_to(jobs)
            data = json.loads(assignment.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        preview = data.get('preview') or {}
        name = preview.get('display_name') or data.get('action_id') or attempt.parent.name
        # No directory separators/control characters in display names.
        name = re.sub(r'[/\\\x00-\x1f\x7f]', '_', str(name)).strip('. ')[:90] or '未命名动作'
        identity = hashlib.sha256(str(attempt).encode()).hexdigest()[:10]
        runs = attempt / 'runs'
        if not runs.is_dir():
            continue
        event_dirs = sorted({event.parent for event in runs.rglob('events.out.tfevents.*')})
        for index, target in enumerate(event_dirs, 1):
            try:
                target.resolve().relative_to(jobs)
            except ValueError:
                continue
            label = f'{name}__训练记录_{identity}'
            if len(event_dirs) > 1:
                label += f'__{index}'
            link = view / label
            if link.is_symlink() and link.resolve() == target.resolve():
                continue
            if link.exists() or link.is_symlink():
                raise RuntimeError(f'View name collision; refusing to replace: {link}')
            link.symlink_to(target.resolve(), target_is_directory=True)
    return view


if __name__ == '__main__':
    print(build_view(sys.argv[1], sys.argv[2]))
