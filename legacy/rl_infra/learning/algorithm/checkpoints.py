"""Publish complete checkpoints before retiring this run's numbered snapshots."""
import os
from pathlib import Path
import re
import tempfile
import warnings

NUMBERED = re.compile(r'model_(0|[1-9][0-9]*)\.pt')


def save_checkpoint(path, writer, keep_last):
    """Keep numbered snapshots by iteration; preserve best/custom files and links.

    writer receives a staging path with the original filename. A failed write or
    publish leaves existing checkpoints intact; retention follows successful
    atomic replacement only. This function never scans outside the run directory.
    """
    if type(keep_last) is not int or keep_last < 1:
        raise ValueError('keep_last_checkpoints must be a positive integer')
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Refuse to replace a checkpoint symlink')
    with tempfile.TemporaryDirectory(prefix='.checkpoint-save-', dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        writer(str(staged))
        if not staged.is_file() or staged.is_symlink() or not staged.stat().st_size:
            raise ValueError('Checkpoint writer did not produce a nonempty file')
        with staged.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(staged, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    if NUMBERED.fullmatch(path.name) is None:
        return
    checkpoints = []
    for candidate in path.parent.iterdir():
        match = NUMBERED.fullmatch(candidate.name)
        if match and candidate.is_file() and not candidate.is_symlink():
            checkpoints.append((int(match[1]), candidate))
    # Always protect the checkpoint just published, even for an explicit save at
    # an earlier iteration. The remaining slots go to the highest iterations.
    others = sorted((item for item in checkpoints if item[1] != path), reverse=True)
    for _, old in others[max(0, keep_last - 1):]:
        try:
            old.unlink()
        except OSError as exc:
            warnings.warn(f'Could not retire checkpoint {old.name}: {exc}', RuntimeWarning)
