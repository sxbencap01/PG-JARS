"""Filesystem and namespace boundaries for a clean, result-independent execution."""
from pathlib import Path


def within(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def assert_local_output(path, root):
    path = Path(path).resolve()
    if not within(path, root):
        raise ValueError(f'Output must stay inside the V14.1 workspace: {path}')
    return path


def assert_not_readonly(path, roots):
    path = Path(path).resolve()
    if any(within(path, root) for root in roots):
        raise PermissionError(f'Attempt to write into a read-only data/source directory: {path}')
    return path


def assert_new_execution(run, root):
    run = assert_local_output(run, root)
    if not within(run, Path(root) / 'training_runs'):
        raise ValueError('Training execution must be in this workspace/training_runs')
    return run
