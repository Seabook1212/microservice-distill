"""Place new experiment caches on optional external storage, keeping run paths stable."""
import os
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def cache_root():
    value = os.environ.get('DISTILL_CACHE_ROOT')
    if value is None:
        config = PROJECT / '.cache-root'
        value = config.read_text().strip() if config.is_file() else ''
    if not value:
        return None
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise ValueError('DISTILL_CACHE_ROOT or .cache-root must specify an absolute path')
    return root.resolve()


def create_cache(path):
    """Only redirect fresh cache outputs under this checkout's artifacts directory."""
    path = Path(path)
    if path.is_symlink() and not path.is_dir():
        raise FileNotFoundError(f'Cache link unavailable: {path} -> {path.readlink()}')
    artifacts = (PROJECT / 'artifacts').resolve()
    location = path.resolve()
    if path.exists() or artifacts not in location.parents:
        path.mkdir(parents=True, exist_ok=True)
        return path
    root = cache_root()
    if root is None:
        path.mkdir(parents=True, exist_ok=True)
        return path
    if root == artifacts or artifacts in root.parents:
        raise ValueError('Choose a cache root outside artifacts/')
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = root / location.relative_to(artifacts).parent
    # An interrupted run may have archived its old cache symlink under another name.
    # A fresh target prevents an accidental reuse or overwrite of that cache.
    parent.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix=path.name + '.', dir=parent))
    try:
        path.symlink_to(target, target_is_directory=True)
    except OSError:
        target.rmdir()
        raise
    return path
