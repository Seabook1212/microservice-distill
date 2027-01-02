from pathlib import Path

import pytest

from teacher import cache_storage as storage


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'PROJECT', tmp_path)
    monkeypatch.delenv('DISTILL_CACHE_ROOT', raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_redirect_and_reuse(project, monkeypatch):
    root = project / 'nvme'
    (project / '.cache-root').write_text(str(root) + '\n')
    path = Path('artifacts/experiment/tt/fold-2/students/nodes')
    assert storage.create_cache(path) == path
    target = path.resolve()
    assert path.is_symlink() and target.parent == root / 'experiment/tt/fold-2/students'
    (path / 'metadata.json').write_text('{}')
    assert (target / 'metadata.json').is_file()
    monkeypatch.setenv('DISTILL_CACHE_ROOT', str(project / 'other'))
    assert storage.create_cache(path).resolve() == target
    path.rename(path.with_name('archived'))
    assert storage.create_cache(path).resolve().is_relative_to(project / 'other')
    assert (path.with_name('archived') / 'metadata.json').is_file()


def test_explicit_paths_and_legacy_caches(project, monkeypatch):
    existing = storage.create_cache('artifacts/old/cache')
    (existing / 'manifest.json').touch()
    assert not existing.is_symlink()
    monkeypatch.setenv('DISTILL_CACHE_ROOT', str(project / 'nvme'))
    assert not storage.create_cache(existing).is_symlink()
    assert (existing / 'manifest.json').exists()
    assert not storage.create_cache(project / 'custom').is_symlink()
    assert not (project / 'nvme').exists()


def test_no_silent_fallback(project, monkeypatch):
    cache = project / 'artifacts/run/cache'
    monkeypatch.setenv('DISTILL_CACHE_ROOT', 'relative')
    with pytest.raises(ValueError, match='absolute'):
        storage.create_cache(cache)
    root = project / 'blocked'
    root.touch()
    monkeypatch.setenv('DISTILL_CACHE_ROOT', str(root))
    with pytest.raises(OSError):
        storage.create_cache(cache)
    assert not cache.exists()
    cache.symlink_to(project / 'offline')
    with pytest.raises(FileNotFoundError, match='unavailable'):
        storage.create_cache(cache)
    assert not (project / 'offline').exists()
