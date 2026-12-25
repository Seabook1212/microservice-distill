from types import SimpleNamespace

import pytest

from scripts.compare_local_graph import FUSION_BASELINES, FUSION_MODELS, edge_models, fusion_source, validate_edges
from scripts.compare_teacher import STAGE, variants
from scripts.fusion_report import FOLDS, validation_table
from teacher.data import dump


def test_fusion_sources_require_matching_de_unless_retraining(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / 'artifacts' / 'sn-local-graph.example'
    root = source / 'fold-1'
    root.mkdir(parents=True)
    config = dict(app='sn', limit_per_group=0, epochs=20, batch_size=16, min_validation_f1=.995, folds=[1])
    dump(source / 'settings.json', config)
    dump(root / 'split.json', {})
    args = SimpleNamespace(**config, source='auto', re2ob_smoke_groups=0, retrain_de=False)
    with pytest.raises(ValueError, match='Choose --source'):
        fusion_source(args)
    args.retrain_de = True
    assert fusion_source(args).resolve() == source
    for name in FUSION_BASELINES:
        (root / name / 'model').mkdir(parents=True)
        for file in ('model/best.pt', 'model/history.json', 'train.seconds'):
            (root / name / file).touch()
    args.retrain_de = False
    assert fusion_source(args).resolve() == source
    args.epochs = 1
    with pytest.raises(ValueError, match='Choose --source'):
        fusion_source(args)


@pytest.mark.parametrize('stage,sweep', [('fusion', False), ('edge', False), ('edge', True), (STAGE, False)])
def test_validation_screen_balances_apps_without_test_reports(tmp_path, stage, sweep):
    models = FUSION_MODELS if stage == 'fusion' else edge_models(sweep)
    extra = {}
    if stage == STAGE:
        models = variants(20)
        extra = dict(models=models)
    baseline = 'D-concat' if stage == 'fusion' else 'D0'
    paths = []
    for app, folds in FOLDS.items():
        root = tmp_path / app
        paths.append(root)
        root.mkdir()
        cfg = dict(stage=stage, app=app, limit_per_group=0, epochs=20, batch_size=16,
                   min_validation_f1=.995, folds=folds)
        dump(root / 'settings.json', cfg)
        for fold in folds:
            for model in models:
                output = root / f'fold-{fold}' / model
                output.mkdir(parents=True)
                score = .8 if model == baseline else (.6 if app == 're2ob' else .87)
                dump(output / 'selection.json', dict(validation_gated_top1=score,
                                                     validation_gated_mrr=.9, validation_f1=fold / 5))
    _, rows = validation_table(paths, stage=stage, edge_sweep=sweep, **extra)
    assert rows[0]['model'] == baseline
    assert {r['model'] for r in rows} == set(models)
    assert rows[1]['macro_validation_gated_top1'] == pytest.approx(.78)
    assert rows[1]['worst_app_validation_gated_top1'] == .6
    assert rows[1]['tt_validation_f1_std'] > 0
    assert rows[1]['re2ob_validation_f1_std'] is None
    dump(root / 'settings.json', dict(cfg, epochs=1))
    with pytest.raises(ValueError, match='must match'):
        validation_table(paths, stage=stage, edge_sweep=sweep, **extra)
    dump(root / 'settings.json', dict(cfg, limit_per_group=4))
    with pytest.raises(ValueError, match='Expected one full'):
        validation_table(paths, stage=stage, edge_sweep=sweep, **extra)


def test_edge_experiment_requires_sequences_and_valid_audit(tmp_path):
    from teacher.edge_gru import EDGE_SEQUENCE_FEATURES

    assert list(edge_models(False)) == ['D0', 'D2']
    assert list(edge_models(True)) == ['D0', 'D1', 'D2', 'D3']
    with pytest.raises(ValueError, match='edge-sequence'):
        validate_edges(tmp_path, tmp_path, {})
    meta = dict(edge_sequence_features=EDGE_SEQUENCE_FEATURES, source_windows='new')
    dump(tmp_path / 'cache-validation.json', dict(splits_disjoint=True, source_windows='old'))
    with pytest.raises(ValueError, match='split changed'):
        validate_edges(tmp_path, tmp_path, meta)
