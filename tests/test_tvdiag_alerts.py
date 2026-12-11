import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from teacher.data import METRICS, TTAdapter, SNAdapter
from teacher.log_features import Drain
from tvdiag.alerts import (TraceDetector, historical_samples, read_instance_run, resolve_root,
                           window_alerts)
from tvdiag.cli import decoded, make_model, scores
from tvdiag.data import IncidentCache, NATIVE_FORMAT
from tvdiag.preprocess import fit_fasttext


def test_raw_jaeger_nodes_distinguish_replicas_and_avoid_guessing_join(tmp_path):
    metrics = tmp_path / 'metrics'
    metrics.mkdir()
    (metrics / 'api.csv').write_text('timestamp,cpu_usage_total\n3,0.8\n')

    def process(service, host):
        return dict(serviceName=service, tags=[dict(key='hostname', value=host)])

    def span(i, process, parent=None, status=None):
        return dict(spanID=i, traceID='trace', processID=process, operationName='request',
                    startTime=2_000_000, duration=1_000_000,
                    references=[dict(refType='CHILD_OF', traceID='trace', spanID=parent)] if parent else [],
                    tags=[dict(key='http.status_code', value=status)] if status else [])

    raw = dict(traceID='trace', processes={'p1': process('api', 'api-a'), 'p2': process('api', 'api-b'),
                                           'p3': process('db', 'db-1')},
               spans=[span('a', 'p1'), span('b', 'p2', 'a', '503'), span('c', 'p3', 'b', '200')])
    (tmp_path / 'spans.json').write_text(json.dumps([raw, raw]))
    cfg = dict(app='TT', trace_shift_seconds=0, log_shift_seconds=0)
    run = read_instance_run({'path': str(tmp_path)}, cfg, TTAdapter)
    assert run['audit']['duplicate_traces'] == 1
    assert run['audit']['ambiguous_metric_services'] == 1
    assert 'api' not in run['singletons']
    assert resolve_root({'name': 'dockercomposemanifests_api_1'}, TTAdapter, run) is None
    assert resolve_root({'name': 'api-a'}, TTAdapter, run) == 'api@api-a'
    assert resolve_root({'name': 'socialnetwork_db-2'}, SNAdapter, run) is None
    detector = TraceDetector(seed=0, contamination=.05, min_samples=2)
    alerts = detector.trace_alerts(run['calls'])
    assert alerts == [(3., 'api@api-a', 'api@api-b', 'api@api-b&api@api-a&request&503')]
    before, _ = window_alerts(run, {'start': 2., 'end': 2.99}, {}, Drain(), set(), alerts)
    assert not before
    documents, edges = window_alerts(run, {'start': 2., 'end': 3.}, {}, Drain(), set(), alerts)
    assert len(documents) == 3 and len(edges) == 2
    assert documents['api@api-a']['trace'] == documents['api@api-b']['trace']
    assert not documents['api@api-a']['metric']


def test_detector_calibration_uses_only_training_intervals():
    node = 'api@api-a'
    run = dict(singletons={'api': node}, metrics={'api': [[t, *([float(t)] * len(METRICS))]
                                                          for t in (1, 2, 3, 4)]},
               logs={'api': [(1, 'INFO', ('train',)), (4, 'ERROR', ('test',))]},
               calls=[(2, node, 'db@db-1', 'op', 10., '200'),
                      (4, node, 'db@db-1', 'op', 100., '503')])
    rows = {'run': [{'split': 'train', 'start': 0, 'end': 2},
                    {'split': 'test', 'start': 2, 'end': 4}]}
    detector = TraceDetector(seed=0, contamination=.05, min_samples=2)
    stats, drain, _ = historical_samples(lambda: iter([('run', run)]), rows, detector)
    np.testing.assert_allclose(stats[node][0], 1.5)
    assert drain.match(('test',)) is None
    assert detector.status[node, 'db@db-1', 'op'] == {'200': 1}
    documents, _ = window_alerts(dict(run, observations=[]), rows['run'][1], stats, drain, set(), [])
    assert 'api@api-a&cpu_usage_total&up' in documents[node]['metric']
    assert documents[node]['log'] == ['api@api-a&unknown']


def test_native_cache_skips_projection_and_aggregates_replicas_for_service_ranking(tmp_path):
    cfg = dict(app='SN', data_root='/unavailable')
    meta = dict(format=NATIVE_FORMAT, config=cfg, embedding_dim=2,
                instance_catalog=['svc@instance-1', 'svc@instance-2', 'other@instance'],
                instance_services=['svc', 'svc', 'other'])
    row = dict(file='window.pt', start=0, end=1, run='run', split='train', y=1, target=0,
               event_ids=['run:0'], root_service='svc', fault_type='cpu_load')
    (tmp_path / 'metadata.json').write_text(json.dumps(meta))
    (tmp_path / 'manifest.json').write_text(json.dumps([row]))
    cache = IncidentCache(tmp_path)
    model = make_model(cache, {})
    assert all(isinstance(encoder.projection, torch.nn.Identity) for encoder in model.encoders.values())
    batch = SimpleNamespace(ptr=torch.tensor([0, 3]), service_id=torch.tensor([0, 1, 2]),
                            candidate=torch.ones(3, dtype=torch.bool), window_id=['a'])
    output = (torch.tensor([1., 3., 2.]), torch.tensor([[2.]]), {})
    result = next(decoded(output, batch, cache.services, cache.classes, 3, cache.instance_services))
    assert [item['instance'] for item in result['top_k']] == ['svc@instance-2', 'other@instance', 'svc@instance-1']
    assert result['service_ranking'] == ['svc', 'other']
    assert result['service_top_k'][0]['score'] == 3.
    misses = [dict(event_id='a', rank=None, actual_type='cpu_load', predicted_type='cpu_load',
                   actual_service='svc', service_rank=None)]
    metrics = scores(misses, cache.classes, [])
    assert metrics['localization']['denominator'] == 0
    assert metrics['service_localization']['denominator'] == 1
    assert metrics['service_localization']['top1'] == 0.


def test_fasttext_training_only_embeddings_and_augmentation(tmp_path):
    fasttext = pytest.importorskip('fasttext')
    records = defaultdict(list)
    for split, tokens in [('train', ['cpu&up', 'cpu&down']), ('test', ['hidden_test_word'])]:
        row = dict(root='svc@host', root_service='svc', fault_type='cpu_load')
        records[split].append((row, {'svc@host': {'metric': tokens}}, []))
    model, report = fit_fasttext(fasttext, 'metric', lambda split: iter(records[split]),
                                 tmp_path, dim=4, epochs=2, augment_min=2, seed=42)
    assert report['training_documents'] == 1 and report['augmented_documents'] == 1
    assert model.get_word_vector('cpu&up').shape == (4,)
    assert 'hidden_test_word' not in model.words
