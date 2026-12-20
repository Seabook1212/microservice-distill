"""Matched Student ablations. Select on validation before optional test evaluation."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch

from teacher.cli import checkpoint_score
from teacher.data import dump
from .cli import train, evaluate
from .data import export_nodes
from .influence import DEFAULT_STRENGTH
from .model import validate_steps
from .temporal import DEFAULT_STEPS

WEIGHTS = dict(L='lambda_logits', C='lambda_context', P='lambda_repr',
               R='lambda_rel', D='lambda_directed')
CORE = ('S', 'LC', 'LCR', 'D', 'LCD')
SCREEN = CORE + ('L', 'C', 'P', 'R', 'LCP', 'LCD1', 'LCDsym', 'LCPD', 'LCRD', 'LCPRD')
FULL = tuple(''.join(keys) or 'S' for n in range(6) for keys in itertools.combinations(WEIGHTS, n))
INFLUENCE = ('LCR', 'LCR-topology', 'LCR-fault')
INFLUENCE_P = ('LCPR', 'LCPR-topology', 'LCPR-fault')
TEMPORAL = ('LCPR-topology', 'LCPR-topology-state', 'LCPR-topology-delta')
PLANS = dict(core=CORE, screen=SCREEN, full=FULL, influence=INFLUENCE,
             influence_repr=INFLUENCE + INFLUENCE_P, temporal=TEMPORAL)
METRICS = ('f1', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr')


def configuration(mode, seed):
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/student_context_directed.json').read_text())
    mode, _, weighting = mode.partition('-')
    weighting, _, temporal_mode = weighting.partition('-')
    if temporal_mode:
        cfg.update(temporal_mode=temporal_mode, temporal_steps=list(DEFAULT_STEPS), lambda_temporal=.1)
    cfg['influence'] = weighting or 'off'
    cfg['influence_strength'] = DEFAULT_STRENGTH
    cfg['seed'] = seed
    for key, name in WEIGHTS.items():
        cfg[name] = float(key in mode)
    cfg['directed']['max_hops'] = 1 if mode == 'LCD1' else 2
    cfg['directed']['symmetric'] = mode == 'LCDsym'
    return cfg


def summarize(rows, floor):
    """Rank modes by the existing checkpoint rule applied to mean validation metrics."""
    results = []
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group = [r for r in rows if r['mode'] == mode]
        result = dict(mode=mode, seeds=len(group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            if None in values:
                raise ValueError('Ranking distillation experiments require labeled validation roots')
            result[metric] = mean(values)
            result[metric + '_std'] = stdev(values) if len(values) > 1 else None
        results.append(result)
    return sorted(results, key=lambda r: checkpoint_score(r, floor), reverse=True)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--teacher-checkpoint', required=True)
    parser.add_argument('--nodes', help='Existing node cache. Otherwise export once.')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--min-validation-f1', type=float, default=.995)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--influence-strength', type=float, default=DEFAULT_STRENGTH)
    parser.add_argument('--temporal-steps', type=int, nargs='+', default=DEFAULT_STEPS)
    parser.add_argument('--lambda-temporal', type=float, default=.1)
    parser.add_argument('--temporal-cache', type=Path, help='Shared training prefix targets')
    parser.add_argument('--data-root', help='Override the Teacher cache raw trace path')
    plan = parser.add_mutually_exclusive_group()
    plan.add_argument('--plan', choices=PLANS, default='core')
    plan.add_argument('--modes', nargs='+', choices=FULL + ('LCD1', 'LCDsym') + INFLUENCE[1:] + INFLUENCE_P[1:] + TEMPORAL[1:])
    parser.add_argument('--test-finalists', action='store_true',
                        help='Evaluate the winner, included core controls and requested influence or temporal comparisons')
    args = parser.parse_args()
    modes = args.modes or PLANS[args.plan]
    if any(m in TEMPORAL[1:] for m in modes):
        if not math.isfinite(args.lambda_temporal) or args.lambda_temporal <= 0:
            parser.error('Temporal comparisons require a positive finite weight')
        cfg = json.loads((Path(args.cache) / 'metadata.json').read_text())['config']
        validate_steps(args.temporal_steps, cfg['window_seconds'] // cfg['slice_seconds'])
    if not math.isfinite(args.influence_strength) or args.influence_strength < 0:
        parser.error('Expected a finite nonnegative influence strength')
    if len(set(args.seeds)) != len(args.seeds) or len(set(modes)) != len(modes):
        parser.error('Use distinct seeds and modes')
    if not 0 <= args.min_validation_f1 <= 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error('Expected F1 floor in [0,1], positive epochs and batch size')
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    if not args.nodes:
        args.nodes = root / 'nodes'
        export_nodes(args.cache, args.nodes)
    rows = []
    for seed in args.seeds:
        for mode in modes:
            run = root / f'seed-{seed}' / mode
            run.mkdir(parents=True)
            cfg = configuration(mode, seed)
            if mode in TEMPORAL[1:]:
                cfg.update(temporal_steps=args.temporal_steps, lambda_temporal=args.lambda_temporal)
            cfg.update(epochs=args.epochs, batch_size=args.batch_size, min_validation_f1=args.min_validation_f1)
            cfg['influence_strength'] = args.influence_strength
            dump(run / 'config.json', cfg)
            print(f'Training {mode}, seed {seed}', flush=True)
            train(argparse.Namespace(cache=args.cache, nodes=args.nodes, device=args.device,
                                     temporal_cache=args.temporal_cache or root / 'temporal-cache', data_root=args.data_root,
                                     teacher_checkpoint=args.teacher_checkpoint, epochs=args.epochs,
                                     batch_size=args.batch_size, min_validation_f1=args.min_validation_f1,
                                     output=run / 'model', config=run / 'config.json', context_localization=True))
            state = torch.load(run / 'model/best.pt', map_location='cpu', weights_only=False)
            audit = json.loads((run / 'model/training_audit.json').read_text())
            entry = json.loads((run / 'model/history.json').read_text())[state['epoch']]
            counts = entry['counts']
            changes = entry.get('mean_abs_weight_change', {})
            rows.append(dict(mode=mode, seed=seed, epoch=state['epoch'] + 1,
                             training_seconds=audit['training_seconds'], prefix_seconds=audit['prefix_seconds'],
                             temporal_mode=cfg.get('temporal_mode', 'off'), temporal_steps=cfg.get('temporal_steps', []),
                             lambda_temporal=cfg.get('lambda_temporal', 0), temporal_count=counts.get('temporal', 0),
                             temporal_loss=entry['losses'].get('temporal'),
                             influence=cfg['influence'], influence_strength=args.influence_strength,
                             repr_weight_change=changes.get('representation'), rel_weight_change=changes.get('relation'),
                             manifest=state['manifest_sha256'], relation_pairs=counts['relation'],
                             callers_1hop=counts.get('directed_1hop'), callers_2hop=counts.get('directed_2hop'),
                             **state['validation']))
            write_csv(root / 'validation.csv', rows)
    summary = summarize(rows, args.min_validation_f1)
    write_csv(root / 'summary.csv', summary)
    winner = summary[0]['mode']
    print(f'Validation selection: {winner}. See {root / "summary.csv"}', flush=True)
    if args.test_finalists:
        test = []
        finalists = {winner, *CORE, *INFLUENCE}
        if any(m in INFLUENCE_P[1:] for m in modes):
            finalists.update(INFLUENCE_P)
        if any(m in TEMPORAL[1:] for m in modes):
            finalists.update(TEMPORAL)
        for row in rows:
            mode, seed = row['mode'], row['seed']
            if mode not in finalists:
                continue
            run = root / f'seed-{seed}' / mode
            evaluate(argparse.Namespace(nodes=args.nodes, device=args.device, batch_size=args.batch_size,
                                        split='test', checkpoint=run / 'model/best.pt',
                                        output=run / 'results', top_k=5))
            report = json.loads((run / 'results/evaluation.json').read_text())
            test.append(dict(mode=mode, seed=seed, selected=mode == winner, **report))
        write_csv(root / 'test.csv', test)


if __name__ == '__main__':
    main()
