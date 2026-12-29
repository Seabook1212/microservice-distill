from argparse import Namespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from scripts.compare_teacher import effects
from scripts.compare_teacher_ablation import RANK_FACTORS, training_plans
from teacher.cli import ranking_diagnostics
from teacher.model import Teacher, hard_negative_loss


def window(candidate, target, label=1):
    return Data(num_nodes=len(candidate), candidate=torch.tensor(candidate, dtype=torch.bool),
                target=torch.tensor([target]), y=torch.tensor([label]))


def test_hinge_uses_local_candidate_index_and_skips_unusable_windows():
    batch = Batch.from_data_list([
        window([1, 1, 0, 1], 1), window([1, 1], 0), window([1, 1], 0, 0),
        window([1, 1], -1), window([0, 1], 0), window([1], 0),
    ])
    logits = torch.tensor([1., 2., 100., 3., 7., 2., 1., 9., 1., 9., 1., 9., 3.], requires_grad=True)
    loss, count = hard_negative_loss(logits, batch, margin=.5)
    assert count == 2 and loss.item() == pytest.approx(.75)
    loss.backward()
    assert logits.grad.tolist() == [0., -.5, 0., .5] + [0.] * 9


def test_hinge_has_differentiable_zero_without_negative_candidates():
    batch = Batch.from_data_list([window([1], 0), window([0, 0], -1)])
    logits = torch.randn(3, requires_grad=True)
    loss, count = hard_negative_loss(logits, batch, margin=1.)
    assert count == 0 and loss.item() == 0.
    loss.backward()
    assert not logits.grad.any()


@pytest.mark.parametrize('width', [9, 10])
def test_edge_values_change_single_neighbor_outputs_in_both_directions(width):
    torch.manual_seed(123)
    edges = torch.tensor([[0, 1], [1, 0]])
    attrs = torch.zeros(2, width)
    attrs[:, 8] = torch.tensor([1., -1.])
    batch = Batch.from_data_list([Data(x=torch.randn(2, 3, 6), edge_index=edges,
                                       edge_attr=attrs, original_edge_index=edges[:, :1],
                                       service_id=torch.arange(2), window_id='a')])
    def build(enabled):
        torch.manual_seed(42)
        return Teacher(6, width, hidden=8, layers=1, heads=2, direction_aware=True,
                       edge_conditioned=enabled).eval()
    original = build(False)
    rng = torch.get_rng_state()
    model = build(True)
    assert torch.equal(torch.get_rng_state(), rng)
    for key, value in original.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value)
    changed = batch.clone()
    changed.edge_attr[:, 1] = 3.
    torch.testing.assert_close(original(batch)['h_teacher'], original(changed)['h_teacher'])
    out = model(changed)['h_teacher']
    assert ((out - model(batch)['h_teacher']).abs().sum(dim=1) > 1.e-5).all()
    out[:, 0].sum().backward()
    for stream in (model.edge_values, model.reverse_edge_values):
        assert stream[0].weight.grad[:, 1].abs().sum() > 0
    batch.edge_index = edges[:, :0]
    batch.edge_attr = attrs[:0]
    assert model(batch)['h_teacher'].isfinite().all()
    build(True).load_state_dict(model.state_dict())


def test_factorial_plans_share_direction_baseline_and_isolate_changes():
    args = Namespace(epochs=20, seed=42, batch_size=16, tolerance=.005, lambda_loc=2.,
                     ema_decay=.99, study='rank-edge', lambda_rank=.5, rank_margin=1.)
    rows = []
    for cfg, policies in training_plans('tt', args):
        assert set(policies) == {False}
        name = policies[False]
        assert cfg['static_topology'] and cfg['model']['direction_aware']
        assert 'relative_f1_tolerance' not in cfg and cfg['lambda_loc'] == 1
        assert not cfg['cosine_lr'] and not cfg['ema_decay']
        assert cfg['lambda_rank'] == (.5 if 'rank' in name else 0)
        assert cfg['model']['edge_conditioned'] == ('edge' in name)
        rows.append(dict(app='tt', fold=1, model=name, validation_f1=.9, validation_gated_top1=.9,
                         f1=.9, gated_top1=.6 + .02 * ('rank' in name) + .03 * ('edge' in name),
                         top1=.8, gated_top5=.99, gated_mrr=.9, forward_seconds=1.))
    pairs, avg = effects(rows, RANK_FACTORS, prefix='direction')
    assert len(rows) == len(pairs) == 4
    assert {r['factor']: r['gated_top1_pp'] for r in avg} == pytest.approx({'rank': 2., 'edge': 3.})


def test_diagnostics_separate_rank_and_detection_errors():
    rows = [dict(y=1, target=0, ranking=rank, alert=False) for rank in
            [['a', 'b', 'c'], ['b', 'a', 'c'], ['c', 'b', 'a']]]
    windows = [dict(edges=[dict(caller=1, callee=0)])] * len(rows)
    assert ranking_diagnostics(rows, windows, ['a', 'b', 'c']) == dict(
        raw_top1_errors=2, rank2_windows=1, adjacent_errors=1, correct_but_missed=1)
