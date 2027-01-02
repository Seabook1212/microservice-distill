import sys

import pytest
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from scripts import compare_student_capacity as capacity
from student.cli import load_student
from student.distill import objective
from student.model import Student, pool_context


@pytest.mark.parametrize('width,expected', [(8, 1106), (16, 3682), (32, 13250), (64, 50050)])
@pytest.mark.parametrize('dim', [34, 36])
def test_lcr_projection_only_affects_training_context(tmp_path, width, expected, dim):
    torch.manual_seed(42)
    cfg = dict(node_dim=dim, hidden=width, output_dim=width, context_localization=True)
    model = Student(**cfg)
    assert sum(p.numel() for p in model.parameters()) == expected + (dim - 34) * width
    graphs = [Data(x=torch.randn(3, 10, dim), num_nodes=3, candidate=torch.ones(3, dtype=torch.bool),
                   valid_node=torch.tensor([True, True, False]), service_id=torch.arange(3),
                   original_edge_index=torch.tensor([[0], [1]]), y=torch.tensor([1.]),
                   target=torch.tensor([0]), window_id=str(i)) for i in range(2)]
    batch = Batch.from_data_list(graphs)
    output = model(batch.x, batch.batch, batch.valid_node)
    target = dict(h_teacher=torch.randn(6, 64, requires_grad=True),
                  localization_logits=torch.randn(6, requires_grad=True),
                  service_id=batch.service_id, node_to_window=batch.batch, window_ids=batch.window_id)
    weights = dict(lambda_loc=1., lambda_repr=0., lambda_context=1., lambda_logits=1., lambda_rel=1.)
    adapter = torch.nn.Linear(width, 64) if width != 64 else None
    total, terms, counts = objective(output, batch, weights, target, temperature=2., context_projection=adapter)
    assert counts['context'] == counts['logits'] == counts['relation'] == 2
    native = output['h_student']
    assert output['graph_context'].shape == (2, width * 2)
    projected = native if adapter is None else adapter(native)
    # Explicitly exclude padded nodes, and pool after the projection.
    def normalized_context(values):
        parts = [values[:2], values[3:5]]
        return F.normalize(torch.stack([torch.cat((x.mean(0), x.amax(0))) for x in parts]), dim=-1)
    expected_loss = (normalized_context(projected) - normalized_context(target['h_teacher'])).square().sum(1).mean()
    torch.testing.assert_close(terms['context'], expected_loss)
    assert torch.allclose(output['graph_context'], pool_context(native, batch.batch, batch.valid_node, 2))
    if adapter is not None:
        for loss in ('detection', 'localization', 'logits', 'relation'):
            assert torch.autograd.grad(terms[loss], adapter.weight, allow_unused=True, retain_graph=True)[0] is None
    total.backward()
    assert target['h_teacher'].grad is None and target['localization_logits'].grad is None
    if adapter is not None:
        assert adapter.weight.grad.norm() > 0
    assert model.gru.weight_ih_l0.grad.norm() > 0
    file = tmp_path / 'best.pt'
    torch.save(dict(kind='student', model=model.state_dict(), model_config=cfg), file)
    restored, _ = load_student(file, 'cpu')
    prediction = restored(batch.x, batch.batch, batch.valid_node)
    for key in ('detection_logits', 'localization_logits'):
        torch.testing.assert_close(output[key], prediction[key])


def test_widths_and_reuse(monkeypatch):
    args = ['compare_student_capacity', 'all', '--teacher-run', 'abf']
    monkeypatch.setattr(sys, 'argv', args)
    assert capacity.parse_args().widths == [32, 16, 8, 64]
    for flags in [['--widths', '16', '16'], ['--widths', '8', '--reuse-supervised64', 'old']]:
        monkeypatch.setattr(sys, 'argv', args + flags)
        with pytest.raises(SystemExit):
            capacity.parse_args()


def test_capacity_delta_summary_separates_widths_and_datasets():
    groups = [('tt', 16, 3.), ('sn', 16, 0.), ('tt', 32, 9.), ('tt', 16, -1.)]
    rows = [dict(app=a, width=w, gated_top1_delta_pp=v) for a, w, v in groups]
    tt, sn, wide = capacity.summarize_deltas(rows)
    assert tt['folds'] == 2 and tt['gated_top1_delta_pp_mean'] == 1.
    assert tt['gated_top1_delta_pp_wins'] == 1 and sn['gated_top1_delta_pp_wins'] == 0
    assert wide['gated_top1_delta_pp_mean'] == 9. and wide['gated_top1_delta_pp_std'] is None
