import pytest
import torch
from torch_geometric.data import Data, Batch
from student.model import Student
from student.distill import objective, relation_pairs
from student.cli import infer_payload
from teacher.model import Teacher


def sample(n, edges=None, positive=True):
    edges = torch.tensor(edges if edges is not None else [[], []], dtype=torch.long)
    return Data(x=torch.randn(n,4,34),edge_index=edges,original_edge_index=edges,
                edge_attr=torch.zeros(edges.shape[1],9),service_id=torch.arange(n),
                candidate=torch.ones(n,dtype=torch.bool),valid_node=torch.ones(n,dtype=torch.bool),
                y=torch.tensor([float(positive)]),target=torch.tensor([n-1 if positive else -1]),
                window_id=f'window-{n}',num_nodes=n)


def test_mixed_sizes_no_graph_mask_and_streaming():
    a,b=sample(2),sample(5)
    b.valid_node[-1]=False
    batch=Batch.from_data_list([a,b]); m=Student(34,8,8).eval()
    out=m(batch.x,batch.batch,batch.valid_node)
    single=m(a.x,torch.zeros(2,dtype=torch.long))
    torch.testing.assert_close(out['detection_logits'][:1],single['detection_logits'])
    torch.testing.assert_close(out['localization_logits'][:2],single['localization_logits'])
    changed=batch.x.clone();changed[-1]*=100
    torch.testing.assert_close(out['detection_logits'],m(changed,batch.batch,batch.valid_node)['detection_logits'])
    hidden=None
    for t in range(4):local,hidden=m.step(batch.x[:,t],hidden)
    torch.testing.assert_close(local,out['h_local_student'])
    # Refinement/scoring for one service cannot depend on another service.
    changed=batch.x.clone();changed[0]+=30
    torch.testing.assert_close(out['localization_logits'][1:],m(changed,batch.batch)['localization_logits'][1:])


def test_pairs_and_frozen_teacher_updates():
    batch=Batch.from_data_list([sample(3,[[0,1,0],[1,0,1]]),sample(2)])
    extra=torch.tensor([[0,0,3,-1],[0,3,4,1]])
    pairs=relation_pairs(torch.cat([batch.original_edge_index,extra],1),batch.batch,batch.valid_node)
    assert pairs.tolist()==[[0,3],[1,4]]
    teacher=Teacher(34,9,hidden=8,heads=2).eval().requires_grad_(False)
    before={k:v.clone() for k,v in teacher.state_dict().items()}
    student=Student(34,8,8);opt=torch.optim.AdamW(student.parameters())
    with torch.no_grad():target=teacher(batch)
    output=student(batch.x,batch.batch)
    loss,terms,counts=objective(output,batch,dict(lambda_loc=1,lambda_repr=1,lambda_rel=1),target)
    assert counts==dict(detection=2,localization=2,representation=5,relation=1,logits=0,context=0)
    assert torch.isfinite(loss)
    loss.backward();opt.step()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(v,before[k]) for k,v in teacher.state_dict().items())
    assert student.gru.weight_ih_l0.grad.abs().sum()>0
    target['service_id']=target['service_id'].flip(0)
    with pytest.raises(ValueError,match='service_id'):objective(output,batch,dict(lambda_loc=1,lambda_repr=1,lambda_rel=1),target)


@pytest.mark.parametrize('wr,wl',[(0,0),(1,0),(0,1),(1,1)])
def test_modes_empty_edges_and_no_localization(wr,wl):
    batch=Batch.from_data_list([sample(2,positive=False),sample(4,positive=False)])
    model=Student(34,8,8);teacher=Teacher(34,9,hidden=8,heads=2).eval()
    with torch.no_grad():target=teacher(batch) if wr or wl else None
    loss,terms,counts=objective(model(batch.x,batch.batch),batch,dict(lambda_loc=1,lambda_repr=wr,lambda_rel=wl),target)
    assert counts['localization']==counts['relation']==0
    assert counts['representation']==(6 if wr else 0)
    assert terms['relation']==0 and torch.isfinite(loss)
    loss.backward()


def test_inference_checkpoint_and_names(tmp_path):
    from student.cli import load_student
    model=Student(34,8,8)
    state=dict(kind='student',model=model.state_dict(),model_config=dict(node_dim=34,hidden=8,output_dim=8),threshold=0.,metadata={'services':['a','b','c']})
    path=tmp_path/'student.pt';torch.save(state,path)
    loaded,saved=load_student(path,torch.device('cpu'))
    payload=dict(x=torch.randn(3,4,34),node_to_window=[0,0,1],service_id=[2,0,1],candidate=[True,False,True])
    rows=infer_payload(loaded,saved,payload,torch.device('cpu'))
    assert rows[0]['ranking']==['c'] and rows[1]['ranking']==['b']
    assert rows[0]['top_k']==['c']


def test_representation_and_relations_math():
    import torch.nn.functional as F
    batch=Batch.from_data_list([sample(3,[[0,1,1,2],[1,0,2,1]])])
    s=torch.tensor([[1.,0.],[0.,1.],[1.,1.]],requires_grad=True)
    t=torch.tensor([[0.,1.],[0.,1.],[1.,0.]])
    out=dict(h_student=s,detection_logits=torch.zeros(1,requires_grad=True),localization_logits=torch.zeros(3,requires_grad=True))
    target=dict(h_teacher=t,node_to_window=batch.batch,service_id=batch.service_id,window_ids=batch.window_id)
    _,terms,counts=objective(out,batch,dict(lambda_loc=1,lambda_repr=1,lambda_rel=1),target)
    torch.testing.assert_close(terms['representation'],F.mse_loss(F.normalize(s,dim=-1),F.normalize(t,dim=-1)))
    torch.testing.assert_close(terms['relation'],((torch.tensor([0.,2**-.5])-torch.tensor([1.,0.]))**2).mean())
    assert counts['relation']==2


def test_localization_logits_distillation_respects_candidates_and_labels():
    import torch.nn.functional as F
    from student.distill import localization_logits_loss

    labeled, normal, masked = sample(3), sample(2, positive=False), sample(2)
    labeled.candidate[1] = False
    masked.valid_node[-1] = False
    batch = Batch.from_data_list([labeled, normal, masked])
    student = torch.arange(7, dtype=torch.float32).requires_grad_()
    teacher = (-student.detach()).requires_grad_()
    temperature = 2.
    loss, count = localization_logits_loss(student, teacher, batch, batch.valid_node, temperature)
    indices = [0, 2]
    expected = temperature ** 2 * F.kl_div(
        (student[indices] / temperature).log_softmax(0),
        (teacher[indices] / temperature).softmax(0),
        reduction='sum',
    )
    assert count == 1
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None
    assert student.grad[[1, 3, 4, 5, 6]].eq(0).all()
    assert student.grad[indices].abs().sum() > 0


def test_context_localization_and_distillation():
    import torch.nn.functional as F

    a, b = sample(2), sample(3, positive=False)
    b.valid_node[-1] = False
    batch = Batch.from_data_list([a, b])
    student = Student(34, 8, 8, context_localization=True).eval()
    out = student(batch.x, batch.batch, batch.valid_node)
    alone = student(a.x, torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(out['localization_logits'][:2], alone['localization_logits'])
    assert student.localization[0].in_features == 24
    teacher = torch.randn(5, 8, requires_grad=True)
    target = dict(h_teacher=teacher, node_to_window=batch.batch, service_id=batch.service_id,
                  window_ids=batch.window_id)
    total, terms, counts = objective(
        out, batch, dict(lambda_loc=1, lambda_repr=0, lambda_rel=0, lambda_context=1), target
    )
    groups = (teacher[:2], teacher[2:4])
    pooled = torch.stack([torch.cat((h.mean(0), h.amax(0))) for h in groups])
    expected = (F.normalize(out['graph_context']) - F.normalize(pooled)).square().sum(-1).mean()
    torch.testing.assert_close(terms['context'], expected)
    assert counts['context'] == 2
    total.backward()
    assert teacher.grad is None


def test_invalid_pair_nodes_and_membership_alignment():
    from student.distill import check_alignment
    batch=Batch.from_data_list([sample(2),sample(3)])
    batch.valid_node[1]=False
    edges=torch.tensor([[0,1,2,2,3],[1,0,3,3,2]])
    assert relation_pairs(edges,batch.batch,batch.valid_node).tolist()==[[2],[3]]
    target=dict(h_teacher=torch.zeros(5,8),service_id=batch.service_id,
                node_to_window=batch.batch.flip(0),window_ids=batch.window_id)
    with pytest.raises(ValueError,match='node_to_window'):check_alignment(batch,target)


def test_node_export_has_no_edges_and_keeps_normalization(tmp_path):
    import json
    from student.data import export_nodes, NodeDataset
    from teacher.data import FEATURES
    root=tmp_path/'graphs';root.mkdir()
    d=sample(2);d.x[...,len(FEATURES):]=1
    torch.save(d,root/'sample.pt')
    rows=[dict(file='sample.pt',split=s,edges=[{'caller':0,'callee':1}]) for s in ['train','val','test']]
    (root/'manifest.json').write_text(json.dumps(rows))
    meta=dict(features=FEATURES,mean=[1]*len(FEATURES),std=[2]*len(FEATURES),services=['a','b'],config={})
    (root/'metadata.json').write_text(json.dumps(meta))
    export_nodes(root,tmp_path/'nodes')
    exported=NodeDataset(tmp_path/'nodes','test')[0]
    assert 'edge_index' not in exported and 'edge_attr' not in exported
    assert all('edges' not in r for r in json.loads((tmp_path/'nodes'/'manifest.json').read_text()))
    torch.testing.assert_close(exported.x[...,:len(FEATURES)],(d.x[...,:len(FEATURES)]-1)/2)


def test_shortest_observed_hops_stay_in_window():
    from student.distill import hop_masks

    # 0->1->2 and 0->3->2, shortcut 1->3, real reverse 1->0, isolated 4.
    graph = sample(5, [[0, 1, 0, 3, 1, 1, 0], [1, 2, 3, 2, 3, 0, 1]])
    graph.edge_index = torch.cat([graph.edge_index, graph.edge_index.flip(0),
                                  torch.tensor([[0, 2], [2, 4]])], dim=1)
    other = sample(3, [[0, 1], [1, 2]])
    other.valid_node[1] = False
    batch = Batch.from_data_list([graph, other, sample(2)])
    extra = torch.tensor([[0, 5, 2, -1, 9], [5, 7, 2, 1, 10]])
    batch.original_edge_index = torch.cat([batch.original_edge_index, extra], dim=1)
    one, two = hop_masks(batch, batch.valid_node, 2)
    assert one.shape == (3, 5, 5)
    assert one[0].nonzero().tolist() == [[0, 1], [0, 3], [1, 0], [1, 2], [1, 3], [3, 2]]
    assert two.nonzero().tolist() == [[0, 0, 2]]
    assert one[1:].nonzero().tolist() == [[0, 0, 2]]
    assert len(hop_masks(batch, batch.valid_node, 1)) == 1


def test_directed_kl_single_target_reversal_and_gradient():
    from student.distill import directed_loss

    batch = Batch.from_data_list([sample(2, [[0], [1]], positive=False)])
    local = torch.eye(2, requires_grad=True)
    teacher = dict(h_local=local, h_teacher=torch.tensor([[1., 0.], [1., 0.]], requires_grad=True))
    student = dict(h_local_student=torch.eye(2, requires_grad=True),
                   h_student=torch.eye(2, requires_grad=True))
    loss, counts = directed_loss(student, teacher, batch, batch.valid_node, temperature=1.)
    probs = torch.tensor([1., 0.]).softmax(0)
    expected = (probs * (2 * probs).log()).sum()
    torch.testing.assert_close(loss['directed'], expected)
    assert counts == dict(directed=1, directed_1hop=1, directed_2hop=0)
    loss['directed'].backward()
    assert student['h_local_student'].grad[0].abs().sum() > 0
    assert student['h_student'].grad[1].abs().sum() > 0
    assert all(t.grad is None for t in teacher.values())
    batch.original_edge_index = batch.original_edge_index.flip(0)
    reverse, _ = directed_loss(student, teacher, batch, batch.valid_node)
    torch.testing.assert_close(reverse['directed'], torch.tensor(0.))
    symmetric, _ = directed_loss(student, teacher, batch, batch.valid_node, symmetric=True)
    assert symmetric['directed'] > 0


def test_directed_mixed_batch_and_node_only_reload(tmp_path):
    from student.cli import load_student
    torch.manual_seed(42)
    batch = Batch.from_data_list([sample(4, [[0, 0, 1], [1, 3, 2]], False), sample(2, positive=False)])
    model = Student(34, 8, 8, context_localization=True)
    teacher = Teacher(34, 9, hidden=8, heads=2).requires_grad_(False).eval()
    with torch.no_grad():
        target = teacher(batch)
    opt = torch.optim.AdamW(model.parameters())
    out = model(batch.x, batch.batch)
    weights = dict(lambda_loc=1, lambda_repr=0, lambda_rel=0, lambda_directed=1)
    total, terms, counts = objective(out, batch, weights, target)
    assert counts['localization'] == 0
    assert (counts['directed_1hop'], counts['directed_2hop']) == (2, 1)
    torch.testing.assert_close(terms['directed'], (2*terms['directed_1hop'] + terms['directed_2hop'])/3)
    torch.testing.assert_close(total, terms['detection'] + terms['directed'])
    assert terms['directed_2hop'] > 0
    terms['directed'].backward()
    assert model.gru.weight_ih_l0.grad.abs().sum() > 0
    assert model.refine[-1].weight.grad.abs().sum() > 0
    opt.step()
    state = dict(kind='student', model=model.state_dict(),
                 model_config=dict(node_dim=34, hidden=8, output_dim=8, context_localization=True))
    torch.save(state, tmp_path/'best.pt')
    reloaded, _ = load_student(tmp_path/'best.pt', 'cpu')
    after = reloaded(batch.x, batch.batch)
    torch.testing.assert_close(after['h_student'], model(batch.x, batch.batch)['h_student'])
    assert not torch.equal(out['h_student'], after['h_student'])
    batch.original_edge_index = torch.empty(2, 0, dtype=torch.long)
    empty, terms, counts = objective(after, batch, weights, target)
    assert counts['directed'] == 0 and terms['directed'] == 0
    assert torch.isfinite(empty)
    empty.backward()
    assert all(p.grad is None for p in teacher.parameters())


def test_distillation_plans_and_validation_selection():
    from student.ablation import FULL, SCREEN, WEIGHTS, configuration, summarize
    assert len({tuple(configuration(m, 42)[k] for k in WEIGHTS.values()) for m in FULL}) == 32
    assert all(configuration(m, 42)['model']['context_localization'] for m in SCREEN)
    assert configuration('LCD1', 42)['directed']['max_hops'] == 1
    assert configuration('LCDsym', 42)['directed']['symmetric']
    assert not configuration('LCD', 42)['lambda_rel']
    rows = [dict(mode=m, f1=f, gated_mrr=r, gated_top1=r, gated_top3=1., gated_top5=1.)
            for m, f, r in [('S', .99, .99), ('LC', 1., .90), ('LCD', .996, .99), ('LCD', .996, .79)]]
    result = summarize(rows, .995)
    assert [r['mode'] for r in result] == ['LC', 'LCD', 'S']
    assert result[1]['gated_mrr_std'] > 0


def test_lcr_default_matches_ablation_and_keeps_lc():
    import json
    from student.ablation import CORE, SCREEN, FULL, WEIGHTS, configuration
    from student.cli import DEFAULT_CONFIG

    cfg = json.loads(DEFAULT_CONFIG.read_text())
    assert {key for key, weight in WEIGHTS.items() if cfg[weight]} == set('LCR')
    expected = configuration('LCR', 42)
    assert all(expected[key] == value for key, value in cfg.items())
    legacy = json.loads(DEFAULT_CONFIG.with_name('student_context.json').read_text())
    assert {key for key, weight in WEIGHTS.items() if legacy.get(weight)} == set('LC')
    assert set(CORE) == {'S', 'LC', 'LCR', 'D', 'LCD'}
    assert len(set(SCREEN)) == len(SCREEN) == 15
    assert len(set(FULL)) == 32


def test_influence_is_window_local_masked_and_frozen():
    from student.distill import observed_edges, unordered_pairs
    from student.influence import influence_weights

    a = sample(5, [[0, 0, 1, 2, 3], [1, 1, 0, 3, 4]])
    a.valid_node[4] = False
    a.x.zero_()
    a.edge_attr[:, 8] = 1
    # Reverse message and static prior must not inject error evidence.
    a.edge_index = torch.cat((a.edge_index, torch.tensor([[1, 2], [0, 3]])), 1)
    a.edge_attr = torch.nn.functional.pad(a.edge_attr, (0, 1, 0, 2))
    a.edge_attr[-2:, 4:7] = 1
    a.edge_attr[-2:, 8:] = torch.tensor([[-1., 0.], [1., 1.]])
    b = sample(2, [[0], [1]])
    b.edge_attr = torch.nn.functional.pad(b.edge_attr, (0, 1))
    b.edge_attr[:, 8] = 1
    batch = Batch.from_data_list([a, b])
    # Cross-window edges and an invalid intermediate service cannot affect propagation.
    batch.original_edge_index = torch.cat((batch.original_edge_index, torch.tensor([[0], [5]])), 1)
    target = dict(h_local=torch.ones(7, 4, requires_grad=True),
                  detection_logits=torch.tensor([10., -10.], requires_grad=True))

    def weights(mode='fault'):
        edges = observed_edges(batch.original_edge_index, batch.batch, batch.valid_node)
        return influence_weights(batch, target, batch.valid_node, edges, unordered_pairs(edges), mode, 2.)

    batch.edge_attr[0, 4] = 1.  # mask still zero
    batch.x[0, 0, 0] = 6.        # missing observation
    batch.x[4] = 500.
    node, pair = weights()
    assert not node.requires_grad and not pair.requires_grad
    torch.testing.assert_close(pair, torch.ones(3))
    torch.testing.assert_close(node[:4], torch.ones(4))
    batch.edge_attr[0, 6] = 1.
    node, pair = weights()
    assert pair[0] > 1 > pair[1] and pair[2] == 1
    assert node[0] > node[2]
    torch.testing.assert_close(node[:4].mean(), torch.tensor(1.))
    torch.testing.assert_close(pair[:2].mean(), torch.tensor(1.))
    torch.testing.assert_close(weights('topology')[1], torch.ones(3))
    batch.edge_attr[0, 6] = 0.
    batch.x[0, 0, 17] = 1.
    assert weights()[1][0] > 1
    batch.x[0, 0, 17] = 0.
    batch.edge_attr[3, 3] = 3.
    assert weights()[1][1] > 1
    target['detection_logits'] = torch.full((2,), -100.)
    torch.testing.assert_close(weights()[1], torch.ones(3))


def test_influence_changes_only_active_p_and_r():
    from student.influence import validate
    torch.manual_seed(7)
    batch = Batch.from_data_list([sample(4, [[0, 0, 2], [1, 2, 3]]), sample(2, positive=False)])
    batch.edge_attr[:, 8] = 1.
    batch.edge_attr[0, 4] = batch.edge_attr[0, 6] = 1.
    teacher = Teacher(34, 9, hidden=8, heads=2).eval()
    target = teacher(batch)
    model = Student(34, 8, 8, context_localization=True)
    output = model(batch.x, batch.batch)
    cfg = dict(lambda_loc=1, lambda_repr=1, lambda_rel=1, lambda_logits=1, lambda_context=1)
    baseline, terms, counts = objective(output, batch, cfg, target)
    disabled, _, _ = objective(output, batch, cfg, target, influence='fault', influence_strength=0)
    assert torch.equal(baseline, disabled)
    total, weighted, n = objective(output, batch, cfg, target, influence='fault')
    assert n == counts
    for key in ('logits', 'context', 'detection', 'localization'):
        assert torch.equal(weighted[key], terms[key])
    for key in ('representation', 'relation'):
        assert not torch.equal(weighted[key], terms[key])
    total.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert torch.isfinite(model.gru.weight_ih_l0.grad).all()
    with pytest.raises(ValueError):
        validate('fault', -1, cfg)
    with pytest.raises(ValueError):
        validate('fault', 1, dict(lambda_repr=0, lambda_rel=0))


def test_influence_without_calls_and_ablation_controls():
    from student.ablation import configuration, PLANS
    from student.influence import structural_scores
    adjacency = torch.zeros(1, 4, 4, dtype=torch.bool)
    adjacency[0, 0, 1:] = adjacency[0, 1:, 0] = True
    local = torch.tensor([[[1., 0.], [0., 1.], [0., 1.], [0., 1.]]])
    score = structural_scores(local, adjacency)
    assert torch.isfinite(score).all() and score[0, 0] != score[0, 1]
    batch = Batch.from_data_list([sample(2, positive=False)])
    target = Teacher(34, 9, hidden=8, heads=2).eval()(batch)
    out = Student(34, 8, 8)(batch.x, batch.batch)
    for mode in PLANS['influence_repr']:
        cfg = configuration(mode, 42)
        assert cfg['lambda_repr'] == int('P' in mode)
        assert cfg['lambda_directed'] == 0
        loss, terms, counts = objective(out, batch, cfg, target, influence=cfg['influence'])
        assert torch.isfinite(loss) and counts['relation'] == 0 and terms['relation'] == 0
