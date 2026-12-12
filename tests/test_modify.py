import torch

from eadro.model import joint_loss
from modify.model import MODIFy, TraceDiffusion


def test_modify_joint_training_and_window_isolation():
    torch.manual_seed(42)
    model = MODIFy(3, 4, 5, [[0, 0, 1, 2], [0, 1, 1, 2]], graph_hidden=8)
    inputs = (torch.randn(2, 3, 4, 7), torch.randn(2, 3, 4, 1), torch.randn(2, 3, 5))
    model.eval()
    with torch.no_grad():
        batched = model(*inputs)
        assert [p.shape for p in batched] == [(2, 2), (2, 3)]
        for index in range(2):
            single = model(*(x[index:index + 1] for x in inputs))
            for expected, actual in zip(batched, single, strict=True):
                torch.testing.assert_close(expected[index:index + 1], actual)
        for expected, actual in zip(batched, model(*inputs), strict=True):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    model.train()
    detection, localization = model(*inputs)
    loss = joint_loss(detection, localization, torch.tensor([1, 0]), torch.tensor([2, -1]), .5)
    assert torch.isfinite(loss)
    optimizer = torch.optim.Adam(model.parameters())
    loss.backward()
    parameters = (model.trace_diffusion.denoiser[0].weight, model.metric_encoder.projection.weight,
                  model.log_encoder.weight, model.fusion.scale_logits, model.graph.att,
                  model.detect[-1].weight, model.locate[-1].weight)
    for parameter in parameters:
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    before = model.locate[-1].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.locate[-1].weight)


def test_trace_diffusion_perturbs_training_inputs_and_uses_clean_eval():
    diffusion = TraceDiffusion(100)
    diffusion.denoiser = torch.nn.Identity()
    latency = torch.zeros(2, 3, 1)
    assert diffusion(latency).abs().sum() > 0
    diffusion.eval()
    torch.testing.assert_close(diffusion(latency), torch.zeros(2, 3, 2))


def test_modify_can_train_on_single_normal_window_with_one_isolated_service():
    model = MODIFy(1, 4, 2, [[], []], graph_hidden=8)
    detection, localization = model(torch.zeros(1, 1, 4, 7), torch.zeros(1, 1, 4, 1),
                                    torch.zeros(1, 1, 2))
    loss = joint_loss(detection, localization, torch.tensor([0]), torch.tensor([-1]), .5)
    loss.backward()
    assert torch.isfinite(loss)
    assert detection.shape == (1, 2) and localization.shape == (1, 1)
    assert model.detect[-1].bias.grad.abs().sum() > 0
    assert model.locate[-1].bias.grad.abs().sum() == 0
