import weakref

import pytest
import torch
from torch import nn

from prime_rl.configs.trainer import GradientCaptureConfig, IPOLossConfig
from prime_rl.orchestrator.batch import build_bin_cost, prepare_batch
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.gradient_statistics import CUDAGradientStatistics, GradientStatistics
from prime_rl.trainer.rl.gradients import RolloutGradientCapture
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn
from prime_rl.transports.batch.types import TrainingSample


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def statistics_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires a CUDA or ROCm GPU")
    return torch.device(request.param)


@pytest.fixture
def statistics(statistics_device):
    return CUDAGradientStatistics() if statistics_device.type == "cuda" else GradientStatistics()


def test_gradient_statistics_match_stacked_reference_with_unused_parameters(statistics, statistics_device):
    samples = [
        {"weight": torch.tensor([1.0, 2.0]), "bias": None, "unused": None},
        {"weight": torch.tensor([-3.0, 4.0]), "bias": torch.tensor([2.0]), "unused": None},
        {"weight": torch.tensor([5.0, -2.0]), "bias": torch.tensor([-1.0]), "unused": None},
    ]
    stacked = torch.tensor([[1.0, 2.0, 0.0], [-3.0, 4.0, 2.0], [5.0, -2.0, -1.0]], dtype=torch.float64)
    for sample in samples:
        statistics.update(
            {name: value.to(statistics_device) if value is not None else None for name, value in sample.items()}
        )

    assert statistics.count == 3
    torch.testing.assert_close(statistics.gradient_sum["weight"].cpu(), stacked[:, :2].sum(dim=0).float())
    torch.testing.assert_close(statistics.gradient_sum["bias"].cpu(), stacked[:, 2:].sum(dim=0).float())
    assert statistics.gradient_sum["unused"] is None
    assert float(statistics.squared_norm_sum) == pytest.approx(stacked.square().sum().item())
    mean = stacked.mean(dim=0)
    variance = (stacked - mean).square().sum().item() / (len(stacked) - 1)
    metrics = statistics.finalize()
    assert metrics["snr/count"] == 3
    assert metrics["snr/mean_norm"] == pytest.approx(mean.norm().item())
    assert metrics["snr/variance"] == pytest.approx(variance)
    assert metrics["snr/value"] == pytest.approx(mean.square().sum().item() / variance)
    assert statistics.gradient_sum == {}
    assert statistics.count == 0
    assert statistics.squared_norm_sum == 0.0


def test_gradient_statistics_omit_undefined_variance_for_zero_or_one_rollout(statistics, statistics_device):
    assert statistics.finalize() == {"snr/count": 0}
    statistics.update({"weight": None})
    statistics.update({"weight": None})
    assert statistics.finalize() == {"snr/count": 2, "snr/mean_norm": 0.0, "snr/variance": 0.0}
    statistics.update({"weight": torch.tensor([3.0, 4.0], device=statistics_device)})
    assert statistics.finalize() == {"snr/count": 1, "snr/mean_norm": 5.0}


@pytest.mark.parametrize("nonzero_count", [0, 1, 2, 4])
def test_scored_denominators_match_explicit_zero_vectors(statistics, statistics_device, nonzero_count):
    scored_count = 4
    gradients = torch.tensor([[3.0, 4.0], [-1.0, 2.0], [5.0, 3.0], [-3.0, 4.0]], dtype=torch.float64)
    gradients[nonzero_count:] = 0
    for gradient in gradients[:nonzero_count]:
        statistics.update({"weight": gradient.to(statistics_device)})
    metrics = statistics.finalize(scored_count=scored_count)
    for subset, values in (("all_scored", gradients), ("nonzero_advantage", gradients[:nonzero_count])):
        expected = {"count": len(values)}
        if len(values):
            expected["mean_norm"] = float(values.mean(dim=0).norm())
        if len(values) > 1:
            expected["variance"] = float(values.var(dim=0).sum())
            if expected["variance"]:
                expected["value"] = expected["mean_norm"] ** 2 / expected["variance"]
        prefix = f"snr/{subset}/"
        assert {k.removeprefix(prefix): v for k, v in metrics.items() if k.startswith(prefix)} == pytest.approx(
            expected
        )


@pytest.mark.parametrize("gradient", [[1.25, -2.5], [0.0, 0.0]])
def test_identical_rollout_gradients_have_zero_variance_and_no_snr(gradient, statistics, statistics_device):
    for _ in range(3):
        statistics.update({"weight": torch.tensor(gradient, device=statistics_device)})
    metrics = statistics.finalize()
    assert metrics["snr/count"] == 3
    assert metrics["snr/mean_norm"] == pytest.approx(torch.tensor(gradient, dtype=torch.float64).norm().item())
    assert metrics["snr/variance"] == 0.0
    assert "snr/value" not in metrics


@pytest.mark.parametrize("delta,below_roundoff", [(1 / 128, False), (0.0001, True)])
def test_nearly_identical_rollout_gradients(statistics, statistics_device, delta, below_roundoff):
    samples = torch.tensor([[1.0, -2.0], [1 + delta, -2 - delta], [1 - delta, -2 + delta]], dtype=torch.float32)
    for sample in samples:
        statistics.update({"weight": sample.to(statistics_device)})
    mean = samples.double().mean(dim=0)
    variance = (samples.double() - mean).square().sum().item() / (len(samples) - 1)
    metrics = statistics.finalize()
    if below_roundoff:
        assert metrics["snr/variance"] == 0.0
        assert "snr/value" not in metrics
        return
    assert metrics["snr/variance"] > 0.0
    assert metrics["snr/variance"] == pytest.approx(variance, rel=1e-6, abs=0)
    assert metrics["snr/value"] == pytest.approx(mean.square().sum().item() / variance, rel=1e-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_gradient_statistics_retain_only_the_sum_and_release_it_after_finalization(
    statistics, statistics_device, dtype
):
    first_gradient = torch.tensor([1.0, 2.0], requires_grad=True, device=statistics_device, dtype=dtype)
    first_reference = weakref.ref(first_gradient)
    statistics.update({"weight": first_gradient, "bias": torch.tensor([0.5], device=statistics_device)})
    first_gradient.detach().zero_()
    torch.testing.assert_close(statistics.gradient_sum["weight"].cpu(), torch.tensor([1.0, 2.0]))
    del first_gradient
    assert first_reference() is None
    for index in range(100):
        statistics.update(
            {
                "weight": torch.tensor([float(index), 1.0], device=statistics_device),
                "bias": torch.tensor([0.5], device=statistics_device),
            }
        )
        assert set(statistics.gradient_sum) == {"weight", "bias"}
        assert sum(value.numel() for value in statistics.gradient_sum.values()) == 3
        for value in statistics.gradient_sum.values():
            assert value.device.type == statistics_device.type and value.dtype == torch.float32
            assert not value.requires_grad and value.grad_fn is None
    metrics = statistics.finalize()
    assert metrics["snr/count"] == 101
    assert statistics.gradient_sum == {}
    assert statistics.squared_norm_sum == 0.0
    assert statistics.count == 0
    statistics.update({"weight": torch.tensor([0.0, 0.0], device=statistics_device)})
    assert statistics.finalize() == {"snr/count": 1, "snr/mean_norm": 0.0}


def test_capture_counts_masked_real_rollouts_but_skips_padding(statistics_device):
    model = nn.Linear(2, 1, bias=False).to(statistics_device)
    logprobs = model(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=statistics_device)).flatten()
    mask = torch.tensor([[True, False, False]], device=statistics_device)
    sequence_losses = []
    loss, _ = compute_loss(
        trainer_logprobs=list(logprobs.split(1)),
        inference_logprobs=list(logprobs.detach().split(1)),
        ref_logprobs=None,
        advantages=list(torch.ones(3, device=statistics_device).split(1)),
        loss_mask=list(mask.flatten().split(1)),
        rl_weights=None,
        ce_weights=None,
        ref_kl_weights=None,
        rl_loss_fn=setup_rl_loss_fn(IPOLossConfig()),
        rl_scale=1,
        ce_scale=1,
        ref_kl_scale=1,
        per_sequence_losses=sequence_losses,
    )
    batch = {
        "sequence_lengths": [1, 1, 1],
        "trace_ids": ["rollout-1", "truncated-rollout-2", ""],
        "loss_mask": mask,
        "rl_weights": None,
        "ce_weights": None,
        "ref_kl_weights": None,
    }
    capture = RolloutGradientCapture(
        model, GradientCaptureConfig(steps=[1], verify=True, statistics_device=statistics_device.type), [batch]
    )
    capture.capture_microbatch(loss, sequence_losses)
    assert capture.statistics.count == 2
    assert model.weight.grad is None
    loss.backward()
    metrics = capture.finish_step()
    assert metrics["snr/count"] == 2
    assert metrics["snr/variance"] > 0.0
    assert metrics["snr/value"] == pytest.approx(0.5)
    assert capture.statistics.gradient_sum == {}


@pytest.mark.parametrize(("strategy", "peak_partial"), [("sequence", 2), ("rollout", 0)])
def test_packing_strategy_preserves_rollout_statistics(statistics_device, strategy, peak_partial):
    # Sequence packing puts both long branches first. Each complete rollout fits in six tokens.
    samples = [
        TrainingSample(
            trace_id=trace,
            token_ids=[value] * length,
            mask=[False] * (length - 1) + [True],
            logprobs=[0.0] * length,
            temperatures=[1.0] * length,
            advantages=[1.0] * length,
            env_name="test",
        )
        for trace, value, length in [("a", 1, 4), ("b", 2, 4), ("a", 3, 2), ("b", 4, 2)]
    ]
    packed = prepare_batch(samples, 8, 1, build_bin_cost(None), packing_strategy=strategy)[0]
    batches = [DataLoader.micro_batch_to_tensor(batch) for batch in packed]
    model = nn.Linear(1, 1, bias=False).to(statistics_device)
    config = GradientCaptureConfig(steps=[1], verify=True, statistics_device=statistics_device.type)
    capture = RolloutGradientCapture(model, config, batches)
    for batch in batches:
        capture.before_forward()
        x = batch["input_ids"].to(statistics_device, dtype=torch.float32).reshape(-1, 1)
        outputs = model(x).flatten() * batch["loss_mask"].to(statistics_device).flatten()
        losses = [part.sum() for part in outputs.split(batch["sequence_lengths"])]
        loss = torch.stack(losses).sum()
        capture.capture_microbatch(loss, losses)
        loss.backward()

    # With one active token per branch, the rollout gradients are 1+3 and 2+4.
    metrics = capture.finish_step()
    assert metrics["snr/peak_partial_traces"] == peak_partial
    assert metrics["snr/count"] == 2
    assert metrics["snr/mean_norm"] == pytest.approx(5.0)
    assert metrics["snr/variance"] == pytest.approx(2.0)
    assert metrics["snr/value"] == pytest.approx(12.5)
    assert model.weight.grad.item() == pytest.approx(10.0)


def test_capture_sums_packed_and_split_branches(statistics_device):
    model = nn.Linear(2, 1, bias=False).to(statistics_device)
    batches = [
        {"sequence_lengths": [1, 1, 1], "trace_ids": ["packed", "split", "packed"]},
        {"sequence_lengths": [1, 1], "trace_ids": ["single", "split"]},
    ]
    capture = RolloutGradientCapture(
        model, GradientCaptureConfig(steps=[1], statistics_device=statistics_device.type), batches
    )
    features = [[[1, 2], [3, 4], [-1, -2]], [[2, 1], [1, -1]]]
    for index, rows in enumerate(features):
        capture.before_forward()
        outputs = model(torch.tensor(rows, device=statistics_device, dtype=torch.float32)).flatten()
        loss = outputs.sum()
        capture.capture_microbatch(loss, list(outputs.unbind()))
        if index == 0:
            assert capture.statistics.count == 1
            assert capture.partial_gradients.keys() == {"split"}
            assert capture.partial_gradients["split"]["weight"].device.type == "cpu"
            assert capture.partial_gradients["split"]["weight"].dtype == torch.float32
            with pytest.raises(RuntimeError, match="complete every expected rollout"):
                capture.finish_step()
        loss.backward()

    reference = torch.tensor([[0, 0], [4, 3], [2, 1]], dtype=torch.float64)
    assert not capture.partial_gradients
    assert float(capture.statistics.squared_norm_sum) == pytest.approx(reference.square().sum().item())
    torch.testing.assert_close(model.weight.grad.cpu().flatten(), reference.sum(dim=0).float())
    metrics = capture.finish_step()
    assert metrics["snr/peak_partial_traces"] == 1
    assert metrics["snr/count"] == len(reference)
    assert metrics["snr/variance"] == pytest.approx(reference.var(dim=0).sum().item())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 1e308])
def test_gradient_statistics_reject_nonfinite_moments(statistics, statistics_device, value):
    with pytest.raises(ValueError, match="Non-finite"):
        statistics.update({"weight": torch.tensor([value], dtype=torch.float64, device=statistics_device)})
        statistics.finalize()


def test_cuda_gradient_statistics_reject_cpu_inputs():
    statistics = CUDAGradientStatistics()
    with pytest.raises(ValueError, match="single GPU"):
        statistics.update({"weight": torch.ones(2)})
