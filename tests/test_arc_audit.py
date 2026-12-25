import torch

from arc_lm.arc_lm import CortexConfig, CortexLM
from arc_lm.audit import autograd_update, compare_update


def _model(seed=3):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    cfg = CortexConfig(
        vocab_size=17, d_model=8, n_layers=3, free_sweeps=32,
        nudge_sweeps=32, beta=0.001, gain=0.5, damping=0.5,
        logit_scale=1.3, output_bias=True,
    )
    return CortexLM(cfg), torch.randint(0, cfg.vocab_size, (1, 7))


def test_audit_compares_all_parameters_without_populating_grad():
    model, tokens = _model()
    result = compare_update(model, tokens)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert result["aggregate"]["contrastive"]["relative_l2"] < 0.01
    assert result["aggregate"]["readout"]["relative_l2"] < 1e-4
    assert result["reference_loss"] == result["current_stats"]["weighted_nll"] or abs(
        result["reference_loss"] - result["current_stats"]["weighted_nll"]
    ) < 1e-5
    for name, metric in result["metrics"].items():
        assert metric["cosine"] > 0.999, name
        assert metric["relative_l2"] < 0.01, name


def test_audit_supports_signed_sequence_weights_and_zero_mask():
    model, tokens = _model(seed=8)
    # Use a batch with more than one sequence to exercise the (B,) API in both
    # the local rule and the independent autograd reference.
    tokens = torch.cat([tokens, tokens + 1], dim=0)
    sequence_weights = torch.tensor([0.5, -1.25])
    result = compare_update(model, tokens, weights=sequence_weights)
    assert result["aggregate"]["contrastive"]["relative_l2"] < 0.02

    zero = compare_update(model, tokens, mask=torch.zeros_like(tokens))
    assert zero["aggregate"]["all"]["relative_l2"] == 0.0
    assert all(torch.count_nonzero(x) == 0 for x in zero["current"].deltas.values())
    assert all(torch.count_nonzero(x) == 0 for x in zero["reference"]["deltas"].values())


def test_autograd_update_normalize_false_is_the_batch_sum():
    model, tokens = _model(seed=12)
    normalized = autograd_update(model, tokens, normalize=True)
    summed = autograd_update(model, tokens, normalize=False)
    n_targets = tokens.shape[0] * (tokens.shape[1] - 1)
    for name in normalized["deltas"]:
        torch.testing.assert_close(
            summed["deltas"][name], normalized["deltas"][name] * n_targets,
            atol=2e-5, rtol=2e-5,
        )
