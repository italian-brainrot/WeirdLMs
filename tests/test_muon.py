import copy

import torch

from weird_lms.muon import (
    Muon,
    MuonWithAuxAdam,
    make_muon_optimizer,
    partition_parameters,
    zeropower_via_newtonschulz5,
)
from weird_lms.ratchet import RatchetConfig, RatchetLM


def small_ratchet():
    return RatchetLM(RatchetConfig(
        vocab_size=19,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=12,
        d_head=4,
        d_value=4,
        chunk_size=4,
        attn_every=2,
    ))


def test_newton_schulz_is_finite_and_approximately_orthogonal():
    torch.manual_seed(10)
    grad = torch.randn(12, 5, dtype=torch.float64)
    original = grad.clone()
    result = zeropower_via_newtonschulz5(grad, steps=5)
    assert result.shape == grad.shape
    assert result.dtype == grad.dtype
    assert torch.isfinite(result).all()
    torch.testing.assert_close(grad, original)
    singular_values = torch.linalg.svdvals(result)
    # The quintic Muon iteration is intentionally approximate, but should not
    # collapse the spectrum or produce a non-finite update.
    assert (singular_values > 0.4).all()
    assert (singular_values < 1.6).all()


def test_muon_step_preserves_grad_and_supports_state_dict():
    torch.manual_seed(11)
    parameter = torch.nn.Parameter(torch.randn(5, 3))
    optimizer = Muon([parameter], lr=0.01, momentum=0.9, ns_steps=3)
    parameter.grad = torch.randn_like(parameter)
    gradient = parameter.grad.clone()
    before = parameter.detach().clone()
    optimizer.step()
    assert not torch.equal(parameter, before)
    torch.testing.assert_close(parameter.grad, gradient)
    assert "momentum_buffer" in optimizer.state[parameter]

    # Optimizer.state_dict() intentionally contains live tensor references;
    # deep-copy it to model serialization into an independent checkpoint.
    state = copy.deepcopy(optimizer.state_dict())
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = Muon([restored_parameter], lr=0.01, momentum=0.9, ns_steps=3)
    restored.load_state_dict(state)
    # Use the same next gradient for a meaningful state round-trip check.
    next_gradient = torch.randn_like(parameter)
    parameter.grad = next_gradient.clone()
    restored_parameter.grad = next_gradient.clone()
    optimizer.step()
    restored.step()
    torch.testing.assert_close(parameter, restored_parameter)


def test_aux_adamw_matches_torch_adamw():
    torch.manual_seed(12)
    actual = torch.nn.Parameter(torch.randn(4, 3))
    expected = torch.nn.Parameter(actual.detach().clone())
    gradient = torch.randn_like(actual)
    actual.grad = gradient.clone()
    expected.grad = gradient.clone()
    kwargs = dict(lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    hybrid = MuonWithAuxAdam([
        {"params": [actual], "use_muon": False, **kwargs},
    ])
    reference = torch.optim.AdamW([expected], **kwargs)
    for _ in range(3):
        actual.grad = gradient.clone()
        expected.grad = gradient.clone()
        hybrid.step()
        reference.step()
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)


def test_ratchet_parameter_partition_and_model_step():
    torch.manual_seed(13)
    model = small_ratchet()
    muon_params, adam_params = partition_parameters(model)
    assert muon_params and adam_params
    assert len(muon_params) + len(adam_params) == len(list(model.parameters()))
    assert all(parameter.ndim >= 2 for parameter in muon_params)
    assert any(parameter.ndim == 1 for parameter in adam_params)
    assert id(model.embed.weight) in {id(parameter) for parameter in adam_params}
    assert id(model.head.weight) in {id(parameter) for parameter in adam_params}

    optimizer = make_muon_optimizer(
        model, muon_lr=0.02, adam_lr=0.0003,
        muon_weight_decay=0.0, adam_weight_decay=0.1,
    )
    assert [group["use_muon"] for group in optimizer.param_groups] == [True, False]
    ids = torch.randint(0, model.cfg.vocab_size, (2, 8))
    loss = model(ids).square().mean()
    loss.backward()
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert any("momentum_buffer" in state for state in optimizer.state.values())
    assert any("exp_avg" in state for state in optimizer.state.values())
