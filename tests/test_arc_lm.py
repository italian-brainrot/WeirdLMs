
import pytest
import torch
import torch.nn.functional as F

from arc_lm.arc_lm import (
    RICH_POLES,
    CortexConfig,
    CortexLM,
    Update,
    _scan,
    apply_adam_update,
    apply_update,
    compute_update,
    generate,
)


def test_chunked_scan_matches_literal_forward_and_reverse():
    torch.manual_seed(0)
    B, T, G, D, C = 2, 11, 3, 4, 4
    rho = torch.tensor([0.0, 0.7, 0.95])
    theta = torch.tensor([0.0, 0.2, 0.6])
    lam = torch.polar(rho, theta)
    scale = torch.sqrt(1 - rho**2)
    k = torch.arange(C + 1, dtype=torch.float32)
    powers = torch.polar(rho[None, :] ** k[:, None], theta[None, :] * k[:, None])
    i = torch.arange(C)
    diff = i[:, None] - i[None, :]
    K = powers[diff.clamp(min=0)] * (diff >= 0)[:, :, None] * scale[None, None, :]
    v = powers[1 : C + 1]
    x = torch.randn(B, T, G, D, dtype=torch.complex64)

    actual = _scan(x, K, v)
    expected = torch.empty_like(x)
    state = torch.zeros(B, G, D, dtype=x.dtype)
    for t in range(T):
        state = lam[None, :, None] * state + scale[None, :, None] * x[:, t]
        expected[:, t] = state
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    delta = torch.randn_like(x)
    actual_reverse = _scan(delta, K.conj(), v.conj(), reverse=True)
    expected_reverse = torch.empty_like(delta)
    state = torch.zeros(B, G, D, dtype=delta.dtype)
    for t in range(T - 1, -1, -1):
        state = scale[None, :, None] * delta[:, t] + lam.conj()[None, :, None] * state
        expected_reverse[:, t] = state
    torch.testing.assert_close(actual_reverse, expected_reverse, atol=1e-5, rtol=1e-5)


def test_rich_pole_basis_forward():
    torch.manual_seed(5)
    cfg = CortexConfig(
        vocab_size=19, d_model=8, n_layers=2, poles=RICH_POLES,
        free_sweeps=2, nudge_sweeps=1,
    )
    model = CortexLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 6))
    logits = model(tokens)
    assert model.G == len(RICH_POLES)
    assert logits.shape == (2, 5, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_zero_readout_blocks_hidden_contrastive_signal():
    torch.manual_seed(6)
    cfg = CortexConfig(
        vocab_size=19, d_model=8, n_layers=3, free_sweeps=4,
        nudge_sweeps=2, output_bias=True,
    )
    model = CortexLM(cfg)
    with torch.no_grad():
        model.O.zero_()
    tokens = torch.randint(0, cfg.vocab_size, (1, 7))
    upd = compute_update(model, tokens)
    for name in ('W', 'P', 'b', 'Q', 'E'):
        assert torch.count_nonzero(upd.deltas[name]) == 0, name
    assert torch.count_nonzero(upd.deltas['O']) > 0
    assert torch.count_nonzero(upd.deltas['output_bias']) > 0


def test_relax_drives_layers_one_through_top():
    cfg = CortexConfig(vocab_size=8, d_model=4, n_layers=3, damping=1.0,
                       free_sweeps=1, nudge_sweeps=1)
    model = CortexLM(cfg)
    with torch.no_grad():
        model.W.zero_()
        z = torch.ones(1, 1, 4)
        u = torch.tensor([[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]])
        h = model.relax(z, u, None, None, 1)
    # W=0 isolates the drive: layer 0 has no P/b input, layer 1 gets u0,
    # and the top layer gets u1.  This catches the old off-by-one indexing.
    torch.testing.assert_close(h[0, 0, 0], torch.zeros(4))
    torch.testing.assert_close(h[0, 0, 1], torch.tanh(u[0, 0, 0]))
    torch.testing.assert_close(h[0, 0, 2], torch.tanh(u[0, 0, 1]))


def test_update_matches_reference_gradient_with_scaled_logits():
    torch.manual_seed(3)
    torch.set_num_threads(2)
    cfg = CortexConfig(vocab_size=17, d_model=8, n_layers=3, free_sweeps=40,
                       nudge_sweeps=40, beta=0.001, gain=0.5, damping=0.5,
                       logit_scale=1.3, output_bias=True)
    model = CortexLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (1, 7))

    def scan(x):
        B, T, G, D = x.shape
        y = torch.empty_like(x)
        state = torch.zeros(B, G, D, dtype=x.dtype)
        for t in range(T):
            state = model.lam[None, :, None] * state + model.trace_scale[None, :, None] * x[:, t]
            y[:, t] = state
        return y

    def relax(z, u, sweeps):
        B, T, d = z.shape
        L = model.cfg.n_layers
        a = model.cfg.damping
        hs = [torch.zeros(B, T, d, dtype=z.dtype) for _ in range(L)]
        for iteration in range(sweeps):
            order = range(L) if iteration % 2 == 0 else range(L - 1, -1, -1)
            for layer in order:
                pre = torch.matmul(z if layer == 0 else hs[layer - 1], model.W[layer].t())
                if layer < L - 1:
                    pre = pre + torch.matmul(hs[layer + 1], model.W[layer + 1])
                if layer > 0:
                    pre = pre + u[:, :, layer - 1]
                hs[layer] = (1 - a) * hs[layer] + a * torch.tanh(pre)
        return torch.stack(hs, dim=2)

    def reference_loss():
        e = model.E[tokens[:, :-1]]
        x = e.unsqueeze(2).expand(e.shape[0], e.shape[1], model.G, e.shape[2]).to(torch.complex64)
        m = scan(x)
        c = torch.stack([m.real, m.imag], dim=3).reshape(
            e.shape[0], e.shape[1], 2 * model.G * e.shape[2]
        )
        z = torch.tanh(c @ model.Q.t())
        u = (z @ model.P.t() + model.b.reshape(-1)).view(
            e.shape[0], e.shape[1], model.cfg.n_layers - 1, e.shape[2]
        )
        h = relax(z, u, model.cfg.free_sweeps)
        logits = (h[:, :, -1] @ model.O.t()) * model.cfg.logit_scale
        if model.output_bias is not None:
            logits = logits + model.output_bias
        return F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tokens[:, 1:].reshape(-1))

    update = compute_update(model, tokens)
    reference_loss().backward()
    for name, parameter in model.named_parameters():
        expected = -parameter.grad
        actual = update.deltas[name]
        cosine = F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
        assert cosine.item() > 0.999, (name, cosine.item())
        relative_error = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
        assert relative_error.item() < 0.01, (name, relative_error.item())


def test_trust_region_does_not_freeze_zero_initialized_bias():
    cfg = CortexConfig(vocab_size=8, d_model=4, n_layers=3)
    model = CortexLM(cfg)
    assert torch.count_nonzero(model.b) == 0
    upd = Update(
        deltas={"b": torch.ones_like(model.b)},
        stats={},
        n_train=1.0,
    )
    apply_update(model, upd, lr=1.0, trust=0.05)
    assert torch.count_nonzero(model.b) > 0
    torch.testing.assert_close(model.b.norm(), torch.tensor(0.05), atol=1e-6, rtol=1e-6)


def test_adam_update_handles_zero_bias_and_saves_moments():
    cfg = CortexConfig(vocab_size=8, d_model=4, n_layers=3)
    model = CortexLM(cfg)
    upd = Update(deltas={"b": torch.ones_like(model.b)}, stats={}, n_train=1.0)
    state = {"step": 0, "first_moment": {}, "second_moment": {}}
    apply_adam_update(model, upd, state, lr=0.01, trust=0.01, project=False)
    assert state["step"] == 1
    assert set(state["first_moment"]) == {"b"}
    assert torch.count_nonzero(model.b) > 0
    assert model.b.norm() <= 0.01 + 1e-6


def test_per_sequence_weights_and_mask_match_expanded_inputs():
    torch.manual_seed(21)
    cfg = CortexConfig(vocab_size=19, d_model=8, n_layers=3, free_sweeps=6,
                       nudge_sweeps=3, beta=0.05)
    model = CortexLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 7))
    sequence_weights = torch.tensor([0.5, -1.25])
    sequence_mask = torch.tensor([1.0, 0.0])
    expanded_weights = sequence_weights[:, None].expand_as(tokens)
    expanded_mask = sequence_mask[:, None].expand_as(tokens)

    direct = compute_update(model, tokens, mask=sequence_mask, weights=sequence_weights)
    expanded = compute_update(model, tokens, mask=expanded_mask, weights=expanded_weights)
    for name in direct.deltas:
        torch.testing.assert_close(direct.deltas[name], expanded.deltas[name])

    with pytest.raises(ValueError, match="batch size"):
        compute_update(model, tokens, weights=torch.ones(3))


def test_generation_greedy_matches_forward():
    torch.manual_seed(11)
    cfg = CortexConfig(vocab_size=23, d_model=16, n_layers=3, free_sweeps=8,
                       nudge_sweeps=3, output_bias=True)
    model = CortexLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 5))
    new, logps = generate(model, prompt, n_new=4, top_k=1)
    assert new.shape == (2, 4)
    assert logps.shape == (2, 4)
    for i in range(new.shape[1]):
        prefix = torch.cat([prompt, new[:, :i]], dim=1)
        # forward leaves out its last input; append a dummy to score the prefix.
        dummy = torch.zeros_like(prefix[:, :1])
        expected = model(torch.cat([prefix, dummy], dim=1))[:, -1].argmax(dim=-1)
        assert torch.equal(expected, new[:, i])
