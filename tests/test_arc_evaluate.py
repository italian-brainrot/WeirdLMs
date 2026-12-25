import numpy as np
import torch
import torch.nn.functional as F

from arc_lm.arc_lm import CortexConfig, CortexLM
from arc_lm.evaluate import evaluate_batches


def test_evaluate_batches_preserves_historical_and_explicit_medians():
    torch.manual_seed(31)
    cfg = CortexConfig(vocab_size=19, d_model=8, n_layers=2, free_sweeps=4)
    model = CortexLM(cfg)
    batches = [torch.randint(0, cfg.vocab_size, (2, 6)) for _ in range(3)]
    result = evaluate_batches(model, batches)
    manual = [
        float(F.cross_entropy(
            model(tokens).reshape(-1, cfg.vocab_size), tokens[:, 1:].reshape(-1)
        ))
        for tokens in batches
    ]
    assert result["eval_batches"] == 3
    assert result["eval_target_tokens"] == 3 * 2 * 5
    assert abs(result["nll_mean"] - float(np.mean(manual))) < 1e-6
    # Historical ARC-LM uses the upper middle batch loss for an even count.
    assert abs(result["nll_median"] - sorted(manual)[len(manual) // 2]) < 1e-6
    assert result["batch_nll_median_upper"] == result["nll_median"]
    assert result["first64_nll"] == result["nll_mean"] or abs(
        result["first64_nll"] - result["nll_mean"]
    ) < 1e-6
    assert result["last64_nll"] == result["nll_mean"] or abs(
        result["last64_nll"] - result["nll_mean"]
    ) < 1e-6
    assert np.isfinite(result["token_nll_median"])
