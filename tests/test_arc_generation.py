import json
from dataclasses import asdict

import torch

import arc_lm
from arc_lm.arc_lm import CortexConfig, CortexLM
from arc_lm.generation import main


def test_generation_cli_preserves_package_api(tmp_path):
    torch.manual_seed(0)
    cfg = CortexConfig(vocab_size=257, d_model=4, n_layers=2, free_sweeps=2,
                       nudge_sweeps=1)
    model = CortexLM(cfg)
    checkpoint = tmp_path / "tiny.pt"
    torch.save({
        "model_config": asdict(cfg),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "step": 0,
        "training_args": {},
    }, checkpoint)
    output = tmp_path / "generation.txt"
    logps_output = tmp_path / "logps.json"
    main([
        str(checkpoint), "A", "--n-new", "2", "--device", "cpu",
        "--top-k", "2", "--output", str(output),
        "--logps-output", str(logps_output),
    ])
    assert output.exists()
    assert len(json.loads(logps_output.read_text())["logps"]) == 2
    # Importing the CLI submodule must not shadow arc_lm.generate().
    assert callable(arc_lm.generate)
