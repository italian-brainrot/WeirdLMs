# Ratchet-LM TinyBrain

Implemented exact gated RLS/Cholesky cores in a hybrid RMSNorm/SwiGLU trunk
with RoPE and causal attention every second layer.

- **Model:** 2,461,256 parameters; width 192, 4 layers, 4 heads, core width 48,
  chunk 64, one bank (decay floor 0.95).
- **Training:** 50,000 steps, batch 8, sequence 256, **102M target tokens**;
  AdamW, 2,000-step warmup and cosine decay; 1,229.62 seconds on RTX 5070 Ti.
- **Fixed 16-batch validation:** NLL **1.332787** at step 50,000 (best 1.332601
  at step 47,000), down from 5.570722.
- **Shared 256-batch ARC holdout:** final NLL **1.306702** (1.885173 bits/byte),
  versus **1.411875** for the transformer re-evaluated on the same 261,120
  targets.  The 47,000-step checkpoint scored 1.310653.
- **Core audit:** float64 chunk/stream maximum prediction error 2.084e-12 and
  information error 6.782e-12; all 40 tests pass.

Checkpoints are gitignored local artifacts.  See `../README.md` for reproduction
and `../docs/FINDINGS.md` for protocol and limitations.
