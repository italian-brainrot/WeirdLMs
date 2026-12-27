# Long-context and throughput screen

Tested the preserved 256-token transformer and no-BOCPD Ratchet checkpoints at
512, 1024, and 2048 tokens using context extension plus matched short
fine-tuning.  Ratchet-Muon retained lower held-out next-byte NLL in all three
probes (final gaps versus transformer: **0.200, 0.197, and 0.318 nats/target**;
128/128 paired batches won each time).  A same-optimizer Ratchet-AdamW control
also remained ahead at 512/1024, by **0.088/0.066**.

Ratchet was slower: the transformer processed about **3.6–4.5×** more target
tokens/s at 512/1024 in the primary fine-tune arms, and **6.95×** more in the
2048 small-batch probe.  BF16 autocast gave the transformer a large long-context
speedup; Ratchet BF16 did not help consistently.  Ratchet chunk 128 and optional
`torch.compile` improved throughput, but the chunk audit found numerical
instability at larger chunks, so chunk 64 remains the conservative choice.

**Recommendation:** use a newly trained, target-context transformer (preferably
RoPE, BF16/AdamW) for the main SFT+RL line.  Keep Ratchet-Muon as an SFT-only
quality branch; do not start RL with BOCPD/Böhning or assume Ratchet is
rollout-ready.  These are small byte-level, one-seed results, not downstream
reasoning/tool-calling evidence.  See [README.md](README.md) for protocol,
raw metrics, commands, and limitations.
