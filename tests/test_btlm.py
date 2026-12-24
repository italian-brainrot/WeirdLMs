import torch

from weird_lms.btlm import BTLM, BTLMConfig


def small_config(**overrides):
    values = dict(
        vocab_size=32,
        device="cpu",
        ctx_order=2,
        ngram_orders=2,
        rp_short=2,
        rp_long=1,
        short_window=3,
        long_window=5,
        max_pair_len=32,
        ngram_bits=6,
        base_candidates=32,
        max_depth=3,
        trees_per_update=1,
        min_child_samples=2,
        max_bins=8,
        max_cat_bins=8,
        chunk_tokens=16,
        hist_feat_chunk=2,
        tree_block=2,
        gamma=0.0,
    )
    values.update(overrides)
    return BTLMConfig(**values)


def make_model(**overrides):
    cfg = small_config(**overrides)
    return BTLM(cfg, token_bytes=[bytes([i]) for i in range(32)])


def test_causal_features_and_normalized_base():
    model = make_model()
    ids = torch.randint(0, 32, (2, 12))
    batch = model._prepare(ids)
    # At t=0 every previous-token categorical feature is internal PAD.
    first_positions = torch.tensor([0, 12])
    assert torch.all(batch.Xcat[first_positions, :2] == model.PAD)
    assert torch.equal(batch.Xcat[1, 0], ids[0, 0])
    assert batch.Xcat[1, 1] == model.PAD
    # Both random-projection bags are exactly zero at the first position.
    rp_start = model.num_names.index("rps_0")
    assert torch.count_nonzero(batch.Xnum[first_positions, rp_start:]) == 0
    parts = model._base_parts(batch.hctx, batch.extra)
    probs = model._full_base_probs(parts, model._unigram())
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(1), torch.ones(probs.shape[0]), atol=1e-5)


def test_update_tree_routing_soft_targets_and_checkpoint(tmp_path):
    torch.manual_seed(4)
    model = make_model()
    ids = torch.randint(0, 32, (3, 20))
    mask = torch.ones_like(ids)
    mask[:, 0] = 0
    stats = model.update(ids, mask)
    assert stats["n_trees"] == 1
    assert torch.isfinite(model.score(ids)).all()

    batch = model._prepare(ids)
    binned = model._bin(batch.Xnum, batch.Xcat)
    for tree in model.trees:
        actual = model._single_tree_z(binned, tree)
        expected = []
        for row in binned:
            node = 0
            for _ in range(tree.depth):
                feature = int(tree.feat[node])
                right = feature >= 0 and int(row[feature]) > int(tree.thr[node])
                node = 2 * node + 1 + int(right)
            expected.append(tree.leaf[node - ((1 << tree.depth) - 1)])
        assert torch.equal(actual, torch.stack(expected))

    # Soft targets have [B,T,V], not [B,T,T].
    model.update(
        ids, mask, target_probs=torch.full((3, 20, 32), 1 / 32),
        n_trees=1, update_base=False,
    )
    path = tmp_path / "model.pt"
    model.save(str(path))
    loaded = BTLM.load(str(path))
    assert torch.allclose(loaded.score(ids), model.score(ids), atol=1e-6)


def test_base_update_does_not_change_current_tree_fit():
    torch.manual_seed(11)
    ids = torch.randint(0, 32, (2, 16))
    mask = torch.ones_like(ids)
    mask[:, 0] = 0
    a = make_model()
    b = make_model()
    a.update(ids, mask, update_base=True)
    b.update(ids, mask, update_base=False)
    assert len(a.trees) == len(b.trees) == 1
    for key in ("feat", "thr", "leaf"):
        assert torch.equal(getattr(a.trees[0], key), getattr(b.trees[0], key))
    assert not torch.equal(a.uni_cnt, b.uni_cnt)


def test_more_ngram_orders_than_categorical_context():
    model = make_model(ctx_order=1, ngram_orders=3)
    ids = torch.randint(0, 32, (1, 8))
    batch = model._prepare(ids)
    assert batch.hctx.shape == (8, 3)
    assert torch.isfinite(batch.Xnum).all()
