# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 full-attention visits on the rotated affine8 KV cache."""

from __future__ import annotations

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache
from test_inkling_vlm_mtp import (  # noqa: F401  (autouse fixture)
    _TINY_LOOP,
    _TINY_LOOPCD,
    _TINY_PLAIN,
    _inkling2_tiny,
    tiny_control_tokens,
)

from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache
from omlx.patches.inkling2 import kernels
from omlx.patches.inkling2 import model as inkling2_model
from omlx.scheduler import Scheduler


def _pack(cache):
    """Convert every full-attention KVCache in ``cache`` to affine8."""
    for i, c in enumerate(cache):
        if type(c) is KVCache:
            cache[i] = Affine8KVCache.from_cache(c, bits=8)
    return cache


def _packed(cache):
    return [c for c in cache if isinstance(c, Affine8KVCache)]


@pytest.mark.parametrize("dims", [_TINY_PLAIN, _TINY_LOOP], ids=["plain", "looped"])
def test_packed_attention_equals_dense_attention_over_the_dequantized_cache(
    dims, monkeypatch
):
    """Rotating the queries and un-rotating the output is exact."""
    model = _inkling2_tiny(**dims)
    original = inkling2_model.Inkling2Attention._attend_packed
    diffs = []

    def spy(self, q, k, v, rel, sink, kv):
        out = original(self, q, k, v, rel, sink, kv)
        keys, values = kv.dequantize()
        dtype = v.dtype
        reference = kernels.banded_sink_attention(
            q,
            keys.astype(dtype),
            values.astype(dtype),
            rel,
            sink,
            scale=self.scale,
            window=self.window,
            left_padding=getattr(kv, "left_padding", None),
        )
        diffs.append(mx.abs(out - reference).max().item())
        return out

    monkeypatch.setattr(inkling2_model.Inkling2Attention, "_attend_packed", spy)
    ids = mx.random.randint(0, 300, (1, 30))
    cache = model.make_cache()
    model(ids[:, :20], cache=cache)
    _pack(cache)
    model(ids[:, 20:24], cache=cache)
    for t in range(24, 30):
        model(ids[:, t : t + 1], cache=cache)
    assert diffs and max(diffs) < 1e-5


@pytest.mark.parametrize("dims", [_TINY_PLAIN, _TINY_LOOP], ids=["plain", "looped"])
def test_packed_decode_stays_close_to_the_dense_cache(dims):
    model = _inkling2_tiny(**dims)
    ids = mx.random.randint(0, 300, (1, 32))
    dense, packed = model.make_cache(), model.make_cache()
    model(ids[:, :24], cache=dense)
    model(ids[:, :24], cache=packed)
    _pack(packed)
    assert len(_packed(packed)) == model.model.cache_layout().__len__() - sum(
        kv is None for kv, _ in model.model.cache_layout()
    )
    for t in range(24, 32):
        want = model(ids[:, t : t + 1], cache=dense)[..., :300]
        got = model(ids[:, t : t + 1], cache=packed)[..., :300]
        scale = mx.abs(want).max().item()
        assert mx.abs(got - want).max().item() < 0.02 * scale
    assert all(c.offset == 32 for c in _packed(packed))


@pytest.mark.parametrize(
    "dims, drafts", [(_TINY_PLAIN, 7), (_TINY_LOOP, 15)], ids=["plain", "looped"]
)
def test_packed_verify_rollback_matches_sequential_decode(dims, drafts):
    model = _inkling2_tiny(**dims)
    ids = mx.random.randint(0, 300, (1, 40))
    reference = model.make_cache()
    model(ids[:, :20], cache=reference)
    _pack(reference)
    for t in range(20, 24):
        model(ids[:, t : t + 1], cache=reference)
    expected = model(ids[:, 24:25], cache=reference)
    cache = model.make_cache()
    model(ids[:, :20], cache=cache)
    _pack(cache)
    model(
        ids[:, 20 : 21 + drafts],
        cache=cache,
        return_hidden=True,
        capture_layer_ids=[5, model.model.num_visits],
    )
    assert model.mtp_partial_rollback(cache, 3, drafts)
    got = model(ids[:, 24:25], cache=cache)
    assert {c.offset for c in _packed(cache)} == {25}
    # Each key row is quantized on its own, so verify and decode write the
    # same codes.
    assert mx.abs(got[..., :300] - expected[..., :300]).max().item() < 1e-4


def test_packed_batch_verify_rolls_each_row_back_to_its_own_count():
    model = _inkling2_tiny(sliding_window_size=16, rel_extent=16, **_TINY_LOOPCD)
    ids = mx.random.randint(0, 300, (2, 70))
    lengths, rounds, block = (41, 9), ([1, 5], [6, 0]), 7
    ends = list(lengths)
    for accepted in rounds:
        ends = [end + a + 1 for end, a in zip(ends, accepted)]
    alone, expected = [], []
    for row, (n, end) in enumerate(zip(lengths, ends)):
        cache = model.make_cache()
        model(ids[row : row + 1, :n], cache=cache)
        alone.append(_pack(cache))
        reference = model.make_cache()
        model(ids[row : row + 1, :n], cache=reference)
        _pack(reference)
        for t in range(n, end):
            model(ids[row : row + 1, t : t + 1], cache=reference)
        expected.append(model(ids[row : row + 1, end : end + 1], cache=reference))
    joined = []
    for a, b in zip(*alone):
        if hasattr(a, "offset"):
            joined.append(type(a).merge([a, b]))
        else:
            a.extend(b)
            joined.append(a)
    assert any(isinstance(c, BatchAffine8KVCache) for c in joined)
    starts = list(lengths)
    for accepted in rounds:
        tokens = mx.stack([ids[row, s : s + block] for row, s in enumerate(starts)])
        out = model(tokens, cache=joined, return_hidden=True, capture_layer_ids=[5])
        model.rollback_speculative_cache(joined, out.gdn_states, accepted, block)
        starts = [s + a + 1 for s, a in zip(starts, accepted)]
    full = next(c for c in joined if isinstance(c, BatchAffine8KVCache))
    assert full.offset.tolist() == ends
    nxt = mx.stack([ids[row, end : end + 1] for row, end in enumerate(ends)])
    got = model(nxt, cache=joined)
    for row, want in enumerate(expected):
        diff = mx.abs(got[row, :, :300] - want[0, :, :300]).max().item()
        assert diff < 1e-3


@pytest.fixture
def scheduler(mock_model, mock_tokenizer):
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    scheduler._turboquant_kv_bits = 8.0
    scheduler._turboquant_kv_scheme = "affine8"
    scheduler._turboquant_skip_last = False
    return scheduler


def test_scheduler_converts_only_the_full_attention_visits(scheduler):
    model = _inkling2_tiny(**_TINY_LOOP)
    scheduler.model = model
    scheduler._mla_model = None
    cache = model.make_cache()
    model(mx.random.randint(0, 300, (1, 12)), cache=cache)
    others = [c for c in cache if type(c) is not KVCache]
    assert scheduler._turboquant_eligible(cache)
    scheduler._apply_turboquant_kv_convert(cache)
    assert len(_packed(cache)) == sum(
        kv is not None for kv, _ in model.model.cache_layout()
    )
    assert [c for c in cache if not isinstance(c, Affine8KVCache)] == others
    assert scheduler._turboquant_eligible(cache)
