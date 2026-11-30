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


# --- int8 long-attention kernel -------------------------------------------

_WIDE = dict(_TINY_PLAIN, head_dim=128)  # full-attention heads the kernel covers


@pytest.fixture(params=["simd", "nax"])
def decode_kernel(request, monkeypatch):
    """Run a test on the SIMD decode kernel and on the tensor-unit one."""
    from omlx.patches.inkling2 import fused

    if request.param == "nax" and not fused.nax_verify_check_passed():
        pytest.skip("no NAX GPU")
    monkeypatch.setattr(
        fused, "nax_verify_check_passed", lambda: request.param == "nax"
    )
    return request.param


def _decode_reference_queries(qr, kernel):
    """The queries as the kernel multiplies them: int8 rows on NAX."""
    if kernel != "nax":
        return qr
    qs = mx.maximum(mx.abs(qr).max(axis=-1, keepdims=True), 1e-30) / 127.0
    return mx.round(qr / qs) * qs


# Float reference tolerance: exact float math on SIMD; BF16 probabilities
# times the codes on the tensor units.
_DECODE_TOL = {"simd": 1e-4, "nax": 1e-2}


def _states(hkv, s, seed=0):
    mx.random.seed(seed)
    cache = Affine8KVCache(bits=8)
    keys = (mx.random.normal((1, hkv, s, 128)) * 2).astype(mx.bfloat16)
    values = mx.random.normal((1, hkv, s, 128)).astype(mx.bfloat16)
    ks, vs = cache.update_and_fetch(keys, values)
    return cache, cache._unwrap(ks), cache._unwrap(vs)


@pytest.mark.parametrize("s", [5, 300, 1027])
@pytest.mark.parametrize("length", [1, 4, 7, 16])
@pytest.mark.parametrize("padded", [False, True])
def test_packed_kernel_matches_float_attention_over_the_dequantized_rows(
    s, length, padded, decode_kernel
):
    from omlx.patches.inkling2 import fused

    hq, hkv, r = 24, 8, 64
    if length > s:
        pytest.skip("more queries than keys")
    cache, ks, vs = _states(hkv, s)
    q = mx.random.normal((1, hq, length, 128)) * 2
    rel = mx.random.normal((1, length, hq, r)).astype(mx.bfloat16)
    sink = mx.random.normal((1, length, hq)).astype(mx.bfloat16)
    lp = mx.array([3], dtype=mx.int32) if padded else None
    qr = cache.key_codec.prepare_queries(q)
    assert fused.packed_attention_supported(qr, ks)
    got = fused.long_decode_attention_packed(
        qr, ks, vs, rel, sink, scale=128**-0.5, left_padding=lp
    )
    want = kernels._masked_attention(
        _decode_reference_queries(qr, decode_kernel),
        cache.key_codec.dequantize_rotated(ks, mx.float32),
        cache.value_codec.dequantize_rotated(vs, mx.float32),
        rel.astype(mx.float32),
        sink.astype(mx.float32),
        128**-0.5,
        0,
        lp,
    )
    assert got.dtype == mx.float32
    assert mx.abs(got - want).max().item() < _DECODE_TOL[decode_kernel]


def test_packed_kernel_rows_keep_their_bits_in_any_block(decode_kernel):
    """A verify row equals the same row decoded alone (MTP stays exact)."""
    from omlx.patches.inkling2 import fused

    hq, hkv, r, length, s = 24, 8, 64, 9, 700
    cache, ks, vs = _states(hkv, s, seed=3)
    qr = cache.key_codec.prepare_queries(mx.random.normal((1, hq, length, 128)))
    rel = mx.random.normal((1, length, hq, r)).astype(mx.bfloat16)
    sink = mx.random.normal((1, length, hq)).astype(mx.bfloat16)
    block = fused.long_decode_attention_packed(qr, ks, vs, rel, sink, scale=0.1)
    for t in range(length):
        end = s - length + t + 1
        cut = [
            type(st)(st.norms[:, :, :end], st.indices[:, :, :end]) for st in (ks, vs)
        ]
        alone = fused.long_decode_attention_packed(
            qr[:, :, t : t + 1], *cut, rel[:, t : t + 1], sink[:, t : t + 1], scale=0.1
        )
        assert mx.array_equal(alone[:, :, 0], block[:, :, t]).item()


def _batch_states(hkv, s, seed=0):
    mx.random.seed(seed)
    cache = Affine8KVCache(bits=8)
    keys = (mx.random.normal((2, hkv, s, 128)) * 2).astype(mx.bfloat16)
    values = mx.random.normal((2, hkv, s, 128)).astype(mx.bfloat16)
    ks, vs = cache.update_and_fetch(keys, values)
    return cache, cache._unwrap(ks), cache._unwrap(vs)


def _row(st, b, end):
    return type(st)(st.norms[b : b + 1, :, :end], st.indices[b : b + 1, :, :end])


@pytest.mark.parametrize("length", [1, 4, 7, 16])
def test_packed_kernel_reads_each_batch_row_to_its_own_padding_and_end(
    length, decode_kernel
):
    """Rows of a batch: own left padding, own end (a ragged MTP rollback)."""
    from omlx.patches.inkling2 import fused

    hq, hkv, r, s = 24, 8, 64, 1100
    cache, ks, vs = _batch_states(hkv, s, seed=5)
    lp, ends = [0, 37], [s - 9, s]
    q = mx.random.normal((2, hq, length, 128)) * 2
    rel = mx.random.normal((2, length, hq, r)).astype(mx.bfloat16)
    sink = mx.random.normal((2, length, hq)).astype(mx.bfloat16)
    qr = cache.key_codec.prepare_queries(q)
    got = fused.long_decode_attention_packed(
        qr,
        ks,
        vs,
        rel,
        sink,
        scale=128**-0.5,
        left_padding=mx.array(lp, dtype=mx.int32),
        ends=ends,
    )
    for b in range(2):
        want = kernels._masked_attention(
            _decode_reference_queries(qr[b : b + 1], decode_kernel),
            cache.key_codec.dequantize_rotated(_row(ks, b, ends[b]), mx.float32),
            cache.value_codec.dequantize_rotated(_row(vs, b, ends[b]), mx.float32),
            rel[b : b + 1].astype(mx.float32),
            sink[b : b + 1].astype(mx.float32),
            128**-0.5,
            0,
            mx.array([lp[b]], dtype=mx.int32),
        )
        assert mx.abs(got[b : b + 1] - want).max().item() < _DECODE_TOL[decode_kernel]
        # Same columns, same padding: a row has the bits it has run alone.
        alone = fused.long_decode_attention_packed(
            qr[b : b + 1],
            _row(ks, b, ends[b]),
            _row(vs, b, ends[b]),
            rel[b : b + 1],
            sink[b : b + 1],
            scale=128**-0.5,
            left_padding=mx.array([lp[b]], dtype=mx.int32),
        )
        assert mx.array_equal(alone, got[b : b + 1]).item()


def _count_packed_kernel(monkeypatch):
    from omlx.patches.inkling2 import fused

    calls = []
    real = fused.long_decode_attention_packed

    def counted(*a, **kw):
        calls.append(a[0].shape[2] if a[0].shape[0] == 1 else tuple(a[0].shape[::2]))
        return real(*a, **kw)

    monkeypatch.setattr(fused, "long_decode_attention_packed", counted)
    return calls


def test_wide_heads_decode_through_the_packed_kernel(monkeypatch, decode_kernel):
    """The int8 kernel gives what dequantizing the same codes gives (within
    the int8 query rounding on the tensor units)."""
    from omlx.patches.inkling2 import fused

    calls = _count_packed_kernel(monkeypatch)
    model = _inkling2_tiny(**_WIDE)
    ids = mx.random.randint(0, 300, (1, 32))
    kernel, dequant = model.make_cache(), model.make_cache()
    model(ids[:, :24], cache=kernel)
    model(ids[:, :24], cache=dequant)
    _pack(kernel)
    _pack(dequant)
    supported = fused.packed_attention_supported
    for t in range(24, 32):
        got = model(ids[:, t : t + 1], cache=kernel)[..., :300]
        monkeypatch.setattr(fused, "packed_attention_supported", lambda *a: False)
        want = model(ids[:, t : t + 1], cache=dequant)[..., :300]
        monkeypatch.setattr(fused, "packed_attention_supported", supported)
        assert (
            mx.abs(got - want).max().item() < {"simd": 1e-5, "nax": 5e-3}[decode_kernel]
        )
    assert calls and set(calls) == {1}


def test_wide_heads_verify_rollback_matches_sequential_decode(monkeypatch):
    calls = _count_packed_kernel(monkeypatch)
    model = _inkling2_tiny(**_WIDE)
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
    model(ids[:, 20:28], cache=cache, return_hidden=True, capture_layer_ids=[5])
    assert model.mtp_partial_rollback(cache, 3, 7)
    got = model(ids[:, 24:25], cache=cache)
    assert 8 in calls
    assert mx.abs(got[..., :300] - expected[..., :300]).max().item() < 1e-4


def test_wide_heads_batch_verify_reads_ragged_rows_without_realigning(monkeypatch):
    """Two rows, rolled back by different counts, stay in the int8 kernel."""
    calls = _count_packed_kernel(monkeypatch)
    aligned = []
    real_align = BatchAffine8KVCache._align_row_ends
    monkeypatch.setattr(
        BatchAffine8KVCache,
        "_align_row_ends",
        lambda self: (aligned.append(1), real_align(self))[1],
    )
    model = _inkling2_tiny(
        sliding_window_size=16, rel_extent=16, **dict(_TINY_LOOPCD, head_dim=128)
    )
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
    starts = list(lengths)
    for accepted in rounds:
        tokens = mx.stack([ids[row, s : s + block] for row, s in enumerate(starts)])
        out = model(tokens, cache=joined, return_hidden=True, capture_layer_ids=[5])
        model.rollback_speculative_cache(joined, out.gdn_states, accepted, block)
        starts = [s + a + 1 for s, a in zip(starts, accepted)]
    nxt = mx.stack([ids[row, end : end + 1] for row, end in enumerate(ends)])
    got = model(nxt, cache=joined)
    for row, want in enumerate(expected):
        diff = mx.abs(got[row, :, :300] - want[0, :, :300]).max().item()
        assert diff < 1e-3
    assert (2, block) in calls and (2, 1) in calls
    assert not aligned


@pytest.mark.parametrize("s, length", [(300, 64), (1100, 300), (9000, 200)])
@pytest.mark.parametrize("padded", [False, True])
def test_nax_affine8_prefill_matches_the_bf16_kernel_over_the_dequantized_rows(
    s, length, padded
):
    """The int8 NAX kernel matches the BF16 one over the same int8 values."""
    from omlx.utils import nax_attention

    if not nax_attention.banded_check_passed(mx.bfloat16):
        pytest.skip("no NAX GPU")
    assert nax_attention.affine8_check_passed(mx.bfloat16)
    hq, hkv, r = 24, 8, 64
    cache, ks, vs = _states(hkv, s, seed=11)
    qr = cache.key_codec.prepare_queries(mx.random.normal((1, hq, length, 128)) * 2)
    qr = qr.astype(mx.bfloat16)
    rel = mx.random.normal((1, length, hq, r)).astype(mx.bfloat16)
    sink = mx.random.normal((1, length, hq)).astype(mx.bfloat16)
    lp = mx.array([5], dtype=mx.int32) if padded else None
    got = nax_attention.nax_banded_sink_attention_affine8(
        qr, ks, vs, rel, sink, scale=128**-0.5, left_padding=lp
    )
    k = cache.key_codec.dequantize_rotated(ks, mx.float32)
    v = cache.value_codec.dequantize_rotated(vs, mx.float32)
    # The kernel runs the queries as int8 rows; the reference uses the same
    # codes, so this checks the kernel and not the query rounding.
    q32 = qr.astype(mx.float32)
    qs = mx.maximum(mx.abs(q32).max(axis=-1, keepdims=True), 1e-30) / 127.0
    qr = (mx.round(q32 / qs) * qs).astype(mx.bfloat16)
    want = kernels._masked_attention(
        qr.astype(mx.float32),
        k,
        v,
        rel.astype(mx.float32),
        sink.astype(mx.float32),
        128**-0.5,
        0,
        lp,
    )
    bf16 = nax_attention.nax_banded_sink_attention(
        qr,
        k.astype(mx.bfloat16),
        v.astype(mx.bfloat16),
        rel,
        sink,
        scale=128**-0.5,
        left_padding=lp,
    )
    floor = mx.abs(bf16.astype(mx.float32) - want).max().item()
    err = mx.abs(got.astype(mx.float32) - want).max().item()
    # Codes and int32 dot products are exact, so the int8 kernel is no
    # further from fp32 than the BF16 kernel over the same values.
    assert err <= max(1.25 * floor, 2e-3), (err, floor)


def test_wide_heads_prefill_reads_the_codes(monkeypatch):
    from omlx.utils import nax_attention

    if not nax_attention.banded_check_passed(mx.bfloat16):
        pytest.skip("no NAX GPU")
    calls = []
    real = nax_attention.nax_banded_sink_attention_affine8
    monkeypatch.setattr(
        nax_attention,
        "nax_banded_sink_attention_affine8",
        lambda *a, **kw: (calls.append(a[0].shape[2]), real(*a, **kw))[1],
    )
    model = _inkling2_tiny(**_WIDE)
    ids = mx.random.randint(0, 300, (1, 96))
    kernel, dequant = model.make_cache(), model.make_cache()
    model(ids[:, :24], cache=kernel)
    model(ids[:, :24], cache=dequant)
    _pack(kernel)
    _pack(dequant)
    got = model(ids[:, 24:96], cache=kernel)[..., :300]
    monkeypatch.setattr(
        nax_attention, "nax_banded_sink_attention_affine8", lambda *a, **kw: None
    )
    want = model(ids[:, 24:96], cache=dequant)[..., :300]
    assert calls and set(calls) == {72}
    assert mx.abs(got - want).max().item() < 5e-2


@pytest.mark.parametrize("route", ["nax", "dequantize"])
def test_prefill_reserve_keeps_every_logit(monkeypatch, route):
    """A packed cache sized for the whole prompt up front (the scheduler's
    prefill reserve) gives the logits of one that grows step by step, on the
    int8 NAX prefill and on the dequantizing path; the latter dequantizes the
    written rows, not the reserved allocation."""
    from omlx.utils import nax_attention

    if route == "nax" and not nax_attention.banded_check_passed(mx.bfloat16):
        pytest.skip("no NAX GPU")
    read = []
    if route == "dequantize":
        monkeypatch.setattr(
            nax_attention, "nax_banded_sink_attention_affine8", lambda *a, **kw: None
        )
        from omlx.affine4 import Affine8Codec

        codec = Affine8Codec
        real = codec.dequantize_rotated

        def spy(self, state, dtype):
            read.append(state.norms.shape[2])
            return real(self, state, dtype)

        monkeypatch.setattr(codec, "dequantize_rotated", spy)
    model = _inkling2_tiny(**_WIDE)
    ids = mx.random.randint(0, 300, (1, 200))

    def run(reserve):
        cache = model.make_cache()
        model(ids[:, :24], cache=cache)
        _pack(cache)
        if reserve:
            for c in _packed(cache):
                mx.eval(c.reserve_prefill_capacity(4000))
        out = [model(ids[:, s : s + 32], cache=cache) for s in range(24, 184, 32)]
        out += [model(ids[:, t : t + 1], cache=cache) for t in range(184, 192)]
        return mx.concatenate([o[..., :300] for o in out], axis=1)

    want = run(False)
    read.clear()
    got = run(True)
    assert mx.array_equal(got, want)
    if route == "dequantize":
        assert read and max(read) < 4000
