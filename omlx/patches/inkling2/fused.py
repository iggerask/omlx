# SPDX-License-Identifier: Apache-2.0
"""Long-context full-attention decode and verify kernel for Inkling 2."""

from __future__ import annotations

import mlx.core as mx

KEYS_PER_SPLIT = 256
_NSG = 8
_ROWS = 4
_MERGE_NSG = 8
HEAD_DIM = 128
# Metal: a threadgroup holds at most 32 KB of threadgroup memory.
_THREADGROUP_BYTES = 32768

# Invariant: splits are fixed KEYS_PER_SPLIT ranges counted from key 0.
# - query t of L sits at key S - L + t and sees keys [lp, S - L + t].
# - a masked key has weight 0, so a split without a visible key leaves its partial unchanged.
# - the merge folds split g in simdgroup g % _MERGE_NSG in ascending g, so a row has the same bits in any block.
_ATTN_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int RG = HALVES == 1 ? L : (L + 1) / 2;
    constexpr int ROWS = GROUP * RG;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int nsplit = dims[0];
    const int lp = dims[1];
    const int hh = HALVES == 1 ? 0 : int(sg % 2);
    const int split = int(threadgroup_position_in_grid.y) * (NSG / HALVES) + int(sg / HALVES);
    const int t0 = hh * RG;
    const uint hk = threadgroup_position_in_grid.z;
    const int S = k_shape[2];
    const float qscale = scale[0] * LOG2E;
    threadgroup float4 qs[GROUP * L][D / 4];
    threadgroup float ps[NSG][ROWS][32];
    for (uint i = tid; i < GROUP * L * D / 4; i += 32 * NSG) {
        const uint row = i / (D / 4), c = i % (D / 4);
        const uint g = row / L, t = row % L;
        const device T* qp = q + (hk * GROUP + g) * q_strides[1] + t * q_strides[2]
            + (c * 4) * q_strides[3];
        qs[row][c] = float4(float(qp[0]), float(qp[q_strides[3]]),
                            float(qp[2 * q_strides[3]]), float(qp[3 * q_strides[3]])) * qscale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (split >= nsplit) return;
    const int s0 = split * SPLIT;
    const int s1 = min(S, s0 + SPLIT);
    const device T* kb = k + hk * k_strides[1];
    const device T* vb = v + hk * v_strides[1];
    float m[ROWS], l[ROWS], acc[ROWS][4];
    for (int r = 0; r < ROWS; ++r) {
        m[r] = -INFINITY; l[r] = 0.0f;
        for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;
    }
    for (int tile = s0; tile < s1; tile += 32) {
        const int j = tile + int(lane);
        float sc[ROWS];
        if (j < s1 && j >= lp) {
            float kd[ROWS];
            for (int r = 0; r < ROWS; ++r) kd[r] = 0.0f;
            const device T* kp = kb + (size_t)j * k_strides[2];
            for (int c = 0; c < D / 4; ++c) {
                const float4 kv = float4(float(kp[4 * c]), float(kp[4 * c + 1]),
                                         float(kp[4 * c + 2]), float(kp[4 * c + 3]));
                for (int r = 0; r < ROWS; ++r) {
                    const int t = min(t0 + r % RG, L - 1);
                    kd[r] += dot(qs[(r / RG) * L + t][c], kv);
                }
            }
            for (int r = 0; r < ROWS; ++r) {
                const int g = r / RG, t = t0 + r % RG;
                const int d = S - L + t - j;
                float s = (d < 0 || t >= L) ? -INFINITY : kd[r];
                if (t < L && d >= 0 && d < R) s += float(rel[(t * HQ + hk * GROUP + g) * R + d]) * LOG2E;
                sc[r] = s;
            }
        } else {
            for (int r = 0; r < ROWS; ++r) sc[r] = -INFINITY;
        }
        float p[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const float mn = max(m[r], simd_max(sc[r]));
            if (mn == -INFINITY) { p[r] = 0.0f; continue; }
            const float f = m[r] == -INFINITY ? 0.0f : fast::exp2(m[r] - mn);
            p[r] = sc[r] == -INFINITY ? 0.0f : fast::exp2(sc[r] - mn);
            l[r] = l[r] * f + simd_sum(p[r]);
            for (int i = 0; i < 4; ++i) acc[r][i] *= f;
            m[r] = mn;
        }
        const int nk = min(32, s1 - tile);
        for (int r = 0; r < ROWS; ++r) ps[sg][r][lane] = p[r];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < nk; ++kk) {
            const device T* vp = vb + (size_t)(tile + kk) * v_strides[2] + lane * 4;
            const float4 vv = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
            for (int r = 0; r < ROWS; ++r) {
                const float pk = ps[sg][r][kk];
                if (pk != 0.0f) {
                    for (int i = 0; i < 4; ++i) acc[r][i] += pk * vv[i];
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < ROWS; ++r) {
        const int g = r / RG, t = t0 + r % RG;
        if (t >= L) continue;
        device float* pp = part + (((size_t)(hk * GROUP + g) * L + t) * nsplit + split) * (D + 2);
        for (int i = 0; i < 4; ++i) pp[lane * 4 + i] = acc[r][i];
        if (lane == 0) { pp[D] = m[r]; pp[D + 1] = l[r]; }
    }
"""


def _packed_source(source: str) -> str:
    """``_ATTN_SOURCE`` over rotated affine8 rows: each key or value row is
    ``D / 4`` words of four int8 codes (dimension order, little endian) and
    one float32 scale. The query arrives as QT (float32, already rotated)."""
    swaps = [
        (
            "const device T* qp = q +",
            "const device QT* qp = q +",
        ),
        (
            "const device T* kb = k + hk * k_strides[1];\n"
            "    const device T* vb = v + hk * v_strides[1];",
            "const device uint* kb = k + hk * k_strides[1];\n"
            "    const device uint* vb = v + hk * v_strides[1];\n"
            "    const device float* ksb = ks + hk * ks_strides[1];\n"
            "    const device float* vsb = vs + hk * vs_strides[1];",
        ),
        (
            "const device T* kp = kb + (size_t)j * k_strides[2];",
            "const device uint* kp = kb + (size_t)j * k_strides[2];",
        ),
        (
            "const float4 kv = float4(float(kp[4 * c]), float(kp[4 * c + 1]),\n"
            "                                         float(kp[4 * c + 2]), float(kp[4 * c + 3]));",
            "const float4 kv = float4(as_type<char4>(kp[c]));",
        ),
        (
            "            for (int r = 0; r < ROWS; ++r) {\n"
            "                const int g = r / RG, t = t0 + r % RG;\n"
            "                const int d = S - L + t - j;",
            "            const float ksj = ksb[(size_t)j * ks_strides[2]];\n"
            "            for (int r = 0; r < ROWS; ++r) kd[r] *= ksj;\n"
            "            for (int r = 0; r < ROWS; ++r) {\n"
            "                const int g = r / RG, t = t0 + r % RG;\n"
            "                const int d = S - L + t - j;",
        ),
        (
            "const device T* vp = vb + (size_t)(tile + kk) * v_strides[2] + lane * 4;\n"
            "            const float4 vv = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));",
            "const device uint* vp = vb + (size_t)(tile + kk) * v_strides[2] + lane;\n"
            "            const float4 vv = float4(as_type<char4>(vp[0]))\n"
            "                * vsb[(size_t)(tile + kk) * vs_strides[2]];",
        ),
    ]
    swaps += [
        # Batched: threadgroup z is (row, kv head); each row has its own
        # left padding and end column in dims = [nsplit, lp0, end0, lp1, ...].
        (
            "const int lp = dims[1];",
            "const uint bz = threadgroup_position_in_grid.z;\n"
            "    const int b = int(bz) / HKV;\n"
            "    const int lp = dims[1 + 2 * b];",
        ),
        (
            "const uint hk = threadgroup_position_in_grid.z;",
            "const uint hk = bz % HKV;",
        ),
        ("const int S = k_shape[2];", "const int S = dims[2 + 2 * b];"),
        (
            "const device QT* qp = q + (hk * GROUP + g) * q_strides[1]",
            "const device QT* qp = q + b * q_strides[0] + (hk * GROUP + g) * q_strides[1]",
        ),
        (
            "const device uint* kb = k + hk * k_strides[1];\n"
            "    const device uint* vb = v + hk * v_strides[1];\n"
            "    const device float* ksb = ks + hk * ks_strides[1];\n"
            "    const device float* vsb = vs + hk * vs_strides[1];",
            "const device uint* kb = k + b * k_strides[0] + hk * k_strides[1];\n"
            "    const device uint* vb = v + b * v_strides[0] + hk * v_strides[1];\n"
            "    const device float* ksb = ks + b * ks_strides[0] + hk * ks_strides[1];\n"
            "    const device float* vsb = vs + b * vs_strides[0] + hk * vs_strides[1];",
        ),
        (
            "rel[(t * HQ + hk * GROUP + g) * R + d]",
            "rel[((b * L + t) * HQ + hk * GROUP + g) * R + d]",
        ),
        (
            "part + (((size_t)(hk * GROUP + g) * L + t) * nsplit + split) * (D + 2)",
            "part + ((((size_t)b * HQ + hk * GROUP + g) * L + t) * nsplit + split) * (D + 2)",
        ),
    ]
    for old, new in swaps:
        if source.count(old) != 1:
            raise RuntimeError(f"long attention source changed near: {old[:40]}")
        source = source.replace(old, new)
    return source


def _packed_merge_source(source: str) -> str:
    """``_MERGE_SOURCE`` over a batch: part is [B, Hq, L, nsplit, D + 2]."""
    old = "    const int t = row % L;\n    const int h = row / L;\n"
    new = (
        "    const int t = row % L;\n"
        "    const int h = (row / L) % HQ;\n"
        "    const int b = row / (L * HQ);\n"
    )
    old2 = "sink[t * sink_strides[1] + h * sink_strides[2]]"
    new2 = "sink[b * sink_strides[0] + t * sink_strides[1] + h * sink_strides[2]]"
    for o in (old, old2):
        if source.count(o) != 1:
            raise RuntimeError(f"merge source changed near: {o[:40]}")
    return source.replace(old, new).replace(old2, new2)


_MERGE_SOURCE = """
    constexpr int DPL = D / 32;
    constexpr float LOG2E = 1.4426950408889634f;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x;
    const int L = part_shape[2];
    const int nsplit = part_shape[3];
    const int t = row % L;
    const int h = row / L;
    const device float* pp = part + (size_t)row * nsplit * (D + 2);
    const float sk = float(sink[t * sink_strides[1] + h * sink_strides[2]]) * LOG2E;
    threadgroup float tm[NSG];
    threadgroup float to[NSG][D + 1];
    float mt = sk;
    for (int g = int(sg * 32 + lane); g < nsplit; g += NSG * 32) mt = max(mt, pp[g * (D + 2) + D]);
    mt = simd_max(mt);
    if (lane == 0) tm[sg] = mt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NSG; ++i) mt = max(mt, tm[i]);
    float lt = 0.0f;
    float o[DPL];
    for (int i = 0; i < DPL; ++i) o[i] = 0.0f;
    for (int g = int(sg); g < nsplit; g += NSG) {
        const float mg = pp[g * (D + 2) + D];
        if (mg == -INFINITY) continue;
        const float f = fast::exp2(mg - mt);
        lt += pp[g * (D + 2) + D + 1] * f;
        for (int i = 0; i < DPL; ++i) o[i] += pp[g * (D + 2) + lane + 32 * i] * f;
    }
    for (int i = 0; i < DPL; ++i) to[sg][lane + 32 * i] = o[i];
    if (lane == 0) to[sg][D] = lt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    lt = fast::exp2(sk - mt);
    for (int i = 0; i < NSG; ++i) lt += to[i][D];
    const float inv = 1.0f / lt;
    device T* op = out + (size_t)row * D;
    for (int i = 0; i < DPL; ++i) {
        float o_sum = 0.0f;
        for (int j = 0; j < NSG; ++j) o_sum += to[j][lane + 32 * i];
        op[lane + 32 * i] = T(o_sum * inv);
    }
"""

_kernels: dict = {}


def _kernel(name: str, source: str, inputs: list, outputs: list):
    kern = _kernels.get(name)
    if kern is None:
        kern = _kernels[name] = mx.fast.metal_kernel(
            name=f"inkling2_{name}",
            input_names=inputs,
            output_names=outputs,
            source=source,
            ensure_row_contiguous=False,
        )
    return kern


def _threadgroup_bytes(group: int, length: int) -> int:
    rows = length if length <= _ROWS else -(-length // 2)
    return 4 * group * (length * HEAD_DIM + _NSG * rows * 32)


def _rows_per_pass(group: int) -> int:
    return max(
        n
        for n in range(1, 2 * _ROWS + 1)
        if _threadgroup_bytes(group, n) <= _THREADGROUP_BYTES
    )


def long_attention_supported(q: mx.array, k: mx.array, v: mx.array) -> bool:
    """Shapes and dtypes ``long_decode_attention`` covers: one sequence,
    128-wide heads with contiguous rows, BF16 activations on the GPU."""
    return (
        mx.default_device() == mx.gpu
        and q.shape[0] == 1
        and q.shape[-1] == HEAD_DIM
        and q.dtype == mx.bfloat16
    )


def packed_attention_supported(q: mx.array, keys) -> bool:
    """``long_decode_attention_packed`` covers batches of 128-wide heads
    whose rows are 32 words of int8 codes with float32 scales."""
    return (
        mx.default_device() == mx.gpu
        and q.shape[-1] == HEAD_DIM
        and keys.indices.dtype == mx.uint32
        and keys.indices.shape[-1] == HEAD_DIM // 4
        and keys.norms.dtype == mx.float32
    )


def long_decode_attention_packed(
    q, keys, values, rel, sink, *, scale, left_padding=None, ends=None
):
    """``long_decode_attention`` over a rotated affine8 cache, read in place:
    on the tensor units on NAX GPUs (``long_decode_attention_packed_nax``),
    else on the SIMD kernel (``long_decode_attention_packed_simd``). One
    kernel serves every block length, so a verify row keeps the bits the
    same row gets when decoded alone."""
    fn = (
        long_decode_attention_packed_nax
        if nax_verify_check_passed()
        else long_decode_attention_packed_simd
    )
    return fn(
        q, keys, values, rel, sink, scale=scale, left_padding=left_padding, ends=ends
    )


def long_decode_attention_packed_simd(
    q, keys, values, rel, sink, *, scale, left_padding=None, ends=None
):
    """``long_decode_attention`` over a rotated affine8 cache, read in place.

    q: [B, Hq, L, D] float32, rotated like the keys; ``keys`` / ``values``:
    states with ``indices`` [B, Hkv, S, D / 4] uint32 and ``norms`` [B, Hkv, S]
    float32 (the per-row scale). ``left_padding``: [B] array or None;
    ``ends``: each row's end column (rows trimmed by different counts end
    before S), None when every row ends at S. Query t of row b sits at key
    ends[b] - L + t. Returns the rotated output [B, Hq, L, D] float32; rotate
    it back with the value codec.
    """
    b, hq, length, d = q.shape
    hkv, s = keys.indices.shape[1], keys.indices.shape[2]
    ends = [s] * b if ends is None else [int(e) for e in ends]
    lp = (
        left_padding.astype(mx.int32)
        if left_padding is not None
        else mx.zeros((b,), dtype=mx.int32)
    )
    step = _rows_per_pass(hq // hkv)
    outs = []
    for t0 in range(0, length, step):
        t1 = min(length, t0 + step)
        # The keys a block of rows sees end where its last row sits.
        block_ends = [e - length + t1 for e in ends]
        outs.append(
            _packed_block(
                q[:, :, t0:t1],
                keys,
                values,
                rel[:, t0:t1],
                sink[:, t0:t1],
                scale,
                lp,
                block_ends,
            )
        )
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


def _packed_block(q, keys, values, rel, sink, scale, lp, ends):
    b, hq, length, d = q.shape
    hkv = keys.indices.shape[1]
    r = rel.shape[-1]
    nsplit = -(-max(ends) // KEYS_PER_SPLIT)
    halves = 1 if length <= _ROWS else 2
    rows = mx.stack([lp, mx.array(ends, dtype=mx.int32)], axis=1).reshape(-1)
    dims = mx.concatenate([mx.array([nsplit], dtype=mx.int32), rows])
    (part,) = _kernel(
        "long_attention_affine8",
        _packed_source(_ATTN_SOURCE),
        ["q", "k", "v", "ks", "vs", "rel", "dims", "scale"],
        ["part"],
    )(
        inputs=[
            q,
            keys.indices,
            values.indices,
            keys.norms,
            values.norms,
            mx.contiguous(rel),
            dims,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("QT", q.dtype),
            ("D", d),
            ("GROUP", hq // hkv),
            ("R", r),
            ("NSG", _NSG),
            ("SPLIT", KEYS_PER_SPLIT),
            ("L", length),
            ("HALVES", halves),
            ("HQ", hq),
            ("HKV", hkv),
        ],
        grid=(32 * _NSG, -(-nsplit // (_NSG // halves)), b * hkv),
        threadgroup=(32 * _NSG, 1, 1),
        output_shapes=[(b, hq, length, nsplit, d + 2)],
        output_dtypes=[mx.float32],
    )
    (out,) = _kernel(
        "long_attention_affine8_merge",
        _packed_merge_source(_MERGE_SOURCE),
        ["part", "sink"],
        ["out"],
    )(
        inputs=[part, sink],
        template=[("T", q.dtype), ("D", d), ("NSG", _MERGE_NSG), ("HQ", hq)],
        grid=(32 * _MERGE_NSG * b * hq * length, 1, 1),
        threadgroup=(32 * _MERGE_NSG, 1, 1),
        output_shapes=[(b, hq, length, d)],
        output_dtypes=[q.dtype],
    )
    return out


def long_decode_attention(q, k, v, rel, sink, *, scale, left_padding=None):
    """``kernels.banded_sink_attention`` for full-attention layers (no window).

    q: [1, Hq, L, D]; k, v: [1, Hkv, S, D] whose last dimension is contiguous
    (cache views); rel: [1, L, Hq, R]; sink: [1, L, Hq]; ``left_padding``: [1]
    array or None. Query t sits at key S - L + t. Returns [1, Hq, L, D].
    """
    return _blocks(q, k, v, rel, sink, scale, left_padding)


def _blocks(q, k, v, rel, sink, scale, left_padding):
    length, s = q.shape[2], k.shape[2]
    step = _rows_per_pass(q.shape[1] // k.shape[1])
    outs = []
    for t0 in range(0, length, step):
        t1 = min(length, t0 + step)
        end = s - length + t1
        outs.append(
            _attention_block(
                q[:, :, t0:t1],
                k[:, :, :end],
                v[:, :, :end],
                rel[:, t0:t1],
                sink[:, t0:t1],
                scale,
                left_padding,
            )
        )
    return mx.concatenate(outs, axis=2)


def _attention_block(q, k, v, rel, sink, scale, left_padding):
    _, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    r = rel.shape[-1]
    nsplit = -(-s // KEYS_PER_SPLIT)
    halves = 1 if length <= _ROWS else 2
    lp = (
        left_padding.astype(mx.int32)
        if left_padding is not None
        else mx.zeros((1,), dtype=mx.int32)
    )
    dims = mx.concatenate([mx.array([nsplit], dtype=mx.int32), lp])
    scale_arr = mx.array([scale], dtype=mx.float32)
    kernel = _kernel(
        "long_attention",
        _ATTN_SOURCE,
        ["q", "k", "v", "rel", "dims", "scale"],
        ["part"],
    )
    part = kernel(
        inputs=[q, k, v, mx.contiguous(rel), dims, scale_arr],
        template=[
            ("T", q.dtype),
            ("D", d),
            ("GROUP", hq // hkv),
            ("R", r),
            ("NSG", _NSG),
            ("SPLIT", KEYS_PER_SPLIT),
            ("L", length),
            ("HALVES", halves),
            ("HQ", hq),
        ],
        grid=(32 * _NSG, -(-nsplit // (_NSG // halves)), hkv),
        threadgroup=(32 * _NSG, 1, 1),
        output_shapes=[(1, hq, length, nsplit, d + 2)],
        output_dtypes=[mx.float32],
    )[0]
    return _kernel("long_attention_merge", _MERGE_SOURCE, ["part", "sink"], ["out"])(
        inputs=[part, sink],
        template=[("T", q.dtype), ("D", d), ("NSG", _MERGE_NSG)],
        grid=(32 * _MERGE_NSG * hq * length, 1, 1),
        threadgroup=(32 * _MERGE_NSG, 1, 1),
        output_shapes=[(1, hq, length, d)],
        output_dtypes=[q.dtype],
    )[0]


# Decode and verify over affine8 on the tensor units (NAX GPUs). A KV head's
# GROUP query heads x L rows form the matmul's M rows (16 per simdgroup, NF
# simdgroups), each threadgroup reads one SPLIT of keys, and the partials go
# through the same merge as the SIMD kernel (which adds the sink). Q @ K.T is
# int8 x int8 into int32 (queries quantized per row), so a row's scores are
# exact wherever it sits in the tile; P @ V is BF16 P x int8 codes. Splits are
# absolute key ranges and every per-row step is order-fixed, so a row has the
# same bits in any block, as MTP verify needs.
NAX_SPLIT = 512

_VERIFY_NAX_SOURCE = """
    using namespace omlx_nax;
    constexpr int kU = 16;
    constexpr int BK = 32;
    constexpr int TK = BK / kU;
    constexpr int TD = D / kU;
    constexpr int M = GROUP * L;
    constexpr float LOG2E = 1.4426950408889634f;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int split = int(threadgroup_position_in_grid.y);
    const int bz = int(threadgroup_position_in_grid.z);
    const int b = bz / HKV;
    const int hk = bz % HKV;
    const int nsplit = dims[0];
    const int lp = dims[1 + 2 * b];
    const int S = dims[2 + 2 * b];
    const int s0 = split * SPLIT;
    const int s1 = min(S, s0 + SPLIT);
    const float qk_scale = scale[0] * LOG2E;
    threadgroup int8_t KVs[2 * BK * 144];

    const short2 sc = BaseNAXFrag::get_coord();
    const short sn = sc.x;
    const short sm = sc.y;
    const int r0 = int(sg) * kU;
    bool rok[2];
    int tq[2];
    int hq[2];
    float qrow[2];
    OMLX_NAX_UNROLL
    for (short ii = 0; ii < 2; ii++) {
      const int r = r0 + sm + ii * 8;
      rok[ii] = r < M;
      const int g = rok[ii] ? r / L : 0;
      tq[ii] = rok[ii] ? r % L : 0;
      hq[ii] = hk * GROUP + g;
      qrow[ii] = rok[ii] ? qs[(b * HQ + hq[ii]) * L + tq[ii]] : 0.0f;
    }

    // This simdgroup's 16 query rows, all head dims, as int8 fragments.
    NAXTile<int8_t, 1, TD> Qreg;
    const device int8_t* qb = q + (int64_t)(b * HQ + hk * GROUP) * L * D;
    OMLX_NAX_UNROLL
    for (short id = 0; id < TD; id++) {
      thread auto& f = Qreg.frag_at(0, id);
      OMLX_NAX_UNROLL
      for (short i = 0; i < 2; i++) {
        const int r = r0 + sm + i * 8;
        char4 w = char4(0);
        if (r < M) {
          w = char4(*(const device packed_char4*)(qb + r * D + id * kU + sn));
        }
        f[i * 4 + 0] = w.x;
        f[i * 4 + 1] = w.y;
        f[i * 4 + 2] = w.z;
        f[i * 4 + 3] = w.w;
      }
    }

    const device int8_t* K8 = (const device int8_t*)(k + b * k_strides[0] + hk * k_strides[1]);
    const device int8_t* V8 = (const device int8_t*)(v + b * v_strides[0] + hk * v_strides[1]);
    const int64_t k_row = 4 * k_strides[2];
    const int64_t v_row = 4 * v_strides[2];
    const device float* KSb = ks + b * ks_strides[0] + hk * ks_strides[1];
    const device float* VSb = vs + b * vs_strides[0] + hk * vs_strides[1];

    NAXTile<float, 1, TD> Otile;
    Otile.clear();
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.0f, 0.0f};

    for (int kb0 = s0; kb0 < s1; kb0 += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int c = int(sg) * 32 + int(lane); c < BK * 8; c += NF * 32) {
        const int row = c >> 3;
        const int part = (c & 7) * 16;
        const int key = kb0 + row;
        uint4 kw = uint4(0), vw = uint4(0);
        if (key < s1) {
          kw = *(const device uint4*)(K8 + key * k_row + part);
          vw = *(const device uint4*)(V8 + key * v_row + part);
        }
        *(threadgroup uint4*)(KVs + row * 144 + part) = kw;
        *(threadgroup uint4*)(KVs + (BK + row) * 144 + part) = vw;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      NAXTile<int32_t, 1, TK> Sint;
      Sint.clear();
      OMLX_NAX_UNROLL
      for (short id = 0; id < TD; id++) {
        NAXTile<int8_t, 1, 1> Qt;
        Qt.frag_at(0, 0) = Qreg.frag_at(0, id);
        NAXTile<int8_t, 2, 1> Kt;
        load_codes_tg(Kt, KVs + id * kU, 144);
        BaseNAXFrag::mma(
            Sint.frag_at(0, 0), Sint.frag_at(0, 1), Qt.frag_at(0, 0),
            metal::false_type{}, Kt.frag_at(0, 0), Kt.frag_at(1, 0),
            metal::true_type{});
      }

      float sv[2][TK * 4];
      OMLX_NAX_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < 4; jj++) {
          const int j = kb0 + ik * kU + sn + jj;
          const float kscale = j < s1 ? KSb[j * ks_strides[2]] : 0.0f;
          OMLX_NAX_UNROLL
          for (short ii = 0; ii < 2; ii++) {
            const int d = S - L + tq[ii] - j;
            const bool vis = rok[ii] && j < s1 && j >= lp && d >= 0;
            float x = float(Sint.frag_at(0, ik)[ii * 4 + jj]) * qrow[ii] * kscale * qk_scale;
            if (vis && d < R) {
              x += float(rel[((b * L + tq[ii]) * HQ + hq[ii]) * R + d]) * LOG2E;
            }
            sv[ii][ik * 4 + jj] = vis ? x : -INFINITY;
          }
        }
      }

      NAXTile<bfloat, 1, TK> Pt;
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < 2; ii++) {
        float mb = -INFINITY;
        OMLX_NAX_UNROLL
        for (short e = 0; e < TK * 4; e++) mb = max(mb, sv[ii][e]);
        mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
        mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
        const float mn = max(mrow[ii], mb);
        const float factor = mn == -INFINITY ? 1.0f : fast::exp2(mrow[ii] - mn);
        float rs = 0.0f;
        OMLX_NAX_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < 4; jj++) {
            const float x = sv[ii][ik * 4 + jj];
            const float p = x == -INFINITY ? 0.0f : fast::exp2(x - mn);
            rs += p;
            const int j = kb0 + ik * kU + sn + jj;
            const float vscale = j < s1 ? VSb[j * vs_strides[2]] : 0.0f;
            Pt.frag_at(0, ik)[ii * 4 + jj] = bfloat(p * vscale);
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        lrow[ii] = lrow[ii] * factor + rs;
        mrow[ii] = mn;
        OMLX_NAX_UNROLL
        for (short id = 0; id < TD; id++) {
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < 4; jj++) Otile.frag_at(0, id)[ii * 4 + jj] *= factor;
        }
      }

      OMLX_NAX_UNROLL
      for (short id = 0; id < TD; id += 2) {
        OMLX_NAX_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<int8_t, 1, 2> Vt;
          load_codes_tg(Vt, KVs + (BK + ik * kU) * 144 + id * kU, 144);
          BaseNAXFrag::mma(
              Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Pt.frag_at(0, ik),
              metal::false_type{}, Vt.frag_at(0, 0), Vt.frag_at(0, 1),
              metal::false_type{});
        }
      }
    }

    OMLX_NAX_UNROLL
    for (short ii = 0; ii < 2; ii++) {
      if (!rok[ii]) continue;
      device float* pp = part
          + ((((size_t)(b * HQ + hq[ii]) * L + tq[ii]) * nsplit + split) * (D + 2));
      OMLX_NAX_UNROLL
      for (short id = 0; id < TD; id++) {
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < 4; jj++) pp[id * kU + sn + jj] = Otile.frag_at(0, id)[ii * 4 + jj];
      }
      if (sn == 0) {
        pp[D] = mrow[ii];
        pp[D + 1] = lrow[ii];
      }
    }
"""

_VERIFY_NAX_HELPERS = """
namespace omlx_nax {
template <short TR, short TC>
METAL_FUNC void load_codes_tg(
    thread NAXTile<int8_t, TR, TC>& tile,
    const threadgroup int8_t* src,
    const int ld) {
  const short2 sc = BaseNAXFrag::get_coord();
  OMLX_NAX_UNROLL
  for (short fr = 0; fr < TR; fr++) {
    OMLX_NAX_UNROLL
    for (short fc = 0; fc < TC; fc++) {
      thread auto& f = tile.frag_at(fr, fc);
      OMLX_NAX_UNROLL
      for (short i = 0; i < BaseNAXFrag::kElemRows; i++) {
        const char4 w = *(const threadgroup char4*)(
            src + (fr * 16 + sc.y + i * BaseNAXFrag::kElemRowsJump) * ld
            + fc * 16 + sc.x);
        f[i * 4 + 0] = w.x;
        f[i * 4 + 1] = w.y;
        f[i * 4 + 2] = w.z;
        f[i * 4 + 3] = w.w;
      }
    }
  }
}
}  // namespace omlx_nax
"""


def _nax_verify_kernel():
    kern = _kernels.get("verify_affine8_nax")
    if kern is None:
        from ...custom_kernels.nax_tiles import NAX_TILE_HEADER

        kern = _kernels["verify_affine8_nax"] = mx.fast.metal_kernel(
            name="inkling2_verify_affine8_nax",
            input_names=["q", "qs", "k", "v", "ks", "vs", "rel", "dims", "scale"],
            output_names=["part"],
            header=NAX_TILE_HEADER + _VERIFY_NAX_HELPERS,
            source=_VERIFY_NAX_SOURCE,
            ensure_row_contiguous=False,
        )
    return kern


def long_decode_attention_packed_nax(
    q, keys, values, rel, sink, *, scale, left_padding=None, ends=None
):
    """``long_decode_attention_packed`` on the tensor units; same arguments
    and result (rotated float32 output)."""
    b, hq, length, d = q.shape
    hkv, s = keys.indices.shape[1], keys.indices.shape[2]
    ends = [s] * b if ends is None else [int(e) for e in ends]
    lp = (
        left_padding.astype(mx.int32)
        if left_padding is not None
        else mx.zeros((b,), dtype=mx.int32)
    )
    q32 = q.astype(mx.float32)
    qs = mx.maximum(mx.abs(q32).max(axis=-1), 1e-30) / 127.0
    qc = mx.round(q32 / qs[..., None]).astype(mx.int8)
    group = hq // hkv
    nf = -(-group * length // 16)
    nsplit = -(-max(ends) // NAX_SPLIT)
    rows = mx.stack([lp, mx.array(ends, dtype=mx.int32)], axis=1).reshape(-1)
    dims = mx.concatenate([mx.array([nsplit], dtype=mx.int32), rows])
    part = _nax_verify_kernel()(
        inputs=[
            qc,
            mx.contiguous(qs),
            keys.indices,
            values.indices,
            keys.norms,
            values.norms,
            mx.contiguous(rel),
            dims,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("D", d),
            ("L", length),
            ("GROUP", group),
            ("HQ", hq),
            ("HKV", hkv),
            ("R", rel.shape[-1]),
            ("SPLIT", NAX_SPLIT),
            ("NF", nf),
        ],
        grid=(32 * nf, nsplit, b * hkv),
        threadgroup=(32 * nf, 1, 1),
        output_shapes=[(b, hq, length, nsplit, d + 2)],
        output_dtypes=[mx.float32],
    )[0]
    (out,) = _kernel(
        "long_attention_affine8_merge",
        _packed_merge_source(_MERGE_SOURCE),
        ["part", "sink"],
        ["out"],
    )(
        inputs=[part, sink],
        template=[("T", mx.float32), ("D", d), ("NSG", _MERGE_NSG), ("HQ", hq)],
        grid=(32 * _MERGE_NSG * b * hq * length, 1, 1),
        threadgroup=(32 * _MERGE_NSG, 1, 1),
        output_shapes=[(b, hq, length, d)],
        output_dtypes=[mx.float32],
    )
    return out


_nax_verify_ok = None


def nax_verify_check_passed() -> bool:
    """Run the tensor-unit decode kernel once against the SIMD kernel (blocks
    of 1, 4 and 16 rows, two rows with their own padding and ends); any
    failure keeps the SIMD kernel."""
    global _nax_verify_ok
    if _nax_verify_ok is None:
        _nax_verify_ok = _check_nax_verify()
    return _nax_verify_ok


def _check_nax_verify() -> bool:
    import logging

    log = logging.getLogger(__name__)
    try:
        from ...custom_kernels.nax import is_nax_available

        if mx.default_device() != mx.gpu or not is_nax_available():
            return False
        from ...affine4 import Affine8KVCache

        key = mx.random.key(51251)
        kk, kv, kq, kr, ksk = mx.random.split(key, 5)
        cache = Affine8KVCache(bits=8)
        ks, vs = cache.update_and_fetch(
            (2 * mx.random.normal((2, 2, 1100, HEAD_DIM), key=kk)).astype(mx.bfloat16),
            mx.random.normal((2, 2, 1100, HEAD_DIM), key=kv).astype(mx.bfloat16),
        )
        ks, vs = cache._unwrap(ks), cache._unwrap(vs)
        lp, ends = mx.array([0, 37], dtype=mx.int32), [1091, 1100]
        err = 0.0
        for length in (1, 4, 16):
            q = cache.key_codec.prepare_queries(
                mx.random.normal((2, 6, length, HEAD_DIM), key=kq)
            )
            rel = mx.random.normal((2, length, 6, 64), key=kr).astype(mx.bfloat16)
            sink = mx.random.normal((2, length, 6), key=ksk).astype(mx.bfloat16)
            args = dict(scale=HEAD_DIM**-0.5, left_padding=lp, ends=ends)
            got = long_decode_attention_packed_nax(q, ks, vs, rel, sink, **args)
            # The reference takes the queries as the kernel rounds them.
            qs = mx.maximum(mx.abs(q).max(axis=-1, keepdims=True), 1e-30) / 127.0
            q8 = mx.round(q / qs) * qs
            want = long_decode_attention_packed_simd(q8, ks, vs, rel, sink, **args)
            err = max(err, mx.abs(got - want).max().item())
        ok = err < 1e-2
    except Exception as exc:  # noqa: BLE001 - any failure keeps the SIMD kernel
        log.warning(
            "Inkling 2 NAX affine8 decode disabled: self-check failed (%s)", exc
        )
        return False
    if not ok:
        log.warning("Inkling 2 NAX affine8 decode disabled: self-check error %.3g", err)
    return ok
