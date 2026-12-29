"""Fused Triton kernels of the published cross-loop attention rules, for timing them in the same engine as ROLM.

They read the paged cache of vLLM directly, run one program per (request, head) in the sparse loops, and use an online
softmax and fixed shapes, so they run inside CUDA graphs. They serve models with one query head per key-value head and
contexts up to `CONTEXT` tokens.

WISE: the source loop makes one pass over the cache. It gives the exact output and the mass of every 32-token chunk, so
the selection needs no second pass. The smallest set of chunks that holds `mass` of the total is found by ranks, without
sorting. Later loops read these chunks and nothing else.

FlashLoop: the source loop makes one pass that gives the exact output and all logits. A later loop picks the top keys of
the previous set by a bisection of the stored logits. The count is exact, and keys whose logits lie within 0.003 of the
threshold may swap. One pass over the picked keys computes the new softmax and removes the old contribution. A constant
budget selects once.

StreamingLLM: the first `sinks` tokens, the last `window` tokens and the token itself, read at every loop after the full
loops.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from rolm.types import PagedCache

CHUNK = 32  # tokens per WISE chunk (a "block" in the paper), also the unit of the source pass
CHUNKS = 128  # chunks per head
CONTEXT = CHUNK * CHUNKS  # longest context
_ROWS = 16  # neighbouring chunks that one program of the source pass reads
_PROGRAMS = CHUNKS // _ROWS


@triton.jit
def _read_kernel(Q, KC, VC, BT, SL, OC, LM, S, sq_t, sq_h, s_kb, s_ko, s_kh, s_vb, s_vo, s_vh, s_bt, H, scale,
                 BS: tl.constexpr, CP: tl.constexpr, PB: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, BLK: tl.constexpr,
                 CH: tl.constexpr, L: tl.constexpr, KEEP: tl.constexpr):
    """Full read. The CP rows of the matrix products are neighbouring chunks of one head: a key enters the row of its
    own chunk."""
    pid = tl.program_id(0)
    bk = pid // PB
    part = pid % PB
    b = bk // H
    h = bk % H
    r = tl.arange(0, CP)
    d = tl.arange(0, DP)
    dm = d < D
    q = tl.load(Q + b * sq_t + h * sq_h + r[:, None] * 0 + d[None, :], mask=dm[None, :], other=0.0)
    c0 = part * CP * CH
    c1 = tl.minimum(c0 + CP * CH, tl.load(SL + b))
    m_i = tl.full([CP], -float("inf"), tl.float32)
    l_i = tl.zeros([CP], dtype=tl.float32)
    acc = tl.zeros([CP, DP], dtype=tl.float32)
    for start in range(c0, c1, BLK):
        n = start + tl.arange(0, BLK)
        nm = n < c1
        blk = tl.load(BT + b * s_bt + n // BS, mask=nm, other=0).to(tl.int64)
        off = (n % BS).to(tl.int64)
        k = tl.load(KC + blk[:, None] * s_kb + off[:, None] * s_ko + h * s_kh + d[None, :], mask=nm[:, None] & dm[None, :], other=0.0)
        v = tl.load(VC + blk[:, None] * s_vb + off[:, None] * s_vo + h * s_vh + d[None, :], mask=nm[:, None] & dm[None, :], other=0.0)
        own = nm[None, :] & (((n - c0) // CH)[None, :] == r[:, None])
        s = tl.where(own, tl.dot(q, tl.trans(k)) * scale, -float("inf"))
        if KEEP:
            tl.store(S + bk.to(tl.int64) * L + n, tl.max(s, 0), mask=nm)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_ref = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_ref))
        p = tl.exp(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    ok = l_i > 0
    inv = tl.where(ok, 1.0 / tl.where(ok, l_i, 1.0), 0.0)
    row = bk * (CP * PB) + part * CP + r
    tl.store(OC + row[:, None] * D + d[None, :], (acc * inv[:, None]).to(OC.dtype.element_ty), mask=dm[None, :])
    tl.store(LM + row, tl.where(ok, m_i + tl.log(tl.where(ok, l_i, 1.0)), -1e30))


@triton.jit
def _mix_kernel(OC, LM, SL, OUT, LOGMASS, OP, IDX, CNT, so_t, so_h, H, eta,
                CH: tl.constexpr, NC: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, WISE: tl.constexpr):
    """Exact output from the chunk outputs. WISE: also the smallest set of highest-mass chunks whose mass reaches eta
    (ties by index): a chunk is in the set if the chunks ranked before it hold less than eta."""
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    c = tl.arange(0, NC)
    d = tl.arange(0, DP)
    dm = d < D
    lm = tl.load(LM + pid * NC + c)
    top = tl.max(lm, 0)
    w = tl.where(lm > -1e29, tl.exp(lm - top), 0.0)
    tot = tl.maximum(tl.sum(w, 0), 1e-30)
    oc = tl.load(OC + (pid * NC + c)[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
    o = tl.sum(oc * w[:, None], 0) / tot
    tl.store(OUT + b * so_t + h * so_h + d, o.to(OUT.dtype.element_ty), mask=dm)
    if WISE:
        first = (w[None, :] > w[:, None]) | ((w[None, :] == w[:, None]) & (c[None, :] < c[:, None]))
        before = tl.sum(tl.where(first, w[None, :], 0.0), 1)
        sel = (c * CH < tl.load(SL + b)) & (before < eta * tot)
        rank = tl.cumsum(sel.to(tl.int32), 0)
        tl.store(IDX + pid * NC + rank - 1, c, mask=sel)
        tl.store(CNT + pid, tl.sum(sel.to(tl.int32), 0))
    else:
        tl.store(OP + pid * D + d, o, mask=dm)
        tl.store(LOGMASS + pid, top + tl.log(tot))


@triton.jit
def _wise_kernel(Q, KC, VC, BT, SL, IDX, CNT, OUT, sq_t, sq_h, s_kb, s_ko, s_kh, s_vb, s_vo, s_vh, s_bt, so_t, so_h, H, scale,
                 BS: tl.constexpr, CH: tl.constexpr, NC: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, GP: tl.constexpr,
                 TWO: tl.constexpr):
    """Fresh softmax over the selected chunks, two chunks (64 keys) per step. Row 0 of the matrix products is the query,
    the others are padding."""
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    g = tl.arange(0, GP)
    d = tl.arange(0, DP)
    dm = d < D
    q = tl.load(Q + b * sq_t + h * sq_h + g[:, None] * 0 + d[None, :], mask=(g[:, None] == 0) & dm[None, :], other=0.0)
    cnt = tl.load(CNT + pid)
    seq = tl.load(SL + b)
    t = tl.arange(0, TWO)
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([GP, DP], dtype=tl.float32)
    for i in range(0, cnt, TWO // CH):
        j = i + t // CH
        c = tl.load(IDX + pid * NC + j, mask=j < cnt, other=0)
        n = c * CH + t % CH
        nm = (j < cnt) & (n < seq)
        blk = tl.load(BT + b * s_bt + n // BS, mask=nm, other=0).to(tl.int64)
        off = (n % BS).to(tl.int64)
        k = tl.load(KC + blk[:, None] * s_kb + off[:, None] * s_ko + h * s_kh + d[None, :], mask=nm[:, None] & dm[None, :], other=0.0)
        v = tl.load(VC + blk[:, None] * s_vb + off[:, None] * s_vo + h * s_vh + d[None, :], mask=nm[:, None] & dm[None, :], other=0.0)
        s = tl.sum(tl.where(g[:, None] == 0, tl.dot(q, tl.trans(k)), 0.0), 0) * scale
        s = tl.where(nm, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.dot(tl.where(g[:, None] == 0, p[None, :], 0.0).to(v.dtype), v)
        m_i = m_new
    o = tl.sum(tl.where(g[:, None] == 0, acc, 0.0), 0) / tl.maximum(l_i, 1e-30)
    tl.store(OUT + b * so_t + h * so_h + d, o.to(OUT.dtype.element_ty), mask=dm)


@triton.jit
def _window_kernel(Q, KC, VC, BT, SL, OUT, sq_t, sq_h, s_kb, s_ko, s_kh, s_vb, s_vo, s_vh, s_bt, so_t, so_h, H, scale, WINDOW,
                   BS: tl.constexpr, SINK: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, GP: tl.constexpr, BLK: tl.constexpr):
    """Softmax over the first SINK tokens and the last WINDOW tokens before the current one and the current one: one
    list of positions."""
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    g = tl.arange(0, GP)
    d = tl.arange(0, DP)
    dm = d < D
    q = tl.load(Q + b * sq_t + h * sq_h + g[:, None] * 0 + d[None, :], mask=(g[:, None] == 0) & dm[None, :], other=0.0)
    cur = tl.load(SL + b) - 1
    wlo = tl.maximum(cur - WINDOW, 0)
    ns = tl.minimum(SINK, wlo)
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([GP, DP], dtype=tl.float32)
    for i in range(0, ns + cur + 1 - wlo, BLK):
        j = i + tl.arange(0, BLK)
        n = tl.where(j < ns, j, wlo + j - ns)
        nm = n <= cur
        blk = tl.load(BT + b * s_bt + n // BS, mask=nm, other=0).to(tl.int64)
        off = (n % BS).to(tl.int64)
        k = tl.load(KC + blk[:, None] * s_kb + off[:, None] * s_ko + h * s_kh + d[None, :], mask=nm[:, None] & dm[None, :], other=0.0)
        v = tl.load(VC + blk[:, None] * s_vb + off[:, None] * s_vo + h * s_vh + d[None, :], mask=nm[:, None] & dm[None, :], other=0.0)
        s = tl.sum(tl.where(g[:, None] == 0, tl.dot(q, tl.trans(k)), 0.0), 0) * scale
        s = tl.where(nm, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.dot(tl.where(g[:, None] == 0, p[None, :], 0.0).to(v.dtype), v)
        m_i = m_new
    o = tl.sum(tl.where(g[:, None] == 0, acc, 0.0), 0) / tl.maximum(l_i, 1e-30)
    tl.store(OUT + b * so_t + h * so_h + d, o.to(OUT.dtype.element_ty), mask=dm)


@triton.jit
def _select_kernel(S, IDX, CNT, LOGMASS, MASS, SL, BUD, H, L: tl.constexpr, M: tl.constexpr, FIRST: tl.constexpr, STEPS: tl.constexpr):
    """Top-c of the previous set by its logits, in place: IDX and S keep the picked keys in the order of their
    positions. All logits of the head sit in registers (at most M keys); the threshold is found by bisection. MASS
    becomes the old weight of the picked keys (the frozen mass). FIRST: the set is all keys."""
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * L
    c = tl.load(BUD + pid // H)
    if FIRST:
        n0 = tl.load(SL + pid // H)
    else:
        n0 = tl.load(CNT + pid)
    j = tl.arange(0, M)
    jm = j < n0
    s = tl.load(S + base + j, mask=jm, other=-float("inf"))
    top = tl.load(LOGMASS + pid)  # upper bound of the logits; keys 40 below it weigh less than 1e-17
    lo = top - 40.0
    hi = top + 1e-3
    bot = -float("inf")  # at least c keys lie at or above bot, fewer than c at or above hi
    up = 0
    for it in tl.static_range(STEPS):
        mid = 0.5 * (lo + hi)
        cn = tl.sum((jm & (s >= mid)).to(tl.int32), 0)  # jm: a padded request has no keys, and its log-mass is minus infinity
        ok = cn >= c
        lo = tl.where(ok, mid, lo)
        bot = tl.where(ok, mid, bot)
        hi = tl.where(ok, hi, mid)
        up = tl.where(ok, up, cn)
    inb = jm & (s >= bot) & (s < hi)  # the last bin: its first keys fill the places that are left
    sel = jm & ((s >= hi) | (inb & (tl.cumsum(inb.to(tl.int32), 0) <= c - up)))
    at = tl.cumsum(sel.to(tl.int32), 0) - 1
    if FIRST:
        x = j
    else:
        x = tl.load(IDX + base + j, mask=jm, other=0)
    tl.store(IDX + base + at, x, mask=sel)
    tl.store(S + base + at, s, mask=sel)
    tl.store(CNT + pid, tl.sum(sel.to(tl.int32), 0))
    tl.store(MASS + pid, tl.load(MASS + pid) * tl.sum(tl.where(sel, tl.exp(s - top), 0.0), 0))


@triton.jit
def _flashloop_kernel(Q, KC, VC, BT, SL, S, IDX, CNT, LOGMASS, FAC, MASS, OP, VO, OUT,
                      sq_t, sq_h, s_kb, s_ko, s_kh, s_vb, s_vo, s_vh, s_bt, so_t, so_h, H, scale,
                      BS: tl.constexpr, L: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, GP: tl.constexpr, BLK: tl.constexpr):
    """o <- o - sum_S p V + m softmax_S(q K) V with m = sum_S p. Row 0 of the products: the new softmax, row 1: the old
    weights p. The token's own value changes from loop to loop, so its old contribution is removed with its old value
    (VO)."""
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    base = pid.to(tl.int64) * L
    g = tl.arange(0, GP)
    d = tl.arange(0, DP)
    dm = d < D
    q = tl.load(Q + b * sq_t + h * sq_h + g[:, None] * 0 + d[None, :], mask=(g[:, None] == 0) & dm[None, :], other=0.0)
    cnt = tl.load(CNT + pid)
    cur = tl.load(SL + b) - 1
    top = tl.load(LOGMASS + pid)
    m0 = tl.load(FAC + pid)  # weight of the previous set: p = m0 exp(s - top)
    mass = tl.load(MASS + pid)  # its part on the current set
    m_i = -float("inf")
    l_i = 0.0
    end = tl.maximum(cnt - 1, 0)  # the token itself can only be the last picked key
    own = tl.where((cnt > 0) & (tl.load(IDX + base + end) == cur), m0 * tl.exp(tl.load(S + base + end) - top), 0.0)
    acc = tl.zeros([GP, DP], dtype=tl.float32)
    for i in range(0, cnt, BLK):
        j = i + tl.arange(0, BLK)
        jm = j < cnt
        n = tl.load(IDX + base + j, mask=jm, other=0)
        p0 = tl.where(jm, m0 * tl.exp(tl.load(S + base + j, mask=jm, other=0.0) - top), 0.0)
        blk = tl.load(BT + b * s_bt + n // BS, mask=jm, other=0).to(tl.int64)
        off = (n % BS).to(tl.int64)
        k = tl.load(KC + blk[:, None] * s_kb + off[:, None] * s_ko + h * s_kh + d[None, :], mask=jm[:, None] & dm[None, :], other=0.0)
        v = tl.load(VC + blk[:, None] * s_vb + off[:, None] * s_vo + h * s_vh + d[None, :], mask=jm[:, None] & dm[None, :], other=0.0)
        s = tl.sum(tl.where(g[:, None] == 0, tl.dot(q, tl.trans(k)), 0.0), 0) * scale
        tl.store(S + base + j, s, mask=jm)
        s = tl.where(jm, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        w = tl.where(g[:, None] == 0, p[None, :], tl.where(g[:, None] == 1, p0[None, :], 0.0))
        acc = acc * tl.where(g == 0, alpha, 1.0)[:, None] + tl.dot(w.to(tl.float16), v.to(tl.float16))  # fp16: the old part must cancel
        m_i = m_new
    l_i = tl.maximum(l_i, 1e-30)
    new = tl.sum(tl.where(g[:, None] == 0, acc, 0.0), 0) / l_i
    old = tl.sum(tl.where(g[:, None] == 1, acc, 0.0), 0)
    bc = tl.load(BT + b * s_bt + tl.maximum(cur, 0) // BS).to(tl.int64)
    own_offset = (tl.maximum(cur, 0) % BS).to(tl.int64)
    vn = tl.load(VC + bc * s_vb + own_offset * s_vo + h * s_vh + d, mask=dm & (cur >= 0), other=0.0).to(tl.float32)
    vp = tl.load(VO + pid * D + d, mask=dm, other=0.0).to(tl.float32)
    o = tl.load(OP + pid * D + d, mask=dm, other=0.0) - old + mass * new + own * (vn - vp)
    tl.store(OP + pid * D + d, o, mask=dm)
    tl.store(VO + pid * D + d, vn.to(VO.dtype.element_ty), mask=dm)
    tl.store(OUT + b * so_t + h * so_h + d, o.to(OUT.dtype.element_ty), mask=dm)
    tl.store(LOGMASS + pid, m_i + tl.log(l_i))
    tl.store(FAC + pid, mass)


@dataclass
class WiseSelection:
    """The chunks that WISE keeps for every head."""

    chunks: torch.Tensor  # [requests, heads, CHUNKS] int32: the first `count` entries are the chunk numbers
    count: torch.Tensor  # [requests, heads] int32


@dataclass
class FlashLoopState:
    """What FlashLoop carries from loop to loop for every head."""

    logits: torch.Tensor  # [requests, heads, CONTEXT] fp32: logits of the keys in the set, in the order of `keys`
    keys: torch.Tensor  # [requests, heads, CONTEXT] int32: positions of the keys in the set
    count: torch.Tensor  # [requests, heads] int32
    logmass: torch.Tensor  # [requests, heads] fp32: log of the summed exponential logits of the set
    weight: torch.Tensor  # [requests, heads] fp32: mass of the set in the true softmax
    kept: torch.Tensor  # [requests, heads] fp32: the part of that mass that the next set keeps
    output: torch.Tensor  # [requests, heads, dim] fp32: the output of the last loop
    own_value: torch.Tensor  # [requests, heads, dim]: value of the token itself at the last loop
    first: bool = True  # the set is still all keys
    fraction: float | None = None  # share of the keys that the set holds


def own_value(cache: PagedCache, requests: int) -> torch.Tensor:
    """The value of the token that is being generated, read from the cache with fixed shapes. [requests, kv_heads, dim]"""
    last = (cache.lengths[:requests] - 1).clamp_min(0).long()
    rows = torch.arange(requests, device=last.device)
    return cache.values[cache.table[rows, last // cache.values.shape[1]].long(), last % cache.values.shape[1]]


def _strides(query: torch.Tensor, cache: PagedCache) -> tuple[int, ...]:
    keys, values = cache.keys, cache.values
    return (query.stride(0), query.stride(1), keys.stride(0), keys.stride(1), keys.stride(2),
            values.stride(0), values.stride(1), values.stride(2), cache.table.stride(0))


def _read_chunks(query: torch.Tensor, cache: PagedCache, keep_logits: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    requests, heads, dim = query.shape
    outputs = torch.empty(requests, heads, CHUNKS, dim, device=query.device, dtype=torch.float16)
    logmasses = torch.empty(requests, heads, CHUNKS, device=query.device, dtype=torch.float32)
    logits = torch.empty(requests, heads, CONTEXT, device=query.device, dtype=torch.float32) if keep_logits else logmasses
    _read_kernel[(requests * heads * _PROGRAMS,)](
        query, cache.keys, cache.values, cache.table, cache.lengths, outputs, logmasses, logits, *_strides(query, cache), heads,
        cache.scale, BS=cache.keys.shape[1], CP=_ROWS, PB=_PROGRAMS, D=dim, DP=triton.next_power_of_2(dim), BLK=64, CH=CHUNK, L=CONTEXT,
        KEEP=keep_logits,
        num_warps=4)
    return outputs, logmasses, logits


def _mix(query, cache, outputs, logmasses, out, mass, wise):
    requests, heads, dim = query.shape
    kwargs = dict(device=query.device)
    count = torch.empty(requests, heads, dtype=torch.int32, **kwargs)
    logmass = torch.empty(requests, heads, dtype=torch.float32, **kwargs)
    partial = torch.empty(requests, heads, dim, dtype=torch.float32, **kwargs)
    chunks = torch.empty(requests, heads, CONTEXT if not wise else CHUNKS, dtype=torch.int32, **kwargs)
    _mix_kernel[(requests * heads,)](
        outputs, logmasses, cache.lengths, out, logmass, partial, chunks, count, out.stride(0), out.stride(1), heads, mass,
        CH=CHUNK, NC=CHUNKS, D=dim, DP=triton.next_power_of_2(dim), WISE=wise, num_warps=4)
    return chunks, count, logmass, partial


def read_wise(query: torch.Tensor, cache: PagedCache, out: torch.Tensor, mass: float) -> WiseSelection:
    """The source loop of WISE: writes the exact output and returns the chunks that hold `mass` of the attention mass."""
    outputs, logmasses, _ = _read_chunks(query, cache, keep_logits=False)
    chunks, count, _, _ = _mix(query, cache, outputs, logmasses, out, mass, wise=True)
    return WiseSelection(chunks, count)


def route_wise(query: torch.Tensor, cache: PagedCache, selection: WiseSelection, out: torch.Tensor) -> None:
    """A later loop of WISE: a fresh softmax over the selected chunks."""
    requests, heads, dim = query.shape
    _wise_kernel[(requests * heads,)](
        query, cache.keys, cache.values, cache.table, cache.lengths, selection.chunks, selection.count, out, *_strides(query, cache),
        out.stride(0), out.stride(1), heads, cache.scale,
        BS=cache.keys.shape[1], CH=CHUNK, NC=CHUNKS, D=dim, DP=triton.next_power_of_2(dim), GP=16, TWO=64, num_warps=4)


def read_flashloop(query: torch.Tensor, cache: PagedCache, out: torch.Tensor, value: torch.Tensor) -> FlashLoopState:
    """The source loop of FlashLoop: writes the exact output and keeps what the sparse loops need. `value`: the value of
    the token itself now."""
    requests, heads, _ = query.shape
    outputs, logmasses, logits = _read_chunks(query, cache, keep_logits=True)
    keys, count, logmass, partial = _mix(query, cache, outputs, logmasses, out, 1.0, wise=False)
    ones = torch.ones(requests, heads, device=query.device)
    return FlashLoopState(logits, keys, count, logmass, ones, ones.clone(), partial, value.clone(memory_format=torch.contiguous_format))


def route_flashloop(query: torch.Tensor, cache: PagedCache, state: FlashLoopState, fraction: float, out: torch.Tensor) -> None:
    """A later loop of FlashLoop that reads `fraction` of all keys. The set changes only if the fraction does."""
    requests, heads, dim = query.shape
    if fraction != state.fraction:
        budget = torch.ceil(cache.lengths[:requests].double() * fraction).to(torch.int32).clamp_min(1)
        width = min(CONTEXT, triton.next_power_of_2(int(CONTEXT * (state.fraction or 1.0)) + 1))
        _select_kernel[(requests * heads,)](
            state.logits, state.keys, state.count, state.logmass, state.kept, cache.lengths, budget, heads,
            L=CONTEXT, M=width, FIRST=state.first, STEPS=14, num_warps=4)
        state.first = False
        state.fraction = fraction
    _flashloop_kernel[(requests * heads,)](
        query, cache.keys, cache.values, cache.table, cache.lengths, state.logits, state.keys, state.count, state.logmass, state.weight,
        state.kept, state.output, state.own_value, out, *_strides(query, cache), out.stride(0), out.stride(1), heads, cache.scale,
        BS=cache.keys.shape[1], L=CONTEXT, D=dim, DP=triton.next_power_of_2(dim), GP=16, BLK=128, num_warps=4)


def route_streaming(query: torch.Tensor, cache: PagedCache, sinks: int, window: int, out: torch.Tensor) -> None:
    """StreamingLLM: softmax over the first `sinks` tokens, the last `window` tokens before the current one, and the
    current one."""
    requests, heads, dim = query.shape
    _window_kernel[(requests * heads,)](
        query, cache.keys, cache.values, cache.table, cache.lengths, out, *_strides(query, cache), out.stride(0), out.stride(1), heads,
        cache.scale, window, BS=cache.keys.shape[1], SINK=sinks, D=dim, DP=triton.next_power_of_2(dim), GP=16, BLK=64, num_warps=4)
