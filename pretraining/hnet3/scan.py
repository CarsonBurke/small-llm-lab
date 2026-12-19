"""Fused 2-pass Triton kernel for Causal HiT Soft-Chunk Rotary Pooling.

Computes, for each row ``b`` and complex channel ``c = 0 .. D/2 - 1``:

    Z_t = g_t * Z_{t-1} + w_t
    S_t = g_t * R(theta_c) * S_{t-1} + w_t * v_t
    y_t = S_t / (Z_t + eps)

where ``g_t in [0, 1]`` is the continuation gate (``1 - p_{t-1}``, zero at
position 0 and document boundaries), ``w_t > 0`` is the per-position salience
weight, and ``R(theta_c)`` is a fixed 2x2 rotation (half DC ``theta=0`` for
bag-of-features pooling, half rotary ``theta in (0, pi/4]`` for within-chunk
relative byte order).

Both forward and backward are exact for arbitrary sequence lengths via a
2-pass chunked scan (tile size ``BLOCK_T = 64``), holding all ``D/2`` complex
channels in one threadblock so channel reductions (``dw``, ``dg``, ``bar_Z``)
need zero atomics and remain deterministic.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False


def make_chunk_rotary_freqs(dim: int, device=None) -> tuple[Tensor, Tensor]:
    """(cos, sin) of shape ``(dim // 2,)`` float32: first half DC (theta=0),
    second half rotary phases spanning ``[pi/4, pi/400]``."""
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}")
    half = dim // 2
    dc = half // 2
    rot = half - dc
    theta_rot = (math.pi / 4.0) * (100.0 ** (-torch.linspace(0.0, 1.0, rot, dtype=torch.float32, device=device)))
    theta = torch.cat([torch.zeros(dc, dtype=torch.float32, device=device), theta_rot])
    return theta.cos(), theta.sin()


def causal_rotary_pool_ref(
    v: Tensor,
    w: Tensor,
    g: Tensor,
    cos_f: Tensor,
    sin_f: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Exact pure-PyTorch reference (CPU/GPU, arbitrary dtype, supports gradcheck)."""
    B, L, D = v.shape
    C = D // 2
    v_f = v.float().view(B, L, C, 2)
    vr, vi = v_f[..., 0], v_f[..., 1]
    w_f = w.float()
    g_f = g.float()
    cf = cos_f.float()[None, :]
    sf = sin_f.float()[None, :]

    sr = vr.new_zeros(B, C)
    si = vi.new_zeros(B, C)
    z = w_f.new_zeros(B)
    ys = []
    for t in range(L):
        gt = g_f[:, t]
        wt = w_f[:, t]
        # Rotate previous state: (c * sr - s * si, s * sr + c * si)
        nsr = gt[:, None] * (cf * sr - sf * si) + wt[:, None] * vr[:, t]
        nsi = gt[:, None] * (sf * sr + cf * si) + wt[:, None] * vi[:, t]
        nz = gt * z + wt
        sr, si, z = nsr, nsi, nz
        inv = 1.0 / (z[:, None] + eps)
        ys.append(torch.stack((sr * inv, si * inv), dim=-1))
    return torch.stack(ys, dim=1).reshape(B, L, D).to(v.dtype)


if HAS_TRITON:

    @triton.jit
    def _rotary_pool_fwd_chunk_kernel(
        V,
        W,
        G,
        COS,
        SIN,
        A_OUT,
        SR_OUT,
        SI_OUT,
        Z_OUT,
        L,
        C,
        stride_vb,
        stride_vl,
        stride_wb,
        stride_gb,
        stride_ab,
        stride_sb,
        stride_sk,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        k = tl.program_id(1)
        t0 = k * BLOCK_T

        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        cf = tl.load(COS + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        sf = tl.load(SIN + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        sr = tl.zeros([BLOCK_C], dtype=tl.float32)
        si = tl.zeros([BLOCK_C], dtype=tl.float32)
        z = tl.zeros([], dtype=tl.float32)
        a_prod = tl.full([], 1.0, dtype=tl.float32)

        base_v = V + b * stride_vb
        base_w = W + b * stride_wb
        base_g = G + b * stride_gb

        for j in range(BLOCK_T):
            t = t0 + j
            if t < L:
                gt = tl.load(base_g + t).to(tl.float32)
                wt = tl.load(base_w + t).to(tl.float32)
                v_ptr = base_v + t * stride_vl + offs_c * 2
                vr = tl.load(v_ptr, mask=mask_c, other=0.0).to(tl.float32)
                vi = tl.load(v_ptr + 1, mask=mask_c, other=0.0).to(tl.float32)

                nsr = gt * (cf * sr - sf * si) + wt * vr
                nsi = gt * (sf * sr + cf * si) + wt * vi
                sr = nsr
                si = nsi
                z = gt * z + wt
                a_prod = a_prod * gt

        tl.store(A_OUT + b * stride_ab + k, a_prod)
        tl.store(Z_OUT + b * stride_ab + k, z)
        out_off = b * stride_sb + k * stride_sk + offs_c
        tl.store(SR_OUT + out_off, sr, mask=mask_c)
        tl.store(SI_OUT + out_off, si, mask=mask_c)

    @triton.jit
    def _rotary_pool_fwd_inter_kernel(
        A_IN,
        SR_IN,
        SI_IN,
        Z_IN,
        COS_M,
        SIN_M,
        INIT_SR,
        INIT_SI,
        INIT_Z,
        K,
        C,
        stride_ab,
        stride_sb,
        stride_sk,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        cm = tl.load(COS_M + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        sm = tl.load(SIN_M + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        psr = tl.zeros([BLOCK_C], dtype=tl.float32)
        psi = tl.zeros([BLOCK_C], dtype=tl.float32)
        pz = tl.zeros([], dtype=tl.float32)

        for k in range(K):
            off_s = b * stride_sb + k * stride_sk + offs_c
            off_a = b * stride_ab + k
            tl.store(INIT_SR + off_s, psr, mask=mask_c)
            tl.store(INIT_SI + off_s, psi, mask=mask_c)
            tl.store(INIT_Z + off_a, pz)

            ak = tl.load(A_IN + off_a).to(tl.float32)
            zk = tl.load(Z_IN + off_a).to(tl.float32)
            srk = tl.load(SR_IN + off_s, mask=mask_c, other=0.0).to(tl.float32)
            sik = tl.load(SI_IN + off_s, mask=mask_c, other=0.0).to(tl.float32)

            npsr = ak * (cm * psr - sm * psi) + srk
            npsi = ak * (sm * psr + cm * psi) + sik
            psr = npsr
            psi = npsi
            pz = ak * pz + zk

    @triton.jit
    def _rotary_pool_fwd_apply_kernel(
        V,
        W,
        G,
        COS,
        SIN,
        INIT_SR,
        INIT_SI,
        INIT_Z,
        Y_OUT,
        Z_ALL,
        L,
        C,
        eps,
        stride_vb,
        stride_vl,
        stride_wb,
        stride_gb,
        stride_ab,
        stride_sb,
        stride_sk,
        stride_yb,
        stride_yl,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        k = tl.program_id(1)
        t0 = k * BLOCK_T

        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        cf = tl.load(COS + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        sf = tl.load(SIN + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        off_s = b * stride_sb + k * stride_sk + offs_c
        sr = tl.load(INIT_SR + off_s, mask=mask_c, other=0.0).to(tl.float32)
        si = tl.load(INIT_SI + off_s, mask=mask_c, other=0.0).to(tl.float32)
        z = tl.load(INIT_Z + b * stride_ab + k).to(tl.float32)

        base_v = V + b * stride_vb
        base_w = W + b * stride_wb
        base_g = G + b * stride_gb
        base_y = Y_OUT + b * stride_yb
        base_za = Z_ALL + b * stride_wb

        for j in range(BLOCK_T):
            t = t0 + j
            if t < L:
                gt = tl.load(base_g + t).to(tl.float32)
                wt = tl.load(base_w + t).to(tl.float32)
                v_ptr = base_v + t * stride_vl + offs_c * 2
                vr = tl.load(v_ptr, mask=mask_c, other=0.0).to(tl.float32)
                vi = tl.load(v_ptr + 1, mask=mask_c, other=0.0).to(tl.float32)

                nsr = gt * (cf * sr - sf * si) + wt * vr
                nsi = gt * (sf * sr + cf * si) + wt * vi
                sr = nsr
                si = nsi
                z = gt * z + wt

                inv = 1.0 / (z + eps)
                y_ptr = base_y + t * stride_yl + offs_c * 2
                tl.store(y_ptr, sr * inv, mask=mask_c)
                tl.store(y_ptr + 1, si * inv, mask=mask_c)
                tl.store(base_za + t, z)

    @triton.jit
    def _rotary_pool_bwd_chunk_kernel(
        DY,
        Y,
        Z_ALL,
        G,
        COS,
        SIN,
        A_REV,
        ASR_OUT,
        ASI_OUT,
        AZ_OUT,
        L,
        C,
        eps,
        stride_yb,
        stride_yl,
        stride_wb,
        stride_gb,
        stride_ab,
        stride_sb,
        stride_sk,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        k = tl.program_id(1)
        t0 = k * BLOCK_T

        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        cf = tl.load(COS + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        sf = tl.load(SIN + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        asr = tl.zeros([BLOCK_C], dtype=tl.float32)
        asi = tl.zeros([BLOCK_C], dtype=tl.float32)
        az = tl.zeros([], dtype=tl.float32)
        a_prod = tl.full([], 1.0, dtype=tl.float32)

        base_dy = DY + b * stride_yb
        base_y = Y + b * stride_yb
        base_za = Z_ALL + b * stride_wb
        base_g = G + b * stride_gb

        # Reverse loop j = BLOCK_T - 1 .. 0
        for jj in range(BLOCK_T):
            j = BLOCK_T - 1 - jj
            t = t0 + j
            if t < L:
                zt = tl.load(base_za + t).to(tl.float32)
                inv = 1.0 / (zt + eps)
                dy_ptr = base_dy + t * stride_yl + offs_c * 2
                y_ptr = base_y + t * stride_yl + offs_c * 2
                dyr = tl.load(dy_ptr, mask=mask_c, other=0.0).to(tl.float32)
                dyi = tl.load(dy_ptr + 1, mask=mask_c, other=0.0).to(tl.float32)
                yr = tl.load(y_ptr, mask=mask_c, other=0.0).to(tl.float32)
                yi = tl.load(y_ptr + 1, mask=mask_c, other=0.0).to(tl.float32)

                bar_sr = dyr * inv
                bar_si = dyi * inv
                dot = tl.sum(dyr * yr + dyi * yi, axis=0)
                bar_z = -dot * inv

                if j < BLOCK_T - 1 and (t + 1) < L:
                    gn = tl.load(base_g + t + 1).to(tl.float32)
                    # R(-theta) * (asr, asi) = (c * asr + s * asi, -s * asr + c * asi)
                    nasr = bar_sr + gn * (cf * asr + sf * asi)
                    nasi = bar_si + gn * (-sf * asr + cf * asi)
                    asr = nasr
                    asi = nasi
                    az = bar_z + gn * az
                    a_prod = a_prod * gn
                else:
                    asr = bar_sr
                    asi = bar_si
                    az = bar_z
                    a_prod = tl.full([], 1.0, dtype=tl.float32)

        # Include g[t0 + BLOCK_T] into A_REV if next tile exists, so inter-scan multiplies cleanly.
        t_next = t0 + BLOCK_T
        if t_next < L:
            g_edge = tl.load(base_g + t_next).to(tl.float32)
            a_prod = a_prod * g_edge
        else:
            a_prod = tl.zeros([], dtype=tl.float32)

        tl.store(A_REV + b * stride_ab + k, a_prod)
        tl.store(AZ_OUT + b * stride_ab + k, az)
        off_s = b * stride_sb + k * stride_sk + offs_c
        tl.store(ASR_OUT + off_s, asr, mask=mask_c)
        tl.store(ASI_OUT + off_s, asi, mask=mask_c)

    @triton.jit
    def _rotary_pool_bwd_inter_kernel(
        A_REV,
        ASR_IN,
        ASI_IN,
        AZ_IN,
        COS_M,
        SIN_M,
        NEXT_ASR,
        NEXT_ASI,
        NEXT_AZ,
        K,
        C,
        stride_ab,
        stride_sb,
        stride_sk,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        cm = tl.load(COS_M + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        sm = tl.load(SIN_M + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        nsr = tl.zeros([BLOCK_C], dtype=tl.float32)
        nsi = tl.zeros([BLOCK_C], dtype=tl.float32)
        nz = tl.zeros([], dtype=tl.float32)

        # Reverse over tiles k = K - 1 .. 0
        for kk in range(K):
            k = K - 1 - kk
            off_s = b * stride_sb + k * stride_sk + offs_c
            off_a = b * stride_ab + k
            # Store exact aS[t0 + BLOCK_T] entering tile k from the right
            tl.store(NEXT_ASR + off_s, nsr, mask=mask_c)
            tl.store(NEXT_ASI + off_s, nsi, mask=mask_c)
            tl.store(NEXT_AZ + off_a, nz)

            # Compute exact aS[t0] of tile k = local_start + A_REV[k] * R(-M*theta) * next_aS
            ak = tl.load(A_REV + off_a).to(tl.float32)
            azk = tl.load(AZ_IN + off_a).to(tl.float32)
            asrk = tl.load(ASR_IN + off_s, mask=mask_c, other=0.0).to(tl.float32)
            asik = tl.load(ASI_IN + off_s, mask=mask_c, other=0.0).to(tl.float32)

            cur_sr = asrk + ak * (cm * nsr + sm * nsi)
            cur_si = asik + ak * (-sm * nsr + cm * nsi)
            nsr = cur_sr
            nsi = cur_si
            nz = azk + ak * nz

    @triton.jit
    def _rotary_pool_bwd_apply_kernel(
        V,
        W,
        G,
        DY,
        Y,
        Z_ALL,
        COS,
        SIN,
        NEXT_ASR,
        NEXT_ASI,
        NEXT_AZ,
        DV,
        DW,
        DG,
        L,
        C,
        eps,
        stride_vb,
        stride_vl,
        stride_wb,
        stride_gb,
        stride_ab,
        stride_sb,
        stride_sk,
        stride_yb,
        stride_yl,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        k = tl.program_id(1)
        t0 = k * BLOCK_T

        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        cf = tl.load(COS + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        sf = tl.load(SIN + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        off_s = b * stride_sb + k * stride_sk + offs_c
        asr = tl.load(NEXT_ASR + off_s, mask=mask_c, other=0.0).to(tl.float32)
        asi = tl.load(NEXT_ASI + off_s, mask=mask_c, other=0.0).to(tl.float32)
        az = tl.load(NEXT_AZ + b * stride_ab + k).to(tl.float32)

        base_v = V + b * stride_vb
        base_w = W + b * stride_wb
        base_g = G + b * stride_gb
        base_dy = DY + b * stride_yb
        base_y = Y + b * stride_yb
        base_za = Z_ALL + b * stride_wb
        base_dv = DV + b * stride_vb
        base_dw = DW + b * stride_wb
        base_dg = DG + b * stride_gb

        for jj in range(BLOCK_T):
            j = BLOCK_T - 1 - jj
            t = t0 + j
            if t < L:
                zt = tl.load(base_za + t).to(tl.float32)
                inv = 1.0 / (zt + eps)
                dy_ptr = base_dy + t * stride_yl + offs_c * 2
                y_ptr = base_y + t * stride_yl + offs_c * 2
                dyr = tl.load(dy_ptr, mask=mask_c, other=0.0).to(tl.float32)
                dyi = tl.load(dy_ptr + 1, mask=mask_c, other=0.0).to(tl.float32)
                yr = tl.load(y_ptr, mask=mask_c, other=0.0).to(tl.float32)
                yi = tl.load(y_ptr + 1, mask=mask_c, other=0.0).to(tl.float32)

                bar_sr = dyr * inv
                bar_si = dyi * inv
                bar_z = -tl.sum(dyr * yr + dyi * yi, axis=0) * inv

                if (t + 1) < L:
                    gn = tl.load(base_g + t + 1).to(tl.float32)
                    nasr = bar_sr + gn * (cf * asr + sf * asi)
                    nasi = bar_si + gn * (-sf * asr + cf * asi)
                    asr = nasr
                    asi = nasi
                    az = bar_z + gn * az
                else:
                    asr = bar_sr
                    asi = bar_si
                    az = bar_z

                wt = tl.load(base_w + t).to(tl.float32)
                v_ptr = base_v + t * stride_vl + offs_c * 2
                vr = tl.load(v_ptr, mask=mask_c, other=0.0).to(tl.float32)
                vi = tl.load(v_ptr + 1, mask=mask_c, other=0.0).to(tl.float32)

                dv_ptr = base_dv + t * stride_vl + offs_c * 2
                tl.store(dv_ptr, wt * asr, mask=mask_c)
                tl.store(dv_ptr + 1, wt * asi, mask=mask_c)

                dwt = az + tl.sum(asr * vr + asi * vi, axis=0)
                tl.store(base_dw + t, dwt)

                if t > 0:
                    z_prev = tl.load(base_za + t - 1).to(tl.float32)
                    scale_prev = z_prev + eps
                    yp_ptr = base_y + (t - 1) * stride_yl + offs_c * 2
                    spr = tl.load(yp_ptr, mask=mask_c, other=0.0).to(tl.float32) * scale_prev
                    spi = tl.load(yp_ptr + 1, mask=mask_c, other=0.0).to(tl.float32) * scale_prev
                    # R(theta) * S_{t-1}
                    rsr = cf * spr - sf * spi
                    rsi = sf * spr + cf * spi
                    dgt = az * z_prev + tl.sum(asr * rsr + asi * rsi, axis=0)
                    tl.store(base_dg + t, dgt)
                else:
                    tl.store(base_dg + t, 0.0)


class _CausalRotaryPoolFn(torch.autograd.Function):
    BLOCK_T = 64

    @staticmethod
    def forward(ctx, v: Tensor, w: Tensor, g: Tensor, cos_f: Tensor, sin_f: Tensor, eps: float):
        v = v.contiguous()
        w = w.float().contiguous()
        g = g.float().contiguous()
        cos_f = cos_f.float().contiguous()
        sin_f = sin_f.float().contiguous()
        B, L, D = v.shape
        C = D // 2
        BLOCK_T = _CausalRotaryPoolFn.BLOCK_T
        BLOCK_C = triton.next_power_of_2(C)
        K = math.ceil(L / BLOCK_T)

        a_chunk = torch.empty((B, K), device=v.device, dtype=torch.float32)
        sr_end = torch.empty((B, K, C), device=v.device, dtype=torch.float32)
        si_end = torch.empty((B, K, C), device=v.device, dtype=torch.float32)
        z_end = torch.empty((B, K), device=v.device, dtype=torch.float32)

        _rotary_pool_fwd_chunk_kernel[(B, K)](
            v,
            w,
            g,
            cos_f,
            sin_f,
            a_chunk,
            sr_end,
            si_end,
            z_end,
            L,
            C,
            v.stride(0),
            v.stride(1),
            w.stride(0),
            g.stride(0),
            a_chunk.stride(0),
            sr_end.stride(0),
            sr_end.stride(1),
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
        )

        # cos(M * theta), sin(M * theta) for exact inter-tile rotation
        theta = torch.atan2(sin_f, cos_f)
        cos_m = (theta * BLOCK_T).cos().contiguous()
        sin_m = (theta * BLOCK_T).sin().contiguous()

        init_sr = torch.empty_like(sr_end)
        init_si = torch.empty_like(si_end)
        init_z = torch.empty_like(z_end)

        _rotary_pool_fwd_inter_kernel[(B,)](
            a_chunk,
            sr_end,
            si_end,
            z_end,
            cos_m,
            sin_m,
            init_sr,
            init_si,
            init_z,
            K,
            C,
            a_chunk.stride(0),
            sr_end.stride(0),
            sr_end.stride(1),
            BLOCK_C=BLOCK_C,
        )

        y_f32 = torch.empty((B, L, D), device=v.device, dtype=torch.float32)
        z_all = torch.empty((B, L), device=v.device, dtype=torch.float32)

        _rotary_pool_fwd_apply_kernel[(B, K)](
            v,
            w,
            g,
            cos_f,
            sin_f,
            init_sr,
            init_si,
            init_z,
            y_f32,
            z_all,
            L,
            C,
            eps,
            v.stride(0),
            v.stride(1),
            w.stride(0),
            g.stride(0),
            a_chunk.stride(0),
            sr_end.stride(0),
            sr_end.stride(1),
            y_f32.stride(0),
            y_f32.stride(1),
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
        )

        ctx.save_for_backward(v, w, g, y_f32, z_all, cos_f, sin_f, cos_m, sin_m)
        ctx.eps = eps
        ctx.out_dtype = v.dtype
        return y_f32.to(v.dtype)

    @staticmethod
    def backward(ctx, dy: Tensor):
        v, w, g, y_f32, z_all, cos_f, sin_f, cos_m, sin_m = ctx.saved_tensors
        eps = ctx.eps
        dy_f32 = dy.float().contiguous()
        B, L, D = v.shape
        C = D // 2
        BLOCK_T = _CausalRotaryPoolFn.BLOCK_T
        BLOCK_C = triton.next_power_of_2(C)
        K = math.ceil(L / BLOCK_T)

        a_rev = torch.empty((B, K), device=v.device, dtype=torch.float32)
        asr_start = torch.empty((B, K, C), device=v.device, dtype=torch.float32)
        asi_start = torch.empty((B, K, C), device=v.device, dtype=torch.float32)
        az_start = torch.empty((B, K), device=v.device, dtype=torch.float32)

        _rotary_pool_bwd_chunk_kernel[(B, K)](
            dy_f32,
            y_f32,
            z_all,
            g,
            cos_f,
            sin_f,
            a_rev,
            asr_start,
            asi_start,
            az_start,
            L,
            C,
            eps,
            y_f32.stride(0),
            y_f32.stride(1),
            w.stride(0),
            g.stride(0),
            a_rev.stride(0),
            asr_start.stride(0),
            asr_start.stride(1),
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
        )

        next_asr = torch.empty_like(asr_start)
        next_asi = torch.empty_like(asi_start)
        next_az = torch.empty_like(az_start)

        _rotary_pool_bwd_inter_kernel[(B,)](
            a_rev,
            asr_start,
            asi_start,
            az_start,
            cos_m,
            sin_m,
            next_asr,
            next_asi,
            next_az,
            K,
            C,
            a_rev.stride(0),
            asr_start.stride(0),
            asr_start.stride(1),
            BLOCK_C=BLOCK_C,
        )

        dv = torch.empty_like(v)
        dw = torch.empty_like(w)
        dg = torch.empty_like(g)

        _rotary_pool_bwd_apply_kernel[(B, K)](
            v,
            w,
            g,
            dy_f32,
            y_f32,
            z_all,
            cos_f,
            sin_f,
            next_asr,
            next_asi,
            next_az,
            dv,
            dw,
            dg,
            L,
            C,
            eps,
            v.stride(0),
            v.stride(1),
            w.stride(0),
            g.stride(0),
            a_rev.stride(0),
            asr_start.stride(0),
            asr_start.stride(1),
            y_f32.stride(0),
            y_f32.stride(1),
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
        )

        return dv, dw, dg, None, None, None


@torch.compiler.disable
def causal_rotary_pool(
    v: Tensor,
    w: Tensor,
    g: Tensor,
    cos_f: Tensor,
    sin_f: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Causal HiT Soft-Chunk Rotary Pooling: Triton on CUDA, exact PyTorch on CPU."""
    if v.is_cuda and HAS_TRITON:
        return _CausalRotaryPoolFn.apply(v, w, g, cos_f, sin_f, eps)
    return causal_rotary_pool_ref(v, w, g, cos_f, sin_f, eps)


# --------------------------------------------------------------------------
# Fused 2-pass Triton scan for segment-resetting packed chunk EMA
# --------------------------------------------------------------------------


def segment_reset_ema_ref(
    z: Tensor,
    w: Tensor,
    is_seg_start: Tensor,
    start_vec: Tensor,
) -> Tensor:
    """Exact pure-PyTorch reference for ``zbar_k = w_k z_k + (1 - w_k) * base_k``
    where ``base_k = start_vec`` if ``k == 0 or is_seg_start[k]`` else ``zbar_{k-1}``."""
    if z.dim() != 3 or z.size(0) != 1 or z.size(1) <= 0:
        raise ValueError(f"expected (1, M>0, D), got {tuple(z.shape)}")
    M, D = z.size(1), z.size(2)
    if w.shape != (1, M) or is_seg_start.shape != (M,) or start_vec.shape != (D,):
        raise ValueError(
            f"shape mismatch: z={tuple(z.shape)}, w={tuple(w.shape)}, "
            f"is_seg_start={tuple(is_seg_start.shape)}, start_vec={tuple(start_vec.shape)}"
        )
    zf = z.float()[0]
    wf = w.float()[0]
    sf = is_seg_start.bool().clone()
    sf[0] = True
    st = start_vec.float()
    out = torch.empty((M, D), device=z.device, dtype=torch.float32)
    prev = st
    for k in range(M):
        base = st if sf[k] else prev
        wk = wf[k]
        prev = wk * zf[k] + (1.0 - wk) * base
        out[k] = prev
    return out.unsqueeze(0).to(z.dtype)


if HAS_TRITON:

    @triton.jit
    def _ema_fwd_chunk_kernel(
        Z,
        W,
        SEG,
        START,
        A_CHUNK,
        B_CHUNK,
        M,
        D,
        stride_zm,
        stride_bm,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        k = tl.program_id(0)
        pd = tl.program_id(1)
        t0 = k * BLOCK_T
        offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        st_vec = tl.load(START + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        a_acc = 1.0

        for i in range(BLOCK_T):
            t = t0 + i
            valid = t < M
            wt = tl.load(W + t, mask=valid, other=0.0).to(tl.float32)
            seg_raw = tl.load(SEG + t, mask=valid, other=0).to(tl.int32)
            is_s = (seg_raw != 0) | (t == 0)
            s_f = tl.where(is_s, 1.0, 0.0)
            zt = tl.load(Z + t * stride_zm + offs_d, mask=mask_d & valid, other=0.0).to(tl.float32)
            at = tl.where(valid, (1.0 - wt) * (1.0 - s_f), 1.0)
            bt = tl.where(valid, wt * zt + (1.0 - wt) * s_f * st_vec, 0.0)
            y_acc = at * y_acc + bt
            a_acc = at * a_acc

        if pd == 0:
            tl.store(A_CHUNK + k, a_acc)
        tl.store(B_CHUNK + k * stride_bm + offs_d, y_acc, mask=mask_d)

    @triton.jit
    def _ema_fwd_inter_kernel(
        A_CHUNK,
        B_CHUNK,
        INIT_Y,
        K,
        D,
        stride_bm,
        BLOCK_D: tl.constexpr,
    ):
        pd = tl.program_id(0)
        offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        y_prev = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(K):
            tl.store(INIT_Y + k * stride_bm + offs_d, y_prev, mask=mask_d)
            ak = tl.load(A_CHUNK + k).to(tl.float32)
            bk = tl.load(B_CHUNK + k * stride_bm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            y_prev = ak * y_prev + bk

    @triton.jit
    def _ema_fwd_apply_kernel(
        Z,
        W,
        SEG,
        START,
        INIT_Y,
        Y_OUT,
        M,
        D,
        stride_zm,
        stride_bm,
        stride_ym,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        k = tl.program_id(0)
        pd = tl.program_id(1)
        t0 = k * BLOCK_T
        offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        st_vec = tl.load(START + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y_acc = tl.load(INIT_Y + k * stride_bm + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        for i in range(BLOCK_T):
            t = t0 + i
            valid = t < M
            wt = tl.load(W + t, mask=valid, other=0.0).to(tl.float32)
            seg_raw = tl.load(SEG + t, mask=valid, other=0).to(tl.int32)
            is_s = (seg_raw != 0) | (t == 0)
            s_f = tl.where(is_s, 1.0, 0.0)
            zt = tl.load(Z + t * stride_zm + offs_d, mask=mask_d & valid, other=0.0).to(tl.float32)
            at = tl.where(valid, (1.0 - wt) * (1.0 - s_f), 1.0)
            bt = tl.where(valid, wt * zt + (1.0 - wt) * s_f * st_vec, 0.0)
            y_acc = at * y_acc + bt
            tl.store(Y_OUT + t * stride_ym + offs_d, y_acc, mask=mask_d & valid)

    @triton.jit
    def _ema_bwd_chunk_kernel(
        DY,
        W,
        SEG,
        LAM_START,
        M,
        D,
        stride_ym,
        stride_bm,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        k = tl.program_id(0)
        pd = tl.program_id(1)
        t0 = k * BLOCK_T
        offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        lam_next = tl.zeros([BLOCK_D], dtype=tl.float32)
        for ri in range(BLOCK_T):
            i = BLOCK_T - 1 - ri
            t = t0 + i
            valid = t < M
            wt = tl.load(W + t, mask=valid, other=0.0).to(tl.float32)
            seg_raw = tl.load(SEG + t, mask=valid, other=0).to(tl.int32)
            is_s = (seg_raw != 0) | (t == 0)
            s_f = tl.where(is_s, 1.0, 0.0)
            at = tl.where(valid, (1.0 - wt) * (1.0 - s_f), 1.0)
            dyt = tl.load(DY + t * stride_ym + offs_d, mask=mask_d & valid, other=0.0).to(tl.float32)
            lam_t = dyt + lam_next
            lam_next = tl.where(valid, at * lam_t, lam_next)

        tl.store(LAM_START + k * stride_bm + offs_d, lam_next, mask=mask_d)

    @triton.jit
    def _ema_bwd_inter_kernel(
        A_CHUNK,
        LAM_START,
        NEXT_LAM,
        K,
        D,
        stride_bm,
        BLOCK_D: tl.constexpr,
    ):
        pd = tl.program_id(0)
        offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        lam_carry = tl.zeros([BLOCK_D], dtype=tl.float32)
        for rk in range(K):
            k = K - 1 - rk
            tl.store(NEXT_LAM + k * stride_bm + offs_d, lam_carry, mask=mask_d)
            ak = tl.load(A_CHUNK + k).to(tl.float32)
            lsk = tl.load(LAM_START + k * stride_bm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            lam_carry = lsk + ak * lam_carry

    @triton.jit
    def _ema_bwd_apply_kernel(
        Z,
        W,
        SEG,
        START,
        Y_F32,
        DY,
        NEXT_LAM,
        DZ,
        DW_PART,
        DSTART_PART,
        M,
        D,
        stride_zm,
        stride_ym,
        stride_bm,
        stride_dwp,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        k = tl.program_id(0)
        pd = tl.program_id(1)
        t0 = k * BLOCK_T
        offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        st_vec = tl.load(START + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        lam_next = tl.load(NEXT_LAM + k * stride_bm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dstart_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for ri in range(BLOCK_T):
            i = BLOCK_T - 1 - ri
            t = t0 + i
            valid = t < M
            wt = tl.load(W + t, mask=valid, other=0.0).to(tl.float32)
            seg_raw = tl.load(SEG + t, mask=valid, other=0).to(tl.int32)
            is_s = (seg_raw != 0) | (t == 0)
            s_f = tl.where(is_s, 1.0, 0.0)
            at = tl.where(valid, (1.0 - wt) * (1.0 - s_f), 1.0)
            dyt = tl.load(DY + t * stride_ym + offs_d, mask=mask_d & valid, other=0.0).to(tl.float32)
            lam_t = dyt + lam_next

            dz_t = wt * lam_t
            tl.store(DZ + t * stride_zm + offs_d, dz_t, mask=mask_d & valid)

            zt = tl.load(Z + t * stride_zm + offs_d, mask=mask_d & valid, other=0.0).to(tl.float32)
            has_prev = valid & (t > 0) & (~is_s)
            y_prev = tl.load(Y_F32 + (t - 1) * stride_ym + offs_d, mask=mask_d & has_prev, other=0.0).to(tl.float32)
            base = tl.where(is_s, st_vec, y_prev)
            dw_vec = tl.where(mask_d & valid, lam_t * (zt - base), 0.0)
            dw_t = tl.sum(dw_vec, axis=0)
            if valid:
                tl.store(DW_PART + pd * stride_dwp + t, dw_t)

            dstart_acc += tl.where(valid, lam_t * (1.0 - wt) * s_f, 0.0)
            lam_next = tl.where(valid, at * lam_t, lam_next)

        tl.store(DSTART_PART + k * stride_bm + offs_d, dstart_acc, mask=mask_d)


class _SegmentResetEmaFn(torch.autograd.Function):
    BLOCK_T = 128
    BLOCK_D = 64

    @staticmethod
    def forward(ctx, z: Tensor, w: Tensor, is_seg_start: Tensor, start_vec: Tensor):
        if z.dim() != 3 or z.size(0) != 1 or z.size(1) <= 0:
            raise ValueError(f"expected (1, M>0, D), got {tuple(z.shape)}")
        M, D = z.size(1), z.size(2)
        if w.shape != (1, M) or is_seg_start.shape != (M,) or start_vec.shape != (D,):
            raise ValueError(
                f"shape mismatch: z={tuple(z.shape)}, w={tuple(w.shape)}, "
                f"is_seg_start={tuple(is_seg_start.shape)}, start_vec={tuple(start_vec.shape)}"
            )
        z_c = z[0].contiguous()
        w_c = w[0].float().contiguous()
        seg_c = is_seg_start.to(torch.uint8).contiguous()
        st_c = start_vec.float().contiguous()

        BLOCK_T = _SegmentResetEmaFn.BLOCK_T
        BLOCK_D = _SegmentResetEmaFn.BLOCK_D
        K = math.ceil(M / BLOCK_T)
        ND = math.ceil(D / BLOCK_D)

        a_chunk = torch.empty((K,), device=z.device, dtype=torch.float32)
        b_chunk = torch.empty((K, D), device=z.device, dtype=torch.float32)
        init_y = torch.empty((K, D), device=z.device, dtype=torch.float32)
        y_f32 = torch.empty((M, D), device=z.device, dtype=torch.float32)

        _ema_fwd_chunk_kernel[(K, ND)](
            z_c, w_c, seg_c, st_c, a_chunk, b_chunk,
            M, D, z_c.stride(0), b_chunk.stride(0),
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )
        _ema_fwd_inter_kernel[(ND,)](
            a_chunk, b_chunk, init_y,
            K, D, b_chunk.stride(0),
            BLOCK_D=BLOCK_D,
        )
        _ema_fwd_apply_kernel[(K, ND)](
            z_c, w_c, seg_c, st_c, init_y, y_f32,
            M, D, z_c.stride(0), b_chunk.stride(0), y_f32.stride(0),
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )

        ctx.save_for_backward(z_c, w_c, seg_c, st_c, a_chunk, y_f32)
        ctx.z_dtype = z.dtype
        ctx.w_dtype = w.dtype
        ctx.start_dtype = start_vec.dtype
        return y_f32.unsqueeze(0).to(z.dtype)

    @staticmethod
    def backward(ctx, dy: Tensor):
        z_c, w_c, seg_c, st_c, a_chunk, y_f32 = ctx.saved_tensors
        M, D = z_c.shape
        dy_f32 = dy[0].float().contiguous()

        BLOCK_T = _SegmentResetEmaFn.BLOCK_T
        BLOCK_D = _SegmentResetEmaFn.BLOCK_D
        K = math.ceil(M / BLOCK_T)
        ND = math.ceil(D / BLOCK_D)

        lam_start = torch.empty((K, D), device=z_c.device, dtype=torch.float32)
        next_lam = torch.empty((K, D), device=z_c.device, dtype=torch.float32)
        dz_f32 = torch.empty((M, D), device=z_c.device, dtype=torch.float32)
        dw_part = torch.empty((ND, M), device=z_c.device, dtype=torch.float32)
        dstart_part = torch.empty((K, D), device=z_c.device, dtype=torch.float32)

        _ema_bwd_chunk_kernel[(K, ND)](
            dy_f32, w_c, seg_c, lam_start,
            M, D, dy_f32.stride(0), lam_start.stride(0),
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )
        _ema_bwd_inter_kernel[(ND,)](
            a_chunk, lam_start, next_lam,
            K, D, lam_start.stride(0),
            BLOCK_D=BLOCK_D,
        )
        _ema_bwd_apply_kernel[(K, ND)](
            z_c, w_c, seg_c, st_c, y_f32, dy_f32, next_lam,
            dz_f32, dw_part, dstart_part,
            M, D, z_c.stride(0), y_f32.stride(0), lam_start.stride(0), dw_part.stride(0),
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )

        dz = dz_f32.unsqueeze(0).to(ctx.z_dtype)
        dw = dw_part.sum(0).unsqueeze(0).to(ctx.w_dtype)
        dstart = dstart_part.sum(0).to(ctx.start_dtype)
        return dz, dw, None, dstart


@torch.compiler.disable
def segment_reset_ema(
    z: Tensor,
    w: Tensor,
    is_seg_start: Tensor,
    start_vec: Tensor,
) -> Tensor:
    """Fused 2-pass Triton segment-resetting chunk EMA on CUDA, exact PyTorch on CPU."""
    if z.is_cuda and HAS_TRITON and z.size(0) == 1:
        return _SegmentResetEmaFn.apply(z, w, is_seg_start, start_vec)
    return segment_reset_ema_ref(z, w, is_seg_start, start_vec)
