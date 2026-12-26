// SPDX-License-Identifier: Apache-2.0
// Patch merger GELU, in place on SRD2. SRD0/SRD1 disjoint unused dummies.
// Scalars [elements=1..4608, 1], ceil(elements/64) wave64 groups.
// For |x| < 8 evaluate Phi(x) = 0.5 + x * H / (sqrt(2*pi) * E).
// H = 1 + x^2/3 + x^4/(3*5) + ... ; E = exp(x^2/2). Both positive
// series use 128 backward steps in F64. Taking their ratio avoids a
// low-precision exponential at the cancellation-prone negative tail.
// v[0:1] coefficient, v[2:3] x^2, v[4:5] H, v[6:7] E. No external scratch.
.text
.p2align 8
.globl vision_gaussian_gelu_gfx1151
.type vision_gaussian_gelu_gfx1151,@function
vision_gaussian_gelu_gfx1151:
    s_version 0x2006
    s_cmp_gt_u32 s14, 71
    s_cbranch_scc1 .Lend
    s_cmp_eq_u32 s12, 0
    s_cbranch_scc1 .Lend
    s_cmp_gt_u32 s12, 4608
    s_cbranch_scc1 .Lend
    s_cmp_eq_u32 s13, 1
    s_cbranch_scc0 .Lend
    v_and_b32 v0, 0x3ff, v0
    s_nop 7
    v_lshl_add_u32 v0, s14, 6, v0
    s_nop 7
    v_cmp_gt_u32_e32 vcc, s12, v0
    s_nop 7
    s_and_b64 exec, exec, vcc
    s_nop 7
    s_cbranch_execz .Lend
    v_lshlrev_b32 v0, 2, v0
    s_nop 7
    buffer_load_dword v1, v0, s[8:11], 0 offen
    s_waitcnt vmcnt(0)
    // Handle finite tails exactly as the encoder. Preserve any NaN or
    // infinity for the status scan. Save only live lanes with |x| < 8.
    v_and_b32 v2, 0x7fffffff, v1
    s_nop 7
    v_cmp_gt_u32_e32 vcc, 0x41000000, v2
    s_nop 7
    s_and_b64 s[16:17], exec, vcc
    s_andn2_b64 exec, exec, vcc
    s_nop 7
    s_cbranch_execz .Lbody
    v_max_f32 v3, 0, v1
    v_cmp_gt_u32_e32 vcc, 0x7f800000, v2
    s_nop 7
    v_cndmask_b32_e32 v3, v1, v3, vcc
    s_nop 7
    buffer_store_dword v3, v0, s[8:11], 0 offen
    s_waitcnt_vscnt null, 0
.Lbody:
    s_mov_b64 exec, s[16:17]
    s_nop 7
    s_cbranch_execz .Lend
    v_cvt_f64_f32 v[2:3], v1
    s_nop 7
    v_mul_f64 v[2:3], v[2:3], v[2:3]
    s_nop 7
    v_mov_b32 v4, 0
    v_mov_b32 v5, 0x3ff00000
    v_mov_b32 v6, 0
    v_mov_b32 v7, 0x3ff00000
    s_mov_b32 s15, 257
.Lhorner:
    v_cvt_f64_u32 v[0:1], s15
    s_nop 7
    v_rcp_f64 v[0:1], v[0:1]
    s_nop 7
    v_mul_f64 v[0:1], v[2:3], v[0:1]
    s_nop 7
    v_mul_f64 v[4:5], v[4:5], v[0:1]
    s_nop 7
    v_add_f64 v[4:5], 1.0, v[4:5]
    s_nop 7
    s_sub_u32 s15, s15, 1
    v_cvt_f64_u32 v[0:1], s15
    s_nop 7
    v_rcp_f64 v[0:1], v[0:1]
    s_nop 7
    v_mul_f64 v[0:1], v[2:3], v[0:1]
    s_nop 7
    v_mul_f64 v[6:7], v[6:7], v[0:1]
    s_nop 7
    v_add_f64 v[6:7], 1.0, v[6:7]
    s_nop 7
    s_sub_u32 s15, s15, 1
    s_cmp_gt_u32 s15, 1
    s_cbranch_scc1 .Lhorner
    v_rcp_f64 v[6:7], v[6:7]
    s_nop 7
    v_mul_f64 v[4:5], v[4:5], v[6:7]
    s_nop 7
    // Recover the physical lane ID by counting an all-ones mask, not EXEC.
    // These lanes have not yet written their own element.
    v_mbcnt_lo_u32_b32 v0, -1, 0
    s_nop 7
    v_mbcnt_hi_u32_b32 v0, -1, v0
    s_nop 7
    v_lshl_add_u32 v0, s14, 6, v0
    s_nop 7
    v_lshlrev_b32 v0, 2, v0
    s_nop 7
    buffer_load_dword v1, v0, s[8:11], 0 offen
    s_waitcnt vmcnt(0)
    v_cvt_f64_f32 v[2:3], v1
    v_mov_b32 v6, 0x33d43651
    v_mov_b32 v7, 0x3fd98845
    s_nop 7
    v_mul_f64 v[4:5], v[4:5], v[6:7]
    s_nop 7
    v_mul_f64 v[4:5], v[4:5], v[2:3]
    s_nop 7
    v_add_f64 v[4:5], 0.5, v[4:5]
    s_nop 7
    v_mul_f64 v[4:5], v[4:5], v[2:3]
    s_nop 7
    v_cvt_f32_f64 v1, v[4:5]
    s_nop 7
    buffer_store_dword v1, v0, s[8:11], 0 offen
    s_waitcnt_vscnt null, 0
.Lend:
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    s_endpgm
.size vision_gaussian_gelu_gfx1151, .-vision_gaussian_gelu_gfx1151
.rept 64
    s_code_end
.endr
