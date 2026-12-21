// SPDX-License-Identifier: Apache-2.0
// Encoder MLP GELU, in place on SRD2. SRD0/SRD1 disjoint unused dummies.
// Scalars [elements=1..4608, 1], ceil(elements/64) wave64 groups.
// Compute tanh(z) via exp(-2*abs(z)) to avoid overflowing the exponential.
// Fractional exponential and reciprocal are hardware approximations.
.text
.p2align 8
.globl vision_tanh_gelu_gfx1151
.type vision_tanh_gelu_gfx1151,@function
vision_tanh_gelu_gfx1151:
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
    // z = (2/sqrt(pi) * 1/sqrt(2)) * (x + 0.044715*x*x*x).
    v_mul_f32 v2, 0x3d372713, v1
    s_nop 7
    v_mul_f32 v2, v2, v1
    s_nop 7
    v_mul_f32 v2, v2, v1
    s_nop 7
    v_add_f32 v2, v1, v2
    s_nop 7
    v_mul_f32 v2, 0x3f4c422a, v2
    s_nop 7
    v_and_b32 v3, 0x80000000, v2
    v_and_b32 v2, 0x7fffffff, v2
    s_nop 7
    v_mul_f32 v2, 0xc038aa3b, v2
    s_nop 7
    v_exp_f32 v2, v2
    s_nop 7
    v_add_f32 v4, 1.0, v2
    v_sub_f32 v2, 1.0, v2
    s_nop 7
    v_rcp_f32 v4, v4
    s_nop 7
    v_mul_f32 v2, v2, v4
    s_nop 7
    v_xor_b32 v2, v3, v2
    s_nop 7
    v_add_f32 v2, 1.0, v2
    v_mul_f32 v1, 0.5, v1
    s_nop 7
    v_mul_f32 v1, v1, v2
    s_nop 7
    buffer_store_dword v1, v0, s[8:11], 0 offen
    s_waitcnt_vscnt null, 0
.Lend:
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    s_endpgm
.size vision_tanh_gelu_gfx1151, .-vision_tanh_gelu_gfx1151
.rept 64
    s_code_end
.endr
