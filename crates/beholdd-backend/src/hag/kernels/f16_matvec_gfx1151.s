// SPDX-License-Identifier: Apache-2.0
// Unqualified GFX1151 Qwen3-VL projector kernel. One wave64 lane per row.
// Exact SRDs: little-endian IEEE binary16 weights, F32 input, F32 output.
// s12 columns and s13 rows in 1..4608, s14 workgroup X in 0..71.
// s15..s18 scratch. v0 global row, v1/v2 row byte offsets, v3 accumulator,
// v4/v5 widened weight and input. Preserve the CPU's increasing-column
// order and separate F32 multiplication and addition.
.text
.p2align 8
.globl f16_matvec_gfx1151
.type f16_matvec_gfx1151,@function
f16_matvec_gfx1151:
    s_version 0x2006
    s_cmp_gt_u32 s14, 71
    s_cbranch_scc1 .Lend
    // Unsigned subtraction also rejects zero before any byte arithmetic.
    s_sub_u32 s15, s12, 1
    s_cmp_gt_u32 s15, 4607
    s_cbranch_scc1 .Lend
    s_sub_u32 s15, s13, 1
    s_cmp_gt_u32 s15, 4607
    s_cbranch_scc1 .Lend
    s_lshl_b32 s18, s12, 1
    s_mul_i32 s15, s18, s13
    s_cmp_eq_u32 s2, s15
    s_cbranch_scc0 .Lend
    s_lshl_b32 s15, s12, 2
    s_cmp_eq_u32 s6, s15
    s_cbranch_scc0 .Lend
    s_lshl_b32 s15, s13, 2
    s_cmp_eq_u32 s10, s15
    s_cbranch_scc0 .Lend
    v_and_b32 v0, 0x3ff, v0
    s_nop 7
    v_lshl_add_u32 v0, s14, 6, v0
    s_nop 7
    v_cmp_gt_u32_e32 vcc, s13, v0
    s_nop 7
    s_and_b64 exec, exec, vcc
    s_nop 7
    s_cbranch_execz .Lend
    v_mul_lo_u32 v1, s18, v0
    s_nop 7
    v_lshlrev_b32 v2, 2, v0
    s_nop 7
    v_mov_b32 v3, 0
    s_mov_b32 s16, 0
    s_mov_b32 s17, 0
.Lcolumn:
    s_nop 7
    buffer_load_ushort v4, v1, s[0:3], s16 offen
    buffer_load_dword v5, off, s[4:7], s17
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v4, v4
    s_nop 7
    v_mul_f32 v4, v4, v5
    s_nop 7
    v_add_f32 v3, v3, v4
    s_nop 7
    s_add_u32 s16, s16, 2
    s_add_u32 s17, s17, 4
    // s6 is the exact input byte length checked above.
    s_cmp_lt_u32 s17, s6
    s_cbranch_scc1 .Lcolumn
    buffer_store_dword v3, v2, s[8:11], 0 offen
    s_waitcnt_vscnt null, 0
.Lend:
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    s_endpgm
.size f16_matvec_gfx1151, .-f16_matvec_gfx1151
.rept 64
    s_code_end
.endr
