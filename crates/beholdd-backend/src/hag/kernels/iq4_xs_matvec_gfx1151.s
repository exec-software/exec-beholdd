// SPDX-License-Identifier: Apache-2.0 AND MIT
// UNQUALIFIED SOURCE. IQ4_XS matvec, 136 bytes per 256 columns, wave64.
// Table values are from beholdd-kernel/src/iquant_tables.rs (ggml MIT notice).
// SRD0 exact rows*row_bytes, SRD1 columns*4, SRD2 rows*4.
// s12 columns (256..17408), s13 rows (1..4096), s14 workgroup X.
// v1 row byte base, v2 output byte, v3 F32 sum, v6 group multiplier.
// v0/v4/v5/v7 scratch. s15..s29 scratch. Accumulate in column order.
.text
.p2align 8
.globl iq4_xs_matvec_gfx1151
.type iq4_xs_matvec_gfx1151,@function
iq4_xs_matvec_gfx1151:
    s_version 0x2006
    s_cmp_gt_u32 s14, 63
    s_cbranch_scc1 .Lend
    s_cmp_eq_u32 s12, 0
    s_cbranch_scc1 .Lend
    s_cmp_gt_u32 s12, 17408
    s_cbranch_scc1 .Lend
    s_and_b32 s15, s12, 255
    s_cmp_eq_u32 s15, 0
    s_cbranch_scc0 .Lend
    s_cmp_eq_u32 s13, 0
    s_cbranch_scc1 .Lend
    s_cmp_gt_u32 s13, 4096
    s_cbranch_scc1 .Lend
    s_lshr_b32 s25, s12, 8
    s_mul_i32 s25, s25, 136
    s_mul_i32 s15, s25, s13
    s_cmp_eq_u32 s2, s15
    s_cbranch_scc0 .Lend
    s_lshl_b32 s24, s12, 2
    s_cmp_eq_u32 s6, s24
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
    v_mul_lo_u32 v1, s25, v0
    s_nop 7
    v_lshlrev_b32 v2, 2, v0
    s_nop 7
    v_mov_b32 v3, 0
    s_mov_b32 s15, 0
    s_mov_b32 s17, 0
    // Four little-endian groups of signed IQ4_NL bytes.
    s_mov_b32 s26, 0xbfad9881
    s_mov_b32 s27, 0xf6eaddcf
    s_mov_b32 s28, 0x26190d01
    s_mov_b32 s29, 0x71594535
.Lblock:
    // s15 block byte offset, s17 running activation byte offset.
    s_mov_b32 s18, 0
.Lgroup:
    s_lshr_b32 s20, s18, 1
    s_add_u32 s20, s20, s15
    s_and_b32 s21, s18, 1
    s_lshl_b32 s21, s21, 2
    s_lshl_b32 s22, s18, 1
    buffer_load_ushort v6, v1, s[0:3], s15 offen
    buffer_load_ushort v0, v1, s[0:3], s15 offen offset:2
    buffer_load_ubyte v4, v1, s[0:3], s20 offen offset:4
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v0, s22, v0
    s_nop 7
    v_and_b32 v0, 3, v0
    s_nop 7
    v_lshlrev_b32 v0, 4, v0
    s_nop 7
    v_lshrrev_b32 v4, s21, v4
    s_nop 7
    v_and_b32 v4, 15, v4
    s_nop 7
    v_or_b32 v4, v0, v4
    s_nop 7
    v_add_nc_u32 v4, -32, v4
    s_nop 7
    v_cvt_f32_i32 v4, v4
    s_nop 7
    v_cvt_f32_f16 v6, v6
    s_nop 7
    v_mul_f32 v6, v6, v4
    s_nop 7
    // Read the sixteen packed bytes twice, low nibbles then high.
    s_lshl_b32 s20, s18, 4
    s_add_u32 s20, s20, s15
    s_mov_b32 s21, 0
.Lplane:
    s_mov_b32 s19, 0
.Lcolumn:
    s_add_u32 s22, s20, s19
    buffer_load_ubyte v4, v1, s[0:3], s22 offen offset:8
    buffer_load_dword v5, off, s[4:7], s17
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v4, s21, v4
    s_nop 7
    v_and_b32 v4, 15, v4
    s_nop 7
    // Select word by high two index bits, signed byte by low two bits.
    v_mov_b32 v7, s26
    s_nop 7
    v_cmp_ge_u32_e32 vcc, 3, v4
    s_nop 7
    v_cndmask_b32_e32 v7, s27, v7, vcc
    s_nop 7
    v_cmp_ge_u32_e32 vcc, 7, v4
    s_nop 7
    v_cndmask_b32_e32 v7, s28, v7, vcc
    s_nop 7
    v_cmp_ge_u32_e32 vcc, 11, v4
    s_nop 7
    v_cndmask_b32_e32 v7, s29, v7, vcc
    s_nop 7
    v_and_b32 v4, 3, v4
    s_nop 7
    v_lshlrev_b32 v4, 3, v4
    s_nop 7
    v_bfe_i32 v4, v7, v4, 8
    s_nop 7
    v_cvt_f32_i32 v4, v4
    s_nop 7
    v_mul_f32 v4, v6, v4
    s_nop 7
    v_mul_f32 v4, v4, v5
    s_nop 7
    v_add_f32 v3, v3, v4
    s_nop 7
    s_add_u32 s17, s17, 4
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 16
    s_cbranch_scc1 .Lcolumn
    s_add_u32 s21, s21, 4
    s_cmp_lt_u32 s21, 8
    s_cbranch_scc1 .Lplane
    s_add_u32 s18, s18, 1
    s_cmp_lt_u32 s18, 8
    s_cbranch_scc1 .Lgroup
    s_add_u32 s15, s15, 136
    s_cmp_lt_u32 s17, s24
    s_cbranch_scc1 .Lblock
    buffer_store_dword v3, v2, s[8:11], 0 offen
    s_waitcnt_vscnt null, 0
.Lend:
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    s_endpgm
.size iq4_xs_matvec_gfx1151, .-iq4_xs_matvec_gfx1151
.rept 64
    s_code_end
.endr
