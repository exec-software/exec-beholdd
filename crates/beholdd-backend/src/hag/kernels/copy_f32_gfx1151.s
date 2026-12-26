// SPDX-License-Identifier: Apache-2.0
// GFX1151 wave64 copy for the Qwen3-VL resident feature handoff.
// Disjoint exact SRDs: unused four-byte dummy, source, destination.
// s12 = words (1..4096), s13 = 1. The copy is integer load/store only:
// signed zero, subnormals and all NaN payload bits survive unchanged.
.text
.p2align 8
.globl copy_f32_gfx1151
.type copy_f32_gfx1151,@function
copy_f32_gfx1151:
    s_version 0x2006
    s_cmp_gt_u32 s14, 63
    s_cbranch_scc1 .Lend
    s_sub_u32 s15, s12, 1
    s_cmp_gt_u32 s15, 4095
    s_cbranch_scc1 .Lend
    s_cmp_eq_u32 s13, 1
    s_cbranch_scc0 .Lend
    s_cmp_eq_u32 s2, 4
    s_cbranch_scc0 .Lend
    s_lshl_b32 s15, s12, 2
    s_cmp_eq_u32 s6, s15
    s_cbranch_scc0 .Lend
    s_cmp_eq_u32 s10, s15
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
    buffer_load_dword v1, v0, s[4:7], 0 offen
    s_waitcnt vmcnt(0)
    buffer_store_dword v1, v0, s[8:11], 0 offen
    s_waitcnt_vscnt null, 0
.Lend:
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    s_endpgm
.size copy_f32_gfx1151, .-copy_f32_gfx1151
.rept 64
    s_code_end
.endr
