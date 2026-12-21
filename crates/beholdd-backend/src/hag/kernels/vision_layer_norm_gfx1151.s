// SPDX-License-Identifier: Apache-2.0
// One wave64 per row. SRD0: F32 input, SRD1: scale then bias, SRD2: output.
// All disjoint. Scalars [width=1..4608, 1]. Population variance, eps=1e-6f32.
// Each lane repeats both increasing-order F64 reductions. v[2:3] holds mean,
// v[4:5] variance then inverse stddev, v[6:7] scratch, v0 output byte offset.
// The final affine uses a rounded F32 normalized value and separate mul/add.
.text
.p2align 8
.globl vision_layer_norm_gfx1151
.type vision_layer_norm_gfx1151,@function
vision_layer_norm_gfx1151:
    s_version 0x2006
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc0 .Lend
    s_cmp_eq_u32 s12, 0
    s_cbranch_scc1 .Lend
    s_cmp_gt_u32 s12, 4608
    s_cbranch_scc1 .Lend
    s_cmp_eq_u32 s13, 1
    s_cbranch_scc0 .Lend
    s_lshl_b32 s16, s12, 2
    v_and_b32 v0, 0x3ff, v0
    s_nop 7
    v_lshlrev_b32 v0, 2, v0
    s_nop 7
    v_cmp_gt_u32_e32 vcc, s16, v0
    s_nop 7
    s_and_b64 exec, exec, vcc
    s_nop 7
    s_cbranch_execz .Lend
    v_mov_b32 v2, 0
    v_mov_b32 v3, 0
    s_mov_b32 s15, 0
.Lmean:
    buffer_load_dword v6, off, s[0:3], s15
    s_waitcnt vmcnt(0)
    v_cvt_f64_f32 v[6:7], v6
    s_nop 7
    v_add_f64 v[2:3], v[2:3], v[6:7]
    s_nop 7
    s_add_u32 s15, s15, 4
    s_cmp_lt_u32 s15, s16
    s_cbranch_scc1 .Lmean
    // Refine sum/width using its residual before subtracting close values.
    v_cvt_f64_u32 v[4:5], s12
    s_nop 7
    v_rcp_f64 v[6:7], v[4:5]
    s_nop 7
    v_mul_f64 v[6:7], v[2:3], v[6:7]
    s_nop 7
    v_fma_f64 v[2:3], -v[6:7], v[4:5], v[2:3]
    s_nop 7
    v_rcp_f64 v[4:5], v[4:5]
    s_nop 7
    v_fma_f64 v[2:3], v[2:3], v[4:5], v[6:7]
    s_nop 7
    v_mov_b32 v4, 0
    v_mov_b32 v5, 0
    s_mov_b32 s15, 0
.Lvariance:
    buffer_load_dword v6, off, s[0:3], s15
    s_waitcnt vmcnt(0)
    v_cvt_f64_f32 v[6:7], v6
    s_nop 7
    v_add_f64 v[6:7], v[6:7], -v[2:3]
    s_nop 7
    v_mul_f64 v[6:7], v[6:7], v[6:7]
    s_nop 7
    v_add_f64 v[4:5], v[4:5], v[6:7]
    s_nop 7
    s_add_u32 s15, s15, 4
    s_cmp_lt_u32 s15, s16
    s_cbranch_scc1 .Lvariance
    v_cvt_f64_u32 v[6:7], s12
    s_nop 7
    v_rcp_f64 v[6:7], v[6:7]
    s_nop 7
    v_mul_f64 v[4:5], v[4:5], v[6:7]
    s_nop 7
    v_mov_b32 v6, 0x358637bd
    s_nop 7
    v_cvt_f64_f32 v[6:7], v6
    s_nop 7
    v_add_f64 v[4:5], v[4:5], v[6:7]
    s_nop 7
    v_rsq_f64 v[4:5], v[4:5]
    s_nop 7
.Loutput:
    buffer_load_dword v6, v0, s[0:3], 0 offen
    buffer_load_dword v1, v0, s[4:7], 0 offen
    s_waitcnt vmcnt(0)
    v_cvt_f64_f32 v[6:7], v6
    s_nop 7
    v_add_f64 v[6:7], v[6:7], -v[2:3]
    s_nop 7
    v_mul_f64 v[6:7], v[6:7], v[4:5]
    s_nop 7
    v_cvt_f32_f64 v6, v[6:7]
    s_nop 7
    v_mul_f32 v6, v6, v1
    s_nop 7
    buffer_load_dword v1, v0, s[4:7], s16 offen
    s_waitcnt vmcnt(0)
    v_add_f32 v6, v6, v1
    s_nop 7
    buffer_store_dword v6, v0, s[8:11], 0 offen
    s_waitcnt_vscnt null, 0
    v_add_nc_u32 v0, 256, v0
    s_nop 7
    v_cmp_gt_u32_e32 vcc, s16, v0
    s_nop 7
    s_and_b64 exec, exec, vcc
    s_nop 7
    s_cbranch_execnz .Loutput
.Lend:
    s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    s_endpgm
.size vision_layer_norm_gfx1151, .-vision_layer_norm_gfx1151
.rept 64
    s_code_end
.endr
