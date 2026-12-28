// Auto-generated zero-LDS SGPR Q8_0 SoA64 GEMM loop (1893 instructions)
#define GFX906_Q8_SGPR_GEMM_ASM(acc) \
  asm volatile( \
    "s_waitcnt vmcnt(0) lgkmcnt(0)\n" \
    "buffer_load_dwordx4 v[12:15], %[woq], %[rw], %[sw] offen\n" \
    "buffer_load_dwordx4 v[16:19], %[woq], %[rw], %[sw] offen offset:1024\n" \
    "buffer_load_dwordx4 v[20:23], %[woq], %[rw], %[sw] offen offset:2176\n" \
    "buffer_load_dwordx4 v[24:27], %[woq], %[rw], %[sw] offen offset:3200\n" \
    "buffer_load_ushort v28, %[wod], %[rw], %[sw] offen\n" \
    "buffer_load_ushort v29, %[wod], %[rw], %[sw] offen offset:2176\n" \
    "s_mov_b32 %[oq], %[koq]\n" \
    "s_mov_b32 %[od], %[kod]\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "1:\n" \
    "s_waitcnt vmcnt(0)\n" \
    "v_cvt_f32_f16 v28, v28\n" \
    "v_cvt_f32_f16 v29, v29\n" \
    "s_add_u32 %[sw], %[sw], 0x1100\n" \
    "s_min_u32 %[sw], %[sw], %[swl]\n" \
    "buffer_load_dwordx4 v[30:33], %[woq], %[rw], %[sw] offen\n" \
    "buffer_load_dwordx4 v[34:37], %[woq], %[rw], %[sw] offen offset:1024\n" \
    "buffer_load_dwordx4 v[38:41], %[woq], %[rw], %[sw] offen offset:2176\n" \
    "buffer_load_dwordx4 v[42:45], %[woq], %[rw], %[sw] offen offset:3200\n" \
    "buffer_load_ushort v46, %[wod], %[rw], %[sw] offen\n" \
    "buffer_load_ushort v47, %[wod], %[rw], %[sw] offen offset:2176\n" \
    "v_add3_u32 v50, %[ptb], %[koq], 64\n" \
    "v_min_u32 v50, v50, %[ptm]\n" \
    "global_load_dword v9, v50, %[yq]\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v52, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v52, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v53, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v53, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v54, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v54, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v55, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v55, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v56, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v56, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v57, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v57, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v58, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v58, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v59, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v59, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v60, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v60, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v61, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v61, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v62, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v62, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v63, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v63, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v64, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v64, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v65, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v65, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v66, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v66, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v67, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v67, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v68, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v68, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v69, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v69, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v70, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v70, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v71, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v71, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v72, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v72, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v73, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v73, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v74, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v74, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v75, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v75, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v76, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v76, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v77, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v77, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v78, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v78, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v79, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v79, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s16, 0\n" \
    "v_dot4_i32_i8 v48, v13, s17, v48\n" \
    "v_dot4_i32_i8 v48, v14, s18, v48\n" \
    "v_dot4_i32_i8 v48, v15, s19, v48\n" \
    "v_dot4_i32_i8 v48, v16, s20, v48\n" \
    "v_dot4_i32_i8 v48, v17, s21, v48\n" \
    "v_dot4_i32_i8 v48, v18, s22, v48\n" \
    "v_dot4_i32_i8 v48, v19, s23, v48\n" \
    "v_dot4_i32_i8 v49, v20, s24, 0\n" \
    "v_dot4_i32_i8 v49, v21, s25, v49\n" \
    "v_dot4_i32_i8 v49, v22, s26, v49\n" \
    "v_dot4_i32_i8 v49, v23, s27, v49\n" \
    "v_dot4_i32_i8 v49, v24, s28, v49\n" \
    "v_dot4_i32_i8 v49, v25, s29, v49\n" \
    "v_dot4_i32_i8 v49, v26, s30, v49\n" \
    "v_dot4_i32_i8 v49, v27, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v28\n" \
    "v_fmac_f32 v80, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v29\n" \
    "v_fmac_f32 v80, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s36, 0\n" \
    "v_dot4_i32_i8 v48, v13, s37, v48\n" \
    "v_dot4_i32_i8 v48, v14, s38, v48\n" \
    "v_dot4_i32_i8 v48, v15, s39, v48\n" \
    "v_dot4_i32_i8 v48, v16, s40, v48\n" \
    "v_dot4_i32_i8 v48, v17, s41, v48\n" \
    "v_dot4_i32_i8 v48, v18, s42, v48\n" \
    "v_dot4_i32_i8 v48, v19, s43, v48\n" \
    "v_dot4_i32_i8 v49, v20, s44, 0\n" \
    "v_dot4_i32_i8 v49, v21, s45, v49\n" \
    "v_dot4_i32_i8 v49, v22, s46, v49\n" \
    "v_dot4_i32_i8 v49, v23, s47, v49\n" \
    "v_dot4_i32_i8 v49, v24, s48, v49\n" \
    "v_dot4_i32_i8 v49, v25, s49, v49\n" \
    "v_dot4_i32_i8 v49, v26, s50, v49\n" \
    "v_dot4_i32_i8 v49, v27, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v28\n" \
    "v_fmac_f32 v81, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v29\n" \
    "v_fmac_f32 v81, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_add_u32 %[koq], %[koq], 64\n" \
    "s_add_u32 %[oqm], %[oqm], 64\n" \
    "s_add_u32 %[kod], %[kod], 8\n" \
    "s_add_u32 %[odm], %[odm], 8\n" \
    "s_mov_b32 %[oq], %[koq]\n" \
    "s_mov_b32 %[od], %[kod]\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v12, s52, 0\n" \
    "v_dot4_i32_i8 v48, v13, s53, v48\n" \
    "v_dot4_i32_i8 v48, v14, s54, v48\n" \
    "v_dot4_i32_i8 v48, v15, s55, v48\n" \
    "v_dot4_i32_i8 v48, v16, s56, v48\n" \
    "v_dot4_i32_i8 v48, v17, s57, v48\n" \
    "v_dot4_i32_i8 v48, v18, s58, v48\n" \
    "v_dot4_i32_i8 v48, v19, s59, v48\n" \
    "v_dot4_i32_i8 v49, v20, s60, 0\n" \
    "v_dot4_i32_i8 v49, v21, s61, v49\n" \
    "v_dot4_i32_i8 v49, v22, s62, v49\n" \
    "v_dot4_i32_i8 v49, v23, s63, v49\n" \
    "v_dot4_i32_i8 v49, v24, s64, v49\n" \
    "v_dot4_i32_i8 v49, v25, s65, v49\n" \
    "v_dot4_i32_i8 v49, v26, s66, v49\n" \
    "v_dot4_i32_i8 v49, v27, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v28\n" \
    "v_fmac_f32 v82, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v29\n" \
    "v_fmac_f32 v82, v51, v49\n" \
    "v_dot4_i32_i8 v48, v12, s68, 0\n" \
    "v_dot4_i32_i8 v48, v13, s69, v48\n" \
    "v_dot4_i32_i8 v48, v14, s70, v48\n" \
    "v_dot4_i32_i8 v48, v15, s71, v48\n" \
    "v_dot4_i32_i8 v48, v16, s72, v48\n" \
    "v_dot4_i32_i8 v48, v17, s73, v48\n" \
    "v_dot4_i32_i8 v48, v18, s74, v48\n" \
    "v_dot4_i32_i8 v48, v19, s75, v48\n" \
    "v_dot4_i32_i8 v49, v20, s76, 0\n" \
    "v_dot4_i32_i8 v49, v21, s77, v49\n" \
    "v_dot4_i32_i8 v49, v22, s78, v49\n" \
    "v_dot4_i32_i8 v49, v23, s79, v49\n" \
    "v_dot4_i32_i8 v49, v24, s80, v49\n" \
    "v_dot4_i32_i8 v49, v25, s81, v49\n" \
    "v_dot4_i32_i8 v49, v26, s82, v49\n" \
    "v_dot4_i32_i8 v49, v27, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v28\n" \
    "v_fmac_f32 v83, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v29\n" \
    "v_fmac_f32 v83, v51, v49\n" \
    "s_waitcnt vmcnt(0)\n" \
    "v_cvt_f32_f16 v46, v46\n" \
    "v_cvt_f32_f16 v47, v47\n" \
    "s_add_u32 %[sw], %[sw], 0x1100\n" \
    "s_min_u32 %[sw], %[sw], %[swl]\n" \
    "buffer_load_dwordx4 v[12:15], %[woq], %[rw], %[sw] offen\n" \
    "buffer_load_dwordx4 v[16:19], %[woq], %[rw], %[sw] offen offset:1024\n" \
    "buffer_load_dwordx4 v[20:23], %[woq], %[rw], %[sw] offen offset:2176\n" \
    "buffer_load_dwordx4 v[24:27], %[woq], %[rw], %[sw] offen offset:3200\n" \
    "buffer_load_ushort v28, %[wod], %[rw], %[sw] offen\n" \
    "buffer_load_ushort v29, %[wod], %[rw], %[sw] offen offset:2176\n" \
    "v_add3_u32 v50, %[ptb], %[koq], 64\n" \
    "v_min_u32 v50, v50, %[ptm]\n" \
    "global_load_dword v9, v50, %[yq]\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v52, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v52, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v53, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v53, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v54, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v54, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v55, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v55, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v56, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v56, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v57, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v57, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v58, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v58, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v59, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v59, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v60, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v60, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v61, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v61, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v62, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v62, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v63, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v63, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v64, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v64, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v65, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v65, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v66, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v66, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v67, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v67, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v68, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v68, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v69, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v69, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v70, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v70, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v71, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v71, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v72, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v72, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v73, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v73, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v74, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v74, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v75, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v75, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v76, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v76, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v77, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v77, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v78, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v78, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v79, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v79, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_load_dwordx16 s[52:67], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[88:89], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[68:83], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[90:91], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "v_dot4_i32_i8 v48, v30, s16, 0\n" \
    "v_dot4_i32_i8 v48, v31, s17, v48\n" \
    "v_dot4_i32_i8 v48, v32, s18, v48\n" \
    "v_dot4_i32_i8 v48, v33, s19, v48\n" \
    "v_dot4_i32_i8 v48, v34, s20, v48\n" \
    "v_dot4_i32_i8 v48, v35, s21, v48\n" \
    "v_dot4_i32_i8 v48, v36, s22, v48\n" \
    "v_dot4_i32_i8 v48, v37, s23, v48\n" \
    "v_dot4_i32_i8 v49, v38, s24, 0\n" \
    "v_dot4_i32_i8 v49, v39, s25, v49\n" \
    "v_dot4_i32_i8 v49, v40, s26, v49\n" \
    "v_dot4_i32_i8 v49, v41, s27, v49\n" \
    "v_dot4_i32_i8 v49, v42, s28, v49\n" \
    "v_dot4_i32_i8 v49, v43, s29, v49\n" \
    "v_dot4_i32_i8 v49, v44, s30, v49\n" \
    "v_dot4_i32_i8 v49, v45, s31, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s84, v46\n" \
    "v_fmac_f32 v80, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s85, v47\n" \
    "v_fmac_f32 v80, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s36, 0\n" \
    "v_dot4_i32_i8 v48, v31, s37, v48\n" \
    "v_dot4_i32_i8 v48, v32, s38, v48\n" \
    "v_dot4_i32_i8 v48, v33, s39, v48\n" \
    "v_dot4_i32_i8 v48, v34, s40, v48\n" \
    "v_dot4_i32_i8 v48, v35, s41, v48\n" \
    "v_dot4_i32_i8 v48, v36, s42, v48\n" \
    "v_dot4_i32_i8 v48, v37, s43, v48\n" \
    "v_dot4_i32_i8 v49, v38, s44, 0\n" \
    "v_dot4_i32_i8 v49, v39, s45, v49\n" \
    "v_dot4_i32_i8 v49, v40, s46, v49\n" \
    "v_dot4_i32_i8 v49, v41, s47, v49\n" \
    "v_dot4_i32_i8 v49, v42, s48, v49\n" \
    "v_dot4_i32_i8 v49, v43, s49, v49\n" \
    "v_dot4_i32_i8 v49, v44, s50, v49\n" \
    "v_dot4_i32_i8 v49, v45, s51, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s86, v46\n" \
    "v_fmac_f32 v81, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s87, v47\n" \
    "v_fmac_f32 v81, v51, v49\n" \
    "s_waitcnt lgkmcnt(0)\n" \
    "s_add_u32 %[koq], %[koq], 64\n" \
    "s_add_u32 %[oqm], %[oqm], 64\n" \
    "s_add_u32 %[kod], %[kod], 8\n" \
    "s_add_u32 %[odm], %[odm], 8\n" \
    "s_mov_b32 %[oq], %[koq]\n" \
    "s_mov_b32 %[od], %[kod]\n" \
    "s_cmp_eq_u32 %[cnt], 2\n" \
    "s_cbranch_scc1 2f\n" \
    "s_load_dwordx16 s[16:31], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[84:85], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "s_load_dwordx16 s[36:51], %[yq], %[oq]\n" \
    "s_load_dwordx2 s[86:87], %[yd], %[od]\n" \
    "s_add_u32 %[oq], %[oq], %[kq]\n" \
    "s_min_u32 %[oq], %[oq], %[oqm]\n" \
    "s_add_u32 %[od], %[od], %[kd]\n" \
    "s_min_u32 %[od], %[od], %[odm]\n" \
    "2:\n" \
    "v_dot4_i32_i8 v48, v30, s52, 0\n" \
    "v_dot4_i32_i8 v48, v31, s53, v48\n" \
    "v_dot4_i32_i8 v48, v32, s54, v48\n" \
    "v_dot4_i32_i8 v48, v33, s55, v48\n" \
    "v_dot4_i32_i8 v48, v34, s56, v48\n" \
    "v_dot4_i32_i8 v48, v35, s57, v48\n" \
    "v_dot4_i32_i8 v48, v36, s58, v48\n" \
    "v_dot4_i32_i8 v48, v37, s59, v48\n" \
    "v_dot4_i32_i8 v49, v38, s60, 0\n" \
    "v_dot4_i32_i8 v49, v39, s61, v49\n" \
    "v_dot4_i32_i8 v49, v40, s62, v49\n" \
    "v_dot4_i32_i8 v49, v41, s63, v49\n" \
    "v_dot4_i32_i8 v49, v42, s64, v49\n" \
    "v_dot4_i32_i8 v49, v43, s65, v49\n" \
    "v_dot4_i32_i8 v49, v44, s66, v49\n" \
    "v_dot4_i32_i8 v49, v45, s67, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s88, v46\n" \
    "v_fmac_f32 v82, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s89, v47\n" \
    "v_fmac_f32 v82, v51, v49\n" \
    "v_dot4_i32_i8 v48, v30, s68, 0\n" \
    "v_dot4_i32_i8 v48, v31, s69, v48\n" \
    "v_dot4_i32_i8 v48, v32, s70, v48\n" \
    "v_dot4_i32_i8 v48, v33, s71, v48\n" \
    "v_dot4_i32_i8 v48, v34, s72, v48\n" \
    "v_dot4_i32_i8 v48, v35, s73, v48\n" \
    "v_dot4_i32_i8 v48, v36, s74, v48\n" \
    "v_dot4_i32_i8 v48, v37, s75, v48\n" \
    "v_dot4_i32_i8 v49, v38, s76, 0\n" \
    "v_dot4_i32_i8 v49, v39, s77, v49\n" \
    "v_dot4_i32_i8 v49, v40, s78, v49\n" \
    "v_dot4_i32_i8 v49, v41, s79, v49\n" \
    "v_dot4_i32_i8 v49, v42, s80, v49\n" \
    "v_dot4_i32_i8 v49, v43, s81, v49\n" \
    "v_dot4_i32_i8 v49, v44, s82, v49\n" \
    "v_dot4_i32_i8 v49, v45, s83, v49\n" \
    "v_cvt_f32_i32 v48, v48\n" \
    "v_mul_f32 v50, s90, v46\n" \
    "v_fmac_f32 v83, v50, v48\n" \
    "v_cvt_f32_i32 v49, v49\n" \
    "v_mul_f32 v51, s91, v47\n" \
    "v_fmac_f32 v83, v51, v49\n" \
    "s_sub_u32 %[cnt], %[cnt], 2\n" \
    "s_cmp_lg_u32 %[cnt], 0\n" \
    "s_cbranch_scc1 1b\n" \
    "s_waitcnt vmcnt(0) lgkmcnt(0)\n" \
    : "+{v52}"(acc[0]), "+{v53}"(acc[1]), "+{v54}"(acc[2]), "+{v55}"(acc[3]), "+{v56}"(acc[4]), "+{v57}"(acc[5]), "+{v58}"(acc[6]), "+{v59}"(acc[7]), "+{v60}"(acc[8]), "+{v61}"(acc[9]), "+{v62}"(acc[10]), "+{v63}"(acc[11]), "+{v64}"(acc[12]), "+{v65}"(acc[13]), "+{v66}"(acc[14]), "+{v67}"(acc[15]), "+{v68}"(acc[16]), "+{v69}"(acc[17]), "+{v70}"(acc[18]), "+{v71}"(acc[19]), "+{v72}"(acc[20]), "+{v73}"(acc[21]), "+{v74}"(acc[22]), "+{v75}"(acc[23]), "+{v76}"(acc[24]), "+{v77}"(acc[25]), "+{v78}"(acc[26]), "+{v79}"(acc[27]), "+{v80}"(acc[28]), "+{v81}"(acc[29]), "+{v82}"(acc[30]), "+{v83}"(acc[31]), \
      [sw] "+&s"(sw), [cnt] "+&s"(cnt), [koq] "+&s"(koq), [kod] "+&s"(kod), [oqm] "+&s"(oqm), [odm] "+&s"(odm), [oq] "=&s"(oq), [od] "=&s"(od) \
    : [woq] "v"(woq), [wod] "v"(wod), [rw] "s"(rw), [swl] "s"(swl), [kq] "s"(kq), [kd] "s"(kd), [yq] "s"(yq), [yd] "s"(yd), [ptb] "v"(ptb), [ptm] "v"(ptm) \
    : "v9", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", \
      "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61", "s62", "s63", "s64", "s65", "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79", "s80", "s81", "s82", "s83", "s84", "s85", "s86", "s87", "s88", "s89", "s90", "s91", "scc", "memory")
