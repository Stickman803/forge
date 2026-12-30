#pragma once
#include "kf_rdna2.cuh"
#include "kf_mixers.cuh"
namespace kf::lfm3 {
inline void launch_sconv_in_m1(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 6144, 2048, 1, 2, 4, 4, 8, 96, KF_FUSE_NONE><<<384, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_proj_2048_m1(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 2048, 2048, 1, 2, 4, 4, 8, 96, KF_FUSE_NONE><<<128, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_kv_512_m1(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 512, 2048, 1, 2, 4, 4, 2, 96, KF_FUSE_NONE><<<128, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_ffn_up_m1(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 7680, 2048, 1, 2, 4, 4, 8, 96, KF_FUSE_NONE><<<480, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_ffn_down_m1(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 2048, 7680, 1, 2, 3, 6, 8, 96, KF_FUSE_NONE><<<64, 192, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_head_128k_m1(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q6_K, 128000, 2048, 1, 2, 4, 4, 8, 96, KF_FUSE_NONE><<<8000, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_sconv_in_m8(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 6144, 2048, 8, 2, 4, 4, 8, 128, KF_FUSE_NONE><<<384, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_proj_2048_m8(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 2048, 2048, 8, 2, 4, 4, 8, 128, KF_FUSE_NONE><<<128, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_kv_512_m8(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 512, 2048, 8, 2, 4, 4, 2, 128, KF_FUSE_NONE><<<128, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_ffn_up_m8(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 7680, 2048, 8, 2, 4, 4, 8, 128, KF_FUSE_NONE><<<480, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_ffn_down_m8(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 2048, 7680, 8, 2, 3, 6, 8, 128, KF_FUSE_NONE><<<64, 192, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_attn_gate16_m1(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 16, 2048, 1, 2, 4, 4, 8, 96, KF_FUSE_NONE><<<1, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
inline void launch_attn_gate16_m8(const u8* W, const KF_Q81* Xq, const float* aux, float* part_buf, float* out, float eps, int n_valid, hipStream_t st) {
    (void)part_buf; (void)eps;
    kf_gemv_blk_dot4c<KF_Q4_0, 16, 2048, 8, 2, 4, 4, 1, 128, KF_FUSE_NONE><<<8, 128, 0, st>>>(W, (const u32*)Xq, aux, out, n_valid);
}
}
