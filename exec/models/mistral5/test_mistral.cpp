#include "../../../forge_paths.hpp"
#include "mistral_kernels.cuh"
#include "cpu_cold_pool.hpp"
#include "../../relay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

using namespace forge;
using namespace forge::mistral;
using namespace forge::mistral::ops;
using forge::ops::kNotHeld;
using forge::ops::k_plan;
using forge::ops::k_plane_down;
using forge::ops::k_plane_up;
using forge::ops::k_route;
using forge::ops::plane_up_jobs;
using forge::ops::Score;

namespace {

struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
    uint32_t u() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 16);
    }
    int below(int n) { return (int) (u() % (uint32_t) n); }
    float f() { return (float) (u() & 0xFFFFFFu) / 16777216.f; }
    float n() {
        const double a = f() + 1e-9, b = f();
        return (float) (std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b));
    }
};

Rng g_rng;
int g_bad = 0;

void check_ok(const char* name, bool ok, const std::string& info = "") {
    if (!ok) ++g_bad;
    std::printf("%s %-52s %s\n", ok ? "ok  " : "FAIL", name, info.c_str());
    std::fflush(stdout);
}

void check_err(const char* name, double got_err, double limit, const std::string& info = "") {
    const bool ok = std::isfinite(got_err) && got_err <= limit;
    if (!ok) ++g_bad;
    std::printf("%s %-52s err=%.3g (limit %.3g) %s\n", ok ? "ok  " : "FAIL", name, got_err, limit, info.c_str());
    std::fflush(stdout);
}

double rel_err(const std::vector<float>& got, const std::vector<double>& want) {
    double top = 0.0, worst = 0.0;
    for (double w : want) top = std::max(top, std::fabs(w));
    top = std::max(top, 1e-12);
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        worst = std::max(worst, std::fabs((double) got[i] - want[i]) / top);
    }
    return worst;
}

u32 f32_to_bf16(float f) {
    u32 u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

float bf16_to_f32(u32 h) {
    u32 u = h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float e4m3_ref(uint8_t c) {
    const int E = (c >> 3) & 15, M = c & 7;
    const float mag = E == 0 ? (float) M * 0.001953125f : std::ldexp((float) (8 + M), E - 10);
    return (c & 0x80) ? -mag : mag;
}

double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
double sigm_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double sqrelu_d(double v, double c) {
    if (v <= 0.0) return 0.0;
    const double t = c > 0.0 ? c * std::tanh(v / c) : v;
    return t * t;
}

void make_mxfp4_expert(std::vector<uint8_t>& pa, std::vector<uint8_t>& pb,
                       std::vector<double>& wu, std::vector<double>& wd,
                       bool both_decode = true) {
    using F = forge::bitplane::Mxfp4;
    using S = M5ExpertShape;
    pa.assign(S::A_BYTES, 0);
    pb.assign(S::B_BYTES, 0);

    auto fill_mat = [&](size_t weights, uint8_t* a_dst, uint8_t* b_dst, uint8_t* aux_dst, int8_t* lev_dst, std::vector<double>& wout) {
        std::vector<uint8_t> codes(weights / 2), side(weights / 32);
        for (uint8_t& c : codes) c = (uint8_t) g_rng.u();
        for (uint8_t& sc : side) sc = (uint8_t) (119 + g_rng.below(4));
        const bitplane::Source src = bitplane::separate<F>(codes.data(), side.data());
        bitplane::split<F>(src, weights, a_dst, b_dst, aux_dst);
        bitplane::find_levels<F>(a_dst, b_dst, aux_dst, weights, lev_dst);
        wout.resize(weights);
        for (size_t s = 0; s < weights / 128; ++s) {
            alignas(16) float sc[4];
            _mm_store_ps(sc, F::scale(aux_dst, s));
            for (int k = 0; k < 4; ++k)
                for (int i = 0; i < 32; ++i) {
                    const int ca = (a_dst[s * 32 + i] >> (2 * k)) & 3;
                    const int cb = (b_dst[s * 32 + i] >> (2 * k)) & 3;
                    wout[s * 128 + k * 32 + i] = (double) (both_decode ? F::book[ca * 4 + cb] : lev_dst[ca]) * sc[k] / F::unit;
                }
        }
    };
    fill_mat((size_t) S::UP * S::DIM, pa.data(), pb.data(), pa.data() + S::AUX_AT, (int8_t*) pa.data() + S::LEVELS_AT, wu);
    fill_mat((size_t) S::DIM * S::HID, pa.data() + S::UP_CODES, pb.data() + S::UP_CODES, pa.data() + S::AUX_AT + S::pad(S::UP_AUX), (int8_t*) pa.data() + S::LEVELS_AT + 4, wd);
}

void test_wide_residual_and_norms() {
    constexpr int D = 256, T = 3;
    std::vector<float> x0(T * D), u(T * D), u2(T * D), g0(D), g1(D), b1(D);
    for (float& v : x0) v = g_rng.n();
    for (float& v : u) v = g_rng.n() * 0.5f;
    for (float& v : u2) v = g_rng.n() * 0.3f;
    for (float& v : g0) v = 0.7f + 0.6f * g_rng.f();
    for (float& v : g1) v = 0.7f + 0.6f * g_rng.f();
    for (float& v : b1) v = 0.2f * g_rng.n();

    std::vector<float> R(T * 3 * D), o0(T * D), o1(T * D), rms_o(T * D), ln_o(T * D);
    lanes::run(T, 256, [&] { k_rinit_m5(R.data(), x0.data(), D, T); }, 11);
    const float w[3] = {0.9f, 1.1f, 0.8f}, gam[3] = {0.99f, 0.98f, 0.97f};
    lanes::run(T, 256, [&] { k_write_m5(R.data(), u.data(), u2.data(), w[0], w[1], w[2], gam[0], gam[1], gam[2], D, T, 1); }, 12);
    const float a0[3] = {0.4f, 0.5f, 0.6f}, a1[3] = {0.2f, 0.7f, 0.3f};
    lanes::run(T, 256, [&] { k_read_m5(R.data(), o0.data(), g0.data(), o1.data(), g1.data(), a0[0], a0[1], a0[2], a1[0], a1[1], a1[2], D, T, 1, kNormEps); }, 13);
    lanes::run(T, 256, [&] { k_rms_m5(o0.data(), rms_o.data(), g1.data(), D, T, D, D, kNormEps); }, 14);
    lanes::run(T, 256, [&] { k_ln_m5(o0.data(), ln_o.data(), g1.data(), b1.data(), D, T, D, D, kIdxEps); }, 15);

    std::vector<double> w0(T * D), w1(T * D), wrms(T * D), wln(T * D);
    for (int t = 0; t < T; ++t) {
        double ss0 = 0.0, ss1 = 0.0;
        std::vector<double> r0(D), r1(D);
        for (int d = 0; d < D; ++d) {
            double s[3];
            for (int k = 0; k < 3; ++k) s[k] = gam[k] * x0[t * D + d] + w[k] * (u[t * D + d] + u2[t * D + d]);
            r0[d] = a0[0] * s[0] + a0[1] * s[1] + a0[2] * s[2];
            r1[d] = a1[0] * s[0] + a1[1] * s[1] + a1[2] * s[2];
            ss0 += r0[d] * r0[d];
            ss1 += r1[d] * r1[d];
        }
        const double inv0 = 1.0 / std::sqrt(ss0 / D + kNormEps), inv1 = 1.0 / std::sqrt(ss1 / D + kNormEps);
        double ssr = 0.0, mu = 0.0;
        for (int d = 0; d < D; ++d) {
            w0[t * D + d] = r0[d] * inv0 * g0[d];
            w1[t * D + d] = r1[d] * inv1 * g1[d];
            ssr += w0[t * D + d] * w0[t * D + d];
            mu += w0[t * D + d];
        }
        mu /= D;
        double var = 0.0;
        for (int d = 0; d < D; ++d) var += (w0[t * D + d] - mu) * (w0[t * D + d] - mu);
        const double ir = 1.0 / std::sqrt(ssr / D + kNormEps), il = 1.0 / std::sqrt(var / D + kIdxEps);
        for (int d = 0; d < D; ++d) {
            wrms[t * D + d] = w0[t * D + d] * ir * g1[d];
            wln[t * D + d] = (w0[t * D + d] - mu) * il * g1[d] + b1[d];
        }
    }
    check_err("wide residual dual read o0", rel_err(o0, w0), 2e-6);
    check_err("wide residual dual read o1", rel_err(o1, w1), 2e-6);
    check_err("rms norm", rel_err(rms_o, wrms), 2e-6);
    check_err("layer norm (indexer)", rel_err(ln_o, wln), 2e-6);
}

void test_gemv_bf16_and_fp8() {
    constexpr int R = 64, C = 256, T = 3;
    std::vector<u32> wb(R * C / 2), wf(R * C / 4), sf(R * C / 128);
    std::vector<float> x(T * C), yb(T * R), yf(T * R);
    std::vector<double> wref_b(R * C), wref_f(R * C);
    for (float& v : x) v = g_rng.n();
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; c += 2) {
            const u32 h0 = f32_to_bf16(g_rng.n() * 0.2f), h1 = f32_to_bf16(g_rng.n() * 0.2f);
            wb[r * (C / 2) + c / 2] = h0 | (h1 << 16);
            wref_b[r * C + c] = bf16_to_f32(h0);
            wref_b[r * C + c + 1] = bf16_to_f32(h1);
        }
        uint8_t* sp = (uint8_t*) sf.data() + r * (C / 32);
        for (int b = 0; b < C / 32; ++b) {
            const int ex = -12 + g_rng.below(4);
            sp[b] = (uint8_t) (int8_t) ex;
            const double sc = std::ldexp(1.0, ex);
            for (int i = 0; i < 32; ++i) {
                uint8_t c8 = (uint8_t) g_rng.below(256);
                if ((c8 & 0x7F) == 0x7F) c8 = 0;
                ((uint8_t*) wf.data())[r * C + b * 32 + i] = c8;
                wref_f[r * C + b * 32 + i] = (double) e4m3_ref(c8) * sc;
            }
        }
    }
    lanes::run(R / 4, 128, [&] { k_gemv_bf16_m5(wb.data(), x.data(), yb.data(), R, C, T, C, R, 0); }, 21);
    lanes::run(R / 4, 128, [&] { k_gemv_fp8_m5(wf.data(), sf.data(), x.data(), yf.data(), R, C, T, C, R, 0, 1, kRelu2Clamp); }, 22);
    std::vector<double> ref_b(T * R), ref_f(T * R);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < R; ++r) {
            double sb = 0.0, sf_ = 0.0;
            for (int c = 0; c < C; ++c) {
                sb += wref_b[r * C + c] * x[t * C + c];
                sf_ += wref_f[r * C + c] * x[t * C + c];
            }
            ref_b[t * R + r] = sb;
            ref_f[t * R + r] = sqrelu_d(sf_, kRelu2Clamp);
        }
    check_err("gemv BF16", rel_err(yb, ref_b), 2e-6);
    check_err("gemv FP8 E4M3+UE8M0 + clamped ReLU^2", rel_err(yf, ref_f), 3e-6);
}

void test_gdp3() {
    constexpr int NH = 2, T = 4, QD = 128, VD = 64, STEPS = 3;
    constexpr int ELEMS = QD + STEPS * QD + STEPS * VD, ROWS = ELEMS + VD + STEPS + 1;
    std::vector<float> proj(T * NH * ROWS), cw(NH * ELEMS * 4), Hin(NH * ELEMS * 4), Sin(NH * VD * QD);
    std::vector<float> Hout(NH * ELEMS * 4), Sout(NH * VD * QD), alog(NH), dtb(NH), onorm(NH * VD), out(T * NH * VD);
    for (float& v : proj) v = g_rng.n() * 0.4f;
    for (float& v : cw) v = g_rng.n() * 0.3f;
    for (float& v : Hin) v = g_rng.n() * 0.2f;
    for (float& v : Sin) v = g_rng.n() * 0.1f;
    for (float& v : alog) v = -2.0f + g_rng.f();
    for (float& v : dtb) v = g_rng.n() * 0.2f;
    for (float& v : onorm) v = 0.7f + 0.6f * g_rng.f();

    lanes::run(NH, 256, [&] {
        k_gdp_m5<QD, VD, STEPS>(proj.data(), cw.data(), Hin.data(), Sin.data(), Hout.data(), Sout.data(), alog.data(), dtb.data(), onorm.data(), out.data(), NH, T, NH * ROWS, NH * VD, 0, kNormEps);
    }, 31);

    std::vector<double> wout(T * NH * VD), wS(NH * VD * QD);
    for (int h = 0; h < NH; ++h) {
        std::vector<double> S(VD * QD), H(ELEMS * 4);
        for (int i = 0; i < VD * QD; ++i) S[i] = Sin[h * VD * QD + i];
        for (int i = 0; i < ELEMS * 4; ++i) H[i] = Hin[h * ELEMS * 4 + i];
        for (int t = 0; t < T; ++t) {
            const float* pr = proj.data() + t * NH * ROWS;
            std::vector<double> vec(ELEMS);
            for (int e = 0; e < ELEMS; ++e) {
                const double raw = e < QD ? pr[h * QD + e]
                                 : e < QD + STEPS * QD ? pr[NH * QD + h * STEPS * QD + (e - QD)]
                                 : pr[NH * (QD + STEPS * QD) + h * STEPS * VD + (e - QD - STEPS * QD)];
                const double* c = nullptr;
                (void) c;
                const size_t at = (size_t) (h * ELEMS + e) * 4;
                const double conv = cw[at] * H[e * 4] + cw[at + 1] * H[e * 4 + 1] + cw[at + 2] * H[e * 4 + 2] + cw[at + 3] * raw;
                vec[e] = silu_d(conv);
                H[e * 4] = H[e * 4 + 1];
                H[e * 4 + 1] = H[e * 4 + 2];
                H[e * 4 + 2] = raw;
                H[e * 4 + 3] = 0.0;
            }
            auto l2inv = [&](int base) {
                double ss = 0.0;
                for (int i = 0; i < QD; ++i) ss += vec[base + i] * vec[base + i];
                return 1.0 / std::sqrt(ss + 1e-6);
            };
            const double qi = l2inv(0) / std::sqrt((double) QD);
            const double decay_in = pr[NH * (ROWS - 1) + h] + dtb[h];
            const double sp = decay_in > 20.0 ? decay_in : std::log1p(std::exp(decay_in));
            const double g = std::exp(-std::exp((double) alog[h]) * sp);
            for (double& v : S) v *= g;
            for (int u = 0; u < STEPS; ++u) {
                const double ki = l2inv(QD + u * QD);
                const double beta = sigm_d(pr[NH * (ELEMS + VD) + h * STEPS + u]);
                for (int j = 0; j < VD; ++j) {
                    double vp = 0.0;
                    for (int i = 0; i < QD; ++i) vp += S[j * QD + i] * (vec[QD + u * QD + i] * ki);
                    const double diff = (vec[QD + STEPS * QD + u * VD + j] - vp) * beta;
                    for (int i = 0; i < QD; ++i) S[j * QD + i] += (vec[QD + u * QD + i] * ki) * diff;
                }
            }
            std::vector<double> gt(VD);
            double ss = 0.0;
            for (int j = 0; j < VD; ++j) {
                double o = 0.0;
                for (int i = 0; i < QD; ++i) o += S[j * QD + i] * (vec[i] * qi);
                gt[j] = o * silu_d(pr[NH * ELEMS + h * VD + j]);
                ss += gt[j] * gt[j];
            }
            const double gi = 1.0 / std::sqrt(ss / VD + kNormEps);
            for (int j = 0; j < VD; ++j) wout[(t * NH + h) * VD + j] = gt[j] * gi * onorm[h * VD + j];
        }
        for (int i = 0; i < VD * QD; ++i) wS[h * VD * QD + i] = S[i];
    }
    check_err("GDP-3 mixer output (T=4, 2 heads)", rel_err(out, wout), 1e-5);
    check_err("GDP-3 recurrent state", rel_err(Sout, wS), 1e-5);
}

void test_dsa_attention() {
    constexpr int T = 2, POS0 = 2050, CAP = 2064, TOPK = 2048;
    constexpr int N_TOTAL = POS0 + T;
    std::vector<float> q(T * 4096), kv(T * 512), iqv(T * 512), ikwv(T * 132), scores(T * CAP), out(T * 4096);
    std::vector<u32> K(CAP * 128), V(CAP * 128), IK(CAP * 64);
    std::vector<int> sel(T * TOPK), nsel(T);
    for (int p = 0; p < POS0; ++p) {
        for (int d = 0; d < 256; d += 2) {
            K[p * 128 + d / 2] = f32_to_bf16(g_rng.n() * 0.4f) | (f32_to_bf16(g_rng.n() * 0.4f) << 16);
            V[p * 128 + d / 2] = f32_to_bf16(g_rng.n() * 0.4f) | (f32_to_bf16(g_rng.n() * 0.4f) << 16);
        }
        for (int d = 0; d < 128; d += 2) {
            IK[p * 64 + d / 2] = f32_to_bf16(g_rng.n() * 0.4f) | (f32_to_bf16(g_rng.n() * 0.4f) << 16);
        }
    }
    for (float& v : q) v = g_rng.n() * 0.3f;
    for (float& v : kv) v = g_rng.n() * 0.3f;
    for (float& v : iqv) v = g_rng.n() * 0.3f;
    for (float& v : ikwv) v = g_rng.n() * 0.3f;

    lanes::run(T, 256, [&] { k_kvstore_m5(kv.data(), ikwv.data(), K.data(), V.data(), IK.data(), T, POS0, 512, 132, kHeadDim, kIdxDim); }, 41);
    const int gx = (N_TOTAL + 255) / 256;
    lanes::run(T * gx, 256, [&] { k_idx_score_m5(iqv.data(), ikwv.data() + 128, IK.data(), scores.data(), T, 0, POS0, 512, 132, CAP, gx, kIdxWScale); }, 42);
    lanes::run(T, 256, [&] { k_idx_select_m5(scores.data(), sel.data(), nsel.data(), T, 0, POS0, CAP, TOPK); }, 43);
    lanes::run(T * kAttnHeads, 256, [&] { k_attn_m5(q.data(), K.data(), V.data(), sel.data(), nsel.data(), out.data(), T, 0, 4096, 4096, TOPK, kAttnHeads, kAttnScale); }, 44);

    std::vector<double> wout(T * 4096);
    int sel_mismatch = 0;
    for (int y = 0; y < T; ++y) {
        const int n = POS0 + y + 1;
        std::vector<std::pair<float, int>> sc(n);
        for (int jp = 0; jp < n; ++jp) {
            double s = 0.0;
            for (int hh = 0; hh < 4; ++hh) {
                double d = 0.0;
                for (int c = 0; c < 64; ++c) {
                    const u32 pk = IK[jp * 64 + c];
                    d += iqv[y * 512 + hh * 128 + c * 2] * bf16_to_f32(pk & 0xFFFFu);
                    d += iqv[y * 512 + hh * 128 + c * 2 + 1] * bf16_to_f32(pk >> 16);
                }
                if (d > 0.0) s += (ikwv[y * 132 + 128 + hh] * kIdxWScale) * d;
            }
            sc[jp] = {(float) s, jp};
        }
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int> want_set(TOPK), got_set(TOPK);
        for (int i = 0; i < TOPK; ++i) {
            want_set[i] = sc[i].second;
            got_set[i] = sel[y * TOPK + i];
        }
        std::sort(want_set.begin(), want_set.end());
        std::sort(got_set.begin(), got_set.end());
        for (int i = 0; i < TOPK; ++i) sel_mismatch += (want_set[i] != got_set[i]);

        for (int h = 0; h < kAttnHeads; ++h) {
            std::vector<double> lg(TOPK);
            double mx = -1e30;
            for (int s = 0; s < TOPK; ++s) {
                const int jp = sel[y * TOPK + s];
                double d = 0.0;
                for (int c = 0; c < 128; ++c) {
                    const u32 pk = K[jp * 128 + c];
                    d += q[y * 4096 + h * 256 + c * 2] * bf16_to_f32(pk & 0xFFFFu);
                    d += q[y * 4096 + h * 256 + c * 2 + 1] * bf16_to_f32(pk >> 16);
                }
                lg[s] = d * kAttnScale;
                mx = std::max(mx, lg[s]);
            }
            double den = 0.0;
            for (int s = 0; s < TOPK; ++s) {
                lg[s] = std::exp(lg[s] - mx);
                den += lg[s];
            }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (int s = 0; s < TOPK; ++s) {
                    const int jp = sel[y * TOPK + s];
                    const u32 pk = V[jp * 128 + d / 2];
                    const float vf = bf16_to_f32((d & 1) ? (pk >> 16) : (pk & 0xFFFFu));
                    acc += lg[s] * vf;
                }
                wout[y * 4096 + h * 256 + d] = acc / den;
            }
        }
    }
    check_ok("DSA indexer top-2048 selection (n=2052)", sel_mismatch == 0 && nsel[0] == TOPK && nsel[1] == TOPK,
             "mismatch=" + std::to_string(sel_mismatch));
    check_err("DSA sparse attention output (n=2052)", rel_err(out, wout), 3e-6);
}

void test_hybrid_gpu_cpu_moe_parity() {
    using S = M5ExpertShape;
    constexpr int B = 4, NE = kExperts, K = kTopK, MAXC = B * K;
    const bool vnni = CpuColdExpertPool<S>::has_avxvnni();
    check_ok("CPU AVX-VNNI hardware present", vnni, vnni ? "cpuid 7.1 EAX[4]=1" : "fallback AVX2");

    std::vector<float> logits(B * NE), xs(B, 1.0f), bias(NE), weight(MAXC), lat(B * kLatent);
    std::vector<u32> pick(MAXC);
    for (float& v : logits) v = g_rng.n() * 1.5f;
    for (float& v : bias) v = g_rng.n() * 0.2f;
    for (float& v : lat) v = g_rng.n() * 0.5f;

    lanes::run(B, 32, [&] { k_route<NE, K, 1, B, Score::Sigmoid>(logits.data(), xs.data(), bias.data(), pick.data(), weight.data()); }, 51);

    std::map<int, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> exp_bytes;
    std::map<int, std::pair<std::vector<double>, std::vector<double>>> exp_truth;
    std::vector<int> unique_e;
    for (u32 e : pick) unique_e.push_back((int) e);
    std::sort(unique_e.begin(), unique_e.end());
    unique_e.erase(std::unique(unique_e.begin(), unique_e.end()), unique_e.end());

    // Partition unique picked experts across hub GPU, twin GPU, and CPU AVX-VNNI cold pool!
    std::vector<u32> where_hub(NE * 2, kNotHeld), where_twin(NE * 2, kNotHeld);
    std::vector<uint8_t> gpu_held(NE, 0);
    std::vector<uint8_t> pool_ha, pool_hb, pool_ta, pool_tb;
    u32 sh = 0, st = 0;
    CpuColdExpertPool<S> cpu(NE, 4);
    int n_hub = 0, n_twin = 0, n_cpu = 0;
    for (size_t idx = 0; idx < unique_e.size(); ++idx) {
        const int e = unique_e[idx];
        auto& [pa, pb] = exp_bytes[e];
        auto& [wu, wd] = exp_truth[e];
        make_mxfp4_expert(pa, pb, wu, wd, true);
        if (idx % 3 == 0) {
            where_hub[e * 2] = sh;
            where_hub[e * 2 + 1] = sh;
            pool_ha.insert(pool_ha.end(), pa.begin(), pa.end());
            pool_hb.insert(pool_hb.end(), pb.begin(), pb.end());
            gpu_held[e] = 1;
            ++sh;
            ++n_hub;
        } else if (idx % 3 == 1) {
            where_twin[e * 2] = st;
            where_twin[e * 2 + 1] = st;
            pool_ta.insert(pool_ta.end(), pa.begin(), pa.end());
            pool_tb.insert(pool_tb.end(), pb.begin(), pb.end());
            gpu_held[e] = 1;
            ++st;
            ++n_twin;
        } else {
            cpu.register_direct(e, pa.data(), pb.data(), true);
            ++n_cpu;
        }
    }

    auto run_gpu_side = [&](const std::vector<u32>& where, const std::vector<uint8_t>& pa, const std::vector<uint8_t>& pb, std::vector<float>& out) {
        out.assign(B * kLatent, 0.f);
        if (pa.empty()) return;
        std::vector<PlanHead> head(1);
        std::vector<PlaneCall> calls(NE);
        std::vector<u32> cold(NE * 2), XF(kLatent / 4 * B), HF(MAXC * B * kExpHidden / 4);
        std::vector<float> gain(MAXC * B), xs_sum(kLatent / 32 * B), xn(B), exp_hid(MAXC * B * kExpHidden), hs(MAXC * B * kExpHidden / 32), hn(MAXC * B);
        lanes::run(1, 32, [&] { k_plan<NE, K, B>(pick.data(), where.data(), weight.data(), head.data(), calls.data(), cold.data(), gain.data(), 0.0f); }, 61);
        lanes::run(B, 256, [&] { k_quant_flat_m5(lat.data(), XF.data(), xs_sum.data(), xn.data(), kLatent, B); }, 62);
        lanes::run(plane_up_jobs<S, MAXC>(), 32, [&] { k_plane_up<S, B>(head.data(), calls.data(), (const u32*) pa.data(), (const u32*) pb.data(), XF.data(), xs_sum.data(), xn.data(), exp_hid.data()); }, 63);
        lanes::run(MAXC * B, 32, [&] { k_plane_mid_m5(head.data(), calls.data(), exp_hid.data(), HF.data(), hs.data(), hn.data(), kExpHidden, kExpHidden, B, kRelu2Clamp); }, 64);
        lanes::run(kLatent / 32, 32, [&] { k_plane_down<S, B>(head.data(), calls.data(), (const u32*) pa.data(), (const u32*) pb.data(), HF.data(), hs.data(), hn.data(), gain.data(), out.data()); }, 65);
    };

    std::vector<float> out_hub, out_twin, out_cpu(B * kLatent, 0.f), combined(B * kLatent, 0.f);
    run_gpu_side(where_hub, pool_ha, pool_hb, out_hub);
    run_gpu_side(where_twin, pool_ta, pool_tb, out_twin);
    CpuPoolStats cstats{};
    cpu.run_layer(B, K, pick.data(), weight.data(), gpu_held.data(), lat.data(), kRelu2Clamp, 0.0f, out_cpu.data(), &cstats);
    lanes::run((B * kLatent + 255) / 256, 256, [&] {
        k_combine_moe_m5(out_hub.data(), out_twin.data(), out_cpu.data(), combined.data(), B * kLatent, kRoutedScale);
    }, 66);

    // Direct GPU-vs-CPU parity diagnostics on exact same experts
    std::vector<float> out_cpu_all(B * kLatent, 0.f), out_gpu_all(B * kLatent, 0.f);
    std::vector<u32> where_all(NE * 2, kNotHeld);
    std::vector<uint8_t> all_a, all_b, none_held(NE, 0);
    CpuColdExpertPool<S> cpu_all(NE, 4);
    u32 sa = 0;
    for (int e : unique_e) {
        auto& [pa, pb] = exp_bytes[e];
        where_all[e * 2] = sa;
        where_all[e * 2 + 1] = sa;
        all_a.insert(all_a.end(), pa.begin(), pa.end());
        all_b.insert(all_b.end(), pb.begin(), pb.end());
        cpu_all.register_direct(e, pa.data(), pb.data(), true);
        ++sa;
    }
    std::vector<PlanHead> dh(1);
    std::vector<PlaneCall> dc(NE);
    std::vector<u32> dcold(NE * 2), dXF(kLatent / 4 * B), dHF(MAXC * B * kExpHidden / 4);
    std::vector<float> dgain(MAXC * B), dxsum(kLatent / 32 * B), dxn(B), dhid(MAXC * B * kExpHidden), dhs(MAXC * B * kExpHidden / 32), dhn(MAXC * B);
    lanes::run(1, 32, [&] { k_plan<NE, K, B>(pick.data(), where_all.data(), weight.data(), dh.data(), dc.data(), dcold.data(), dgain.data(), 0.0f); }, 71);
    lanes::run(B, 256, [&] { k_quant_flat_m5(lat.data(), dXF.data(), dxsum.data(), dxn.data(), kLatent, B); }, 72);
    lanes::run(plane_up_jobs<S, MAXC>(), 32, [&] { k_plane_up<S, B>(dh.data(), dc.data(), (const u32*) all_a.data(), (const u32*) all_b.data(), dXF.data(), dxsum.data(), dxn.data(), dhid.data()); }, 73);
    lanes::run(MAXC * B, 32, [&] { k_plane_mid_m5(dh.data(), dc.data(), dhid.data(), dHF.data(), dhs.data(), dhn.data(), kExpHidden, kExpHidden, B, kRelu2Clamp); }, 74);
    lanes::run(kLatent / 32, 32, [&] { k_plane_down<S, B>(dh.data(), dc.data(), (const u32*) all_a.data(), (const u32*) all_b.data(), dHF.data(), dhs.data(), dhn.data(), dgain.data(), out_gpu_all.data()); }, 75);
    // Check XF, HF, and hid against CPU
    std::vector<int8_t> cxq(B * kLatent);
    std::vector<float> cxg(B);
    int xf_diff = 0;
    for (int b = 0; b < B; ++b) {
        CpuColdExpertPool<S>::quantize_input(lat.data() + b * kLatent, kLatent, cxq.data() + b * kLatent, &cxg[b]);
        for (int c = 0; c < kLatent; ++c) {
            const int gv = (int) (int8_t) (dXF[(c / 4) * B + b] >> (8 * (c & 3)));
            if (gv != cxq[b * kLatent + c]) ++xf_diff;
        }
    }
    int hf_diff = 0, hf_gt1 = 0, hf_tot = 0;
    for (u32 n = 0; n < dh[0].calls; ++n) {
        const auto& [wu, wd] = exp_truth[dc[n].expert];
        for (int b = 0; b < B; ++b) {
            if (!((dc[n].rows >> b) & 1u)) continue;
            std::vector<float> h(kExpHidden);
            for (int r = 0; r < kExpHidden; ++r) {
                double s = 0.0;
                for (int c = 0; c < kLatent; ++c) s += wu[r * kLatent + c] * cxq[b * kLatent + c];
                h[r] = (float) sqrelu_d(s * cxg[b], kRelu2Clamp);
            }
            std::vector<int8_t> chq(kExpHidden);
            float chg = 0.f;
            CpuColdExpertPool<S>::quantize_input(h.data(), kExpHidden, chq.data(), &chg);
            for (int c = 0; c < kExpHidden; ++c) {
                const int gv = (int) (int8_t) (dHF[(n * B * (kExpHidden / 4) + (c / 4) * B) + b] >> (8 * (c & 3)));
                const int d = std::abs(gv - chq[c]);
                if (d) { ++hf_diff; if (d > 1) ++hf_gt1; }
                ++hf_tot;
            }
        }
    }
    std::printf("diag: xf_diff=%d hf_diff=%d/%d (gt1=%d)\n", xf_diff, hf_diff, hf_tot, hf_gt1);
    cpu_all.run_layer(B, K, pick.data(), weight.data(), none_held.data(), lat.data(), kRelu2Clamp, 0.0f, out_cpu_all.data());
    std::vector<double> gpu_all_d(out_gpu_all.begin(), out_gpu_all.end());
    std::vector<double> ref_same_hf(B * kLatent, 0.0);
    for (u32 n = 0; n < dh[0].calls; ++n) {
        const auto& [wu, wd] = exp_truth[dc[n].expert];
        (void) wu;
        for (int b = 0; b < B; ++b) {
            if (!((dc[n].rows >> b) & 1u)) continue;
            float g = 0.f;
            for (int i = 0; i < K; ++i)
                if (pick[b * K + i] == dc[n].expert) g = weight[b * K + i];
            for (int r = 0; r < kLatent; ++r) {
                double s = 0.0;
                for (int c = 0; c < kExpHidden; ++c) {
                    const int gv = (int) (int8_t) (dHF[(n * B * (kExpHidden / 4) + (c / 4) * B) + b] >> (8 * (c & 3)));
                    s += wd[r * kExpHidden + c] * gv;
                }
                ref_same_hf[b * kLatent + r] += s * dhn[n * B + b] * g;
            }
        }
    }
    check_err("GPU k_plane_down vs fp64 (exact same int8 HF)", rel_err(out_gpu_all, ref_same_hf), 5e-6);
    check_err("GPU-kernel vs CPU AVX-VNNI direct parity (768x4096)", rel_err(out_cpu_all, gpu_all_d), 1e-3,
              "experts=" + std::to_string(unique_e.size()));

    // Also check Mode::A (plane A only) GPU vs CPU parity
    std::vector<float> out_gpu_a(B * kLatent, 0.f), out_cpu_a(B * kLatent, 0.f);
    lanes::run(1, 32, [&] { k_plan<NE, K, B>(pick.data(), where_all.data(), weight.data(), dh.data(), dc.data(), dcold.data(), dgain.data(), 2.0f); }, 76);
    lanes::run(plane_up_jobs<S, MAXC>(), 32, [&] { k_plane_up<S, B>(dh.data(), dc.data(), (const u32*) all_a.data(), (const u32*) all_b.data(), dXF.data(), dxsum.data(), dxn.data(), dhid.data()); }, 77);
    lanes::run(MAXC * B, 32, [&] { k_plane_mid_m5(dh.data(), dc.data(), dhid.data(), dHF.data(), dhs.data(), dhn.data(), kExpHidden, kExpHidden, B, kRelu2Clamp); }, 78);
    lanes::run(kLatent / 32, 32, [&] { k_plane_down<S, B>(dh.data(), dc.data(), (const u32*) all_a.data(), (const u32*) all_b.data(), dHF.data(), dhs.data(), dhn.data(), dgain.data(), out_gpu_a.data()); }, 79);
    cpu_all.run_layer(B, K, pick.data(), weight.data(), none_held.data(), lat.data(), kRelu2Clamp, 2.0f, out_cpu_a.data());
    std::vector<double> gpu_a_d(out_gpu_a.begin(), out_gpu_a.end());
    check_err("GPU-kernel vs CPU AVX-VNNI Mode::A parity (plane A only)", rel_err(out_cpu_a, gpu_a_d), 1e-3);

    // Independent fp64 golden reference for combined hub+twin+CPU
    std::vector<double> ref(B * kLatent, 0.0);
    std::vector<int8_t> xq(B * kLatent);
    std::vector<float> xg(B);
    for (int b = 0; b < B; ++b) {
        CpuColdExpertPool<S>::quantize_input(lat.data() + b * kLatent, kLatent, xq.data() + b * kLatent, &xg[b]);
    }
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < K; ++k) {
            const int e = (int) pick[b * K + k];
            const float g = weight[b * K + k] * kRoutedScale;
            const auto& [wu, wd] = exp_truth[e];
            std::vector<float> h(kExpHidden);
            float hm = 0.f;
            for (int r = 0; r < kExpHidden; ++r) {
                double s = 0.0;
                for (int c = 0; c < kLatent; ++c) s += wu[r * kLatent + c] * xq[b * kLatent + c];
                h[r] = (float) sqrelu_d(s * xg[b], kRelu2Clamp);
                hm = std::max(hm, std::fabs(h[r]));
            }
            std::vector<int8_t> hq(kExpHidden);
            float hg = 0.f;
            CpuColdExpertPool<S>::quantize_input(h.data(), kExpHidden, hq.data(), &hg);
            for (int r = 0; r < kLatent; ++r) {
                double s = 0.0;
                for (int c = 0; c < kExpHidden; ++c) s += wd[r * kExpHidden + c] * hq[c];
                ref[b * kLatent + r] += s * hg * g;
            }
        }
    }
    check_err("hybrid (hub + twin + CPU AVX-VNNI) MoE vs fp64", rel_err(combined, ref), 1e-3,
              "hub=" + std::to_string(n_hub) + " twin=" + std::to_string(n_twin) + " cpu=" + std::to_string(n_cpu) + " pairs=" + std::to_string(cstats.cold_pairs));
}

int check_pack_parity(const std::string& path) {
    using F = forge::bitplane::Mxfp4;
    using S = M5ExpertShape;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::printf("cannot open %s\n", path.c_str());
        return 1;
    }
    std::vector<uint8_t> w1c(S::UP * S::DIM / 2), w1s(S::UP * S::DIM / 32);
    std::vector<uint8_t> w2c(S::DIM * S::HID / 2), w2s(S::DIM * S::HID / 32);
    std::vector<uint8_t> py_a(S::A_BYTES), py_b(S::B_BYTES);
    in.read((char*) w1c.data(), w1c.size());
    in.read((char*) w1s.data(), w1s.size());
    in.read((char*) w2c.data(), w2c.size());
    in.read((char*) w2s.data(), w2s.size());
    in.read((char*) py_a.data(), py_a.size());
    in.read((char*) py_b.data(), py_b.size());
    if (!in) {
        std::printf("short fixture %s\n", path.c_str());
        return 1;
    }
    std::vector<uint8_t> cpp_a(S::A_BYTES, 0), cpp_b(S::B_BYTES, 0);
    bitplane::split<F>(bitplane::separate<F>(w1c.data(), w1s.data()), (size_t) S::UP * S::DIM, cpp_a.data(), cpp_b.data(), cpp_a.data() + S::AUX_AT);
    bitplane::find_levels<F>(cpp_a.data(), cpp_b.data(), cpp_a.data() + S::AUX_AT, (size_t) S::UP * S::DIM, (int8_t*) cpp_a.data() + S::LEVELS_AT);
    bitplane::split<F>(bitplane::separate<F>(w2c.data(), w2s.data()), (size_t) S::DIM * S::HID, cpp_a.data() + S::UP_CODES, cpp_b.data() + S::UP_CODES, cpp_a.data() + S::AUX_AT + S::pad(S::UP_AUX));
    bitplane::find_levels<F>(cpp_a.data() + S::UP_CODES, cpp_b.data() + S::UP_CODES, cpp_a.data() + S::AUX_AT + S::pad(S::UP_AUX), (size_t) S::DIM * S::HID, (int8_t*) cpp_a.data() + S::LEVELS_AT + 4);
    const bool ok_a = (cpp_a == py_a), ok_b = (cpp_b == py_b);
    check_ok("real_mistral.py split_mxfp4 plane A == bitplane.hpp", ok_a);
    check_ok("real_mistral.py split_mxfp4 plane B == bitplane.hpp", ok_b);
    return (ok_a && ok_b) ? 0 : 1;
}

void bench_cpu_vnni() {
    using S = M5ExpertShape;
    std::vector<uint8_t> pa, pb;
    std::vector<double> wu, wd;
    make_mxfp4_expert(pa, pb, wu, wd, true);
    CpuColdExpertPool<S> cpu(1, 8);
    cpu.register_direct(0, pa.data(), pb.data(), true);
    std::vector<float> lat(kLatent, 0.1f), out(kLatent, 0.f);
    std::vector<u32> pick(1, 0);
    std::vector<float> weight(1, 1.0f);
    uint8_t held[1] = {0};
    // Warm
    cpu.run_layer(1, 1, pick.data(), weight.data(), held, lat.data(), kRelu2Clamp, 0.0f, out.data());
    const int iters = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        cpu.run_layer(1, 1, pick.data(), weight.data(), held, lat.data(), kRelu2Clamp, 0.0f, out.data());
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double ms = dt * 1000.0 / iters;
    const double gbps = ((double) (S::A_BYTES + S::B_BYTES) / 1e9) / (ms / 1000.0);
    std::printf("BENCH cpu AVX-VNNI 1x MXFP4 expert (768x4096): %.3f ms/expert (%.1f GB/s eff, 8 threads)\n", ms, gbps);
}

void test_relay_protocol() {
    struct MemPort {
        std::vector<relay::Cell> cells;
        std::vector<u32> src, dst;
        bool dead(u32) const { return false; }
        bool halted(u32) const { return false; }
        void halt(u32) const {}
        void fail(u32, u32, u32, u32) const {}
        u64 now() const { return 0; }
        void nap() const {}
        relay::Cell load(u32 c) const { return cells[c]; }
        void store(u32 c, relay::Cell v) { cells[c] = v; }
        u32 word(u32 i) const { return src[i]; }
        void land(u32 i, u32 v) { dst[i] = v; }
    };
    const u32 words = 788;
    MemPort p;
    p.cells.assign(relay::cells_of(words), {});
    p.src.resize(words);
    p.dst.assign(words, 0);
    for (u32 i = 0; i < words; ++i) p.src[i] = g_rng.u();
    const relay::Handoff h{1, 1, kWireSiteMoeIn, words, 100000, 100000};
    const auto g = relay::give(p, h, 0, relay::cells_of(words), 1);
    const auto t = relay::take(p, h, 0, relay::cells_of(words), 1);
    check_ok("PeerChannel sealed relay roundtrip (788 words)", g == relay::kFine && t == relay::kFine && p.src == p.dst);
}

void test_partial_pack_folding() {
    using S = M5ExpertShape;
    const std::string pa = forge::model_path("forge/mistral5/experts_a.bin");
    const std::string pb = forge::model_path("forge/mistral5/experts_b.bin");
    if (!std::ifstream(pa, std::ios::binary).good()) {
        std::printf("skip partial pack folding test (pack_4b absent)\n");
        return;
    }
    CpuColdExpertPool<S> cpu(32, 4, 0, 0, pa, pb);
    std::vector<u32> pick = {5, 37, 217, 511};
    std::vector<float> weight = {0.4f, 0.3f, 0.2f, 0.1f};
    std::vector<uint8_t> held(kExperts, 0);
    held[5] = 1;
    std::vector<float> lat(kLatent, 0.05f), out(kLatent, 0.f);
    CpuPoolStats st{};
    cpu.run_layer(1, 4, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.0f, out.data(), &st, 0);
    bool finite = true;
    for (float v : out) finite &= std::isfinite(v);
    check_ok("partial pack_4b (epb=32) folds IDs >= 32 without throw",
             finite && cpu.last_folded() == 3 && st.cold_experts == 3,
             "folded=" + std::to_string(cpu.last_folded()) + " cold_exp=" + std::to_string(st.cold_experts));
}

}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--check-pack") == 0) {
        return check_pack_parity(argv[2]);
    }
    test_wide_residual_and_norms();
    test_gemv_bf16_and_fp8();
    test_gdp3();
    test_dsa_attention();
    test_relay_protocol();
    test_hybrid_gpu_cpu_moe_parity();
    test_partial_pack_folding();
    bench_cpu_vnni();
    std::printf("TEST_MISTRAL %s (%d failures)\n", g_bad ? "FAILED" : "OK", g_bad);
    return g_bad ? 1 : 0;
}
