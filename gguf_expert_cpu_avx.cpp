#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Ivy Bridge (AVX1 + F16C + SSE4.2) compatibility layer:
// Maps 256-bit AVX2 integer & FMA intrinsics to dual 128-bit SSE4.1 hardware ops
// while keeping native 256-bit AVX1 float & F16C instructions at full width.
#if !defined(__AVX2__)

#define _mm256_fmadd_ps(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))

namespace {

inline __m256i ivb_combine(__m128i lo, __m128i hi) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline __m128i ivb_lo(__m256i v) {
    return _mm256_castsi256_si128(v);
}

inline __m128i ivb_hi(__m256i v) {
    return _mm256_extractf128_si256(v, 1);
}

inline __m256i ivb_add_epi8(__m256i a, __m256i b) {
    return ivb_combine(_mm_add_epi8(ivb_lo(a), ivb_lo(b)), _mm_add_epi8(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_sub_epi8(__m256i a, __m256i b) {
    return ivb_combine(_mm_sub_epi8(ivb_lo(a), ivb_lo(b)), _mm_sub_epi8(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_add_epi32(__m256i a, __m256i b) {
    return ivb_combine(_mm_add_epi32(ivb_lo(a), ivb_lo(b)), _mm_add_epi32(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_sub_epi32(__m256i a, __m256i b) {
    return ivb_combine(_mm_sub_epi32(ivb_lo(a), ivb_lo(b)), _mm_sub_epi32(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_and_si256(__m256i a, __m256i b) {
    return ivb_combine(_mm_and_si128(ivb_lo(a), ivb_lo(b)), _mm_and_si128(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_or_si256(__m256i a, __m256i b) {
    return ivb_combine(_mm_or_si128(ivb_lo(a), ivb_lo(b)), _mm_or_si128(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_cmpeq_epi8(__m256i a, __m256i b) {
    return ivb_combine(_mm_cmpeq_epi8(ivb_lo(a), ivb_lo(b)), _mm_cmpeq_epi8(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_cmpeq_epi64(__m256i a, __m256i b) {
    return ivb_combine(_mm_cmpeq_epi64(ivb_lo(a), ivb_lo(b)), _mm_cmpeq_epi64(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_cmpgt_epi32(__m256i a, __m256i b) {
    return ivb_combine(_mm_cmpgt_epi32(ivb_lo(a), ivb_lo(b)), _mm_cmpgt_epi32(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_min_epi32(__m256i a, __m256i b) {
    return ivb_combine(_mm_min_epi32(ivb_lo(a), ivb_lo(b)), _mm_min_epi32(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_max_epi32(__m256i a, __m256i b) {
    return ivb_combine(_mm_max_epi32(ivb_lo(a), ivb_lo(b)), _mm_max_epi32(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_madd_epi16(__m256i a, __m256i b) {
    return ivb_combine(_mm_madd_epi16(ivb_lo(a), ivb_lo(b)), _mm_madd_epi16(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_maddubs_epi16(__m256i a, __m256i b) {
    return ivb_combine(_mm_maddubs_epi16(ivb_lo(a), ivb_lo(b)), _mm_maddubs_epi16(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_shuffle_epi8(__m256i a, __m256i b) {
    return ivb_combine(_mm_shuffle_epi8(ivb_lo(a), ivb_lo(b)), _mm_shuffle_epi8(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_sign_epi8(__m256i a, __m256i b) {
    return ivb_combine(_mm_sign_epi8(ivb_lo(a), ivb_lo(b)), _mm_sign_epi8(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_hadd_epi32(__m256i a, __m256i b) {
    return ivb_combine(_mm_hadd_epi32(ivb_lo(a), ivb_lo(b)), _mm_hadd_epi32(ivb_hi(a), ivb_hi(b)));
}

inline __m256i ivb_srl_epi16(__m256i a, __m128i count) {
    return ivb_combine(_mm_srl_epi16(ivb_lo(a), count), _mm_srl_epi16(ivb_hi(a), count));
}

inline __m256i ivb_cvtepi16_epi32(__m128i a) {
    return ivb_combine(_mm_cvtepi16_epi32(a), _mm_cvtepi16_epi32(_mm_srli_si128(a, 8)));
}

inline __m256i ivb_cvtepu16_epi32(__m128i a) {
    return ivb_combine(_mm_cvtepu16_epi32(a), _mm_cvtepu16_epi32(_mm_srli_si128(a, 8)));
}

inline __m256i ivb_cvtepu8_epi32(__m128i a) {
    return ivb_combine(_mm_cvtepu8_epi32(a), _mm_cvtepu8_epi32(_mm_srli_si128(a, 4)));
}

inline __m256i ivb_cvtepi32_epi64(__m128i a) {
    return ivb_combine(_mm_cvtepi32_epi64(a), _mm_cvtepi32_epi64(_mm_srli_si128(a, 8)));
}

inline __m256i ivb_srlv_epi32(__m256i a, __m256i count) {
    alignas(32) std::uint32_t va[8], vc[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(va), a);
    _mm256_store_si256(reinterpret_cast<__m256i*>(vc), count);
    for (int i = 0; i < 8; ++i) {
        va[i] = (vc[i] < 32U) ? (va[i] >> vc[i]) : 0U;
    }
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(va));
}

inline __m256i ivb_permute2x128_si256(__m256i a, __m256i b, int imm) {
    auto sel = [&](int ctrl) -> __m128i {
        if (ctrl & 0x08) { return _mm_setzero_si128(); }
        switch (ctrl & 0x03) {
        case 0: return ivb_lo(a);
        case 1: return ivb_hi(a);
        case 2: return ivb_lo(b);
        default: return ivb_hi(b);
        }
    };
    return ivb_combine(sel(imm & 0x0F), sel((imm >> 4) & 0x0F));
}

inline __m256i ivb_permute4x64_epi64(__m256i a, int imm) {
    alignas(32) std::uint64_t v[4], r[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(v), a);
    for (int i = 0; i < 4; ++i) {
        r[i] = v[(imm >> (i * 2)) & 0x03];
    }
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(r));
}

inline __m256i ivb_maskload_epi32(const int* mem_addr, __m256i mask) {
    alignas(32) std::int32_t m[8], r[8] = {0};
    _mm256_store_si256(reinterpret_cast<__m256i*>(m), mask);
    for (int i = 0; i < 8; ++i) {
        if (m[i] < 0) { r[i] = mem_addr[i]; }
    }
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(r));
}

} // namespace

#define _mm256_add_epi8(a, b) ivb_add_epi8((a), (b))
#define _mm256_sub_epi8(a, b) ivb_sub_epi8((a), (b))
#define _mm256_add_epi32(a, b) ivb_add_epi32((a), (b))
#define _mm256_sub_epi32(a, b) ivb_sub_epi32((a), (b))
#define _mm256_and_si256(a, b) ivb_and_si256((a), (b))
#define _mm256_or_si256(a, b) ivb_or_si256((a), (b))
#define _mm256_cmpeq_epi8(a, b) ivb_cmpeq_epi8((a), (b))
#define _mm256_cmpeq_epi64(a, b) ivb_cmpeq_epi64((a), (b))
#define _mm256_cmpgt_epi32(a, b) ivb_cmpgt_epi32((a), (b))
#define _mm256_min_epi32(a, b) ivb_min_epi32((a), (b))
#define _mm256_max_epi32(a, b) ivb_max_epi32((a), (b))
#define _mm256_madd_epi16(a, b) ivb_madd_epi16((a), (b))
#define _mm256_maddubs_epi16(a, b) ivb_maddubs_epi16((a), (b))
#define _mm256_shuffle_epi8(a, b) ivb_shuffle_epi8((a), (b))
#define _mm256_sign_epi8(a, b) ivb_sign_epi8((a), (b))
#define _mm256_hadd_epi32(a, b) ivb_hadd_epi32((a), (b))
#define _mm256_slli_epi16(a, imm) ivb_combine(_mm_slli_epi16(ivb_lo(a), (imm)), _mm_slli_epi16(ivb_hi(a), (imm)))
#define _mm256_slli_epi32(a, imm) ivb_combine(_mm_slli_epi32(ivb_lo(a), (imm)), _mm_slli_epi32(ivb_hi(a), (imm)))
#define _mm256_srli_epi32(a, imm) ivb_combine(_mm_srli_epi32(ivb_lo(a), (imm)), _mm_srli_epi32(ivb_hi(a), (imm)))
#define _mm256_srl_epi16(a, count) ivb_srl_epi16((a), (count))
#define _mm256_cvtepi16_epi32(a) ivb_cvtepi16_epi32((a))
#define _mm256_cvtepu16_epi32(a) ivb_cvtepu16_epi32((a))
#define _mm256_cvtepu8_epi32(a) ivb_cvtepu8_epi32((a))
#define _mm256_cvtepi32_epi64(a) ivb_cvtepi32_epi64((a))
inline __m128i ivb_srlv_epi32_128(__m128i a, __m128i count) {
    alignas(16) std::uint32_t va[4], vc[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(va), a);
    _mm_store_si128(reinterpret_cast<__m128i*>(vc), count);
    for (int i = 0; i < 4; ++i) {
        va[i] = (vc[i] < 32U) ? (va[i] >> vc[i]) : 0U;
    }
    return _mm_load_si128(reinterpret_cast<const __m128i*>(va));
}
#define _mm_srlv_epi32(a, count) ivb_srlv_epi32_128((a), (count))

#define _mm256_srlv_epi32(a, count) ivb_srlv_epi32((a), (count))
#define _mm256_permute2x128_si256(a, b, imm) ivb_permute2x128_si256((a), (b), (imm))
#define _mm256_permute4x64_epi64(a, imm) ivb_permute4x64_epi64((a), (imm))
#define _mm256_maskload_epi32(addr, mask) ivb_maskload_epi32((addr), (mask))

#endif // !defined(__AVX2__)

#include "ops/common/silu.h"
#include "ops/moe_experts/gguf_expert_cpu_x86_rows.h"

namespace ninfer::ops::gguf_cpu_detail {
namespace {

inline __m256 exp_ps_avx(__m256 v) {
    const __m256 one = _mm256_set1_ps(1.0F);
    const __m256 n   = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.44269504F)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125F), v);
    r        = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.42860677e-6F), r);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4F), r, _mm256_set1_ps(1.3981999507e-3F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1F));
    p        = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    p        = _mm256_add_ps(p, one);
    const __m256i k = _mm256_cvttps_epi32(n);
    const __m256i clamped =
        _mm256_min_epi32(_mm256_max_epi32(k, _mm256_set1_epi32(-126)), _mm256_set1_epi32(127));
    const __m256 power = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(clamped, _mm256_set1_epi32(127)), 23));
    const __m256 beyond = _mm256_castsi256_ps(_mm256_cmpgt_epi32(k, _mm256_set1_epi32(127)));
    __m256 e = _mm256_mul_ps(_mm256_mul_ps(p, power), _mm256_blendv_ps(one, _mm256_set1_ps(2.0F), beyond));
    e = _mm256_blendv_ps(e, _mm256_setzero_ps(),
                         _mm256_cmp_ps(v, _mm256_set1_ps(-87.3365479F), _CMP_LT_OQ));
    e = _mm256_blendv_ps(e, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)),
                         _mm256_cmp_ps(v, _mm256_set1_ps(88.7228394F), _CMP_GE_OQ));
    return _mm256_blendv_ps(e, v, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
}

inline __m256 negated_avx(__m256 x) {
    return _mm256_xor_ps(x, _mm256_set1_ps(-0.0F));
}

} // namespace

void rows_avx(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
              float* y, std::size_t y_stride) {
    rows_x86(w, x, row_begin, row_end, y, y_stride);
}

void swiglu_avx(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
    const __m256 one = _mm256_set1_ps(1.0F);
    std::size_t i    = 0;
    alignas(32) float products[8];
    for (; i + 8 <= count; i += 8) {
        const __m256 x    = _mm256_loadu_ps(gate + i);
        const __m256 silu = _mm256_div_ps(x, _mm256_add_ps(one, exp_ps_avx(negated_avx(x))));
_mm256_store_ps(products, _mm256_mul_ps(silu, _mm256_loadu_ps(up + i)));
for (int j = 0; j < 8; ++j) {
out[i + j] = float_to_bf16(products[j]);
}
}
for (; i < count; ++i) {
out[i] = float_to_bf16(ops::portable_silu(gate[i]) * up[i]);
}
}
void geglu_avx(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
const __m256 one = _mm256_set1_ps(1.0F);
std::size_t i    = 0;
alignas(32) float products[8];
for (; i + 8 <= count; i += 8) {
const __m256 x     = _mm256_loadu_ps(gate + i);
const __m256 cube  = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.044715F), x), x), x);
const __m256 twice = _mm256_mul_ps(_mm256_set1_ps(1.5957691216057308F), _mm256_add_ps(x, cube));
const __m256 gelu  = _mm256_div_ps(x, _mm256_add_ps(one, exp_ps_avx(negated_avx(twice))));
_mm256_store_ps(products, _mm256_mul_ps(gelu, _mm256_loadu_ps(up + i)));
for (int j = 0; j < 8; ++j) {
out[i + j] = float_to_bf16(products[j]);
}
}
for (; i < count; ++i) {
out[i] = float_to_bf16(ops::gelu_tanh(gate[i]) * up[i]);
}
}
void clamped_swiglu_avx(const float* gate, const float* up, std::size_t count, float scale,
float limit, std::uint16_t* out) {
const __m256 one  = _mm256_set1_ps(1.0F);
const __m256 s    = _mm256_set1_ps(scale);
const __m256 high = _mm256_set1_ps(limit);
const __m256 low  = _mm256_set1_ps(-limit);
const auto bf16r  = [](__m256 v) {
const __m256i bits = _mm256_castps_si256(v);
const __m256i odd  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
const __m256i up16 = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7FFF)), odd);
return _mm256_castsi256_ps(
_mm256_and_si256(up16, _mm256_set1_epi32((int)0xFFFF0000U)));
};
std::size_t i = 0;
alignas(32) float products[8];
for (; i + 8 <= count; i += 8) {
const __m256 g    = _mm256_min_ps(bf16r(_mm256_mul_ps(_mm256_loadu_ps(gate + i), s)), high);
const __m256 u    = _mm256_min_ps(_mm256_max_ps(bf16r(_mm256_mul_ps(_mm256_loadu_ps(up + i), s)), low), high);
const __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, exp_ps_avx(negated_avx(g))));
_mm256_store_ps(products, _mm256_mul_ps(silu, u));
for (int j = 0; j < 8; ++j) {
out[i + j] = float_to_bf16(products[j]);
}
}
clamped_swiglu_scalar(gate + i, up + i, count - i, scale, limit, out + i);
}
} // namespace ninfer::ops::gguf_cpu_detail
