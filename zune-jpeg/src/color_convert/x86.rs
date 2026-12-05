/*
 * Copyright (c) 2025.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! x86-64 colour conversion over SSE2 (every x86-64 CPU) and AVX2: the
//! 16-pixel `ycbcr_to_rgb(a)` pass and the fused h2v1/h2v2 upsample-and-colour
//! rows. The same integer steps as `scalar`, so the output is the same.
//!
//! `Y_CF` is `1 << 14`, so `(Y_CF y + k + YUV_RND) >> 14 == y + ((k + YUV_RND) >> 14)`
//! exactly; the chroma term is formed in 32 bits with `pmaddwd` and the luma
//! added after the shift.

#![cfg(all(feature = "x86", target_arch = "x86_64"))]
#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use core::arch::x86_64::*;

use crate::color_convert::scalar::{CB_CF, CR_CF, C_G_CB_COEF_2, C_G_CR_COEF_1, YUV_RND};
use crate::sample::Sample;

/// Two `i16` multipliers as one `pmaddwd` operand: `lo` for the first of
/// each interleaved pair, `hi` for the second.
#[inline(always)]
unsafe fn pair(lo: i16, hi: i16) -> __m128i {
    _mm_set1_epi32(i32::from(lo as u16) | (i32::from(hi) << 16))
}

/// Colour for 16 pixels from eight-lane `i16` halves, stored as `NC` bytes each.
pub(crate) trait Core {
    #[allow(clippy::too_many_arguments)]
    unsafe fn px16<const NC: usize>(
        y0: __m128i, y1: __m128i, cb0: __m128i, cb1: __m128i, cr0: __m128i, cr1: __m128i,
        out: *mut u8
    );
}

pub(crate) struct Sse2;
pub(crate) struct Avx2;

/// `(a k_lo + b k_hi) >> 14` per lane, narrowed to `i16`.
#[inline(always)]
unsafe fn term(a: __m128i, b: __m128i, k: __m128i, add: __m128i) -> __m128i {
    let lo = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), k), add);
    let hi = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a, b), k), add);
    _mm_packs_epi32(_mm_srai_epi32::<14>(lo), _mm_srai_epi32::<14>(hi))
}

/// Eight pixels' r, g, b as `i16` (not yet clamped).
#[inline(always)]
unsafe fn rgb8(y: __m128i, cb: __m128i, cr: __m128i) -> (__m128i, __m128i, __m128i) {
    let bias = _mm_set1_epi16(128);
    let one = _mm_set1_epi16(1);
    let zero = _mm_setzero_si128();
    let cb = _mm_sub_epi16(cb, bias);
    let cr = _mm_sub_epi16(cr, bias);
    let r = term(cr, one, pair(CR_CF, YUV_RND), zero);
    let b = term(cb, one, pair(CB_CF, YUV_RND), zero);
    let g = term(cr, cb, pair(C_G_CR_COEF_1, C_G_CB_COEF_2), _mm_set1_epi32(i32::from(YUV_RND)));
    (_mm_add_epi16(y, r), _mm_add_epi16(y, g), _mm_add_epi16(y, b))
}

/// Four RGBX pixels to 12 RGB bytes in bytes 0..12, zeros above.
#[inline(always)]
unsafe fn rgb12_sse2(p: __m128i) -> __m128i {
    let lo24 = _mm_set1_epi64x(0x00FF_FFFF);
    let hi24 = _mm_set1_epi64x(0xFFFF_FF00_0000);
    let v = _mm_or_si128(_mm_and_si128(p, lo24), _mm_and_si128(_mm_srli_epi64::<8>(p), hi24));
    let keep = _mm_set_epi64x(0, 0xFFFF_FFFF_FFFF);
    let mid = _mm_set_epi64x(0xFFFF_FFFF, 0xFFFF_0000_0000_0000_u64 as i64);
    _mm_or_si128(_mm_and_si128(v, keep), _mm_and_si128(_mm_srli_si128::<2>(v), mid))
}

/// 16 RGB pixels as four 12-byte groups (zeros above) to 48 bytes.
#[inline(always)]
unsafe fn store48(c0: __m128i, c1: __m128i, c2: __m128i, c3: __m128i, out: *mut u8) {
    let o0 = _mm_or_si128(c0, _mm_slli_si128::<12>(c1));
    let o1 = _mm_or_si128(_mm_srli_si128::<4>(c1), _mm_slli_si128::<8>(c2));
    let o2 = _mm_or_si128(_mm_srli_si128::<8>(c2), _mm_slli_si128::<4>(c3));
    _mm_storeu_si128(out.cast(), o0);
    _mm_storeu_si128(out.add(16).cast(), o1);
    _mm_storeu_si128(out.add(32).cast(), o2);
}

impl Core for Sse2 {
    #[inline(always)]
    unsafe fn px16<const NC: usize>(
        y0: __m128i, y1: __m128i, cb0: __m128i, cb1: __m128i, cr0: __m128i, cr1: __m128i,
        out: *mut u8
    ) {
        let (r0, g0, b0) = rgb8(y0, cb0, cr0);
        let (r1, g1, b1) = rgb8(y1, cb1, cr1);
        let r = _mm_packus_epi16(r0, r1);
        let g = _mm_packus_epi16(g0, g1);
        let b = _mm_packus_epi16(b0, b1);
        let a = _mm_set1_epi8(-1);
        let rg_lo = _mm_unpacklo_epi8(r, g);
        let rg_hi = _mm_unpackhi_epi8(r, g);
        let ba_lo = _mm_unpacklo_epi8(b, a);
        let ba_hi = _mm_unpackhi_epi8(b, a);
        let p0 = _mm_unpacklo_epi16(rg_lo, ba_lo);
        let p1 = _mm_unpackhi_epi16(rg_lo, ba_lo);
        let p2 = _mm_unpacklo_epi16(rg_hi, ba_hi);
        let p3 = _mm_unpackhi_epi16(rg_hi, ba_hi);
        if NC == 4 {
            _mm_storeu_si128(out.cast(), p0);
            _mm_storeu_si128(out.add(16).cast(), p1);
            _mm_storeu_si128(out.add(32).cast(), p2);
            _mm_storeu_si128(out.add(48).cast(), p3);
        } else {
            store48(rgb12_sse2(p0), rgb12_sse2(p1), rgb12_sse2(p2), rgb12_sse2(p3), out);
        }
    }
}

impl Core for Avx2 {
    // Only instantiated inside `avx2` target-feature functions.
    #[inline(always)]
    unsafe fn px16<const NC: usize>(
        y0: __m128i, y1: __m128i, cb0: __m128i, cb1: __m128i, cr0: __m128i, cr1: __m128i,
        out: *mut u8
    ) {
        unsafe { px16_avx2::<NC>(y0, y1, cb0, cb1, cr0, cr1, out) }
    }
}

/// `term` over 16 lanes, plus the luma.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn term256(y: __m256i, a: __m256i, b: __m256i, k: __m128i, add: __m256i) -> __m256i {
    let k = _mm256_broadcastsi128_si256(k);
    let lo = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), k), add);
    let hi = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), k), add);
    _mm256_add_epi16(y, _mm256_packs_epi32(_mm256_srai_epi32::<14>(lo), _mm256_srai_epi32::<14>(hi)))
}

#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn px16_avx2<const NC: usize>(
    y0: __m128i, y1: __m128i, cb0: __m128i, cb1: __m128i, cr0: __m128i, cr1: __m128i,
    out: *mut u8
) {
    let y = _mm256_set_m128i(y1, y0);
    let bias = _mm256_set1_epi16(128);
    let one = _mm256_set1_epi16(1);
    let cb = _mm256_sub_epi16(_mm256_set_m128i(cb1, cb0), bias);
    let cr = _mm256_sub_epi16(_mm256_set_m128i(cr1, cr0), bias);
    let zero = _mm256_setzero_si256();
    let r = term256(y, cr, one, pair(CR_CF, YUV_RND), zero);
    let b = term256(y, cb, one, pair(CB_CF, YUV_RND), zero);
    let g = term256(
        y,
        cr,
        cb,
        pair(C_G_CR_COEF_1, C_G_CB_COEF_2),
        _mm256_set1_epi32(i32::from(YUV_RND))
    );
    // per lane: [r 0..8 | g 0..8] and [b 0..8 | ff]
    let rg = _mm256_packus_epi16(r, g);
    let ba = _mm256_packus_epi16(b, _mm256_set1_epi16(255));
    let rg = _mm256_unpacklo_epi8(rg, _mm256_srli_si256::<8>(rg));
    let ba = _mm256_unpacklo_epi8(ba, _mm256_srli_si256::<8>(ba));
    // lanes: pixels 0..4 | 8..12 and 4..8 | 12..16
    let l = _mm256_unpacklo_epi16(rg, ba);
    let h = _mm256_unpackhi_epi16(rg, ba);
    let s0 = _mm256_permute2x128_si256::<0x20>(l, h);
    let s1 = _mm256_permute2x128_si256::<0x31>(l, h);
    if NC == 4 {
        _mm256_storeu_si256(out.cast(), s0);
        _mm256_storeu_si256(out.add(32).cast(), s1);
    } else {
        let m = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -128, -128, -128, -128, 0, 1, 2, 4, 5, 6, 8,
            9, 10, 12, 13, 14, -128, -128, -128, -128
        );
        let s0 = _mm256_shuffle_epi8(s0, m);
        let s1 = _mm256_shuffle_epi8(s1, m);
        store48(
            _mm256_castsi256_si128(s0),
            _mm256_extracti128_si256::<1>(s0),
            _mm256_castsi256_si128(s1),
            _mm256_extracti128_si256::<1>(s1),
            out
        );
    }
}

#[inline(always)]
unsafe fn ld16(p: &[i16; 16]) -> (__m128i, __m128i) {
    (_mm_loadu_si128(p.as_ptr().cast()), _mm_loadu_si128(p.as_ptr().add(8).cast()))
}

/// `ycbcr_to_rgb(a)` for 16 pixels with SSE2, into `out[*offset..]`.
#[inline(always)]
fn px16_slice<const NC: usize, C: Core>(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    let o = &mut out[*offset..*offset + 16 * NC];
    // SAFETY: SSE2 is part of x86-64; `o` holds the 16 * NC bytes written.
    unsafe {
        let (y0, y1) = ld16(y);
        let (cb0, cb1) = ld16(cb);
        let (cr0, cr1) = ld16(cr);
        C::px16::<NC>(y0, y1, cb0, cb1, cr0, cr1, o.as_mut_ptr());
    }
    *offset += 16 * NC;
}

pub fn ycbcr_to_rgb_sse2(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    px16_slice::<3, Sse2>(y, cb, cr, out, offset);
}

pub fn ycbcr_to_rgba_sse2(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    px16_slice::<4, Sse2>(y, cb, cr, out, offset);
}

/// Horizontal fancy 2x upsample of eight samples `cur` given the sample
/// before (`prev` lane 7) and after (`next` lane 0); see `neon64::horiz`.
#[inline(always)]
unsafe fn horiz(prev: __m128i, cur: __m128i, next: __m128i) -> (__m128i, __m128i) {
    let p = _mm_or_si128(_mm_slli_si128::<2>(cur), _mm_srli_si128::<14>(prev));
    let n = _mm_or_si128(_mm_srli_si128::<2>(cur), _mm_slli_si128::<14>(next));
    let common = _mm_add_epi16(_mm_add_epi16(cur, _mm_add_epi16(cur, cur)), _mm_set1_epi16(2));
    let even = _mm_srai_epi16::<2>(_mm_add_epi16(common, p));
    let odd = _mm_srai_epi16::<2>(_mm_add_epi16(common, n));
    (_mm_unpacklo_epi16(even, odd), _mm_unpackhi_epi16(even, odd))
}

/// One output row; the x86 form of `neon64::h2_row`, with the same chunking,
/// edge handling and overlapping scalar-upsampled tail.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn h2_row<const NC: usize, T: Sample, C: Core>(
    y: &[T], out: &mut [u8], width: usize, cw: usize, vb: impl Fn(usize) -> __m128i,
    sb: impl Fn(usize) -> i16, vr: impl Fn(usize) -> __m128i, sr: impl Fn(usize) -> i16
) {
    assert!(cw >= 16 && width >= 16 && width <= 2 * cw);
    assert!(y.len() >= width && out.len() >= width * NC);
    let mut carry: Option<(usize, [__m128i; 4])> = None;
    for q in 0..width / 16 {
        let x = q * 16;
        let m0 = x / 2;
        let [pcb, ccb, pcr, ccr] = match carry {
            Some((cq, v)) if cq == q => v,
            _ if m0 == 0 => {
                let (b, r) = (vb(0), vr(0));
                // only lane 7 of `prev` is read
                [_mm_slli_si128::<14>(b), b, _mm_slli_si128::<14>(r), r]
            }
            _ => [vb(m0 - 8), vb(m0), vr(m0 - 8), vr(m0)]
        };
        // only lane 0 of `next` is read
        let (ncb, ncr) = if m0 + 16 <= cw {
            (vb(m0 + 8), vr(m0 + 8))
        } else if m0 + 8 < cw {
            (
                _mm_cvtsi32_si128(i32::from(sb(m0 + 8))),
                _mm_cvtsi32_si128(i32::from(sr(m0 + 8)))
            )
        } else {
            (_mm_srli_si128::<14>(ccb), _mm_srli_si128::<14>(ccr))
        };
        carry = Some((q + 1, [ccb, ncb, ccr, ncr]));
        let (cb0, cb1) = horiz(pcb, ccb, ncb);
        let (cr0, cr1) = horiz(pcr, ccr, ncr);
        let y0 = T::ld8(y.as_ptr().add(x));
        let y1 = T::ld8(y.as_ptr().add(x + 8));
        C::px16::<NC>(y0, y1, cb0, cb1, cr0, cr1, out[x * NC..(x + 16) * NC].as_mut_ptr());
    }
    if width % 16 != 0 {
        // The last 16 pixels, overlapping, as the unfused colour pass.
        let x = width - 16;
        let lo = (x / 2).saturating_sub(1);
        let mut vbuf = [[0i16; 12]; 2];
        for t in 0..12 {
            let m = (lo + t).min(cw - 1);
            vbuf[0][t] = sb(m);
            vbuf[1][t] = sr(m);
        }
        let mut tc = [[0i16; 16]; 2];
        for (c, row) in tc.iter_mut().enumerate() {
            let v = |m: usize| vbuf[c][m - lo];
            for (j, o) in row.iter_mut().enumerate() {
                let k = x + j;
                let m = k / 2;
                *o = if k == 0 {
                    v(0)
                } else if k == 2 * cw - 1 {
                    v(cw - 1)
                } else if k & 1 == 0 {
                    (v(m) * 3 + v(m - 1) + 2) >> 2
                } else {
                    (v(m) * 3 + v(m + 1) + 2) >> 2
                };
            }
        }
        let mut ys = [0i16; 16];
        for (o, v) in ys.iter_mut().zip(&y[x..x + 16]) {
            *o = v.get();
        }
        let (y0, y1) = ld16(&ys);
        let (cb0, cb1) = ld16(&tc[0]);
        let (cr0, cr1) = ld16(&tc[1]);
        C::px16::<NC>(y0, y1, cb0, cb1, cr0, cr1, out[x * NC..(x + 16) * NC].as_mut_ptr());
    }
}

#[inline(always)]
unsafe fn h2v1<const NC: usize, T: Sample, C: Core>(
    y: &[T], cb: &[T], cr: &[T], out: &mut [u8], width: usize
) {
    let cw = cb.len();
    assert!(cr.len() == cw);
    // SAFETY: h2_row only asks for vectors at o with o + 8 <= cw and samples below cw.
    unsafe {
        h2_row::<NC, T, C>(
            y,
            out,
            width,
            cw,
            |o| T::ld8(cb[o..o + 8].as_ptr()),
            |m| cb[m].get(),
            |o| T::ld8(cr[o..o + 8].as_ptr()),
            |m| cr[m].get()
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn h2v2<const NC: usize, T: Sample, C: Core>(
    y: &[T], cb: &[T], cb_near: &[T], cr: &[T], cr_near: &[T], out: &mut [u8], width: usize
) {
    let cw = cb.len();
    assert!(cr.len() == cw && cb_near.len() == cw && cr_near.len() == cw);
    let vv = |c: &[T], near: &[T], o: usize| -> __m128i {
        // SAFETY: bounds-checked slices of eight.
        unsafe {
            let a = T::ld8(c[o..o + 8].as_ptr());
            let b = T::ld8(near[o..o + 8].as_ptr());
            let a3 = _mm_add_epi16(a, _mm_add_epi16(a, a));
            _mm_srai_epi16::<2>(_mm_add_epi16(_mm_add_epi16(a3, _mm_set1_epi16(2)), b))
        }
    };
    let sv = |c: &[T], near: &[T], m: usize| (c[m].get() * 3 + 2 + near[m].get()) >> 2;
    // SAFETY: as above.
    unsafe {
        h2_row::<NC, T, C>(
            y,
            out,
            width,
            cw,
            |o| vv(cb, cb_near, o),
            |m| sv(cb, cb_near, m),
            |o| vv(cr, cr_near, o),
            |m| sv(cr, cr_near, m)
        );
    }
}

/// One output row of h2v1 YCbCr, as `neon64::ycbcr_h2v1_row_neon`.
pub unsafe fn ycbcr_h2v1_row_sse2<const NC: usize, T: Sample>(
    y: &[T], cb: &[T], cr: &[T], out: &mut [u8], width: usize
) {
    unsafe { h2v1::<NC, T, Sse2>(y, cb, cr, out, width) }
}

#[target_feature(enable = "avx2")]
pub unsafe fn ycbcr_h2v1_row_avx2<const NC: usize, T: Sample>(
    y: &[T], cb: &[T], cr: &[T], out: &mut [u8], width: usize
) {
    unsafe { h2v1::<NC, T, Avx2>(y, cb, cr, out, width) }
}

/// One output row of h2v2 YCbCr, as `neon64::ycbcr_h2v2_row_neon`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ycbcr_h2v2_row_sse2<const NC: usize, T: Sample>(
    y: &[T], cb: &[T], cb_near: &[T], cr: &[T], cr_near: &[T], out: &mut [u8], width: usize
) {
    unsafe { h2v2::<NC, T, Sse2>(y, cb, cb_near, cr, cr_near, out, width) }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ycbcr_h2v2_row_avx2<const NC: usize, T: Sample>(
    y: &[T], cb: &[T], cb_near: &[T], cr: &[T], cr_near: &[T], out: &mut [u8], width: usize
) {
    unsafe { h2v2::<NC, T, Avx2>(y, cb, cb_near, cr, cr_near, out, width) }
}
