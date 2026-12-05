/*
 * Copyright (c) 2025.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! SSE2 and SSE4.1 integer IDCTs (SSE2 is part of x86-64). The SSE4.1 one
//! also serves the AVX2 tier's `u8` fused paths; `i16` output on AVX2 keeps
//! the AVX2 transform.
//! The same wrapping 32-bit steps as `scalar::idct_int` and
//! `scalar::idct4x4`, four columns at a time, so the output is the same.
//! `S41` uses SSE4.1 `pmulld` for the products; without it they are formed
//! from two `pmuludq`.

#![cfg(all(feature = "x86", target_arch = "x86_64"))]
#![allow(clippy::similar_names, clippy::cast_possible_truncation)]

use core::arch::x86_64::*;

use crate::sample::Sample;

const SCALE_BITS: i32 = 512 + 65536 + (128 << 17);

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn mullo41(a: __m128i, b: __m128i) -> __m128i {
    _mm_mullo_epi32(a, b)
}

/// Wrapping `a * c` per 32-bit lane.
#[inline(always)]
unsafe fn mul<const S41: bool>(a: __m128i, c: i32) -> __m128i {
    let b = _mm_set1_epi32(c);
    if S41 {
        unsafe { mullo41(a, b) }
    } else {
        let e = _mm_mul_epu32(a, b);
        let o = _mm_mul_epu32(_mm_srli_epi64::<32>(a), b);
        _mm_unpacklo_epi32(_mm_shuffle_epi32::<0b1000>(e), _mm_shuffle_epi32::<0b1000>(o))
    }
}

#[inline(always)]
unsafe fn add(a: __m128i, b: __m128i) -> __m128i {
    _mm_add_epi32(a, b)
}

#[inline(always)]
unsafe fn sub(a: __m128i, b: __m128i) -> __m128i {
    _mm_sub_epi32(a, b)
}

#[inline(always)]
unsafe fn transpose4(
    a: __m128i, b: __m128i, c: __m128i, d: __m128i
) -> (__m128i, __m128i, __m128i, __m128i) {
    let t0 = _mm_unpacklo_epi32(a, b);
    let t1 = _mm_unpackhi_epi32(a, b);
    let t2 = _mm_unpacklo_epi32(c, d);
    let t3 = _mm_unpackhi_epi32(c, d);
    (
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3)
    )
}

/// Pack two four-lane halves of a row, clamp to 0..=255 and store.
#[inline(always)]
unsafe fn store_row<T: Sample>(lo: __m128i, hi: __m128i, out: &mut [T], pos: usize) {
    let v = _mm_packs_epi32(lo, hi);
    let v = _mm_min_epi16(_mm_max_epi16(v, _mm_setzero_si128()), _mm_set1_epi16(255));
    let mut tmp = [T::default(); 8];
    unsafe { T::st8(out.get_mut(pos..pos + 8).unwrap_or(&mut tmp).as_mut_ptr(), v) };
}

/// One 1-D pass of `idct_int` over four lanes of eight rows.
#[inline(always)]
unsafe fn pass<const S41: bool, const SHIFT: i32>(r: &mut [__m128i; 8], bias: i32) {
    let bias = _mm_set1_epi32(bias);
    let p1 = mul::<S41>(add(r[2], r[6]), 2217);
    let t2 = add(p1, mul::<S41>(r[6], -7567));
    let t3 = add(p1, mul::<S41>(r[2], 3135));
    let t0 = _mm_slli_epi32::<12>(add(r[0], r[4]));
    let t1 = _mm_slli_epi32::<12>(sub(r[0], r[4]));
    let x0 = add(add(t0, t3), bias);
    let x3 = add(sub(t0, t3), bias);
    let x1 = add(add(t1, t2), bias);
    let x2 = add(sub(t1, t2), bias);

    let p3 = add(r[7], r[3]);
    let p4 = add(r[5], r[1]);
    let p1 = add(r[7], r[1]);
    let p2 = add(r[5], r[3]);
    let p5 = mul::<S41>(add(p3, p4), 4816);
    let mut t0 = mul::<S41>(r[7], 1223);
    let mut t1 = mul::<S41>(r[5], 8410);
    let mut t2 = mul::<S41>(r[3], 12586);
    let mut t3 = mul::<S41>(r[1], 6149);
    let p1 = add(p5, mul::<S41>(p1, -3685));
    let p2 = add(p5, mul::<S41>(p2, -10497));
    let p3 = mul::<S41>(p3, -8034);
    let p4 = mul::<S41>(p4, -1597);
    t3 = add(t3, add(p1, p4));
    t2 = add(t2, add(p2, p3));
    t1 = add(t1, add(p2, p4));
    t0 = add(t0, add(p1, p3));

    r[0] = _mm_srai_epi32::<SHIFT>(add(x0, t3));
    r[1] = _mm_srai_epi32::<SHIFT>(add(x1, t2));
    r[2] = _mm_srai_epi32::<SHIFT>(add(x2, t1));
    r[3] = _mm_srai_epi32::<SHIFT>(add(x3, t0));
    r[4] = _mm_srai_epi32::<SHIFT>(sub(x3, t0));
    r[5] = _mm_srai_epi32::<SHIFT>(sub(x2, t1));
    r[6] = _mm_srai_epi32::<SHIFT>(sub(x1, t2));
    r[7] = _mm_srai_epi32::<SHIFT>(sub(x0, t3));
}

/// Transpose the 8x8 held as left (`l`) and right (`h`) four-lane halves.
#[inline(always)]
unsafe fn transpose8(l: &mut [__m128i; 8], h: &mut [__m128i; 8]) {
    let a = transpose4(l[0], l[1], l[2], l[3]);
    let b = transpose4(h[0], h[1], h[2], h[3]);
    let c = transpose4(l[4], l[5], l[6], l[7]);
    let d = transpose4(h[4], h[5], h[6], h[7]);
    *l = [a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3];
    *h = [c.0, c.1, c.2, c.3, d.0, d.1, d.2, d.3];
}

#[inline(always)]
unsafe fn idct8<T: Sample, const S41: bool>(
    in_vector: &mut [i32; 64], out_vector: &mut [T], stride: usize
) {
    let p = in_vector.as_ptr();
    let mut l = [_mm_setzero_si128(); 8];
    let mut h = [_mm_setzero_si128(); 8];
    for k in 0..8 {
        l[k] = _mm_loadu_si128(p.add(8 * k).cast());
        h[k] = _mm_loadu_si128(p.add(8 * k + 4).cast());
    }
    // AC terms all zero: (DC + 4 + 1024) >> 3 everywhere, as idct_int_1x1.
    let mut ac = _mm_or_si128(_mm_and_si128(l[0], _mm_set_epi32(-1, -1, -1, 0)), h[0]);
    for k in 1..8 {
        ac = _mm_or_si128(ac, _mm_or_si128(l[k], h[k]));
    }
    if _mm_movemask_epi8(_mm_cmpeq_epi32(ac, _mm_setzero_si128())) == 0xFFFF {
        let v = (in_vector[0].wrapping_add(4).wrapping_add(1024) >> 3).clamp(0, 255) as i16;
        let v = _mm_set1_epi16(v);
        for k in 0..8 {
            let mut tmp = [T::default(); 8];
            let pos = k * stride;
            unsafe { T::st8(out_vector.get_mut(pos..pos + 8).unwrap_or(&mut tmp).as_mut_ptr(), v) };
        }
        return;
    }
    pass::<S41, 10>(&mut l, 512);
    pass::<S41, 10>(&mut h, 512);
    transpose8(&mut l, &mut h);
    pass::<S41, 17>(&mut l, SCALE_BITS);
    pass::<S41, 17>(&mut h, SCALE_BITS);
    transpose8(&mut l, &mut h);
    for k in 0..8 {
        store_row(l[k], h[k], out_vector, k * stride);
    }
}

/// The 1-D pass of `idct4x4` over four lanes: rows 0..4 in, eight rows out.
#[inline(always)]
unsafe fn pass4<const S41: bool, const SHIFT: i32>(
    r0: __m128i, r1: __m128i, r2: __m128i, r3: __m128i, bias: i32
) -> [__m128i; 8] {
    let i0 = add(_mm_slli_epi32::<12>(r0), _mm_set1_epi32(bias));
    let p1 = mul::<S41>(r2, 2217);
    let p3 = mul::<S41>(r2, 5352);
    let x0 = add(i0, p3);
    let x1 = add(i0, p1);
    let x2 = sub(i0, p1);
    let x3 = sub(i0, p3);
    let p5 = mul::<S41>(add(r3, r1), 4816);
    let q1 = add(p5, mul::<S41>(r1, -3685));
    let q2 = add(p5, mul::<S41>(r3, -10497));
    let t3 = add(p5, mul::<S41>(r1, 867));
    let t2 = add(p5, mul::<S41>(r3, -5945));
    let t1 = add(q2, mul::<S41>(r1, -1597));
    let t0 = add(q1, mul::<S41>(r3, -8034));
    [
        _mm_srai_epi32::<SHIFT>(add(x0, t3)),
        _mm_srai_epi32::<SHIFT>(add(x1, t2)),
        _mm_srai_epi32::<SHIFT>(add(x2, t1)),
        _mm_srai_epi32::<SHIFT>(add(x3, t0)),
        _mm_srai_epi32::<SHIFT>(sub(x3, t0)),
        _mm_srai_epi32::<SHIFT>(sub(x2, t1)),
        _mm_srai_epi32::<SHIFT>(sub(x1, t2)),
        _mm_srai_epi32::<SHIFT>(sub(x0, t3))
    ]
}

/// `scalar::idct4x4`: only the top-left 4x4 coefficients may be nonzero;
/// only those are read, and the input is never written.
#[inline(always)]
unsafe fn idct4<T: Sample, const S41: bool>(
    in_vector: &mut [i32; 64], out_vector: &mut [T], stride: usize
) {
    let p = in_vector.as_ptr();
    let ld = |k: usize| unsafe { _mm_loadu_si128(p.add(8 * k).cast()) };
    // vertical pass, one lane per column
    let o = pass4::<S41, 10>(ld(0), ld(1), ld(2), ld(3), 512);
    for half in 0..2 {
        // horizontal pass for four rows, one lane per row
        let (c0, c1, c2, c3) =
            transpose4(o[4 * half], o[4 * half + 1], o[4 * half + 2], o[4 * half + 3]);
        let e = pass4::<S41, 17>(c0, c1, c2, c3, SCALE_BITS);
        let a = transpose4(e[0], e[1], e[2], e[3]);
        let b = transpose4(e[4], e[5], e[6], e[7]);
        let base = 4 * half;
        store_row(a.0, b.0, out_vector, base * stride);
        store_row(a.1, b.1, out_vector, (base + 1) * stride);
        store_row(a.2, b.2, out_vector, (base + 2) * stride);
        store_row(a.3, b.3, out_vector, (base + 3) * stride);
    }
}

pub unsafe fn idct_sse2<T: Sample>(in_vector: &mut [i32; 64], out_vector: &mut [T], stride: usize) {
    unsafe { idct8::<T, false>(in_vector, out_vector, stride) }
}

pub unsafe fn idct_sse2_4x4<T: Sample>(
    in_vector: &mut [i32; 64], out_vector: &mut [T], stride: usize
) {
    unsafe { idct4::<T, false>(in_vector, out_vector, stride) }
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn idct_sse41<T: Sample>(
    in_vector: &mut [i32; 64], out_vector: &mut [T], stride: usize
) {
    unsafe { idct8::<T, true>(in_vector, out_vector, stride) }
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn idct_sse41_4x4<T: Sample>(
    in_vector: &mut [i32; 64], out_vector: &mut [T], stride: usize
) {
    unsafe { idct4::<T, true>(in_vector, out_vector, stride) }
}
