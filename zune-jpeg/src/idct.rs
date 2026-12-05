/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! Routines for IDCT
//!
//! Essentially we provide 2 routines for IDCT, a scalar implementation and a not super optimized
//! AVX2 one, i'll talk about them here.
//!
//! There are 2 reasons why we have the avx one
//! 1. No one compiles with -C target-features=avx2 hence binaries won't probably take advantage(even
//! if it exists).
//! 2. AVX employs zero short circuit in a way the scalar code cannot employ it.
//!     - AVX does this by checking for MCU's whose 63 AC coefficients are zero and if true, it writes
//!        values directly, if false, it goes the long way of calculating.
//!     -   Although this can be trivially implemented in the scalar version, it  generates code
//!         I'm not happy width(scalar version that basically loops and that is too many branches for me)
//!         The avx one does a better job of using bitwise or's with (`_mm256_or_si256`) which is magnitudes of faster
//!         than anything I could come up with
//!
//! The AVX code also has some cool transpose_u16 instructions which look so complicated to be cool
//! (spoiler alert, i barely understand how it works, that's why I credited the owner).
//!
#![allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    unused_parens,
    clippy::wildcard_imports
)]

use zune_core::log::debug;
use zune_core::options::DecoderOptions;

use crate::decoder::IDCTPtr;
use crate::idct::scalar::{idct_int, idct_int_1x1};

#[cfg(feature = "x86")]
pub mod avx2;
#[cfg(feature = "x86")]
pub mod sse2;
#[cfg(feature = "neon")]
pub mod neon;

pub mod scalar;

/// Choose an appropriate IDCT function
#[allow(unused_variables)]
pub fn choose_idct_func(options: &DecoderOptions) -> IDCTPtr {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[cfg(feature = "x86")]
    {
        if options.use_avx2() {
            debug!("Using vector integer IDCT");
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: `options.use_avx2()` only returns true if avx2 is supported.
                unsafe { avx2::idct_avx2(a,b,c) }
            };
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "x86"))]
    {
        if options.use_sse41() {
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: `options.use_sse41()` only returns true if SSE4.1 is supported.
                unsafe { sse2::idct_sse41::<i16>(a, b, c) }
            };
        }
        if options.use_sse2() {
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: SSE2 is part of x86-64.
                unsafe { sse2::idct_sse2::<i16>(a, b, c) }
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[cfg(feature = "neon")]
    {
        if options.use_neon() {
            debug!("Using vector integer IDCT");
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: `options.use_neon()` only returns true if neon is supported.
                unsafe { neon::idct_neon::<i16>(a,b,c) }
            };
        }
    }
    debug!("Using scalar integer IDCT");
    // use generic one
    return idct_int;
}

/// Choose a function to implement 4x4 IDCT.
///
/// These functions get the same input but have an extra contract: Only the first 4x4 block of
/// coefficients are non-zero. All other entries are zeroed.
///
/// **The callee must uphold that contract on return**
pub fn choose_idct_4x4_func(_options: &DecoderOptions) -> IDCTPtr {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[cfg(feature = "x86")]
    {
        if _options.use_avx2() {
            debug!("Using vector integer IDCT");
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: `options.use_avx2()` only returns true if avx2 is supported.
                unsafe { avx2::idct_avx2_4x4(a,b,c) }
            };
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "x86"))]
    {
        if _options.use_sse41() {
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: `options.use_sse41()` only returns true if SSE4.1 is supported.
                unsafe { sse2::idct_sse41_4x4::<i16>(a, b, c) }
            };
        }
        if _options.use_sse2() {
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: SSE2 is part of x86-64.
                unsafe { sse2::idct_sse2_4x4::<i16>(a, b, c) }
            };
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[cfg(feature = "neon")]
    {
        if _options.use_neon() {
            return |a: &mut [i32; 64], b: &mut [i16], c: usize| {
                // SAFETY: `options.use_neon()` only returns true if neon is supported.
                unsafe { neon::idct_neon_4x4::<i16>(a, b, c) }
            };
        }
    }
    scalar::idct4x4
}

/// `idct_int_1x1` into any sample type.
#[allow(dead_code, clippy::cast_possible_truncation)]
pub(crate) fn idct_1x1_any<T: crate::sample::Sample>(
    in_vector: &mut [i32; 64], out_vector: &mut [T], stride: usize
) {
    let v = (in_vector[0].wrapping_add(4).wrapping_add(1024) >> 3).clamp(0, 255) as i16;
    let coeff = T::from_clamped(v);
    // Rows past the end are dropped, as the vector transforms do.
    for r in 0..8 {
        if let Some(row) = out_vector.get_mut(r * stride..r * stride + 8) {
            row.fill(coeff);
        }
    }
}

/// The `u8`-sample transforms of the fused row paths, for the tier
/// `set_fused` picked: `four` when only the top-left 4x4 coefficients may be
/// nonzero (that contract as `choose_idct_4x4_func`'s), else the full 8x8.
///
/// # Safety
/// `simd` must be a tier the CPU supports (`JpegDecoder::simd_tier`).
#[cfg(any(feature = "x86", feature = "neon"))]
#[allow(unused_variables)]
#[inline(always)]
pub(crate) unsafe fn idct_u8(
    simd: u8, four: bool, in_vector: &mut [i32; 64], out: &mut [u8], stride: usize
) {
    use crate::sample::simd;
    unsafe {
        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        if simd == simd::NEON {
            return if four {
                neon::idct_neon_4x4::<u8>(in_vector, out, stride)
            } else {
                neon::idct_neon::<u8>(in_vector, out, stride)
            };
        }
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        // The AVX2 tier uses the SSE4.1 transforms (every AVX2 CPU has
        // SSE4.1): an AVX2 `u8` transform measured no faster.
        match (simd, four) {
            (simd::AVX2 | simd::SSE41, false) => return sse2::idct_sse41::<u8>(in_vector, out, stride),
            (simd::AVX2 | simd::SSE41, true) => return sse2::idct_sse41_4x4::<u8>(in_vector, out, stride),
            (simd::SSE2, false) => return sse2::idct_sse2::<u8>(in_vector, out, stride),
            (simd::SSE2, true) => return sse2::idct_sse2_4x4::<u8>(in_vector, out, stride),
            _ => {}
        }
    }
    unreachable!("no u8 transform for this tier")
}

pub fn choose_idct_1x1_func(_: &DecoderOptions) -> IDCTPtr {
    // These are simple stores, no alternative implementation for now
    idct_int_1x1
}

#[cfg(test)]
#[allow(unreachable_code)]
#[allow(dead_code)]
mod tests {
    use super::*;

    #[test]
    fn idct_test0() {
        let stride = 8;
        let mut coeff = [10; 64];
        let mut coeff2 = [10; 64];
        let mut output_scalar = [0; 64];
        let mut output_vector = [0; 64];
        let idct_func = choose_idct_func(&DecoderOptions::new_fast());
        idct_func(&mut coeff, &mut output_vector, stride);
        idct_int(&mut coeff2, &mut output_scalar, stride);
        assert_eq!(output_scalar, output_vector, "IDCT and scalar do not match");
    }

    #[test]
    fn do_idct_test1() {
        let stride = 8;
        let mut coeff = [14; 64];
        let mut coeff2 = [14; 64];
        let mut output_scalar = [0; 64];
        let mut output_vector = [0; 64];
        let idct_func = choose_idct_func(&DecoderOptions::new_fast());
        idct_func(&mut coeff, &mut output_vector, stride);
        idct_int(&mut coeff2, &mut output_scalar, stride);
        assert_eq!(output_scalar, output_vector, "IDCT and scalar do not match");
    }

    #[test]
    fn do_idct_test2() {
        let stride = 8;
        let mut coeff = [0; 64];
        coeff[0] = 255;
        coeff[63] = -256;
        let mut coeff2 = coeff;
        let mut output_scalar = [0; 64];
        let mut output_vector = [0; 64];
        let idct_func = choose_idct_func(&DecoderOptions::new_fast());
        idct_func(&mut coeff, &mut output_vector, stride);
        idct_int(&mut coeff2, &mut output_scalar, stride);
        assert_eq!(output_scalar, output_vector, "IDCT and scalar do not match");
    }

    #[test]
    fn do_idct_zeros() {
        let stride = 8;
        let mut coeff = [0; 64];
        let mut coeff2 = [0; 64];
        let mut output_scalar = [0; 64];
        let mut output_vector = [0; 64];
        let idct_func = choose_idct_func(&DecoderOptions::new_fast());
        idct_func(&mut coeff, &mut output_vector, stride);
        idct_int(&mut coeff2, &mut output_scalar, stride);
        assert_eq!(output_scalar, output_vector, "IDCT and scalar do not match");
    }

    #[test]
    fn idct_4x4() {
        #[rustfmt::skip]
        const A: [i32; 32] = [
            -254, -7, 0, 0, 0, 0, 0, 0,
            7, 0, -30, 32,  0, 0, 0, 0,
            7, 0, -30, 32,  0, 0, 0, 0,
            7, 0, -30, 32,  0, 0, 0, 0,
        ];

        let v: Vec<IDCTPtr> = vec![
            choose_idct_func(&DecoderOptions::new_safe()),
            choose_idct_4x4_func(&DecoderOptions::new_safe()),
            choose_idct_func(&DecoderOptions::new_fast()),
            choose_idct_4x4_func(&DecoderOptions::new_fast()),
        ];
        let dct_names = vec![
            "safe idct",
            "safe idct 4x4",
            "fast idct",
            "fast idct 4x4",
        ];

        let mut color = vec![];

        for idct in v {
            let mut a = [0i32; 64];
            a[..32].copy_from_slice(&A);
            let mut b = [0i16; 64];

            idct(&mut a, &mut b, 8);

            color.push(b);
        }

        for (wnd, name) in color.windows(2).zip(&dct_names) {
            let [a, b] = wnd else { unreachable!() };
            assert_eq!(a, b, "{name}");
        }
    }
}
