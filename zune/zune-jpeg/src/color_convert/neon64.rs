/*
 * Copyright (c) 2025.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! Aarch64 color conversion routines
//! NEON is mandatory on aarch64.

#![cfg(all(feature = "neon", target_arch = "aarch64"))]
use crate::sample::Sample;
use core::arch::aarch64::*;

use crate::color_convert::scalar::{CB_CF, CR_CF, C_G_CB_COEF_2, C_G_CR_COEF_1, YUV_RND, Y_CF};

const C_1: u64 = u64::from_ne_bytes([
    Y_CF.to_ne_bytes()[0],
    Y_CF.to_ne_bytes()[1],
    CR_CF.to_ne_bytes()[0],
    CR_CF.to_ne_bytes()[1],
    CB_CF.to_ne_bytes()[0],
    CB_CF.to_ne_bytes()[1],
    C_G_CR_COEF_1.to_ne_bytes()[0],
    C_G_CR_COEF_1.to_ne_bytes()[1]
]);
const C_2: u64 = u64::from_ne_bytes([
    C_G_CB_COEF_2.to_ne_bytes()[0],
    C_G_CB_COEF_2.to_ne_bytes()[1],
    0,
    0,
    0,
    0,
    0,
    0
]);

#[inline(always)]
unsafe fn ycbcr_to_rgb_baseline_no_clamp(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16]
) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
    unsafe {
        // NEON has 32 registers, so it is good idea to utilize a lot of variables at once

        let cb_cr_bias = vdupq_n_s16(128);
        // 0 - Y coeff, 1 - Cr, 2 - Cb, 3 - G1, 4 - G2
        let coefficients = vcombine_s16(vcreate_s16(C_1), vcreate_s16(C_2));

        let y0 = vld1q_s16(y.as_ptr().cast());
        let y1 = vld1q_s16(y[8..].as_ptr().cast());

        let cb0 = vld1q_s16(cb.as_ptr().cast());
        let cb1 = vld1q_s16(cb[8..].as_ptr().cast());

        let cr0 = vld1q_s16(cr.as_ptr().cast());
        let cr1 = vld1q_s16(cr[8..].as_ptr().cast());
        let _ = (cb_cr_bias, coefficients);
        ycc_core(y0, y1, cb0, cb1, cr0, cr1)
    }
}

/// The body of `ycbcr_to_rgb_baseline_no_clamp` over registers.
#[inline(always)]
unsafe fn ycc_core(
    y0: int16x8_t, y1: int16x8_t, mut cb0: int16x8_t, mut cb1: int16x8_t, mut cr0: int16x8_t,
    mut cr1: int16x8_t
) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
    unsafe {
        let cb_cr_bias = vdupq_n_s16(128);
        let coefficients = vcombine_s16(vcreate_s16(C_1), vcreate_s16(C_2));

        cb0 = vsubq_s16(cb0, cb_cr_bias);
        cb1 = vsubq_s16(cb1, cb_cr_bias);

        cr0 = vsubq_s16(cr0, cb_cr_bias);
        cr1 = vsubq_s16(cr1, cb_cr_bias);

        let bias = vdupq_n_s32(i32::from(YUV_RND));

        let acc0 = vmlal_laneq_s16::<0>(bias, vget_low_s16(y0), coefficients);
        let acc1 = vmlal_high_laneq_s16::<0>(bias, y0, coefficients);
        let acc2 = vmlal_laneq_s16::<0>(bias, vget_low_s16(y1), coefficients);
        let acc3 = vmlal_high_laneq_s16::<0>(bias, y1, coefficients);

        let r0 = vmlal_laneq_s16::<1>(acc0, vget_low_s16(cr0), coefficients);
        let r1 = vmlal_high_laneq_s16::<1>(acc1, cr0, coefficients);
        let r2 = vmlal_laneq_s16::<1>(acc2, vget_low_s16(cr1), coefficients);
        let r3 = vmlal_high_laneq_s16::<1>(acc3, cr1, coefficients);

        let b0 = vmlal_laneq_s16::<2>(acc0, vget_low_s16(cb0), coefficients);
        let b1 = vmlal_high_laneq_s16::<2>(acc1, cb0, coefficients);
        let b2 = vmlal_laneq_s16::<2>(acc2, vget_low_s16(cb1), coefficients);
        let b3 = vmlal_high_laneq_s16::<2>(acc3, cb1, coefficients);

        // Saturating shift right with signed -> unsigned saturation
        let qr0 = vqshrun_n_s32::<14>(r0);
        let qr1 = vqshrun_n_s32::<14>(r1);
        let qr2 = vqshrun_n_s32::<14>(r2);
        let qr3 = vqshrun_n_s32::<14>(r3);

        let mut g0 = vmlal_laneq_s16::<4>(acc0, vget_low_s16(cb0), coefficients);
        let mut g1 = vmlal_high_laneq_s16::<4>(acc1, cb0, coefficients);
        let mut g2 = vmlal_laneq_s16::<4>(acc2, vget_low_s16(cb1), coefficients);
        let mut g3 = vmlal_high_laneq_s16::<4>(acc3, cb1, coefficients);

        let qb0 = vqshrun_n_s32::<14>(b0);
        let qb1 = vqshrun_n_s32::<14>(b1);
        let qb2 = vqshrun_n_s32::<14>(b2);
        let qb3 = vqshrun_n_s32::<14>(b3);

        let r0 = vqmovn_u16(vcombine_u16(qr0, qr1));
        let r1 = vqmovn_u16(vcombine_u16(qr2, qr3));

        let b0 = vqmovn_u16(vcombine_u16(qb0, qb1));
        let b1 = vqmovn_u16(vcombine_u16(qb2, qb3));

        g0 = vmlal_laneq_s16::<3>(g0, vget_low_s16(cr0), coefficients);
        g1 = vmlal_high_laneq_s16::<3>(g1, cr0, coefficients);
        g2 = vmlal_laneq_s16::<3>(g2, vget_low_s16(cr1), coefficients);
        g3 = vmlal_high_laneq_s16::<3>(g3, cr1, coefficients);

        let qg0 = vqshrun_n_s32::<14>(g0);
        let qg1 = vqshrun_n_s32::<14>(g1);
        let qg2 = vqshrun_n_s32::<14>(g2);
        let qg3 = vqshrun_n_s32::<14>(g3);

        let g0 = vqmovn_u16(vcombine_u16(qg0, qg1));
        let g1 = vqmovn_u16(vcombine_u16(qg2, qg3));

        (
            vcombine_u8(r0, r1),
            vcombine_u8(g0, g1),
            vcombine_u8(b0, b1)
        )
    }
}

#[inline(always)]
pub fn ycbcr_to_rgb_neon(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    // call this in another function to tell RUST to vectorize this
    // storing
    unsafe {
        let (r, g, b) = ycbcr_to_rgb_baseline_no_clamp(y, cb, cr);
        vst3q_u8(out.as_mut_ptr(), uint8x16x3_t(r, g, b));
        *offset += 48;
    }
}

#[inline(always)]
unsafe fn store_px<const NC: usize>(r: uint8x16_t, g: uint8x16_t, b: uint8x16_t, out: *mut u8) {
    unsafe {
        if NC == 3 {
            vst3q_u8(out, uint8x16x3_t(r, g, b));
        } else {
            vst4q_u8(out, uint8x16x4_t(r, g, b, vdupq_n_u8(255)));
        }
    }
}

/// Horizontal fancy 2x upsample of eight samples `cur` given the sample
/// before (`prev` lane 7) and after (`next` lane 0), as
/// `upsample_horizontal_neon` computes it. At a row end the missing
/// neighbour is the end sample itself: `(4 v + 2) >> 2 == v`, which is the
/// upsampler's copied end sample.
#[inline(always)]
unsafe fn horiz(prev: int16x8_t, cur: int16x8_t, next: int16x8_t) -> (int16x8_t, int16x8_t) {
    unsafe {
        let p = vextq_s16::<7>(prev, cur);
        let n = vextq_s16::<1>(cur, next);
        let common = vaddq_s16(vmulq_s16(cur, vdupq_n_s16(3)), vdupq_n_s16(2));
        let even = vshrq_n_s16::<2>(vaddq_s16(common, p));
        let odd = vshrq_n_s16::<2>(vaddq_s16(common, n));
        (vzip1q_s16(even, odd), vzip2q_s16(even, odd))
    }
}

/// One output row: chroma rows of `cw` samples (given as eight-sample
/// vectors `vb`/`vr` from an offset, and single samples `sb`/`sr`) are
/// upsampled 2x horizontally and colour converted with the luma row.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn h2_row<const NC: usize, T: Sample>(
    y: &[T], out: &mut [u8], width: usize, cw: usize, vb: impl Fn(usize) -> int16x8_t,
    sb: impl Fn(usize) -> i16, vr: impl Fn(usize) -> int16x8_t, sr: impl Fn(usize) -> i16
) {
    assert!(cw >= 16 && width >= 16 && width <= 2 * cw);
    assert!(y.len() >= width && out.len() >= width * NC);
    unsafe {
        let mut carry: Option<(usize, [int16x8_t; 4])> = None;
        // Every aligned chunk has m0 + 8 <= cw because x + 16 <= width <= 2 cw.
        for q in 0..width / 16 {
            let x = q * 16;
            let m0 = x / 2;
            let [pcb, ccb, pcr, ccr] = match carry {
                Some((cq, v)) if cq == q => v,
                _ if m0 == 0 => {
                    let (b, r) = (vb(0), vr(0));
                    [vdupq_laneq_s16::<0>(b), b, vdupq_laneq_s16::<0>(r), r]
                }
                _ => [vb(m0 - 8), vb(m0), vr(m0 - 8), vr(m0)]
            };
            let (ncb, ncr) = if m0 + 16 <= cw {
                (vb(m0 + 8), vr(m0 + 8))
            } else if m0 + 8 < cw {
                (vdupq_n_s16(sb(m0 + 8)), vdupq_n_s16(sr(m0 + 8)))
            } else {
                (vdupq_laneq_s16::<7>(ccb), vdupq_laneq_s16::<7>(ccr))
            };
            carry = Some((q + 1, [ccb, ncb, ccr, ncr]));
            let (cb0, cb1) = horiz(pcb, ccb, ncb);
            let (cr0, cr1) = horiz(pcr, ccr, ncr);
            let y0 = T::ld8(y.as_ptr().add(x));
            let y1 = T::ld8(y.as_ptr().add(x + 8));
            let (r, g, b) = ycc_core(y0, y1, cb0, cb1, cr0, cr1);
            store_px::<NC>(r, g, b, out[x * NC..(x + 16) * NC].as_mut_ptr());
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
            let (r, g, b) = ycbcr_to_rgb_baseline_no_clamp(&ys, &tc[0], &tc[1]);
            store_px::<NC>(r, g, b, out[x * NC..(x + 16) * NC].as_mut_ptr());
        }
    }
}

/// One output row of h2v1 YCbCr: horizontal fancy upsampling of `cb` and
/// `cr` (one row each, `2 * cb.len()` samples wide) fused with the colour
/// conversion, giving the same bytes as `upsample_horizontal_neon` followed
/// by `ycbcr_to_rgb(a)_neon` over the row.
#[target_feature(enable = "neon")]
pub unsafe fn ycbcr_h2v1_row_neon<const NC: usize, T: Sample>(
    y: &[T], cb: &[T], cr: &[T], out: &mut [u8], width: usize
) {
    let cw = cb.len();
    assert!(cr.len() == cw);
    // SAFETY: h2_row only asks for vectors at o with o + 8 <= cw and samples below cw.
    unsafe {
        h2_row::<NC, T>(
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

/// One output row of h2v2 YCbCr: each chroma row is first upsampled
/// vertically against `near` (the row above for a top output row, below for
/// a bottom one), then horizontally, fused with the colour conversion. The
/// same bytes as `upsample_hv_neon` followed by `ycbcr_to_rgb(a)_neon`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ycbcr_h2v2_row_neon<const NC: usize, T: Sample>(
    y: &[T], cb: &[T], cb_near: &[T], cr: &[T], cr_near: &[T], out: &mut [u8],
    width: usize
) {
    let cw = cb.len();
    assert!(cr.len() == cw && cb_near.len() == cw && cr_near.len() == cw);
    let vv = |c: &[T], near: &[T], o: usize| -> int16x8_t {
        // SAFETY: bounds-checked slices of eight.
        unsafe {
            let a = T::ld8(c[o..o + 8].as_ptr());
            let b = T::ld8(near[o..o + 8].as_ptr());
            vshrq_n_s16::<2>(vaddq_s16(vaddq_s16(vmulq_s16(a, vdupq_n_s16(3)), vdupq_n_s16(2)), b))
        }
    };
    // `upsample_vertical_neon` for one sample.
    let sv = |c: &[T], near: &[T], m: usize| (c[m].get() * 3 + 2 + near[m].get()) >> 2;
    // SAFETY: as above.
    unsafe {
        h2_row::<NC, T>(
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

#[inline(always)]
pub fn ycbcr_to_rgba_neon(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    unsafe {
        let (r, g, b) = ycbcr_to_rgb_baseline_no_clamp(y, cb, cr);
        vst4q_u8(out.as_mut_ptr(), uint8x16x4_t(r, g, b, vdupq_n_u8(255)));
        *offset += 64;
    }
}
