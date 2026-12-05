//! Sample storage between the IDCT and colour conversion. The generic
//! paths keep `i16` samples; the fused NEON and x86-64 row paths keep `u8`, as the
//! IDCT output is already clamped to 0..=255, which halves those buffers.

use alloc::vec::Vec;

use crate::components::Components;
#[cfg(all(feature = "x86", target_arch = "x86"))]
use core::arch::x86 as xa;
#[cfg(all(feature = "x86", target_arch = "x86_64"))]
use core::arch::x86_64 as xa;

/// The vector tier a decode runs its fused row paths and `u8` transforms
/// with, picked once per decode (`JpegDecoder::simd_tier`).
#[allow(dead_code)]
pub(crate) mod simd {
    pub const NONE: u8 = 0;
    pub const NEON: u8 = 1;
    pub const SSE2: u8 = 2;
    pub const SSE41: u8 = 3;
    pub const AVX2: u8 = 4;
}

/// The buffers one component carries between the IDCT and the colour pass.
pub(crate) struct Bufs<'a, T> {
    pub raw: &'a mut Vec<T>,
    pub row: &'a mut Vec<T>,
    pub row_up: &'a mut Vec<T>,
    pub first: &'a mut Vec<T>
}

pub(crate) trait Sample: Copy + Default + 'static {
    fn bufs(c: &mut Components) -> Bufs<'_, Self>;
    fn from_clamped(v: i16) -> Self;
    fn get(self) -> i16;
    /// Eight samples widened to `i16`.
    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    unsafe fn ld8(p: *const Self) -> core::arch::aarch64::int16x8_t;
    /// Eight samples already clamped to 0..=255.
    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    unsafe fn st8(p: *mut Self, v: core::arch::aarch64::int16x8_t);
    /// Eight samples widened to `i16`.
    #[cfg(all(feature = "x86", any(target_arch = "x86", target_arch = "x86_64")))]
    unsafe fn ld8(p: *const Self) -> xa::__m128i;
    /// Eight samples already clamped to 0..=255.
    #[cfg(all(feature = "x86", any(target_arch = "x86", target_arch = "x86_64")))]
    unsafe fn st8(p: *mut Self, v: xa::__m128i);
}

impl Sample for i16 {
    fn bufs(c: &mut Components) -> Bufs<'_, i16> {
        Bufs {
            raw: &mut c.raw_coeff,
            row: &mut c.row,
            row_up: &mut c.row_up,
            first: &mut c.first_row_upsample_dest
        }
    }
    #[inline(always)]
    fn from_clamped(v: i16) -> i16 {
        v
    }
    #[inline(always)]
    fn get(self) -> i16 {
        self
    }
    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    #[inline(always)]
    unsafe fn ld8(p: *const i16) -> core::arch::aarch64::int16x8_t {
        unsafe { core::arch::aarch64::vld1q_s16(p) }
    }
    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    #[inline(always)]
    unsafe fn st8(p: *mut i16, v: core::arch::aarch64::int16x8_t) {
        unsafe { core::arch::aarch64::vst1q_s16(p, v) }
    }
    #[cfg(all(feature = "x86", any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    unsafe fn ld8(p: *const i16) -> xa::__m128i {
        unsafe { xa::_mm_loadu_si128(p.cast()) }
    }
    #[cfg(all(feature = "x86", any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    unsafe fn st8(p: *mut i16, v: xa::__m128i) {
        unsafe { xa::_mm_storeu_si128(p.cast(), v) }
    }
}

impl Sample for u8 {
    fn bufs(c: &mut Components) -> Bufs<'_, u8> {
        Bufs {
            raw: &mut c.raw_u8,
            row: &mut c.row_u8,
            row_up: &mut c.row_up_u8,
            first: &mut c.first_u8
        }
    }
    #[inline(always)]
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    fn from_clamped(v: i16) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn get(self) -> i16 {
        i16::from(self)
    }
    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    #[inline(always)]
    unsafe fn ld8(p: *const u8) -> core::arch::aarch64::int16x8_t {
        use core::arch::aarch64::*;
        unsafe { vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p))) }
    }
    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    #[inline(always)]
    unsafe fn st8(p: *mut u8, v: core::arch::aarch64::int16x8_t) {
        use core::arch::aarch64::*;
        unsafe { vst1_u8(p, vmovn_u16(vreinterpretq_u16_s16(v))) }
    }
    #[cfg(all(feature = "x86", any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    unsafe fn ld8(p: *const u8) -> xa::__m128i {
        use xa::*;
        unsafe { _mm_unpacklo_epi8(_mm_loadl_epi64(p.cast()), _mm_setzero_si128()) }
    }
    #[cfg(all(feature = "x86", any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    unsafe fn st8(p: *mut u8, v: xa::__m128i) {
        use xa::*;
        unsafe { _mm_storel_epi64(p.cast(), _mm_packus_epi16(v, v)) }
    }
}
