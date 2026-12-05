/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

#![allow(
    clippy::if_not_else,
    clippy::similar_names,
    clippy::inline_always,
    clippy::doc_markdown,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]

//! This file exposes a single struct that can decode a huffman encoded
//! Bitstream in a JPEG file
//!
//! This code is optimized for speed.
//! It's meant to be super duper super fast, because everyone else depends on this being fast.
//! It's (annoyingly) serial hence we cant use parallel bitstreams(it's variable length coding.)
//!
//! Furthermore, on the case of refills, we have to do bytewise processing because the standard decided
//! that we want to support markers in the middle of streams(seriously few people use RST markers).
//!
//! So we pull in all optimization steps:
//! - use `inline[always]`? ✅ ,
//! - pre-execute most common cases ✅,
//! - add random comments ✅
//! -  fast paths ✅.
//!
//! Speed-wise: It is probably the fastest JPEG BitStream decoder to ever sail the seven seas because of
//! a couple of optimization tricks.
//! 1. Fast refills from libjpeg-turbo
//! 2. As few as possible branches in decoder fast paths.
//! 3. Accelerated AC table decoding borrowed from stb_image.h written by Fabian Gissen (@ rygorous),
//! improved by me to handle more cases.
//! 4. Safe and extensible routines(e.g. cool ways to eliminate bounds check)
//! 5. No unsafe here, apart from the direct-window slice in `win_of`
//!
//! Readability comes as a second priority(I tried with variable names this time, and we are wayy better than libjpeg).
//!
//! Anyway if you are reading this it means your cool and I hope you get whatever part of the code you are looking for
//! (or learn something cool)
//!
//! Knock yourself out.
use alloc::format;
use alloc::string::ToString;
use zune_core::log::warn;
use core::cmp::min;

use zune_core::bytestream::{ZByteReaderTrait, ZReader};

use crate::errors::DecodeErrors;
use crate::huffman::{HuffmanTable, HUFF_LOOKAHEAD};
use crate::marker::Marker;
use crate::mcu::DCT_BLOCK;
use crate::misc::UN_ZIGZAG;

macro_rules! decode_huff {
    ($stream:tt,$symbol:tt,$table:tt) => {
        let mut code_length = $symbol >> HUFF_LOOKAHEAD;

        ($symbol) &= (1 << HUFF_LOOKAHEAD) - 1;

        if code_length > i32::from(HUFF_LOOKAHEAD)
        {
            // if the symbol cannot be resolved in the first HUFF_LOOKAHEAD bits,
            // we know it lies somewhere between HUFF_LOOKAHEAD and 16 bits since jpeg imposes 16 bit
            // limit, we can therefore look 16 bits ahead and try to resolve the symbol
            // starting from 1+HUFF_LOOKAHEAD bits.
            $symbol = ($stream).peek_bits::<16>() as i32;
            // (Credits to Sean T. Barrett stb library for this optimization)
            // maxcode is pre-shifted 16 bytes long so that it has (16-code_length)
            // zeroes at the end hence we do not need to shift in the inner loop.
            while code_length < 17{
                if $symbol < $table.maxcode[code_length as usize]  {
                    break;
                }
                code_length += 1;
            }

            if code_length == 17{
                // symbol could not be decoded.
                //
                // We may think, lets fake zeroes, noo
                // panic, because Huffman codes are sensitive, probably everything
                // after this will be corrupt, so no need to continue.
                // panic!("Bad Huffman code length");
                return Err(DecodeErrors::Format(format!("Bad Huffman Code 0x{:X}, corrupt JPEG",$symbol)))
            }

            $symbol >>= (16-code_length);
            ($symbol) = i32::from(
                ($table).values
                    [(($symbol + ($table).offset[code_length as usize]) & 0xFF) as usize],
            );
        }
        if code_length> i32::from(($stream).bits_left){
            return Err(DecodeErrors::Format(format!("Code length {code_length}  more than bits left {}",($stream).bits_left)))
        }
        // drop bits read
        ($stream).drop_bits(code_length as u8);
    };
}

/// A `BitStream` struct, a bit by bit reader with super powers
///
#[rustfmt::skip]
#[derive(Clone)]
pub(crate) struct BitStream {
    /// A MSB type buffer that is used for some certain operations
    pub buffer:              u64,
    /// A TOP  aligned MSB type buffer that is used to accelerate some operations like
    /// peek_bits and get_bits.
    ///
    /// By top aligned, I mean the top bit (63) represents the top bit in the buffer.
    aligned_buffer:          u64,
    /// Tell us the bits left the two buffer
    pub(crate) bits_left:    u8,
    /// Did we find a marker(RST/EOF) during decoding?
    pub marker:              Option<Marker>,
    /// An i16 with the bit corresponding to successive_low set to 1, others 0.
    pub successive_low_mask: i16,
    spec_start:              u8,
    spec_end:                u8,
    pub eob_run:             i32,
    pub overread_by:         usize,
    /// True if we have seen end of image marker.
    /// Don't read anything after that.
    pub seen_eoi:            bool,
    /// Direct-window decoding state (see `Fast`); `fwin` is null when off.
    pub(crate) f:            Fast,
    fwin:                    *const u8,
    fwin_len:                usize,
    /// Window bytes before the first marker, for AC refinement blocks.
    fsafe:                   usize,
    /// Input offsets: the first marker at or after `fmark_from` is at
    /// `fmark` (empty range when `fmark_from > fmark`).
    fmark_from:              usize,
    fmark:                   usize,
    /// Direct-window decoding is allowed: the unsafe-enabled build and the
    /// decoder's `use_unsafe` option (see `set_fast`).
    fast_on:                 bool,
    /// Zero bits put into the buffer in place of data (past a marker, past
    /// EOI, or past the end of the input) since the last `reset`. They are
    /// the newest bits, so more of them than `bits_left` means some were
    /// decoded.
    pad:                     u32,
    /// Sticky: decoding read synthesized bits, or a scan stopped before its
    /// last data unit.
    pub(crate) cut:          bool,
}

/// Direct-window decoding needs the unsafe-enabled build.
const FAST: bool = cfg!(any(feature = "x86", feature = "neon"));

/// The input window `fast_begin_if` recorded. Only called while `fwin` is
/// non-null, which needs `FAST`.
#[inline(always)]
fn win_of<'a>(p: *const u8, len: usize) -> &'a [u8] {
    #[cfg(any(feature = "x86", feature = "neon"))]
    {
        // SAFETY: `p`/`len` are the reader's window taken in `fast_begin_if`;
        // the reader is not read, skipped or dropped until `fast_end` clears
        // `fwin`, so the bytes stay valid and unchanged while it is set.
        unsafe { core::slice::from_raw_parts(p, len) }
    }
    #[cfg(not(any(feature = "x86", feature = "neon")))]
    {
        let _ = (p, len);
        &[]
    }
}

/// Bit reader state while entropy data is read straight from the input
/// window. Bits are top-aligned in `acc`; the `nb` top bits are valid and
/// the bits below them are either zero or the true upcoming input bits.
/// `p` counts window bytes taken. `d` is how many of the `nb` bits the
/// byte-at-a-time reader would not have read yet: it reads 32 bits at a
/// refill point that finds fewer than its threshold (32 at symbol starts,
/// 1 before single correction bits), so its state is `nb - d` buffered bits
/// and `d / 8` data bytes further back in the input (`fast_end`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Fast {
    acc:   u64,
    nb:    u32,
    p:     usize,
    d:     u32,
    e_buf: u64,
    e_al:  u64,
    e_bl:  u8,
}

#[inline(always)]
fn has_ff64(w: u64) -> bool {
    let v = !w;
    (v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080) != 0
}

impl Fast {
    /// Load the window until at least 56 bits are buffered. False when the
    /// window is too short or a marker is in reach.
    #[inline(always)]
    fn load(&mut self, win: &[u8]) -> bool {
        let Some(b8) = win.get(self.p..self.p + 8) else { return false };
        let w = u64::from_be_bytes(b8.try_into().unwrap());
        if has_ff64(w) {
            while self.nb < 56 {
                let b = win[self.p];
                if b == 0xFF {
                    if win.get(self.p + 1) != Some(&0) {
                        return false;
                    }
                    self.p += 2;
                } else {
                    self.p += 1;
                }
                self.acc |= u64::from(b) << (56 - self.nb);
                self.nb += 8;
                // `d` may sit below zero (wrapped) until the load lifts it
                self.d = self.d.wrapping_add(8);
                if self.p + 2 > win.len() {
                    return false;
                }
            }
        } else {
            self.acc |= w >> self.nb;
            let k = (63 - self.nb) >> 3;
            self.p += k as usize;
            self.d = self.d.wrapping_add(k * 8);
            self.nb |= 56;
        }
        true
    }
    /// A refill point of the byte-at-a-time reader with threshold `t`.
    #[inline(always)]
    fn refill_at(&mut self, win: &[u8], t: u32) -> bool {
        if self.nb.wrapping_sub(self.d) < t {
            self.d = self.d.wrapping_sub(32);
        }
        if self.d > 63 || self.nb < 32 {
            // d wrapped (the old reader holds more than us), or fewer bits
            // are left than one symbol and its extra bits can take
            return self.load(win) && self.d <= 63;
        }
        true
    }
    #[inline(always)]
    fn refill(&mut self, win: &[u8]) -> bool {
        self.refill_at(win, 32)
    }
    #[inline(always)]
    fn drop(&mut self, n: u32) {
        self.acc <<= n;
        self.nb -= n;
    }
    /// `n` in 1..=16
    #[inline(always)]
    fn get(&mut self, n: u32) -> i32 {
        let v = (self.acc >> (64 - n)) as i32;
        self.drop(n);
        v
    }
}

macro_rules! fhuff {
    ($f:ident, $symbol:ident, $table:expr) => {
        let mut code_length = $symbol >> HUFF_LOOKAHEAD;
        ($symbol) &= (1 << HUFF_LOOKAHEAD) - 1;
        if code_length > i32::from(HUFF_LOOKAHEAD) {
            $symbol = ($f.acc >> 48) as i32;
            while code_length < 17 {
                if $symbol < $table.maxcode[code_length as usize] {
                    break;
                }
                code_length += 1;
            }
            if code_length == 17 {
                return None;
            }
            $symbol >>= 16 - code_length;
            ($symbol) = i32::from(
                ($table).values[(($symbol + ($table).offset[code_length as usize]) & 0xFF) as usize]
            );
        }
        $f.drop(code_length as u32);
    };
}

impl BitStream {
    /// Create a new BitStream
    #[rustfmt::skip]
    pub(crate) fn new() -> BitStream {
        BitStream {
            buffer:              0,
            aligned_buffer:      0,
            bits_left:           0,
            marker:              None,
            successive_low_mask: 1,
            spec_start:          0,
            spec_end:            0,
            eob_run:             0,
            overread_by:         0,
            seen_eoi:            false,
            f:                   Fast::default(),
            fwin:                core::ptr::null(),
            fwin_len:            0,
            fsafe:               0,
            fmark_from:          1,
            fmark:               0,
            fast_on:             false,
            pad:                 0,
            cut:                 false,
        }
    }

    /// Create a new Bitstream for progressive decoding
    #[allow(clippy::redundant_field_names)]
    #[rustfmt::skip]
    pub(crate) fn new_progressive(al: u8, spec_start: u8, spec_end: u8) -> BitStream {
        BitStream {
            buffer:              0,
            aligned_buffer:      0,
            bits_left:           0,
            marker:              None,
            successive_low_mask: 1i16 << al,
            spec_start:          spec_start,
            spec_end:            spec_end,
            eob_run:             0,
            overread_by:         0,
            seen_eoi:            false,
            f:                   Fast::default(),
            fwin:                core::ptr::null(),
            fwin_len:            0,
            fsafe:               0,
            fmark_from:          1,
            fmark:               0,
            fast_on:             false,
            pad:                 0,
            cut:                 false,
        }
    }

    /// Refill the bit buffer by (a maximum of) 32 bits
    ///
    /// # Arguments
    ///  - `reader`:`&mut BufReader<R>`: A mutable reference to an underlying
    ///    File/Memory buffer containing a valid JPEG stream
    ///
    /// This function will only refill if `self.count` is less than 32
    #[inline(always)] // to many call sites? ( perf improvement by 4%)
    pub fn refill<T>(&mut self, reader: &mut ZReader<T>) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        /// Macro version of a single byte refill.
        /// Arguments
        /// buffer-> our io buffer, because rust macros cannot get values from
        /// the surrounding environment bits_left-> number of bits left
        /// to full refill
        macro_rules! refill {
            ($buffer:expr,$byte:expr,$bits_left:expr) => {
                // read a byte from the stream
                // past the end, the byte read is a zero in place of data
                let past = reader.eof()?;
                $byte = u64::from(reader.read_u8());
                if past {
                    self.pad = self.pad.saturating_add(8);
                }
                self.overread_by += usize::from(reader.eof()?);
                // append to the buffer
                // JPEG is a MSB type buffer so that means we append this
                // to the lower end (0..8) of the buffer and push the rest bits above..
                $buffer = ($buffer << 8) | $byte;
                // Increment bits left
                $bits_left += 8;
                // Check for special case  of OxFF, to see if it's a stream or a marker
                if $byte == 0xff {
                    // read next byte
                    let mut next_byte = u64::from(reader.read_u8());
                    // Byte snuffing, if we encounter byte snuff, we skip the byte
                    if next_byte != 0x00 {
                        // skip that byte we read
                        while next_byte == 0xFF {
                            next_byte = u64::from(reader.read_u8());
                        }

                        if next_byte != 0x00 {
                            // Undo the byte append and return
                            $buffer >>= 8;
                            $bits_left -= 8;

                            if $bits_left != 0 {
                                self.aligned_buffer = $buffer << (64 - $bits_left);
                            }

                            let marker = Marker::from_u8(next_byte as u8);
                            self.marker = marker;

                            if let Some(Marker::UNKNOWN(_)) = marker{
                                return Err(DecodeErrors::Format("Unknown marker in bit stream".to_string()));
                            }
                            if next_byte == 0xD9 {
                                // special handling for eoi, fill some bytes,even if its zero,
                                // removes some panics
                                self.buffer <<= 8;
                                self.bits_left += 8;
                                self.pad = self.pad.saturating_add(8);
                                self.aligned_buffer = self.buffer << (64 - self.bits_left);
                            }

                            return Ok(false);
                        }
                    }
                }
            };
        }

        // 32 bits is enough for a decode(16 bits) and receive_extend(max 16 bits)
        if self.bits_left < 32 {
            if self.marker.is_some() || self.seen_eoi {
                // found a marker, or we are in EOI
                // also we are in over-reading mode, where we fill it with zeroes

                // fill with zeroes
                self.buffer <<= 32;
                self.bits_left += 32;
                self.pad = self.pad.saturating_add(32);
                self.aligned_buffer = self.buffer << (64 - self.bits_left);
                return Ok(true);
            }

            if self.overread_by > 0 {
                if self.bits_left == 0 {
                    return Err(DecodeErrors::ExhaustedData);
                }
                // We already hit EOF while refilling. Continue consuming the buffered bits
                // but don't synthesize additional bytes from zero-fill.
                return Ok(true);
            }

            // we optimize for the case where we don't have 255 in the stream and have 4 bytes left
            // as it is the common case
            //
            // so we always read 4 bytes, if read_fixed_bytes errors out, the cursor is
            // guaranteed not to advance in case of failure (is this true), so
            // we revert the read later on (if we have 255), if this fails, we use the normal
            // byte at a time read

            if let Ok(bytes) = reader.read_fixed_bytes_or_error::<4>() {
                // we have 4 bytes to spare, read the 4 bytes into a temporary buffer
                // create buffer
                let msb_buf = u32::from_be_bytes(bytes);
                // check if we have 0xff
                if !has_byte(msb_buf, 255) {
                    self.bits_left += 32;
                    self.buffer <<= 32;
                    self.buffer |= u64::from(msb_buf);
                    self.aligned_buffer = self.buffer << (64 - self.bits_left);
                    return Ok(true);
                }

                reader.rewind(4)?;
            }
            // This serves two reasons,
            // 1: Make clippy shut up
            // 2: Favour register reuse
            let mut byte;
            // 4 refills, if all succeed the stream should contain enough bits to decode a
            // value
            refill!(self.buffer, byte, self.bits_left);
            refill!(self.buffer, byte, self.bits_left);
            refill!(self.buffer, byte, self.bits_left);
            refill!(self.buffer, byte, self.bits_left);
            // Construct an MSB buffer whose top bits are the bitstream we are currently holding.
            self.aligned_buffer = self.buffer << (64 - self.bits_left);
        }
        return Ok(true);
    }
    /// Decode the DC coefficient in a MCU block.
    ///
    /// The decoded coefficient is written to `dc_prediction`
    ///
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::unwrap_used
    )]
    #[inline(always)]
    fn decode_dc<T>(
        &mut self, reader: &mut ZReader<T>, dc_table: &HuffmanTable, dc_prediction: &mut i32
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        let (mut symbol, r);

        if self.bits_left < 32 {
            self.refill(reader)?;
        };
        // look a head HUFF_LOOKAHEAD bits into the bitstream
        symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
        symbol = dc_table.lookup[symbol as usize];

        decode_huff!(self, symbol, dc_table);

        if symbol != 0 {
            r = self.get_bits(symbol as u8);
            symbol = huff_extend(r, symbol);
        }
        // Update DC prediction
        *dc_prediction = dc_prediction.wrapping_add(symbol);

        return Ok(true);
    }

    /// Like `decode_dc` but we do not need the result of the component, we only want to remove it
    /// from the bitstream of the MCU.
    fn discard_dc<T>(
        &mut self, reader: &mut ZReader<T>, dc_table: &HuffmanTable
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        let mut symbol;

        if self.bits_left < 32 {
            self.refill(reader)?;
        };
        // look a head HUFF_LOOKAHEAD bits into the bitstream
        symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
        symbol = dc_table.lookup[symbol as usize];

        decode_huff!(self, symbol, dc_table);

        if symbol != 0 {
            let _ = self.get_bits(symbol as u8);
        }

        return Ok(true);
    }

    /// Decode a Minimum Code Unit(MCU) as quickly as possible
    ///
    /// # Arguments
    /// - reader: The bitstream from where we read more bits.
    /// - dc_table: The Huffman table used to decode the DC coefficient
    /// - ac_table: The Huffman table used to decode AC values
    /// - block: A memory region where we will write out the decoded values
    /// - DC prediction: Last DC value for this component
    ///
    #[allow(
        clippy::many_single_char_names,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    #[inline(never)]
    pub fn decode_mcu_block<T>(
        &mut self, reader: &mut ZReader<T>, dc_table: &HuffmanTable, ac_table: &HuffmanTable,
        qt_table: &[i32; DCT_BLOCK], block: &mut [i32; 64], dc_prediction: &mut i32
    ) -> Result<u16, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        // Get fast AC table as a reference before we enter the hot path
        let ac_lookup = ac_table.ac_lookup.as_ref().unwrap();

        let (mut symbol, mut r, mut fast_ac);
        // Decode AC coefficients
        let mut pos: usize = 1;
        if  self.bits_left < 1 && self.marker.is_some() {
            return Err(DecodeErrors::Format(
                "No more bytes left in stream before marker".to_string()
            ));
        }
        // decode DC, dc prediction will contain the value
        self.decode_dc(reader, dc_table, dc_prediction)?;

        // set dc to be the dc prediction.
        block[0] = dc_prediction.wrapping_mul(qt_table[0]);

        while pos < 64 {
            self.refill(reader)?;
            symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
            fast_ac = ac_lookup[symbol as usize];
            symbol = ac_table.lookup[symbol as usize];

            if fast_ac != 0 {
                //  FAST AC path
                pos += ((fast_ac >> 4) & 15) as usize; // run
                let t_pos = UN_ZIGZAG[min(pos, 63)] & 63;

                block[t_pos] = i32::from(fast_ac >> 8) * (qt_table[t_pos]); // Value
                self.drop_bits((fast_ac & 15) as u8);
                pos += 1;
            } else {
                decode_huff!(self, symbol, ac_table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol != 0 {
                    pos += r as usize;
                    r = self.get_bits(symbol as u8);
                    symbol = huff_extend(r, symbol);
                    let t_pos = UN_ZIGZAG[pos & 63] & 63;

                    block[t_pos] = symbol * qt_table[t_pos];

                    pos += 1;
                } else if r != 15 {
                    return Ok(pos as u16);
                } else {
                    pos += 16;
                }
            }
        }

        return Ok(64);
    }

    /// Advance the bitstream over a block but ignore the data contained.
    ///
    /// This updates DC prediction but we never dequantize and we never do any Zig-Zag translation
    /// either. Still returns the index of the last component read.
    pub fn discard_mcu_block<T>(
        &mut self, reader: &mut ZReader<T>, dc_table: &HuffmanTable, ac_table: &HuffmanTable
    ) -> Result<u16, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        // Get fast AC table as a reference before we enter the hot path
        let ac_lookup = ac_table.ac_lookup.as_ref().unwrap();

        let (mut symbol, mut r, mut fast_ac);
        // Decode AC coefficients
        let mut pos: usize = 1;

        // decode DC, dc prediction will contain the value
        self.discard_dc(reader, dc_table)?;

        while pos < 64 {
            self.refill(reader)?;
            symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
            fast_ac = ac_lookup[symbol as usize];
            symbol = ac_table.lookup[symbol as usize];

            if fast_ac != 0 {
                //  FAST AC path
                pos += ((fast_ac >> 4) & 15) as usize; // run

                self.drop_bits((fast_ac & 15) as u8);
                pos += 1;
            } else {
                decode_huff!(self, symbol, ac_table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol != 0 {
                    pos += r as usize;
                    // Advance over bits but ignore.
                    let _ = self.get_bits(symbol as u8);

                    pos += 1;
                } else if r != 15 {
                    return Ok(pos as u16);
                } else {
                    pos += 16;
                }
            }
        }

        return Ok(64);
    }

    /// Peek `look_ahead` bits ahead without discarding them from the buffer
    #[inline(always)]
    #[allow(clippy::cast_possible_truncation)]
    const fn peek_bits<const LOOKAHEAD: u8>(&self) -> i32 {
        (self.aligned_buffer >> (64 - LOOKAHEAD)) as i32
    }

    /// Discard the next `N` bits without checking
    #[inline]
    fn drop_bits(&mut self, n: u8) {
        // PS: Its a good check, but triggers fuzzer and a lot of false positives
        //debug_assert!(self.bits_left >= n);
        //self.bits_left -= n;
        self.bits_left = self.bits_left.saturating_sub(n);
        self.aligned_buffer <<= n;
    }

    /// Read `n_bits` from the buffer  and discard them
    #[inline(always)]
    #[allow(clippy::cast_possible_truncation)]
    fn get_bits(&mut self, n_bits: u8) -> i32 {
        let mask = (1_u64 << n_bits) - 1;

        self.aligned_buffer = self.aligned_buffer.rotate_left(u32::from(n_bits));
        let bits = (self.aligned_buffer & mask) as i32;
        self.bits_left = self.bits_left.wrapping_sub(n_bits);
        bits
    }

    /// Decode a DC block
    #[allow(clippy::cast_possible_truncation)]
    #[inline]
    pub(crate) fn decode_prog_dc_first<T>(
        &mut self, reader: &mut ZReader<T>, dc_table: &HuffmanTable, block: &mut i16,
        dc_prediction: &mut i32
    ) -> Result<(), DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        self.decode_dc(reader, dc_table, dc_prediction)?;
        *block = (*dc_prediction as i16).wrapping_mul(self.successive_low_mask);
        return Ok(());
    }
    #[inline]
    pub(crate) fn decode_prog_dc_refine<T>(
        &mut self, reader: &mut ZReader<T>, block: &mut i16
    ) -> Result<(), DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        // refinement scan
        if self.bits_left < 1 {
            self.refill(reader)?;
            // if we find a marker, it may happens we don't refill.
            // So let's confirm again that refill worked
            if self.bits_left < 1 {
                return Err(DecodeErrors::Format(
                    "Marker found where not expected in refine bit".to_string()
                ));
            }
        }

        if self.get_bit() == 1 {
            *block = block.wrapping_add(self.successive_low_mask);
        }

        Ok(())
    }

    /// Get a single bit from the bitstream
    fn get_bit(&mut self) -> u8 {
        let k = (self.aligned_buffer >> 63) as u8;
        // discard a bit
        self.drop_bits(1);
        return k;
    }
    pub(crate) fn decode_mcu_ac_first<T>(
        &mut self, reader: &mut ZReader<T>, ac_table: &HuffmanTable, block: &mut [i16; 64]
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        let fast_ac = ac_table.ac_lookup.as_ref().unwrap();
        let bit = self.successive_low_mask;

        let mut k = self.spec_start as usize;
        let (mut symbol, mut r, mut fac);

        // EOB runs are handled in mcu_prog.rs
        'block: loop {
            self.refill(reader)?;
            // Check for marker in the stream

            symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
            fac = fast_ac[symbol as usize];
            symbol = ac_table.lookup[symbol as usize];

            if fac != 0 {
                // fast ac path
                k += ((fac >> 4) & 15) as usize; // run
                let v = (fac >> 8).wrapping_mul(bit);
                block[UN_ZIGZAG[min(k, 63)] & 63] = v; // value
                self.drop_bits((fac & 15) as u8);
                k += 1;
            } else {
                decode_huff!(self, symbol, ac_table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol != 0 {
                    k += r as usize;
                    r = self.get_bits(symbol as u8);
                    symbol = huff_extend(r, symbol);
                    let v = (symbol as i16).wrapping_mul(bit);
                    block[UN_ZIGZAG[k & 63] & 63] = v;
                    k += 1;
                } else {
                    if r != 15 {
                        self.eob_run = 1 << r;
                        self.eob_run += self.get_bits(r as u8);
                        self.eob_run -= 1;
                        break;
                    }

                    k += 16;
                }
            }

            if k > self.spec_end as usize {
                break 'block;
            }
        }
        return Ok(true);
    }
    #[allow(clippy::too_many_lines, clippy::op_ref)]
    fn ac_refine_scalar<T>(
        &mut self, reader: &mut ZReader<T>, table: &HuffmanTable, block: &mut [i16; 64]
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        let bit = self.successive_low_mask;

        let mut k = self.spec_start;
        let (mut symbol, mut r);

        if self.eob_run == 0 {
            'no_eob: loop {
                // Decode a coefficient from the bit stream
                self.refill(reader)?;

                symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
                symbol = table.lookup[symbol as usize];

                decode_huff!(self, symbol, table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol == 0 {
                    if r != 15 {
                        // EOB run is 2^r + bits
                        self.eob_run = 1 << r;
                        self.eob_run += self.get_bits(r as u8);
                        // EOB runs are handled by the eob logic
                        break 'no_eob;
                    }
                } else {
                    // libjpeg-turbo also doesn't return an error here, so let's also warn.
                    if symbol != 1 {
                        warn!("Bad Huffman code, corrupt JPEG?");
                    }
                    // get sign bit
                    // We assume we have enough bits, which should be correct for sane images
                    // since we refill by 32 above
                    if self.get_bit() == 1 {
                        symbol = i32::from(bit);
                    } else {
                        symbol = i32::from(-bit);
                    }
                }

                // Advance over already nonzero coefficients  appending
                // correction bits to the non-zeroes.
                // A correction bit is 1 if the absolute value of the coefficient must be increased

                if k <= self.spec_end {
                    'advance_nonzero: loop {
                        let coefficient = &mut block[UN_ZIGZAG[k as usize & 63] & 63];

                        if *coefficient != 0 {
                            if self.bits_left < 1 {
                                self.refill(reader)?;
                                if self.bits_left < 1 && self.marker.is_some() {
                                    return Err(DecodeErrors::Format(
                                        "Marker found where not expected in refine bit".to_string()
                                    ));
                                }
                            }
                            let b = self.get_bit();
                            correct(coefficient, b, bit);
                        } else {
                            r -= 1;

                            if r < 0 {
                                // reached target zero coefficient.
                                break 'advance_nonzero;
                            }
                        };

                        if k == self.spec_end {
                            break 'advance_nonzero;
                        }

                        k += 1;
                    }
                }

                if symbol != 0 {
                    let pos = UN_ZIGZAG[k as usize & 63];
                    // output new non-zero coefficient.
                    block[pos & 63] = symbol as i16;
                }

                k += 1;

                if k > self.spec_end {
                    break 'no_eob;
                }
            }
        }
        if self.eob_run > 0 {
            // only run if block does not consists of purely zeroes
            if &block[1..] != &[0; 63] {
                self.refill(reader)?;

                while k <= self.spec_end {
                    let coefficient = &mut block[UN_ZIGZAG[k as usize & 63] & 63];

                    if *coefficient != 0 {
                        let b = self.get_bit();
                        correct(coefficient, b, bit);
                    }
                    if self.bits_left < 1 {
                        // refill at the last possible moment
                        self.refill(reader)?;
                    }
                    k += 1;
                }
            }
            // count a block completed in EOB run
            self.eob_run -= 1;
        }
        return Ok(true);
    }

    /// AC refinement over a per-block nonzero bitmap (zigzag order) instead
    /// of every coefficient. Every refill and every bit is consumed at the
    /// same point as in `ac_refine_scalar`, and any state the bitmap path does
    /// not cover is handed to the scalar code. `nz` is the block's nonzero map
    /// on entry, read only by the direct-window path.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn decode_mcu_ac_refine<T>(
        &mut self, reader: &mut ZReader<T>, table: &HuffmanTable, block: &mut [i16; 64],
        nz: &mut u64
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        if !self.fwin.is_null() {
            if self.spec_start != 0
                && self.spec_start <= self.spec_end
                && self.spec_end <= 63
                && self.f.p + REFINE_REACH <= self.fsafe
            {
                let win = win_of(self.fwin, self.fwin_len);
                let mut f = self.f;
                let mut eob = self.eob_run;
                let r = fast_refine(
                    &mut f,
                    win,
                    table,
                    block,
                    nz,
                    self.successive_low_mask,
                    self.spec_start,
                    self.spec_end,
                    &mut eob
                );
                // On an error the stored reader stays at the block start.
                r?;
                self.f = f;
                self.eob_run = eob;
                return Ok(true);
            }
            self.fast_end(reader);
        }
        if self.spec_start == 0 || self.spec_start > self.spec_end || self.spec_end > 63 {
            return self.ac_refine_scalar(reader, table, block);
        }
        let bit = self.successive_low_mask;
        let (start, end) = (self.spec_start, self.spec_end);
        let band = band_mask(start, end);
        let mut map = 0;
        let mut built = false;
        let mut k = start;

        if self.eob_run == 0 {
            loop {
                self.refill(reader)?;
                let mut symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
                symbol = table.lookup[symbol as usize];
                decode_huff!(self, symbol, table);
                let r = symbol >> 4;
                symbol &= 15;
                if symbol == 0 {
                    if r != 15 {
                        self.eob_run = 1 << r;
                        self.eob_run += self.get_bits(r as u8);
                        break;
                    }
                } else {
                    if symbol != 1 {
                        warn!("Bad Huffman code, corrupt JPEG?");
                    }
                    symbol = if self.get_bit() == 1 { i32::from(bit) } else { i32::from(-bit) };
                }
                if !built {
                    map = build_nz(block, start, end);
                    built = true;
                }
                // The walk stops on the (r+1)th zero from k, or at the band end.
                let range = band & (!0_u64 << k);
                let zeros = !map & range;
                let p = if zeros.count_ones() > r as u32 { nth_set(zeros, r as u32) } else { u32::from(end) };
                let mut s = map & range & upto(p);
                while s != 0 {
                    let q = s.trailing_zeros();
                    s &= s - 1;
                    if self.bits_left < 1 {
                        self.refill(reader)?;
                        if self.bits_left < 1 && self.marker.is_some() {
                            return Err(DecodeErrors::Format(
                                "Marker found where not expected in refine bit".to_string()
                            ));
                        }
                    }
                    let b = self.get_bit();
                    correct(&mut block[UN_ZIGZAG[q as usize] & 63], b, bit);
                }
                k = p as u8;
                if symbol != 0 {
                    let v = symbol as i16;
                    block[UN_ZIGZAG[k as usize & 63] & 63] = v;
                    set_nz(&mut map, k as usize, v);
                }
                k += 1;
                if k > end {
                    break;
                }
            }
        }
        if self.eob_run > 0 {
            if block[1..] != [0; 63] {
                self.refill(reader)?;
                if self.bits_left < 1 {
                    self.eob_tail_scalar(reader, block, k)?;
                } else {
                    if !built {
                        map = build_nz(block, start, end);
                    }
                    let mut s = map & band & (!0_u64 << k);
                    while s != 0 {
                        let q = s.trailing_zeros();
                        s &= s - 1;
                        let b = self.get_bit();
                        correct(&mut block[UN_ZIGZAG[q as usize] & 63], b, bit);
                        if self.bits_left < 1 {
                            self.refill(reader)?;
                            if self.bits_left < 1 {
                                self.eob_tail_scalar(reader, block, q as u8 + 1)?;
                                break;
                            }
                        }
                    }
                }
            }
            self.eob_run -= 1;
        }
        Ok(true)
    }

    /// The original EOB-run correction loop from `k`, for states the bitmap
    /// path does not cover (an empty bit buffer, a marker or end of data).
    fn eob_tail_scalar<T>(
        &mut self, reader: &mut ZReader<T>, block: &mut [i16; 64], mut k: u8
    ) -> Result<(), DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        let bit = self.successive_low_mask;
        while k <= self.spec_end {
            let coefficient = &mut block[UN_ZIGZAG[k as usize & 63] & 63];
            if *coefficient != 0 {
                let b = self.get_bit();
                correct(coefficient, b, bit);
            }
            if self.bits_left < 1 {
                self.refill(reader)?;
            }
            k += 1;
        }
        Ok(())
    }

    pub fn update_progressive_params(&mut self, _ah: u8, al: u8, spec_start: u8, spec_end: u8) {
        self.successive_low_mask = 1i16 << al;
        self.spec_start = spec_start;
        self.spec_end = spec_end;
    }

    /// Start reading entropy data straight from the input window, when the
    /// byte-at-a-time reader has not met a marker, the end of data or EOF.
    pub(crate) fn fast_begin<T: ZByteReaderTrait>(&mut self, reader: &mut ZReader<T>) {
        self.fast_begin_if(reader, false);
    }

    /// `fast_begin` for progressive first-pass and DC refinement blocks.
    #[inline(always)]
    pub(crate) fn fast_begin_prog<T: ZByteReaderTrait>(&mut self, reader: &mut ZReader<T>, refine: bool) {
        if self.fwin.is_null() {
            self.fast_begin_if(reader, refine);
        }
    }

    fn fast_begin_if<T: ZByteReaderTrait>(&mut self, reader: &mut ZReader<T>, refine: bool) {
        if !self.fast_on
            || !self.fwin.is_null()
            || self.marker.is_some()
            || self.seen_eoi
            || self.overread_by != 0
            // a refinement scan the bitmap path cannot take stays on the
            // byte-at-a-time reader for the whole scan
            || (refine && (self.spec_start == 0 || self.spec_start > self.spec_end || self.spec_end > 63))
        {
            return;
        }
        let pos = if refine { reader.position().ok() } else { None };
        let w = reader.window();
        if w.len() < 64 {
            return;
        }
        self.fwin = w.as_ptr();
        self.fwin_len = w.len();
        if refine {
            // The first marker at or after `pos` is the one found from any
            // earlier position up to it, so each scan searches its bytes once.
            self.fsafe = match pos.and_then(|p| usize::try_from(p).ok()) {
                Some(p) if self.fmark_from <= p && p <= self.fmark => (self.fmark - p).min(w.len()),
                Some(p) => {
                    let m = marker_at(w);
                    self.fmark_from = p;
                    self.fmark = p + m;
                    m
                }
                None => marker_at(w)
            };
        }
        self.f = Fast {
            acc:   self.aligned_buffer & upto_top(self.bits_left),
            nb:    u32::from(self.bits_left),
            p:     0,
            d:     0,
            e_buf: self.buffer,
            e_al:  self.aligned_buffer,
            e_bl:  self.bits_left,
        };
    }

    /// Leave direct-window decoding: rebuild the state the byte-at-a-time
    /// reader would hold at this point and put the reader there, handing
    /// back the `d / 8` data bytes it would not have read (a stuffed FF 00
    /// is one data byte).
    pub(crate) fn fast_end<T: ZByteReaderTrait>(&mut self, reader: &mut ZReader<T>) {
        if self.fwin.is_null() {
            return;
        }
        let f = self.f;
        let win = win_of(self.fwin, self.fwin_len);
        self.fwin = core::ptr::null();
        if f.p == 0 && f.d == 0 && f.nb == u32::from(f.e_bl) {
            self.buffer = f.e_buf;
            self.aligned_buffer = f.e_al;
            self.bits_left = f.e_bl;
            return;
        }
        let bl = f.nb.wrapping_sub(f.d);
        let mut back = f.d / 8;
        let mut p = f.p;
        while back > 0 {
            if p >= 2 && win[p - 1] == 0 && win[p - 2] == 0xFF {
                p -= 2;
            } else {
                p -= 1;
            }
            back -= 1;
        }
        self.bits_left = bl as u8;
        self.aligned_buffer = f.acc & upto_top(self.bits_left);
        self.buffer = if bl == 0 { 0 } else { self.aligned_buffer >> (64 - bl) };
        let _ = reader.skip(p);
    }

    /// `decode_mcu_block` from the input window when direct-window decoding
    /// is on; any state it does not cover (marker in reach, short window,
    /// bad code) goes back to the byte-at-a-time reader for the whole block.
    #[inline(always)]
    pub fn decode_mcu_block_any<T>(
        &mut self, reader: &mut ZReader<T>, dc_table: &HuffmanTable, ac_table: &HuffmanTable,
        qt_table: &[i32; DCT_BLOCK], block: &mut [i32; 64], dc_prediction: &mut i32
    ) -> Result<u16, DecodeErrors>
    where
        T: ZByteReaderTrait
    {
        if !self.fwin.is_null() {
            let win = win_of(self.fwin, self.fwin_len);
            let mut f = self.f;
            let mut dc = *dc_prediction;
            if let Some(len) = fast_block(&mut f, win, dc_table, ac_table, qt_table, block, &mut dc) {
                self.f = f;
                *dc_prediction = dc;
                return Ok(len);
            }
            block.fill(0);
            self.fast_end(reader);
        }
        self.decode_mcu_block(reader, dc_table, ac_table, qt_table, block, dc_prediction)
    }

    /// `decode_prog_dc_first` from the input window when it is open.
    #[inline(always)]
    pub(crate) fn decode_prog_dc_first_any<T: ZByteReaderTrait>(
        &mut self, reader: &mut ZReader<T>, dc_table: &HuffmanTable, block: &mut i16,
        dc_prediction: &mut i32
    ) -> Result<(), DecodeErrors> {
        if !self.fwin.is_null() {
            let win = win_of(self.fwin, self.fwin_len);
            let mut f = self.f;
            let mut dc = *dc_prediction;
            if fast_dc(&mut f, win, dc_table, &mut dc).is_some() {
                self.f = f;
                *dc_prediction = dc;
                *block = (dc as i16).wrapping_mul(self.successive_low_mask);
                return Ok(());
            }
            self.fast_end(reader);
        }
        self.decode_prog_dc_first(reader, dc_table, block, dc_prediction)
    }

    /// `decode_prog_dc_refine` from the input window when it is open.
    #[inline(always)]
    pub(crate) fn decode_prog_dc_refine_any<T: ZByteReaderTrait>(
        &mut self, reader: &mut ZReader<T>, block: &mut i16
    ) -> Result<(), DecodeErrors> {
        if !self.fwin.is_null() {
            let win = win_of(self.fwin, self.fwin_len);
            let mut f = self.f;
            if f.refill_at(win, 1) {
                if f.get(1) == 1 {
                    *block = block.wrapping_add(self.successive_low_mask);
                }
                self.f = f;
                return Ok(());
            }
            self.fast_end(reader);
        }
        self.decode_prog_dc_refine(reader, block)
    }

    /// `decode_mcu_ac_first` from the input window when it is open. A block
    /// handed back is decoded again from its start: its writes are plain
    /// stores of the same values, so the second pass leaves what one would.
    #[inline(always)]
    pub(crate) fn decode_mcu_ac_first_any<T: ZByteReaderTrait>(
        &mut self, reader: &mut ZReader<T>, ac_table: &HuffmanTable, block: &mut [i16; 64]
    ) -> Result<bool, DecodeErrors> {
        if !self.fwin.is_null() {
            let win = win_of(self.fwin, self.fwin_len);
            let mut f = self.f;
            if let Some(eob) = fast_ac_first(
                &mut f,
                win,
                ac_table,
                block,
                self.successive_low_mask,
                self.spec_start,
                self.spec_end
            ) {
                self.f = f;
                if let Some(e) = eob {
                    self.eob_run = e;
                }
                return Ok(true);
            }
            self.fast_end(reader);
        }
        self.decode_mcu_ac_first(reader, ac_table, block)
    }

    /// Allow direct-window decoding when the build has it and `on` (the
    /// decoder's `use_unsafe` option) is true.
    pub(crate) fn set_fast(&mut self, on: bool) {
        self.fast_on = FAST && on;
    }

    /// Decoding has read zero bits put in place of data, or a scan stopped
    /// before its last data unit, at any point so far.
    pub(crate) fn truncated(&self) -> bool {
        self.cut || self.pad > u32::from(self.bits_left)
    }

    /// The error for a decode that stopped at `e` while refusing truncated
    /// images: `Truncated` when the scan's data had run out (the input
    /// ended, a marker or EOI was reached, or zero bits in place of data
    /// were read), otherwise `e`.
    #[cold]
    pub(crate) fn refusal(&self, e: DecodeErrors) -> DecodeErrors {
        if matches!(e, DecodeErrors::ExhaustedData)
            || self.overread_by > 0
            || self.marker.is_some()
            || self.seen_eoi
            || self.truncated()
        {
            DecodeErrors::Truncated
        } else {
            e
        }
    }

    /// `refusal(e)` when `refuse`, otherwise `e`.
    #[cold]
    pub(crate) fn refusal_if(&self, refuse: bool, e: DecodeErrors) -> DecodeErrors {
        if refuse {
            self.refusal(e)
        } else {
            e
        }
    }

    /// Reset the stream if we have a restart marker
    ///
    /// Restart markers indicate drop those bits in the stream and zero out
    /// everything
    #[cold]
    pub fn reset(&mut self) {
        debug_assert!(self.fwin.is_null());
        self.cut |= self.pad > u32::from(self.bits_left);
        self.pad = 0;
        self.bits_left = 0;
        self.marker = None;
        self.buffer = 0;
        self.aligned_buffer = 0;
        self.eob_run = 0;
    }
}

/// Mask of the top `n` bits.
#[inline(always)]
fn upto_top(n: u8) -> u64 {
    if n == 0 {
        0
    } else {
        !0_u64 << (64 - u32::from(n))
    }
}

/// `BitStream::decode_mcu_block` over a `Fast` reader: the same symbols, the
/// same writes and the same refill points. None hands the block back.
#[inline(always)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn fast_block(
    f: &mut Fast, win: &[u8], dc_table: &HuffmanTable, ac_table: &HuffmanTable,
    qt_table: &[i32; DCT_BLOCK], block: &mut [i32; 64], dc_prediction: &mut i32
) -> Option<u16> {
    let ac_lookup = ac_table.ac_lookup.as_ref().unwrap();
    // DC
    if !f.refill(win) {
        return None;
    }
    let mut symbol = (f.acc >> (64 - HUFF_LOOKAHEAD)) as i32;
    symbol = dc_table.lookup[symbol as usize];
    fhuff!(f, symbol, dc_table);
    if symbol != 0 {
        if symbol > 16 {
            return None;
        }
        let r = f.get(symbol as u32);
        symbol = huff_extend(r, symbol);
    }
    *dc_prediction = dc_prediction.wrapping_add(symbol);
    block[0] = dc_prediction.wrapping_mul(qt_table[0]);

    let mut pos: usize = 1;
    while pos < 64 {
        if !f.refill(win) {
            return None;
        }
        let peek = (f.acc >> (64 - HUFF_LOOKAHEAD)) as usize;
        let fast_ac = ac_lookup[peek];
        let mut symbol = ac_table.lookup[peek];
        if fast_ac != 0 {
            pos += ((fast_ac >> 4) & 15) as usize;
            let t_pos = UN_ZIGZAG[min(pos, 63)] & 63;
            block[t_pos] = i32::from(fast_ac >> 8) * qt_table[t_pos];
            f.drop((fast_ac & 15) as u32);
            pos += 1;
        } else {
            fhuff!(f, symbol, ac_table);
            let r = symbol >> 4;
            symbol &= 15;
            if symbol != 0 {
                pos += r as usize;
                let v = f.get(symbol as u32);
                symbol = huff_extend(v, symbol);
                let t_pos = UN_ZIGZAG[pos & 63] & 63;
                block[t_pos] = symbol * qt_table[t_pos];
                pos += 1;
            } else if r != 15 {
                return Some(pos as u16);
            } else {
                pos += 16;
            }
        }
    }
    Some(64)
}

/// `BitStream::decode_dc` over a `Fast` reader.
#[inline(always)]
fn fast_dc(f: &mut Fast, win: &[u8], dc_table: &HuffmanTable, dc_prediction: &mut i32) -> Option<()> {
    if !f.refill(win) {
        return None;
    }
    let mut symbol = (f.acc >> (64 - HUFF_LOOKAHEAD)) as i32;
    symbol = dc_table.lookup[symbol as usize];
    fhuff!(f, symbol, dc_table);
    if symbol != 0 {
        if symbol > 16 {
            return None;
        }
        let r = f.get(symbol as u32);
        symbol = huff_extend(r, symbol);
    }
    *dc_prediction = dc_prediction.wrapping_add(symbol);
    Some(())
}

/// `BitStream::decode_mcu_ac_first` over a `Fast` reader. `Some(Some(n))`
/// ends the block with an EOB run of `n` more blocks.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn fast_ac_first(
    f: &mut Fast, win: &[u8], ac_table: &HuffmanTable, block: &mut [i16; 64], bit: i16,
    spec_start: u8, spec_end: u8
) -> Option<Option<i32>> {
    let fast_ac = ac_table.ac_lookup.as_ref().unwrap();
    let mut k = spec_start as usize;
    loop {
        if !f.refill(win) {
            return None;
        }
        let peek = (f.acc >> (64 - HUFF_LOOKAHEAD)) as usize;
        let fac = fast_ac[peek];
        let mut symbol = ac_table.lookup[peek];
        if fac != 0 {
            k += ((fac >> 4) & 15) as usize;
            let v = (fac >> 8).wrapping_mul(bit);
            block[UN_ZIGZAG[min(k, 63)] & 63] = v;
            f.drop((fac & 15) as u32);
            k += 1;
        } else {
            fhuff!(f, symbol, ac_table);
            let r = symbol >> 4;
            symbol &= 15;
            if symbol != 0 {
                k += r as usize;
                let x = f.get(symbol as u32);
                let v = (huff_extend(x, symbol) as i16).wrapping_mul(bit);
                block[UN_ZIGZAG[k & 63] & 63] = v;
                k += 1;
            } else {
                if r != 15 {
                    let extra = if r == 0 { 0 } else { f.get(r as u32) };
                    return Some(Some((1 << r) + extra - 1));
                }
                k += 16;
            }
        }
        if k > spec_end as usize {
            return Some(None);
        }
    }
}

/// Window bytes one AC refinement block can need: 64 symbols of at most 17
/// bits, 63 correction bits, every byte stuffed, and the 8-byte load reach.
const REFINE_REACH: usize = 2 * ((64 * 17 + 63) / 8 + 1) + 16;

/// Offset of the first marker (an FF not followed by 00) in `w`, or the end.
fn marker_at(w: &[u8]) -> usize {
    let mut i = 0;
    while i + 8 <= w.len() {
        let x = u64::from_be_bytes(w[i..i + 8].try_into().unwrap());
        if !has_ff64(x) {
            i += 8;
            continue;
        }
        for j in i..i + 8 {
            if w[j] == 0xFF && w.get(j + 1) != Some(&0) {
                return j;
            }
        }
        i += 8;
    }
    while i < w.len() {
        if w[i] == 0xFF && w.get(i + 1) != Some(&0) {
            return i;
        }
        i += 1;
    }
    w.len()
}

impl Fast {
    /// Take `n` (at most 63) correction bits, the first in bit `n - 1` of the
    /// result, as `n` single-bit reads that refill when the byte-at-a-time
    /// reader is empty: before each read, or after each read (`after`).
    #[inline(always)]
    fn take(&mut self, win: &[u8], n: u32, after: bool) -> Option<u64> {
        let bl0 = self.nb.wrapping_sub(self.d);
        let c = if after {
            if n >= bl0 { (n - bl0) / 32 + 1 } else { 0 }
        } else if n > bl0 {
            (n - bl0 + 31) / 32
        } else {
            0
        };
        let mut v = 0_u64;
        let mut m = n;
        while m > 0 {
            let t = m.min(32);
            if self.nb < t && !self.load(win) {
                return None;
            }
            v = (v << t) | (self.acc >> (64 - t));
            self.acc <<= t;
            self.nb -= t;
            m -= t;
        }
        self.d = self.d.wrapping_sub(32 * c);
        if self.d > 63 && (!self.load(win) || self.d > 63) {
            return None;
        }
        Some(v)
    }
}

/// Apply correction bits `v` (first bit on top of the low `n`) to `set`,
/// lowest position first.
#[inline(always)]
fn apply_bits(block: &mut [i16; 64], mut set: u64, n: u32, v: u64, bit: i16) {
    let mut i = n;
    while set != 0 {
        let q = set.trailing_zeros();
        set &= set - 1;
        i -= 1;
        correct(&mut block[UN_ZIGZAG[q as usize] & 63], ((v >> i) & 1) as u8, bit);
    }
}

/// `decode_mcu_ac_refine` over a `Fast` reader, for a block that
/// starts at least `REFINE_REACH` bytes before the next marker, so the window
/// can neither run out nor meet a marker inside it. The only way out early is
/// a bad Huffman code, which is the same error at the same point.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn fast_refine(
    f: &mut Fast, win: &[u8], table: &HuffmanTable, block: &mut [i16; 64], nz: &mut u64, bit: i16,
    start: u8, end: u8, eob_run: &mut i32
) -> Result<(), DecodeErrors> {
    const LOST: &str = "direct window ran out in a refinement block";
    let band = band_mask(start, end);
    let mut map = *nz;
    let mut k = start;
    if *eob_run == 0 {
        loop {
            if !f.refill(win) {
                *nz = map;
                return Err(DecodeErrors::FormatStatic(LOST));
            }
            let mut symbol = (f.acc >> (64 - HUFF_LOOKAHEAD)) as i32;
            symbol = table.lookup[symbol as usize];
            let mut code_length = symbol >> HUFF_LOOKAHEAD;
            symbol &= (1 << HUFF_LOOKAHEAD) - 1;
            if code_length > i32::from(HUFF_LOOKAHEAD) {
                symbol = (f.acc >> 48) as i32;
                while code_length < 17 {
                    if symbol < table.maxcode[code_length as usize] {
                        break;
                    }
                    code_length += 1;
                }
                if code_length == 17 {
                    *nz = map;
                    return Err(DecodeErrors::Format(format!(
                        "Bad Huffman Code 0x{:X}, corrupt JPEG",
                        symbol
                    )));
                }
                symbol >>= 16 - code_length;
                symbol = i32::from(table.values[((symbol + table.offset[code_length as usize]) & 0xFF) as usize]);
            }
            f.drop(code_length as u32);
            let r = symbol >> 4;
            symbol &= 15;
            if symbol == 0 {
                if r != 15 {
                    *eob_run = 1 << r;
                    if r != 0 {
                        *eob_run += f.get(r as u32);
                    }
                    break;
                }
            } else {
                if symbol != 1 {
                    warn!("Bad Huffman code, corrupt JPEG?");
                }
                symbol = if f.get(1) == 1 { i32::from(bit) } else { i32::from(-bit) };
            }
            let range = band & (!0_u64 << k);
            let zeros = !map & range;
            let p = if zeros.count_ones() > r as u32 { nth_set(zeros, r as u32) } else { u32::from(end) };
            let set = map & range & upto(p);
            if set != 0 {
                let n = set.count_ones();
                let Some(v) = f.take(win, n, false) else {
                    *nz = map;
                    return Err(DecodeErrors::FormatStatic(LOST));
                };
                apply_bits(block, set, n, v, bit);
            }
            k = p as u8;
            if symbol != 0 {
                let v = symbol as i16;
                block[UN_ZIGZAG[k as usize & 63] & 63] = v;
                set_nz(&mut map, k as usize, v);
            }
            k += 1;
            if k > end {
                break;
            }
        }
    }
    if *eob_run > 0 {
        if map & !1 != 0 {
            if !f.refill(win) {
                *nz = map;
                return Err(DecodeErrors::FormatStatic(LOST));
            }
            let set = map & band & (!0_u64 << k);
            if set != 0 {
                let n = set.count_ones();
                let Some(v) = f.take(win, n, true) else {
                    *nz = map;
                    return Err(DecodeErrors::FormatStatic(LOST));
                };
                apply_bits(block, set, n, v, bit);
            }
        }
        *eob_run -= 1;
    }
    *nz = map;
    Ok(())
}

/// Do the equivalent of JPEG HUFF_EXTEND
#[inline(always)]
fn huff_extend(x: i32, s: i32) -> i32 {
    // if x<s return x else return x+offset[s] where offset[s] = ( (-1<<s)+1)
    (x) + ((((x) - (1 << ((s) - 1))) >> 31) & (((-1) << (s)) + 1))
}

/// Apply one refinement bit to a nonzero coefficient: when the bit is set and
/// this bit plane is still clear, move the value one step away from zero.
#[inline(always)]
fn correct(c: &mut i16, b: u8, bit: i16) {
    let flag = i16::from(b) & i16::from((*c & bit) == 0);
    *c = c.wrapping_add(((*c >> 15) | 1).wrapping_mul(bit) & flag.wrapping_neg());
}

/// Nonzero bitmap of `block` over zigzag positions `start..=end`.
#[inline(always)]
fn build_nz(block: &[i16; 64], start: u8, end: u8) -> u64 {
    let mut m = 0_u64;
    for p in usize::from(start)..=usize::from(end) {
        m |= u64::from(block[UN_ZIGZAG[p] & 63] != 0) << p;
    }
    m
}

/// Zigzag-ordered nonzero bitmap of a natural-order block: bit `p` is set
/// when coefficient `UN_ZIGZAG[p]` is nonzero. Same as `build_nz(block, 0, 63)`.
#[inline(always)]
pub(crate) fn nz_from_block(block: &[i16; 64]) -> u64 {
    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    {
        use core::arch::aarch64::*;
        static ZZ: [u8; 64] = {
            let mut t = [0u8; 64];
            let mut p = 0;
            while p < 64 {
                t[p] = (UN_ZIGZAG[p] & 63) as u8;
                p += 1;
            }
            t
        };
        static W: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        // SAFETY: NEON is mandatory on aarch64; every load is within the
        // 64-entry arrays.
        unsafe {
            let b = block.as_ptr();
            let nzb = |i: usize| {
                let a = vld1q_s16(b.add(16 * i));
                let c = vld1q_s16(b.add(16 * i + 8));
                vcombine_u8(vmovn_u16(vtstq_s16(a, a)), vmovn_u16(vtstq_s16(c, c)))
            };
            let tbl = uint8x16x4_t(nzb(0), nzb(1), nzb(2), nzb(3));
            let w = vld1q_u8(W.as_ptr());
            let z = ZZ.as_ptr();
            let r0 = vandq_u8(vqtbl4q_u8(tbl, vld1q_u8(z)), w);
            let r1 = vandq_u8(vqtbl4q_u8(tbl, vld1q_u8(z.add(16))), w);
            let r2 = vandq_u8(vqtbl4q_u8(tbl, vld1q_u8(z.add(32))), w);
            let r3 = vandq_u8(vqtbl4q_u8(tbl, vld1q_u8(z.add(48))), w);
            let q = vpaddq_u8(vpaddq_u8(r0, r1), vpaddq_u8(r2, r3));
            let s = vpaddq_u8(q, q);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(s))
        }
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    {
        use core::arch::x86_64::*;
        /// `NZ_NIB[k][n]`: the zigzag bits of natural positions `4k..4k+4`
        /// whose bits are set in nibble `n`.
        static NZ_NIB: [[u64; 16]; 16] = {
            let mut zz_of = [0u8; 64];
            let mut p = 0;
            while p < 64 {
                zz_of[UN_ZIGZAG[p] & 63] = p as u8;
                p += 1;
            }
            let mut t = [[0u64; 16]; 16];
            let mut k = 0;
            while k < 16 {
                let mut n = 0;
                while n < 16 {
                    let mut j = 0;
                    while j < 4 {
                        if n & (1 << j) != 0 {
                            t[k][n] |= 1 << zz_of[4 * k + j];
                        }
                        j += 1;
                    }
                    n += 1;
                }
                k += 1;
            }
            t
        };
        // SAFETY: SSE2 is part of x86-64; every load is within the block.
        let nat = unsafe {
            let b = block.as_ptr();
            let z = _mm_setzero_si128();
            let mut nat = 0_u64;
            for i in 0..4 {
                let a = _mm_cmpeq_epi16(_mm_loadu_si128(b.add(16 * i).cast()), z);
                let c = _mm_cmpeq_epi16(_mm_loadu_si128(b.add(16 * i + 8).cast()), z);
                let zero = _mm_movemask_epi8(_mm_packs_epi16(a, c)) as u32;
                nat |= u64::from(!zero & 0xFFFF) << (16 * i);
            }
            nat
        };
        let mut m = 0_u64;
        for (k, t) in NZ_NIB.iter().enumerate() {
            m |= t[((nat >> (4 * k)) & 15) as usize];
        }
        m
    }
    #[cfg(not(any(
        all(feature = "neon", target_arch = "aarch64"),
        all(feature = "x86", target_arch = "x86_64")
    )))]
    {
        build_nz(block, 0, 63)
    }
}

#[inline(always)]
pub(crate) fn set_nz(nz: &mut u64, pos: usize, v: i16) {
    *nz = (*nz & !(1_u64 << pos)) | (u64::from(v != 0) << pos);
}

#[inline(always)]
fn band_mask(start: u8, end: u8) -> u64 {
    let hi = if end >= 63 { !0 } else { (1_u64 << (end + 1)) - 1 };
    hi & (!0_u64 << start)
}

#[inline(always)]
fn upto(p: u32) -> u64 {
    if p >= 63 {
        !0
    } else {
        (1_u64 << (p + 1)) - 1
    }
}

/// Position of the `n`th (0-based) set bit of `z`; `z` has more than `n`.
#[inline(always)]
fn nth_set(mut z: u64, n: u32) -> u32 {
    for _ in 0..n {
        z &= z - 1;
    }
    z.trailing_zeros()
}

const fn has_zero(v: u32) -> bool {
    // Retrieved from Stanford bithacks
    // @ https://graphics.stanford.edu/~seander/bithacks.html#ZeroInWord
    return !((((v & 0x7F7F_7F7F) + 0x7F7F_7F7F) | v) | 0x7F7F_7F7F) != 0;
}

const fn has_byte(b: u32, val: u8) -> bool {
    // Retrieved from Stanford bithacks
    // @ https://graphics.stanford.edu/~seander/bithacks.html#ZeroInWord
    has_zero(b ^ ((!0_u32 / 255) * (val as u32)))
}

// mod tests {
//     use zune_core::bytestream::ZCursor;
//     use zune_core::colorspace::ColorSpace;
//     use zune_core::options::DecoderOptions;
//
//     use crate::JpegDecoder;
//
//     #[test]
//     fn test_image() {
//         let img = "/Users/etemesi/Downloads/test_IDX_45_RAND_168601280367171438891916_minimized_837.jpg";
//         let data = std::fs::read(img).unwrap();
//         let options = DecoderOptions::new_cmd().jpeg_set_out_colorspace(ColorSpace::RGB);
//         let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data[..]), options);
//
//         decoder.decode().unwrap();
//         println!("{:?}", decoder.options.jpeg_get_out_colorspace())
//     }
// }
