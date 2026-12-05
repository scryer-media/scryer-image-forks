/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

use alloc::vec::Vec;
use alloc::{format, vec};
use core::cmp::min;

use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;
use zune_core::colorspace::ColorSpace::Luma;
use zune_core::log::{error, trace, warn};

use crate::bitstream::BitStream;
use crate::components::SampleRatios;
use crate::decoder::MAX_COMPONENTS;
use crate::errors::DecodeErrors;
use crate::marker::Marker;
use crate::mcu_prog::get_marker;
use crate::misc::{calculate_padded_width, setup_component_params};
use crate::sink::Sink;
use crate::worker::{color_convert, upsample};
use crate::JpegDecoder;

/// A block whose position lies outside its component's sample buffer
/// (sampling layouts the decoder does not lay out correctly).
const BLOCK_OUTSIDE: DecodeErrors = DecodeErrors::FormatStatic("Block outside its component buffer");

/// The size of a DC block for a MCU.

pub const DCT_BLOCK: usize = 64;

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Check for existence of DC and AC Huffman Tables
    pub(crate) fn check_tables(&self) -> Result<(), DecodeErrors> {
        // check that dc and AC tables exist outside the hot path
        for component in &self.components {
            let _ = &self
                .dc_huffman_tables
                .get(component.dc_huff_table)
                .as_ref()
                .ok_or_else(|| {
                    DecodeErrors::HuffmanDecode(format!(
                        "No Huffman DC table for component {:?} ",
                        component.component_id
                    ))
                })?
                .as_ref()
                .ok_or_else(|| {
                    DecodeErrors::HuffmanDecode(format!(
                        "No DC table for component {:?}",
                        component.component_id
                    ))
                })?;

            let _ = &self
                .ac_huffman_tables
                .get(component.ac_huff_table)
                .as_ref()
                .ok_or_else(|| {
                    DecodeErrors::HuffmanDecode(format!(
                        "No Huffman AC table for component {:?} ",
                        component.component_id
                    ))
                })?
                .as_ref()
                .ok_or_else(|| {
                    DecodeErrors::HuffmanDecode(format!(
                        "No AC table for component {:?}",
                        component.component_id
                    ))
                })?;
        }
        Ok(())
    }

    /// Decode MCUs and carry out post processing.
    ///
    /// This is the main decoder loop for the library, the hot path.
    ///
    /// Because of this, we pull in some very crazy optimization tricks hence readability is a pinch
    /// here.
    #[allow(
        clippy::similar_names,
        clippy::too_many_lines,
        clippy::cast_possible_truncation
    )]
    #[inline(never)]
    pub(crate) fn decode_mcu_ycbcr_baseline(
        &mut self, pixels: &mut Sink<'_>
    ) -> Result<(), DecodeErrors> {
        setup_component_params(self)?;

        // check dc and AC tables
        self.check_tables()?;

        let (mut mcu_width, mut mcu_height);

        if self.is_interleaved {
            // set upsampling functions
            self.set_upsampling()?;

            mcu_width = self.mcu_x;
            mcu_height = self.mcu_y;
        } else {
            // For non-interleaved images( (1*1) subsampling)
            // number of MCU's are the widths (+7 to account for paddings) divided bu 8.
            mcu_width = (self.info.width as usize + 7) / 8;
            mcu_height = (self.info.height as usize + 7) / 8;
        }
        let luma_up = self.luma_needs_upsample();
        if self.is_interleaved
            && !luma_up
            && self.input_colorspace.num_components() > 1
            && self.options.jpeg_get_out_colorspace().num_components() == 1
            && (self.info.sample_ratio == SampleRatios::V
                || self.info.sample_ratio == SampleRatios::HV)
        {
            // For a specific set of images, e.g interleaved,
            // when converting from YcbCr to grayscale, we need to
            // take into account mcu height since the MCU decoding needs to take
            // it into account for padding purposes and the post processor
            // parses two rows per mcu width.
            //
            // set coeff to be 2 to ensure that we increment two rows
            // for every mcu processed also
            mcu_height *= self.v_max;
            mcu_height /= self.h_max;
            self.coeff = 2;
        }

        if self.input_colorspace == ColorSpace::Luma && self.is_interleaved {
            warn!("Grayscale image with down-sampled component, resetting component details");

            self.reset_params();

            mcu_width = usize::from(self.info.width).div_ceil(8);
            mcu_height = usize::from(self.info.height).div_ceil(8);
        }
        let width = usize::from(self.info.width);

        let padded_width = calculate_padded_width(width, self.info.sample_ratio);

        let mut stream = BitStream::new();
        stream.set_fast(self.options.use_unsafe());
        let mut tmp = [0_i32; DCT_BLOCK];

        let comp_len = self.components.len();

        // Without every component in this scan, the colour pass runs from
        // `finish_baseline_decoding`, which picks its own path.
        self.fused = 0;
        self.fused_u8 = false;
        if usize::from(self.num_scans) == self.components.len() {
            self.set_fused(width, padded_width, true);
        }
        let fused_u8 = self.fused_u8;
        for (pos, comp) in self.components.iter_mut().enumerate() {
            // Allocate only needed components.
            //
            // For special colorspaces i.e YCCK and CMYK, just allocate all of the needed
            // components.
            if min(
                self.options.jpeg_get_out_colorspace().num_components() - 1,
                pos
            ) == pos
                || comp_len == 4
                || luma_up
            // Special colorspace
            {
                // allocate enough space to hold a whole MCU width
                // this means we should take into account sampling ratios
                // `*8` is because each MCU spans 8 widths.
                let len = comp.width_stride * comp.vertical_sample * 8;

                comp.needed = true;
                if fused_u8 {
                    comp.raw_u8 = vec![0; len];
                } else {
                    comp.raw_coeff = vec![0; len];
                }
            } else {
                comp.needed = false;
            }
        }

        // If all components are contained in the first scan of MCUs, then we can process into
        // (upsampled) pixels immediately after each MCU, for convenience we use each row of MCUS.
        // Otherwise, we must first wait until following SOS provide the remaining components.
        let all_components_in_first_scan = usize::from(self.num_scans) == self.components.len();
        let mut progressive_mcus: [Vec<i16>; 4] = core::array::from_fn(|_| vec![]);

        if !all_components_in_first_scan {
            for (component, mcu) in self.components.iter().zip(&mut progressive_mcus) {
                let len = mcu_width
                    * component.vertical_sample
                    * component.horizontal_sample
                    * mcu_height
                    * 64;
                *mcu = vec![0; len];
            }
        }

        let mut pixels_written = 0;
        let mut grey_after_finish = false;
        // Components that appeared in a scan, one bit each.
        let mut covered = 0_u32;
        let refuse = self.refuse_truncated;

        let is_hv = usize::from(self.is_interleaved);
        let upsampler_scratch_size = is_hv * self.components.iter().map(|x| x.width_stride).max().unwrap_or(0) * 8;
        let mut upsampler_scratch_space = crate::worker::Scratch::new(upsampler_scratch_size);

        'sos: loop {
            trace!(
                "Baseline decoding of components: {:?}",
                &self.z_order[..usize::from(self.num_scans)]
            );

            trace!("Decoding MCU width: {mcu_width}, height: {mcu_height}");
            for &k in &self.z_order[..usize::from(self.num_scans)] {
                covered |= 1 << (k & 31);
            }

            for i in 0..mcu_height {
                if stream.overread_by > 0 {
                    if refuse {
                        return Err(DecodeErrors::Truncated);
                    }
                    // A whole buffer is greyed now and the scan-by-scan path
                    // below paints over it; rows wait for that path, then
                    // the rows it did not reach are greyed.
                    if all_components_in_first_scan || !pixels.is_rows() {
                        pixels.fill_rest(pixels_written);
                    } else {
                        grey_after_finish = true;
                    }
                    if self.options.strict_mode() {
                        return Err(DecodeErrors::FormatStatic("Premature end of buffer"));
                    };

                    error!("Premature end of buffer");
                    break;
                }

                // decode a whole MCU width,
                // this takes into account interleaved components.
                let terminate = if all_components_in_first_scan {
                    self.decode_mcu_width::<false>(
                        mcu_width,
                        i,
                        &mut tmp,
                        &mut stream,
                        &mut progressive_mcus
                    )?
                } else {
                    /* NB: (cae). This code was added due to the issue at https://github.com/etemesi254/zune-image/issues/277
                    *
                    * There is a particular set of images that interleave the start of scan (SOS) with the MCU,
                    * E.g if it's a three component image, we have SOS->MCU ->SOS->MCU ->SOS->MCU
                    * which presents a problem on decoding, we need to buffer the whole image before continuing since
                    * we won't have a row containing all the component data which will be needed e.g for color conversion.
                    *
                    * The mechanisms is that we decode the whole image upfront, which goes against the normal
                    * routine of decoding MCU width , so this requires more memory upfront than initial routines
                    * but it is a single image out of the many corpuses that exist, so its fine.
                    * (image in test-images/jpeg/sos_news.jpeg)

                    * Code contributed by  Aurelia Molzer (https://github.com/197g)

                    *
                    */

                    self.decode_mcu_width::<true>(
                        mcu_width,
                        i,
                        &mut tmp,
                        &mut stream,
                        &mut progressive_mcus
                    )?
                };

                // The row was cut short, read past its data, or the scan
                // ended before its last row.
                if refuse
                    && (stream.truncated()
                        || (!matches!(terminate, McuContinuation::Ok) && i + 1 < mcu_height))
                {
                    return Err(DecodeErrors::Truncated);
                }

                // process that width up until it's impossible. This is faster than allocation the
                // full components, which we skipped earlier.
                if all_components_in_first_scan {
                    self.post_process_into(
                        pixels,
                        i,
                        mcu_height,
                        width,
                        padded_width,
                        &mut pixels_written,
                        &mut upsampler_scratch_space
                    )?;
                }

                match terminate {
                    McuContinuation::Ok => {}
                    McuContinuation::AnotherSos if all_components_in_first_scan => {
                        warn!("More than one SOS despite already having all components");
                        return Ok(());
                    }
                    McuContinuation::AnotherSos => continue 'sos,
                    McuContinuation::InterScanMarker(marker) => {
                        // Handle inter-scan markers (DHT/DQT/etc) uniformly here.
                        // This keeps all marker handling in the outer loop.
                        if self.advance_to_next_sos(marker, &mut stream).map_err(|e| stream.refusal_if(refuse, e))? {
                            continue 'sos;
                        } else {
                            // Hit EOI
                            break;
                        }
                    }
                    McuContinuation::Terminate => {
                        warn!("Got terminate signal, will not process further");
                        pixels.fill_rest(pixels_written);
                        return Ok(());
                    }
                }
            }

            // Breaks if we get here, looping only if we have restarted, i.e. found another SOS and
            // continued at `'sos'.
            break;
        }

        if !all_components_in_first_scan {
            if refuse
                && (stream.truncated() || covered.count_ones() as usize != self.components.len())
            {
                return Err(DecodeErrors::Truncated);
            }
            self.finish_baseline_decoding(&progressive_mcus, mcu_width, pixels)?;
            if grey_after_finish {
                pixels.fill_rest(0);
            }
        }

        // it may happen that some images don't have the whole buffer
        // so we can't panic in case of that
        // assert_eq!(pixels_written, pixels.len());

        // For UHD usecases that tie two images separating them with EOI and
        // SOI markers, it may happen that we do not reach this image end of image
        // So this ensures we reach it
        // Ensure we read EOI
        if !stream.seen_eoi {
            let marker = get_marker(&mut self.stream, &mut stream);
            match marker {
                Ok(_m) => {
                    trace!("Found marker {:?}", _m);
                }
                Err(_) => {
                    if refuse {
                        // the input ended before EOI
                        return Err(DecodeErrors::Truncated);
                    }
                    // ignore error
                }
            }
        }

        trace!("Finished decoding image");

        Ok(())
    }

    /// Process all MCUs when baseline decoding has been processing them component-after-component.
    /// For simplicity this assembles the dequantized blocks in the order that the post processing
    /// of an interleaved baseline decoding would use.
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::cast_sign_loss)]
    pub(crate) fn finish_baseline_decoding(
        &mut self, block: &[Vec<i16>; MAX_COMPONENTS], _mcu_width: usize, pixels: &mut Sink<'_>
    ) -> Result<(), DecodeErrors> {
        let mcu_height = self.mcu_y;

        // Size of our output image(width*height)
        let is_hv = usize::from(self.is_interleaved);
        // Sized from the widest component, as the first need not be the widest
        // (e.g. 1x1, 2x2, 1x1); a 2x2 upsample of any narrower one fits.
        let upsampler_scratch_size = is_hv * self.components.iter().map(|c| c.width_stride).max().unwrap_or(0);
        let width = usize::from(self.info.width);
        let padded_width = calculate_padded_width(width, self.info.sample_ratio);

        let mut upsampler_scratch_space = crate::worker::Scratch::new(upsampler_scratch_size);

        let luma_up = self.luma_needs_upsample();
        for (pos, comp) in self.components.iter_mut().enumerate() {
            // Mark only needed components for computing output colors.
            if min(
                self.options.jpeg_get_out_colorspace().num_components() - 1,
                pos
            ) == pos
                || self.input_colorspace == ColorSpace::YCCK
                || self.input_colorspace == ColorSpace::CMYK
                || luma_up
            {
                comp.needed = true;
            } else {
                comp.needed = false;
            }
        }

        self.set_fused(width, padded_width, false);
        let mut pixels_written = 0;

        // dequantize and idct have been performed, only color convert.
        for i in 0..mcu_height {
            // All the data is already in the right order, we just need to be able to pass it to
            // the post_process & upsample method. That expects all the data to be stored as one
            // row of MCUs in each component's `raw_coeff`.
            'component: for (position, component) in &mut self.components.iter_mut().enumerate() {
                if !component.needed {
                    continue 'component;
                }

                // step is the number of pixels this iteration wil be handling
                // Given by the number of mcu's height and the length of the component block
                // Since the component block contains the whole channel as raw pixels
                // we this evenly divides the pixels into MCU blocks
                //
                // For interleaved images, this gives us the exact pixels comprising a whole MCU
                // block
                // One MCU row of this component's plane. Taken from its
                // geometry, not `block.len() / mcu_height`: Luma output can
                // size `block` for a different row count.
                let step = component.width_stride * component.vertical_sample * 8;

                // where we will be reading our pixels from.
                let (Some(slice), Some(temp_channel)) =
                    (block[position].get(i * step..(i + 1) * step), component.raw_coeff.get_mut(..step))
                else {
                    return Err(DecodeErrors::FormatStatic("Missing samples"));
                };
                temp_channel.copy_from_slice(slice);
            }

            // process that whole stripe of MCUs
            self.post_process_into(
                pixels,
                i,
                mcu_height,
                width,
                padded_width,
                &mut pixels_written,
                &mut upsampler_scratch_space
            )?;
        }

        return Ok(());
    }

    fn decode_mcu_width<const PROGRESSIVE: bool>(
        &mut self, mcu_width: usize, mcu_height: usize, tmp: &mut [i32; 64],
        stream: &mut BitStream, progressive: &mut [Vec<i16>; 4]
    ) -> Result<McuContinuation, DecodeErrors> {
        let is_one_by_one = !self.scan_subsampled;

        // The definition of MCU depends on the sampling factor of involved scans. When components
        // have different factors then each Minimal-Coding-Unit is the least common multiple such
        // that we have an integer number of blocks from each component. But the decoding of these
        // components differs from it otherwise, we need an inner loop with a dynamic amount of
        // coefficients per component, whereas otherwise we have exactly one block of coefficients
        // encoded for each component in the bitstream order.
        //
        // We statically specialize on this to improve code generation of the common case a little
        // bit. We could also special case common sub-sampling cases but be mindful of code bloat.
        let r = if is_one_by_one {
            self.inner_decode_mcu_width::<PROGRESSIVE, false>(
                mcu_width,
                mcu_height,
                tmp,
                stream,
                progressive
            )
        } else {
            self.inner_decode_mcu_width::<PROGRESSIVE, true>(
                mcu_width,
                mcu_height,
                tmp,
                stream,
                progressive
            )
        };
        stream.fast_end(&mut self.stream);
        r
    }

    // Inline-never ensures we do get this function optimize on its own, into two different
    // versions, without the optimizer tripping up over the complexity that comes with the
    // constant folding. And constant folding is quite important for performance here as
    // when `not SAMPLED` then the inner loop has exactly one iteration per component in
    // the scan. The difference was ~1% or a bit more.
    fn inner_decode_mcu_width<const PROGRESSIVE: bool, const SAMPLED: bool>(
        &mut self, mcu_width: usize, mcu_height: usize, tmp: &mut [i32; 64],
        stream: &mut BitStream, progressive: &mut [Vec<i16>; 4]
    ) -> Result<McuContinuation, DecodeErrors> {
        #[cfg(any(all(feature = "neon", target_arch = "aarch64"), all(feature = "x86", target_arch = "x86_64")))]
        let (fused_u8, simd) = (self.fused_u8, self.simd);
        let z_order = self.z_order;
        let z_scans = &z_order[..usize::from(self.num_scans)];

        // How much of the head of `tmp` was written by the last MCU decoding? We only check for
        // two different cases and not all possible outcomes as this is only used to optimize the
        // bytes written in `fill`. Since the clobber happens in UNZIGZAG order we'd be straddling
        // most cache lines anyways even if we did a partial write with the exact length of the
        // coefficient data which was written into `tmp`.
        let mut clobber_more_than_4x4 = true;

        // A scan of one component (PROGRESSIVE=true, scan-by-scan decoding) is not
        // interleaved: its data units run in raster order over that component's own
        // block grid, ceil(width * h / h_max / 8) by ceil(height * v / v_max / 8), so
        // one MCU row of the frame holds `vertical_sample` rows of its blocks. A scan
        // of several components is interleaved, with the frame's MCUs.
        let single = PROGRESSIVE && z_scans.len() == 1;
        let (scan_du_width, block_rows) = if single {
            let comp = &self.components[z_scans[0]];
            let across = (self.info.width as usize * comp.horizontal_sample + self.h_max * 8 - 1)
                / (self.h_max * 8);
            let down = (self.info.height as usize * comp.vertical_sample + self.v_max * 8 - 1)
                / (self.v_max * 8);
            let first = mcu_height * comp.vertical_sample;
            (across, down.saturating_sub(first).min(comp.vertical_sample))
        } else {
            (mcu_width, 1)
        };

        if !PROGRESSIVE {
            stream.fast_begin(&mut self.stream);
        }
        'rows: for block_row in 0..block_rows {
        for j in 0..scan_du_width {
            // iterate over components
            for &k in z_scans {
                // we made this loop body massive due to several different paths that depend on
                // static conditions. Note we (potentially) call into other functions so the
                // compiler will not unroll anything here anyways. The gains from separating
                // differently optimized loop bodies are much greater than a single additional jump
                // here.
                let component = &mut self.components[k];

                let dc_table = self.dc_huffman_tables[component.dc_huff_table % MAX_COMPONENTS]
                    .as_ref()
                    .ok_or_else(|| DecodeErrors::FormatStatic("DC table not found"))?;

                let ac_table = self.ac_huffman_tables[component.ac_huff_table % MAX_COMPONENTS]
                    .as_ref()
                    .ok_or_else(|| DecodeErrors::FormatStatic("AC table not found"))?;

                let qt_table = &component.quantization_table;
                let channel = if PROGRESSIVE {
                    let offset =
                        mcu_height * component.width_stride * 8 * component.vertical_sample;
                    // Small stopgap for https://github.com/etemesi254/zune-image/issues/362
                    if offset >= progressive[k].len(){
                        return Err(DecodeErrors::FormatStatic("Would panic on slice iteration"))
                    }
                    &mut progressive[k][offset..]
                } else {
                    &mut component.raw_coeff
                };

                let component_samples_needed = component.needed;

                // If image is interleaved iterate over scan components,
                // otherwise if it-s non-interleaved, these routines iterate in
                // trivial scanline order(Y,Cb,Cr)
                //
                // Turn the bounds into a compile time constant for a common special case. This
                // allows the compiler to unroll the loop and then do a bunch of interleaving.
                //
                // For PROGRESSIVE (non-interleaved), we iterate data units directly so
                // h_samp/v_samp loops run exactly once.
                let v_step =
                    if SAMPLED && !single { 0..component.vertical_sample } else { 0..1 };

                for v_samp in v_step {
                    let h_step =
                        if SAMPLED && !single { 0..component.horizontal_sample } else { 0..1 };

                    for h_samp in h_step {
                        let result = if component_samples_needed {
                            // Fill the array with zeroes, decode_mcu_block expects
                            // a zero based array. Clobber is in zig-zag order though.
                            // Writing consecutive entries is basically free in terms
                            // of memory throughput so we opt for a larger power of
                            // two which lets the compiler turn this into a repeated
                            // write of a zeroed vector register, which does not have
                            // any branches, instead of a more difficult pattern where
                            // we attempt to overwrite exactly one coefficient.
                            let clobber_len = if !clobber_more_than_4x4 { 32 } else { 64 };

                            tmp[..clobber_len].fill(0);

                            stream.decode_mcu_block_any(
                                &mut self.stream,
                                dc_table,
                                ac_table,
                                qt_table,
                                tmp,
                                &mut component.dc_pred
                            )
                        } else {
                            // We do not touch tmp so there is no need to reset it.
                            stream.fast_end(&mut self.stream);
                            stream.discard_mcu_block(&mut self.stream, dc_table, ac_table)
                        };

                        // If an error occurs we can either propagate it
                        // as an error or print it and call terminate.
                        //
                        // This allows even corrupt images to render something,
                        // even if its bad, matching browsers.
                        //
                        // See example in https://github.com/etemesi254/zune-image/issues/293
                        let len = if let Ok(len) = result {
                            len
                        } else {
                            // result.is_err()
                            if self.refuse_truncated {
                                return Err(stream.refusal(result.err().unwrap()));
                            }
                            return if self.options.strict_mode() {
                                Err(result.err().unwrap())
                            } else {
                                error!("{}", result.err().unwrap());
                                Ok(McuContinuation::Terminate)
                            };
                        };

                        if component_samples_needed {
                            // tmp was only written partially, note that len is in ZigZag order.
                            clobber_more_than_4x4 = len > 10;

                            let idct_position = if single {
                                // For non-interleaved, j indexes data units directly
                                component.width_stride * block_row * 8 + j * 8
                            } else {
                                // derived from stb and rewritten for my tastes
                                let c2 = v_samp * 8;
                                let c3 = ((j * component.horizontal_sample) + h_samp) * 8;

                                component.width_stride * c2 + c3
                            };

                            #[cfg(any(all(feature = "neon", target_arch = "aarch64"), all(feature = "x86", target_arch = "x86_64")))]
                            if !PROGRESSIVE && fused_u8 {
                                let stride = component.width_stride;
                                let out = match component.raw_u8.get_mut(idct_position..) {
                                    Some(out) if len > 1 || out.len() >= 7 * stride + 8 => out,
                                    _ => return Err(BLOCK_OUTSIDE)
                                };
                                if len <= 1 {
                                    crate::idct::idct_1x1_any(tmp, out, stride);
                                } else {
                                    // SAFETY: `fused_u8` implies a supported `simd` tier.
                                    unsafe { crate::idct::idct_u8(simd, len <= 10, tmp, out, stride) };
                                }
                                continue;
                            }
                            // A DC-only block must fit whole (the other transforms
                            // drop rows past the end, as upstream's do).
                            let idct_pos = match channel.get_mut(idct_position..) {
                                Some(out) if len > 1 || out.len() >= 7 * component.width_stride + 8 => out,
                                _ => return Err(BLOCK_OUTSIDE)
                            };

                            if len <= 1 {
                                (self.idct_1x1_func)(tmp, idct_pos, component.width_stride);
                            } else if len <= 10 {
                                (self.idct_4x4_func)(tmp, idct_pos, component.width_stride);
                            } else {
                                //  call idct.
                                (self.idct_func)(tmp, idct_pos, component.width_stride);
                            }
                        }
                    }
                }
            }

            self.todo = self.todo.wrapping_sub(1);

            if self.todo == 0 {
                self.handle_rst_main(stream)?;
                continue;
            }

            if stream.marker.is_some() && stream.bits_left == 0 {
                // data units of this row are left undecoded
                stream.cut |= j + 1 < scan_du_width || block_row + 1 < block_rows;
                break 'rows;
            }
        }
            // A lone component's grid can be narrower than the frame's MCU
            // columns: repeat its edge into those columns, as the upsampler
            // reads one sample past the edge (libjpeg repeats the edge too).
            if single {
                let k = z_scans[0];
                let comp = &self.components[k];
                let (stride, used) = (comp.width_stride, scan_du_width * 8);
                let base = (mcu_height * comp.vertical_sample + block_row) * 8 * stride;
                if comp.needed && used > 0 && used < stride {
                    for r in 0..8 {
                        if let Some(row) = progressive[k].get_mut(base + r * stride..base + (r + 1) * stride) {
                            let edge = row[used - 1];
                            row[used..].fill(edge);
                        }
                    }
                }
            }
        }

        stream.fast_end(&mut self.stream);
        self.check_stream_marker_after_mcu_width(stream)
    }

    fn check_stream_marker_after_mcu_width(
        &mut self, stream: &mut BitStream
    ) -> Result<McuContinuation, DecodeErrors> {
        // After all interleaved components, that's an MCU
        // handle stream markers
        //
        // In some corrupt images, it may occur that header markers occur in the stream.
        // The spec EXPLICITLY FORBIDS this, specifically, in
        // routine F.2.2.5  it says
        // `The only valid marker which may occur within the Huffman coded data is the RSTm marker.`
        //
        // But libjpeg-turbo allows it because of some weird reason. so I'll also
        // allow it because of some weird reason.
        if let Some(m) = stream.marker {
            if m == Marker::EOI {
                // acknowledge and ignore EOI marker.
                stream.marker.take();
                trace!("Found EOI marker");
                // Google Introduced the Ultra-HD image format which is basically
                // stitching two images into one container.
                // They basically separate two images via a EOI and SOI marker
                // so let's just ensure if we ever see EOI, we never read past that
                // ever.
                // https://github.com/google/libultrahdr
                stream.seen_eoi = true;
            } else if let Marker::RST(_) = m {
                //debug_assert_eq!(self.todo, 0);
                if self.todo == 0 {
                    self.handle_rst(stream)?;
                }
            } else if let Marker::SOS = m {
                self.parse_marker_inner(m)?;
                stream.marker.take();
                stream.reset();
                trace!("Found SOS marker");
                return Ok(McuContinuation::AnotherSos);
            } else if matches!(m, Marker::DHT | Marker::DQT | Marker::DRI | Marker::COM)
                || matches!(m, Marker::APP(_))
            {
                // For non-interleaved images, setup markers can appear between scans.
                // Signal the caller to handle this marker and find the next SOS.
                // This keeps all marker parsing in the caller's loop.
                stream.marker.take();
                trace!("Found inter-scan marker {:?}", m);
                return Ok(McuContinuation::InterScanMarker(m));
            } else {
                if self.refuse_truncated {
                    // the scan stops here, before its last data unit
                    return Err(DecodeErrors::Truncated);
                }
                if self.options.strict_mode() {
                    return Err(DecodeErrors::Format(format!(
                        "Marker {m:?} found where not expected"
                    )));
                }
                error!(
                    "Marker `{:?}` Found within Huffman Stream, possibly corrupt jpeg",
                    m
                );

                self.parse_marker_inner(m)?;
                stream.marker.take();
                stream.reset();
                return Ok(McuContinuation::Terminate);
            }
        }

        Ok(McuContinuation::Ok)
    }

    /// Scan for the next SOS marker, parsing setup markers along the way.
    ///
    /// This is the unified marker scanning function used after encountering an
    /// inter-scan marker. It handles DHT, DQT, DRI, COM, and APP markers that
    /// can appear between scans in non-interleaved images.
    ///
    /// # Arguments
    /// * `first_marker` - The first marker that was already detected (not yet parsed)
    /// * `stream` - The bitstream state
    ///
    /// # Returns
    /// * `Ok(true)` - Found SOS, ready to continue decoding
    /// * `Ok(false)` - Found EOI, decoding complete
    /// * `Err(_)` - Error (too many markers, unexpected marker in strict mode, etc.)
    fn advance_to_next_sos(
        &mut self,
        first_marker: Marker,
        stream: &mut BitStream
    ) -> Result<bool, DecodeErrors> {
        // Limit iterations to prevent DoS from malicious files.
        const MAX_INTER_SCAN_MARKERS: usize = 64;

        // Parse the first marker that triggered this call
        self.parse_marker_inner(first_marker)?;
        stream.reset();

        for _ in 0..MAX_INTER_SCAN_MARKERS {
            let marker = get_marker(&mut self.stream, stream)?;

            match marker {
                Marker::SOS => {
                    self.parse_marker_inner(Marker::SOS)?;
                    stream.reset();
                    trace!("Found SOS marker, continuing decode");
                    return Ok(true);
                }
                Marker::EOI => {
                    stream.seen_eoi = true;
                    trace!("Found EOI marker");
                    return Ok(false);
                }
                Marker::DHT | Marker::DQT | Marker::DRI | Marker::COM => {
                    trace!("Parsing inter-scan marker {:?}", marker);
                    self.parse_marker_inner(marker)?;
                }
                Marker::APP(_) => {
                    trace!("Parsing inter-scan APP marker {:?}", marker);
                    self.parse_marker_inner(marker)?;
                }
                other => {
                    if self.options.strict_mode() {
                        return Err(DecodeErrors::Format(format!(
                            "Unexpected marker {:?} while scanning for SOS between scans",
                            other
                        )));
                    }
                    // Non-strict: skip unknown marker
                    warn!("Skipping unexpected marker {:?} between scans", other);
                    let length = self.stream.get_u16_be_err()?;
                    if length >= 2 {
                        self.stream.skip((length - 2) as usize)?;
                    }
                }
            }
        }

        Err(DecodeErrors::FormatStatic(
            "Too many markers between scans (exceeded limit of 64)"
        ))
    }

    // handle RST markers.
    // No-op if not using restarts
    // this routine is shared with mcu_prog
    #[cold]
    pub(crate) fn handle_rst(&mut self, stream: &mut BitStream) -> Result<(), DecodeErrors> {
        self.todo = self.restart_interval;

        if let Some(marker) = stream.marker {
            // Found a marker
            // Read stream and see what marker is stored there
            match marker {
                Marker::RST(_) => {
                    // reset stream
                    stream.reset();
                    // Initialize dc predictions to zero for all components
                    self.components.iter_mut().for_each(|x| x.dc_pred = 0);
                    // Start iterating again. from position.
                }
                Marker::EOI => {
                    // silent pass
                }
                // Valid markers that can appear between scans at a restart boundary
                // (restart interval aligns with end of scan). Leave for caller.
                Marker::SOS | Marker::DHT | Marker::DQT | Marker::DRI | Marker::COM
                | Marker::APP(_) => {}
                _ => {
                    if self.options.strict_mode() {
                        return Err(DecodeErrors::MCUError(format!(
                            "Unexpected marker {marker:?} at restart boundary"
                        )));
                    }
                    warn!("Unexpected marker {:?} at restart boundary", marker);
                }
            }
        }
        Ok(())
    }
    /// The fused upsample-and-colour paths picked by `fused_kind`, over
    /// `i16` or `u8` samples, with the vector tier `set_fused` picked.
    #[cfg(any(all(feature = "neon", target_arch = "aarch64"), all(feature = "x86", target_arch = "x86_64")))]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn fused_rows<S: crate::sample::Sample>(
        &mut self, pixels: &mut [u8], i: usize, mcu_height: usize, width: usize,
        padded_width: usize, pixels_written: &mut usize,
        per_row: Option<(&mut dyn FnMut(&[u8]), usize)>
    ) -> Result<(), DecodeErrors> {
        let out_colorspace_components = self.options.jpeg_get_out_colorspace().num_components();
        let mut px = *pixels_written;
        let comps = &mut self.components[..];
        match self.fused {
            1 => {
                let row = crate::color_convert::h2v1_row_fn::<S>(self.simd, out_colorspace_components);
                let nc = out_colorspace_components;
                let cw = comps[1].width_stride;
                let num_iters = 8 * self.coeff * self.v_max;
                let (y_c, c) = comps.split_at_mut(1);
                let (cb_c, cr_c) = c.split_at_mut(1);
                let (y_raw, cb_raw, cr_raw) =
                    (&*S::bufs(&mut y_c[0]).raw, &*S::bufs(&mut cb_c[0]).raw, &*S::bufs(&mut cr_c[0]).raw);
                let mut dest = RowDest::new(pixels, width * nc, per_row);
                for pos in 0..num_iters {
                    if !dest.room(px) {
                        break;
                    }
                    let y = y_raw.get(pos * padded_width..(pos + 1) * padded_width);
                    let cb = cb_raw.get(pos * cw..(pos + 1) * cw);
                    let cr = cr_raw.get(pos * cw..(pos + 1) * cw);
                    let (Some(y), Some(cb), Some(cr)) = (y, cb, cr) else {
                        return Err(DecodeErrors::FormatStatic("Missing samples"));
                    };
                    dest.write(&mut px, |output| {
                        // SAFETY: fused_kind checked the tier is supported.
                        unsafe { row(y, cb, cr, output, width) }
                    });
                }
                *pixels_written = px;
                return Ok(());
            }
            2 => {
                // `upsample` and the colour pass over the HV destination rows,
                // with each destination row computed as it is converted: chroma
                // row `pos` gives output rows `2 pos` (against the row above) and
                // `2 pos + 1` (against the row below); the last chroma row of a
                // block row waits for the next block row, as there.
                let row = crate::color_convert::h2v2_row_fn::<S>(self.simd, out_colorspace_components);
                let cw = comps[1].width_stride;
                let pw = padded_width;
                let last_i = i == mcu_height.saturating_sub(1);
                let (y_c, c) = comps.split_at_mut(1);
                let (cb_c, cr_c) = c.split_at_mut(1);
                let (y_c, cb_c, cr_c) =
                    (S::bufs(&mut y_c[0]), S::bufs(&mut cb_c[0]), S::bufs(&mut cr_c[0]));
                let mut dest = RowDest::new(pixels, width * out_colorspace_components, per_row);
                let mut emit = |px: &mut usize, y: &[S], cb: (&[S], &[S]), cr: (&[S], &[S])| {
                    if dest.room(*px) {
                        dest.write(px, |out| {
                            // SAFETY: fused_kind checked the tier is supported.
                            unsafe { row(y, cb.0, cb.1, cr.0, cr.1, out, width) }
                        });
                    }
                };
                if i > 0 {
                    // The previous block row's last chroma row, with this block
                    // row's first as the row below.
                    let yf = &y_c.first;
                    let (cbr, crr) = (&cb_c.raw[0..cw], &cr_c.raw[0..cw]);
                    emit(&mut px, &yf[..pw], (&cb_c.row[..], &cb_c.row_up[..]), (&cr_c.row[..], &cr_c.row_up[..]));
                    emit(&mut px, &yf[pw..2 * pw], (&cb_c.row[..], cbr), (&cr_c.row[..], crr));
                }
                let size = 2 * pw;
                let last_y = y_c.raw.rchunks_exact(size).next().unwrap();
                y_c.first.copy_from_slice(last_y);
                for pos in 0..8 {
                    let cur = pos * cw..(pos + 1) * cw;
                    let (up, down) = if i == 0 && pos == 0 {
                        (cur.clone(), cw..2 * cw)
                    } else if i > 0 && pos == 0 {
                        (usize::MAX..0, cw..2 * cw)
                    } else if last_i && pos == 7 {
                        ((pos - 1) * cw..pos * cw, cur.clone())
                    } else if pos > 0 && pos < 7 {
                        ((pos - 1) * cw..pos * cw, (pos + 1) * cw..(pos + 2) * cw)
                    } else {
                        // Kept for the next block row.
                        cb_c.row_up.copy_from_slice(&cb_c.raw[(pos - 1) * cw..pos * cw]);
                        cb_c.row.copy_from_slice(&cb_c.raw[cur.clone()]);
                        cr_c.row_up.copy_from_slice(&cr_c.raw[(pos - 1) * cw..pos * cw]);
                        cr_c.row.copy_from_slice(&cr_c.raw[cur]);
                        continue;
                    };
                    let (cbr, crr) = (&cb_c.raw, &cr_c.raw);
                    let (cb_up, cr_up): (&[S], &[S]) = if up.start == usize::MAX {
                        (&cb_c.row[..], &cr_c.row[..])
                    } else {
                        (&cbr[up.clone()], &crr[up])
                    };
                    let yr = &y_c.raw;
                    emit(
                        &mut px,
                        &yr[2 * pos * pw..(2 * pos + 1) * pw],
                        (&cbr[cur.clone()], cb_up),
                        (&crr[cur.clone()], cr_up)
                    );
                    emit(
                        &mut px,
                        &yr[(2 * pos + 1) * pw..(2 * pos + 2) * pw],
                        (&cbr[cur.clone()], &cbr[down.clone()]),
                        (&crr[cur], &crr[down])
                    );
                }
                *pixels_written = px;
                return Ok(());
            }
            _ => {}
        }

        Ok(())
    }
    /// Pick the fused row path for this decode once the needed components'
    /// `raw_coeff` are allocated. With `as_u8`, the samples it reads are
    /// kept as `u8` instead: the `i16` buffers are released and `u8` ones of
    /// the same sample counts allocated.
    pub(crate) fn set_fused(&mut self, width: usize, padded_width: usize, as_u8: bool) {
        self.simd = self.simd_tier();
        self.fused = self.fused_kind(width, padded_width);
        self.fused_u8 = as_u8 && self.fused != 0;
        if self.fused_u8 {
            for c in &mut self.components {
                // Release each `i16` buffer before its `u8` one is made.
                let n = core::mem::take(&mut c.raw_coeff).len();
                c.raw_u8 = vec![0; n];
                let n = core::mem::take(&mut c.row).len();
                c.row_u8 = vec![0; n];
                let n = core::mem::take(&mut c.row_up).len();
                c.row_up_u8 = vec![0; n];
                let n = core::mem::take(&mut c.first_row_upsample_dest).len();
                c.first_u8 = vec![128; n];
            }
        }
    }
    /// The vector tier this CPU and the options allow for the fused paths.
    pub(crate) fn simd_tier(&self) -> u8 {
        use crate::sample::simd;
        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        if self.options.use_neon() {
            return simd::NEON;
        }
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        {
            if self.options.use_avx2() {
                return simd::AVX2;
            }
            if self.options.use_sse41() {
                return simd::SSE41;
            }
            if self.options.use_sse2() {
                return simd::SSE2;
            }
        }
        simd::NONE
    }
    /// Which fused upsample-and-colour path `post_process` takes:
    /// 1 for h2v1, 2 for h2v2, 0 for the generic path. Those paths produce
    /// one output row at a time, so a row sink needs only a one-row buffer.
    #[allow(unused_variables)]
    pub(crate) fn fused_kind(&self, width: usize, padded_width: usize) -> u8 {
        #[cfg(any(all(feature = "neon", target_arch = "aarch64"), all(feature = "x86", target_arch = "x86_64")))]
        {
            let comps = &self.components[..];
            let base = self.is_interleaved
                && self.simd != crate::sample::simd::NONE
                && self.input_colorspace == ColorSpace::YCbCr
                && matches!(
                    self.options.jpeg_get_out_colorspace(),
                    ColorSpace::RGB | ColorSpace::RGBA
                )
                && comps.len() == 3
                && width >= 16
                && width <= padded_width;
            if !base {
                return 0;
            }
            let vertical = comps
                .iter()
                .any(|c| c.sample_ratio == SampleRatios::HV || c.sample_ratio == SampleRatios::V);
            if !vertical
                && comps[0].sample_ratio == SampleRatios::None
                && comps[1].sample_ratio == SampleRatios::H
                && comps[2].sample_ratio == SampleRatios::H
                && comps[1].width_stride == comps[2].width_stride
                && comps[1].width_stride >= 10
                && padded_width == 2 * comps[1].width_stride
            {
                return 1;
            }
            if vertical
                && self.coeff * self.v_max == 2
                && comps[0].sample_ratio == SampleRatios::None
                && comps[0].vertical_sample == 2
                && comps[0].width_stride == padded_width
                && comps[1..].iter().all(|c| {
                    c.sample_ratio == SampleRatios::HV
                        && c.vertical_sample == 1
                        && c.width_stride == comps[1].width_stride
                })
                && comps[1].width_stride >= 16
                && padded_width == 2 * comps[1].width_stride
            {
                return 2;
            }
        }
        0
    }
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(crate) fn post_process(
        &mut self, pixels: &mut [u8], i: usize, mcu_height: usize, width: usize,
        padded_width: usize, pixels_written: &mut usize, upsampler_scratch_space: &mut crate::worker::Scratch,
        per_row: Option<(&mut dyn FnMut(&[u8]), usize)>
    ) -> Result<(), DecodeErrors> {
        #[cfg(any(all(feature = "neon", target_arch = "aarch64"), all(feature = "x86", target_arch = "x86_64")))]
        if self.fused != 0 {
            return if self.fused_u8 {
                self.fused_rows::<u8>(pixels, i, mcu_height, width, padded_width, pixels_written, per_row)
            } else {
                self.fused_rows::<i16>(pixels, i, mcu_height, width, padded_width, pixels_written, per_row)
            };
        }
        debug_assert!(per_row.is_none());
        let out_colorspace_components = self.options.jpeg_get_out_colorspace().num_components();

        let mut px = *pixels_written;
        // indicates whether image is vertically up-sampled
        let is_vertically_sampled = self
            .components
            .iter()
            .any(|c| c.sample_ratio == SampleRatios::HV || c.sample_ratio == SampleRatios::V);

        let mut comp_len = self.components.len();

        // If we are moving from YCbCr -> Luma, we do not allocate storage for other components, so we
        // will panic when we are trying to read samples, so for that case,
        // hardcode it so that we  don't panic when doing
        //   *samp = &samples[j][pos * padded_width..(pos + 1) * padded_width]
        if out_colorspace_components < comp_len && self.options.jpeg_get_out_colorspace() == Luma {
            comp_len = out_colorspace_components;
        }
        let mut color_conv_function =
            |num_iters: usize, samples: [&[i16]; 4]| -> Result<(), DecodeErrors> {
                for (pos, output) in pixels[px..]
                    .chunks_exact_mut(width * out_colorspace_components)
                    .take(num_iters)
                    .enumerate()
                {
                    let mut raw_samples: [&[i16]; 4] = [&[], &[], &[], &[]];

                    // iterate over each line, since color-convert needs only
                    // one line
                    for (j, samp) in raw_samples.iter_mut().enumerate().take(comp_len) {
                        let temp = &samples[j].get(pos * padded_width..(pos + 1) * padded_width);
                        if temp.is_none() {
                            return Err(DecodeErrors::FormatStatic("Missing samples"));
                        }
                        *samp = temp.unwrap();
                    }
                    color_convert(
                        &raw_samples,
                        self.color_convert_16,
                        self.input_colorspace,
                        self.options.jpeg_get_out_colorspace(),
                        output,
                        width,
                        padded_width
                    )?;
                    px += width * out_colorspace_components;
                }
                Ok(())
            };

        let upsample_all =
            self.is_interleaved && (self.options.jpeg_get_out_colorspace() != ColorSpace::Luma || self.luma_needs_upsample());
        let comps = &mut self.components[..];

        if upsample_all {
            let scratch: &mut [i16] = if comps.iter().any(|c| c.sample_ratio == SampleRatios::HV) {
                upsampler_scratch_space.get()
            } else {
                &mut []
            };
            for comp in comps.iter_mut() {
                upsample(comp, mcu_height, i, scratch, is_vertically_sampled)?;
            }

            if is_vertically_sampled {
                if i > 0 {
                    // write the last line, it wasn't  up-sampled as we didn't have row_down
                    // yet
                    let mut samples: [&[i16]; 4] = [&[], &[], &[], &[]];

                    for (samp, component) in samples.iter_mut().zip(comps.iter()) {
                        *samp = &component.first_row_upsample_dest;
                    }

                    // ensure length matches for all samples
                    let _first_len = samples[0].len();

                    // This was a good check, but can be caused to panic, esp on invalid/corrupt images.
                    // See one in issue https://github.com/etemesi254/zune-image/issues/262, so for now
                    // we just ignore and generate invalid images at the end.

                    //
                    //
                    // for samp in samples.iter().take(comp_len) {
                    //     assert_eq!(first_len, samp.len());
                    // }
                    let num_iters = self.coeff * self.v_max;

                    color_conv_function(num_iters, samples)?;
                }

                // After up-sampling the last row, save  any row that can be used for
                // a later up-sampling,
                //
                // E.g the Y sample is not sampled but we haven't finished upsampling the last row of
                // the previous mcu, since we don't have the down row, so save it
                for component in comps.iter_mut() {
                    if component.sample_ratio != SampleRatios::H {
                        // We don't care about H sampling factors, since it's copied in the workers function

                        // copy last row to be used for the  next color conversion
                        let size = component.vertical_sample
                            * component.width_stride
                            * component.sample_ratio.sample();

                        let last_bytes =
                            component.raw_coeff.rchunks_exact_mut(size).next().unwrap();

                        component
                            .first_row_upsample_dest
                            .copy_from_slice(last_bytes);
                    }
                }
            }

            let mut samples: [&[i16]; 4] = [&[], &[], &[], &[]];

            for (samp, component) in samples.iter_mut().zip(comps.iter()) {
                *samp = if component.sample_ratio == SampleRatios::None {
                    &component.raw_coeff
                } else {
                    &component.upsample_dest
                };
            }

            // we either do 7 or 8 MCU's depending on the state, this only applies to
            // vertically sampled images
            //
            // for rows up until the last MCU, we do not upsample the last stride of the MCU
            // which means that the number of iterations should take that into account is one less the
            // up-sampled size
            //
            // For the last MCU, we upsample the last stride, meaning that if we hit the last MCU, we
            // should sample full raw coeffs
            let is_last_considered = is_vertically_sampled && (i != mcu_height.saturating_sub(1));

            let num_iters = (8 - usize::from(is_last_considered)) * self.coeff * self.v_max;

            color_conv_function(num_iters, samples)?;
        } else {
            let mut channels_ref: [&[i16]; MAX_COMPONENTS] = [&[]; MAX_COMPONENTS];

            self.components
                .iter()
                .enumerate()
                .for_each(|(pos, x)| channels_ref[pos] = &x.raw_coeff);

            if let SampleRatios::Generic(_, v) = self.info.sample_ratio {
                color_conv_function(8 * v * self.coeff, channels_ref)?;
            } else {
                color_conv_function(8 * self.coeff, channels_ref)?;
            }
        }

        *pixels_written = px;
        Ok(())
    }
}

enum McuContinuation {
    Ok,
    AnotherSos,
    /// Found an inter-scan marker (DHT/DQT/DRI/COM/APP) that needs handling.
    /// The caller should parse it and scan for the next SOS.
    InterScanMarker(Marker),
    Terminate
}


/// Output for the fused row paths: the whole-image buffer, or a one-row
/// buffer handed to the row callback as soon as each row is written.
struct RowDest<'p, 'f> {
    pixels: &'p mut [u8],
    rb: usize,
    per_row: Option<(&'f mut dyn FnMut(&[u8]), usize)>
}

impl<'p, 'f> RowDest<'p, 'f> {
    fn new(pixels: &'p mut [u8], rb: usize, per_row: Option<(&'f mut dyn FnMut(&[u8]), usize)>) -> Self {
        RowDest { pixels, rb, per_row }
    }
    /// Whether output row `px / rb` exists.
    #[inline(always)]
    fn room(&self, px: usize) -> bool {
        match &self.per_row {
            None => px + self.rb <= self.pixels.len(),
            Some((_, cap)) => px < cap * self.rb && self.rb <= self.pixels.len()
        }
    }
    /// Write the row at `px` (which `room` accepted) and advance.
    #[inline(always)]
    fn write(&mut self, px: &mut usize, w: impl FnOnce(&mut [u8])) {
        match &mut self.per_row {
            None => w(&mut self.pixels[*px..*px + self.rb]),
            Some((f, _)) => {
                let out = &mut self.pixels[..self.rb];
                w(out);
                f(out);
            }
        }
        *px += self.rb;
    }
}
