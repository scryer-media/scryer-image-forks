/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//!Routines for progressive decoding
/*
This file is needlessly complicated,

It is that way to ensure we don't burn memory anyhow

Memory is a scarce resource in some environments, I would like this to be viable
in such environments

Half of the complexity comes from the jpeg spec, because progressive decoding,
is one hell of a ride.

*/
use alloc::string::ToString;
use alloc::vec::Vec;
use alloc::{format, vec};
use core::cmp::min;

use zune_core::bytestream::{ZByteReaderTrait, ZReader};
use zune_core::colorspace::ColorSpace;
use zune_core::log::{debug, error, warn};

use crate::bitstream::BitStream;
use crate::components::SampleRatios;
use crate::decoder::{JpegDecoder, MAX_COMPONENTS};
use crate::errors::DecodeErrors;
use crate::headers::parse_sos;
use crate::marker::Marker;
use crate::mcu::DCT_BLOCK;
use crate::misc::{calculate_padded_width, setup_component_params};
use crate::sink::Sink;

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Decode a progressive image
    ///
    /// This routine decodes a progressive image, stopping if it finds any error.
    #[allow(
        clippy::needless_range_loop,
        clippy::cast_sign_loss,
        clippy::redundant_else,
        clippy::too_many_lines
    )]
    #[inline(never)]
    pub(crate) fn decode_mcu_ycbcr_progressive(
        &mut self, pixels: &mut Sink<'_>
    ) -> Result<(), DecodeErrors> {
        setup_component_params(self)?;

        let mcu_height;

        // memory location for decoded pixels for components
        let mut block: [Vec<i16>; MAX_COMPONENTS] = [vec![], vec![], vec![], vec![]];
        let mut mcu_width;

        if self.input_colorspace == ColorSpace::Luma && self.is_interleaved {
            warn!("Grayscale image with down-sampled component, resetting component details");
            self.reset_params();
        }

        if self.is_interleaved {
            // this helps us catch component errors.
            self.set_upsampling()?;
        }
        if self.is_interleaved {
            mcu_width = self.mcu_x;
            mcu_height = self.mcu_y;
        } else {
            mcu_width = (self.info.width as usize + 7) / 8;
            mcu_height = (self.info.height as usize + 7) / 8;
        }
        if self.is_interleaved
            && !self.luma_needs_upsample()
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
            // for every mcu processed also. `block` holds whole planes, so
            // its row count stays `mcu_y`: `finish_progressive_decoding`
            // splits it by that count.
            self.coeff = 2;
        }

        mcu_width *= 64;

        #[cfg(test)]
        {
            self.band_used = false;
        }
        if self.bands_fit(pixels, mcu_width, mcu_height) {
            return self.decode_progressive_bands(pixels, mcu_width, mcu_height);
        }

        for i in 0..self.input_colorspace.num_components() {
            let comp = &self.components[i];
            let len = mcu_width * comp.vertical_sample * comp.horizontal_sample * mcu_height;

            block[i] = vec![0; len];
        }

        let mut stream = BitStream::new_progressive(self.succ_low, self.spec_start, self.spec_end);
        stream.set_fast(self.options.use_unsafe());

        self.prog_scans(&mut stream, &mut block)?;
        self.finish_progressive_decoding(&block, pixels)
    }

    /// Decode every scan into `block`, stopping at EOI. `Ok` means the
    /// coefficients are ready to be transformed (all of them, or with
    /// truncated images accepted, as much as the stream held).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn prog_scans<S: ProgStore>(
        &mut self, stream: &mut BitStream, block: &mut S
    ) -> Result<(), DecodeErrors> {
        let mut seen_scans = 1;
        let refuse = self.refuse_truncated;
        // Components that had a first DC scan, one bit each.
        let mut dc_covered = 0_u32;

        // there are multiple scans in the stream, this should resolve the first scan
        let result = self.parse_entropy_coded_data(stream, block);

        if result.is_err() {
            if refuse {
                return Err(stream.refusal(result.err().unwrap()));
            }
            return if self.options.strict_mode() {
                Err(result.err().unwrap())
            } else {
                error!("{}", result.err().unwrap());
                // Go process it and return as much as we can, exiting here
                return Ok(());
            };
        }

        self.scan_done(stream, &mut dc_covered)?;

        // extract marker
        let mut marker = stream
            .marker
            .take()
            .ok_or(if refuse {
                // the input ended after the first scan
                DecodeErrors::Truncated
            } else {
                DecodeErrors::FormatStatic("Marker missing where expected")
            })?;

        // if marker is EOI, we are done, otherwise continue scanning.
        //
        // In case we have a premature image, we print a warning or return
        // an error, depending on the strictness of the decoder, so there
        // is that logic to handle too
        'eoi: while marker != Marker::EOI {
            match marker {
                Marker::SOS => {
                    parse_sos(self)?;

                    stream.update_progressive_params(
                        self.succ_high,
                        self.succ_low,
                        self.spec_start,
                        self.spec_end
                    );
                    // after every SOS, marker, parse data for that scan.
                    let result = self.parse_entropy_coded_data(stream, block);

                    // Do not error out too fast, allows the decoder to continue as much as possible
                    // even after errors
                    if result.is_err() {
                        if refuse {
                            return Err(stream.refusal(result.err().unwrap()));
                        }
                        return if self.options.strict_mode() {
                            Err(result.err().unwrap())
                        } else {
                            error!("{}", result.err().unwrap());
                            break 'eoi;
                        };
                    }
                    self.scan_done(stream, &mut dc_covered)?;
                    // extract marker, might either indicate end of image or we continue
                    // scanning(hence the continue statement to determine).
                    match get_marker(&mut self.stream, stream) {
                        Ok(marker_n) => {
                            marker = marker_n;
                            seen_scans += 1;
                            if seen_scans > self.options.jpeg_get_max_scans() {
                                return Err(DecodeErrors::Format(format!(
                                    "Too many scans, exceeded limit of {}",
                                    self.options.jpeg_get_max_scans()
                                )));
                            }

                            stream.reset();
                            continue 'eoi;
                        }
                        Err(msg) => {
                            if refuse {
                                // the input ended before EOI
                                return Err(stream.refusal(msg));
                            }
                            if self.options.strict_mode() {
                                return Err(msg);
                            }
                            error!("{:?}", msg);
                            break 'eoi;
                        }
                    }
                }
                Marker::RST(_n) => {
                    self.handle_rst(stream)?;
                }
                _ => {
                    self.parse_marker_inner(marker)?;
                }
            }

            match get_marker(&mut self.stream, stream) {
                Ok(marker_n) => {
                    marker = marker_n;
                }
                Err(e) => {
                    if refuse {
                        // the input ended before EOI
                        return Err(stream.refusal(e));
                    }
                    if self.options.strict_mode() {
                        return Err(e);
                    }
                    error!("{}", e);
                    // If we can't get the marker, just break away
                    // allows us to decode some corrupt images
                    // e.g https://github.com/etemesi254/zune-image/issues/294
                    break 'eoi;
                }
            }
        }

        if refuse
            && (stream.truncated() || dc_covered.count_ones() as usize != self.components.len())
        {
            return Err(DecodeErrors::Truncated);
        }
        Ok(())
    }

    /// After a scan decoded without error: with truncated images refused,
    /// stop if it read zero bits in place of data; note its components when
    /// it was a first DC scan.
    fn scan_done(&self, stream: &BitStream, covered: &mut u32) -> Result<(), DecodeErrors> {
        if self.refuse_truncated && stream.truncated() {
            return Err(DecodeErrors::Truncated);
        }
        if self.spec_start == 0 && self.succ_high == 0 {
            for &k in &self.z_order[..usize::from(self.num_scans)] {
                *covered |= 1 << (k & 31);
            }
        }
        Ok(())
    }

    /// Reset progressive parameters
    fn reset_prog_params(&mut self, stream: &mut BitStream) {
        stream.reset();
        self.components.iter_mut().for_each(|x| x.dc_pred = 0);

        // Also reset JPEG restart intervals
        self.todo = if self.restart_interval != 0 { self.restart_interval } else { usize::MAX };
    }

    #[allow(clippy::too_many_lines, clippy::cast_sign_loss)]
    fn parse_entropy_coded_data<S: ProgStore>(
        &mut self, stream: &mut BitStream, buffer: &mut S
    ) -> Result<(), DecodeErrors> {
        let r = self.parse_entropy_coded_data_inner(stream, buffer);
        stream.fast_end(&mut self.stream);
        r
    }

    fn parse_entropy_coded_data_inner<S: ProgStore>(
        &mut self, stream: &mut BitStream, buffer: &mut S
    ) -> Result<(), DecodeErrors> {
        self.reset_prog_params(stream);
        buffer.scan_start(self, stream)?;
        let refine = self.spec_start != 0 && self.succ_high != 0;

        if usize::from(self.num_scans) > self.input_colorspace.num_components() {
            return Err(DecodeErrors::Format(format!(
                "Number of scans {} cannot be greater than number of components, {}",
                self.num_scans,
                self.input_colorspace.num_components()
            )));
        }
        if self.num_scans == 1 {
            // Safety checks
            if self.spec_end != 0 && self.spec_start == 0 {
                return Err(DecodeErrors::FormatStatic(
                    "Can't merge DC and AC corrupt jpeg"
                ));
            }
            // non interleaved data, process one block at a time in trivial scanline order

            let k = self.z_order[0];

            if k >= self.components.len() {
                return Err(DecodeErrors::Format(format!(
                    "Cannot find component {k}, corrupt image"
                )));
            }
            // For non-interleaved scans, iterate over the component's actual data-unit grid.
            let component = &self.components[k];

            let mcu_width = (self.info.width as usize * component.horizontal_sample).div_ceil(self.h_max * 8);
            let mcu_height = (self.info.height as usize * component.vertical_sample).div_ceil(self.v_max * 8);

            // A refine scan derives each block's nonzero map from its
            // coefficients, one block row ahead of use.
            let mut rowmap: Vec<u64> = if refine { vec![0; mcu_width] } else { Vec::new() };
            for i in 0..mcu_height {
                if refine {
                    let stride = self.components[k].width_stride / 8;
                    for (j, m) in rowmap.iter_mut().enumerate() {
                        *m = buffer.nz(k, 64 * (j + i * stride));
                    }
                }
                for j in 0..mcu_width {
                    if self.spec_start != 0 && self.succ_high == 0 && stream.eob_run > 0 {
                        // handle EOB runs here.
                        stream.eob_run -= 1;
                    } else {
                        stream.fast_begin_prog(&mut self.stream, refine);
                        let start = 64 * (j + i * (self.components[k].width_stride / 8));

                        let decoded = buffer.block(k, start, self.spec_start == 0, |data: &mut [i16; 64]| -> Result<(), DecodeErrors> {
                        if self.spec_start == 0 {
                            let pos = self.components[k].dc_huff_table & (MAX_COMPONENTS - 1);
                            let dc_table = self
                                .dc_huffman_tables
                                .get(pos)
                                .ok_or_else(|| DecodeErrors::FormatStatic(
                                    "No huffman table for DC component"
                                ))?
                                .as_ref()
                                .ok_or_else(|| DecodeErrors::FormatStatic(
                                    "Huffman table at index  {} not initialized"
                                ))?;

                            let dc_pred = &mut self.components[k].dc_pred;

                            if self.succ_high == 0 {
                                // first scan for this mcu
                                stream.decode_prog_dc_first_any(
                                    &mut self.stream,
                                    dc_table,
                                    &mut data[0],
                                    dc_pred
                                )?;
                            } else {
                                // refining scans for this MCU
                                stream.decode_prog_dc_refine_any(&mut self.stream, &mut data[0])?;
                            }
                        } else {
                            let pos = self.components[k].ac_huff_table;
                            let ac_table = self
                                .ac_huffman_tables
                                .get(pos)
                                .ok_or_else(|| {
                                    DecodeErrors::Format(format!(
                                        "No huffman table for component:{pos}"
                                    ))
                                })?
                                .as_ref()
                                .ok_or_else(|| {
                                    DecodeErrors::Format(format!(
                                        "Huffman table at index  {pos} not initialized"
                                    ))
                                })?;

                            if self.succ_high == 0 {
                                debug_assert!(stream.eob_run == 0, "EOB run is not zero");

                                stream.decode_mcu_ac_first_any(&mut self.stream, ac_table, data)?;
                            } else {
                                // refinement scan
                                let mut unused = 0_u64;
                                let nz = rowmap.get_mut(j).unwrap_or(&mut unused);
                                stream.decode_mcu_ac_refine(&mut self.stream, ac_table, data, nz)?;
                            }
                            // Check for a marker.
                            // It can appear in stream CC https://github.com/etemesi254/zune-image/issues/300
                            // if let Some(marker) = stream.marker.take() {
                            //     self.parse_marker_inner(marker)?;
                            // }
                        }
                        Ok(())
                        });
                        decoded.ok_or_else(|| DecodeErrors::FormatStatic("Slice to Small"))??;
                    }

                    // + EOB and investigate effect.
                    self.todo -= 1;

                    self.handle_rst_main(stream)?;
                }
            }
        } else {
            if self.spec_end != 0 {
                return Err(DecodeErrors::HuffmanDecode(
                    "Can't merge dc and AC corrupt jpeg".to_string()
                ));
            }
            // process scan n elements in order

            // Do the error checking with allocs here.
            // Make the one in the inner loop free of allocations.
            for k in 0..self.num_scans {
                let n = self.z_order[k as usize];

                if n >= self.components.len() {
                    return Err(DecodeErrors::Format(format!(
                        "Cannot find component {n}, corrupt image"
                    )));
                }

                let component = &mut self.components[n];
                let _ = self
                    .dc_huffman_tables
                    .get(component.dc_huff_table)
                    .ok_or_else(|| {
                        DecodeErrors::Format(format!(
                            "No huffman table for component:{}",
                            component.dc_huff_table
                        ))
                    })?
                    .as_ref()
                    .ok_or_else(|| {
                        DecodeErrors::Format(format!(
                            "Huffman table at index  {} not initialized",
                            component.dc_huff_table
                        ))
                    })?;
            }
            // Interleaved scan

            // Components shall not be interleaved in progressive mode, except for
            // the DC coefficients in the first scan for each component of a progressive frame.
            for i in 0..self.mcu_y {
                for j in 0..self.mcu_x {
                    stream.fast_begin_prog(&mut self.stream, false);
                    // process scan n elements in order
                    for k in 0..self.num_scans {
                        let n = self.z_order[k as usize];
                        let component = &mut self.components[n];
                        let huff_table = self
                            .dc_huffman_tables
                            .get(component.dc_huff_table)
                            .ok_or_else(|| DecodeErrors::FormatStatic("No huffman table for component"))?
                            .as_ref()
                            .ok_or_else(|| DecodeErrors::FormatStatic(
                                "Huffman table at index not initialized"
                            ))?;

                        for v_samp in 0..component.vertical_sample {
                            for h_samp in 0..component.horizontal_sample {
                                let x2 = j * component.horizontal_sample + h_samp;
                                let y2 = i * component.vertical_sample + v_samp;
                                let position = 64 * (x2 + y2 * component.width_stride / 8);
                                let succ_high = self.succ_high;
                                let reader = &mut self.stream;
                                let dc_pred = &mut component.dc_pred;

                                let Some(decoded) = buffer.dc(n, position, |data: &mut i16| {
                                    if succ_high == 0 {
                                        stream.decode_prog_dc_first_any(reader, huff_table, data, dc_pred)
                                    } else {
                                        stream.decode_prog_dc_refine_any(reader, data)
                                    }
                                }) else {
                                    // TODO: (CAE), this is another weird sub-sampling bug, so on fix
                                    // remove this
                                    return Err(DecodeErrors::FormatStatic("Invalid image"));
                                };
                                decoded?;
                            }
                        }
                    }
                    // We want wrapping subtraction here because it means
                    // we get a higher number in the case this underflows
                    self.todo -= 1;
                    // after every scan that's a mcu, count down restart markers.
                    self.handle_rst_main(stream)?;
                }
            }
        }
        return Ok(());
    }

    pub(crate) fn handle_rst_main(&mut self, stream: &mut BitStream) -> Result<(), DecodeErrors> {
        if self.todo == 0 {
            stream.fast_end(&mut self.stream);
            stream.refill(&mut self.stream)?;
        }

        if self.todo == 0
            && self.restart_interval != 0
            && stream.marker.is_none()
            && !stream.seen_eoi
        {
            // if no marker and we are to reset RST, look for the marker, this matches
            // libjpeg-turbo behaviour and allows us to decode images in
            // https://github.com/etemesi254/zune-image/issues/261
            let _start = self.stream.position()?;
            // skip bytes until we find marker
            let marker = get_marker(&mut self.stream, stream);

            // In some images, the RST marker on the last section may not be available
            // as it is maybe stopped by an EOI marker, see in the case of https://github.com/etemesi254/zune-image/issues/292
            // what happened was that we would go looking for the RST marker exhausting all the data
            // in the image and this would return an error, so for now
            // translate it to a warning, but return the image decoded up
            // until that point
            if let Ok(marker) = marker {
                let _end = self.stream.position()?;
                stream.marker = Some(marker);
                // NB some warnings may be false positives.
                warn!(
                    "{} Extraneous bytes before marker {:?}",
                    _end - _start,
                    marker
                );
            } else {
                warn!("RST marker was not found, where expected, image may be garbled")
            }
        }
        if self.todo == 0 {
            self.handle_rst(stream)?
        }
        Ok(())
    }
    fn finish_progressive_decoding(
        &mut self, block: &[Vec<i16>; MAX_COMPONENTS], pixels: &mut Sink<'_>
    ) -> Result<(), DecodeErrors> {
        let mut f = self.finish_begin();
        let mcu_height = f.mcu_height;

        // dequantize, idct and color convert.
        for i in 0..mcu_height {
            // step is the number of pixels this iteration wil be handling
            // Given by the number of mcu's height and the length of the component block
            // Since the component block contains the whole channel as raw pixels
            // we this evenly divides the pixels into MCU blocks
            //
            // For interleaved images, this gives us the exact pixels comprising a whole MCU
            // block
            let rows: [&[i16]; MAX_COMPONENTS] = core::array::from_fn(|position| {
                let step = block[position].len() / mcu_height;
                // where we will be reading our pixels from.
                let start = i * step;
                &block[position][start..start + step]
            });
            self.finish_row(i, &rows, &mut f, pixels)?;
        }

        debug!("Finished decoding image");

        return Ok(());
    }

    /// Set up the transform and colour conversion of MCU rows.
    pub(crate) fn finish_begin(&mut self) -> FinishState {
        // This function is complicated because we need to replicate
        // the function in mcu.rs
        //
        // The advantage is that we do very little allocation and very lot
        // channel reusing.
        // The trick is to notice that we repeat the same procedure per MCU
        // width.
        //
        // So we can set it up that we only allocate temporary storage large enough
        // to store a single mcu width, then reuse it per invocation.
        //
        // This is advantageous to us.
        //
        // Remember we need to have the whole MCU buffer so we store 3 unprocessed
        // channels in memory, and then we allocate the whole output buffer in memory, both of
        // which are huge.
        //
        //

        let mcu_height = if self.is_interleaved {
            self.mcu_y
        } else {
            // For non-interleaved images( (1*1) subsampling)
            // number of MCU's are the widths (+7 to account for paddings) divided by 8.
            self.info.height.div_ceil(8) as usize
        };

        // Size of our output image(width*height)
        let is_hv = usize::from(self.is_interleaved);
        // The widest component: the first need not be the full-size one
        // (e.g. 1x1, 2x2, 1x1 sampling).
        let upsampler_scratch_size = is_hv * self.components.iter().map(|c| c.width_stride).max().unwrap_or(0);
        let width = usize::from(self.info.width);
        let padded_width = calculate_padded_width(width, self.info.sample_ratio);

        let upsampler_scratch_space = crate::worker::Scratch::new(upsampler_scratch_size);
        let tmp = [0_i32; DCT_BLOCK];

        self.set_fused(width, padded_width, true);
        let (fused_u8, simd) = (self.fused_u8, self.simd);
        let luma_up = self.luma_needs_upsample();
        for (pos, comp) in self.components.iter_mut().enumerate() {
            // Allocate only needed components.
            //
            // For special colorspaces i.e YCCK and CMYK, just allocate all of the needed
            // components.
            if min(
                self.options.jpeg_get_out_colorspace().num_components() - 1,
                pos
            ) == pos
                || self.input_colorspace == ColorSpace::YCCK
                || self.input_colorspace == ColorSpace::CMYK
                || luma_up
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

        FinishState {
            mcu_height,
            width,
            padded_width,
            scratch: upsampler_scratch_space,
            tmp,
            fused_u8,
            simd,
            pixels_written: 0
        }
    }

    /// Dequantize, transform and colour convert MCU row `i`, whose
    /// coefficients for each component are `rows`.
    #[allow(clippy::needless_range_loop, clippy::cast_sign_loss)]
    #[cfg_attr(
        not(any(all(feature = "neon", target_arch = "aarch64"), all(feature = "x86", target_arch = "x86_64"))),
        allow(unused_variables)
    )]
    pub(crate) fn finish_row(
        &mut self, i: usize, rows: &[&[i16]; MAX_COMPONENTS], f: &mut FinishState, pixels: &mut Sink<'_>
    ) -> Result<(), DecodeErrors> {
        let (fused_u8, simd) = (f.fused_u8, f.simd);
        let mut tmp = f.tmp;
        {
            'component: for (position, component) in &mut self.components.iter_mut().enumerate() {
                if !component.needed {
                    continue 'component;
                }
                let qt_table = &component.quantization_table;

                let slice = rows[position];

                let temp_channel = &mut component.raw_coeff;

                // The next logical step is to iterate width wise.
                // To figure out how many pixels we iterate by we use effective pixels
                // Given to us by component.x
                // iterate per effective pixels.
                let mcu_x = component.width_stride / 8;

                // iterate per every vertical sample.
                for k in 0..component.vertical_sample {
                    for j in 0..mcu_x {
                        // after writing a single stride, we need to skip 8 rows.
                        // This does the row calculation
                        let width_stride = k * 8 * component.width_stride;
                        let start = j * 64 + width_stride;

                        // See https://github.com/etemesi254/zune-image/issues/262 sample 3.
                        let Some(qt_slice) = slice.get(start..start + 64) else {
                            return Err(DecodeErrors::FormatStatic(
                                "Invalid slice , would panic, invalid image"
                            ));
                        };
                        // The block's coefficients pick the transform: DC only,
                        // top-left 4x4 (zigzag 0..=9), or full; each reads only
                        // the coefficients it needs.
                        let class = class_from_coeffs(qt_slice);
                        let pos = component.idct_pos;
                        component.idct_pos += 8;
                        #[cfg(any(all(feature = "neon", target_arch = "aarch64"), all(feature = "x86", target_arch = "x86_64")))]
                        if fused_u8 {
                            let sl = &mut component.raw_u8[pos..];
                            let stride = component.width_stride;
                            if class == 0 {
                                idct_dc_only(i32::from(qt_slice[0]).wrapping_mul(qt_table[0]), sl, stride);
                            } else {
                                dequant_class(class, qt_slice, qt_table, &mut tmp);
                                // SAFETY: `fused_u8` implies a supported `simd` tier.
                                unsafe { crate::idct::idct_u8(simd, class == 1, &mut tmp, sl, stride) };
                            }
                            continue;
                        }
                        // determine where to write.
                        let sl = &mut temp_channel[pos..];

                        if class == 0 {
                            let dc = i32::from(qt_slice[0]).wrapping_mul(qt_table[0]);
                            idct_dc_only(dc, sl, component.width_stride);
                        } else if class == 1 {
                            for r in 0..4 {
                                for c in 0..4 {
                                    tmp[r * 8 + c] = i32::from(qt_slice[r * 8 + c]) * qt_table[r * 8 + c];
                                }
                            }
                            (self.idct_4x4_func)(&mut tmp, sl, component.width_stride);
                        } else {
                            // dequantize
                            for ((x, out), qt_val) in
                                qt_slice.iter().zip(tmp.iter_mut()).zip(qt_table.iter())
                            {
                                *out = i32::from(*x) * qt_val;
                            }
                            // tmp now contains a dequantized block so idct it
                            (self.idct_func)(&mut tmp, sl, component.width_stride);
                        }
                    }
                    // after every write of 8, skip 7 since idct write stride wise 8 times.
                    //
                    // Remember each MCU is 8x8 block, so each idct will write 8 strides into
                    // sl
                    //
                    // and component.idct_pos is one stride long
                    component.idct_pos += 7 * component.width_stride;
                }
                component.idct_pos = 0;
            }
        }
        f.tmp = tmp;

        // process that width up until it's impossible
        self.post_process_into(
            pixels,
            i,
            f.mcu_height,
            f.width,
            f.padded_width,
            &mut f.pixels_written,
            &mut f.scratch
        )
    }
    pub(crate) fn reset_params(&mut self) {
        /*
        Apparently, grayscale images which can be down sampled exists, which is weird in the sense
        that it has one component Y, which is not usually down sampled.

        This means some calculations will be wrong, so for that we explicitly reset params
        for such occurrences, warn and reset the image info to appear as if it were
        a non-sampled image to ensure decoding works
        */
        self.h_max = 1;
        self.v_max = 1;
        self.info.sample_ratio = SampleRatios::None;
        self.is_interleaved = false;
        self.components[0].vertical_sample = 1;
        self.components[0].width_stride = (((self.info.width as usize) + 7) / 8) * 8;
        self.components[0].horizontal_sample = 1;
    }
}

/// What `finish_begin` sets up for `finish_row`.
pub(crate) struct FinishState {
    pub(crate) mcu_height: usize,
    width:                 usize,
    padded_width:          usize,
    scratch:               crate::worker::Scratch,
    tmp:                   [i32; DCT_BLOCK],
    fused_u8:              bool,
    #[allow(dead_code)]
    simd:                  u8,
    pixels_written:        usize,
}

/// Where a progressive scan's coefficients are kept: the whole planes, or
/// (`mcu_prog_band`) what a later scan's parse depends on.
pub(crate) trait ProgStore {
    /// `nz_from_block` of component `k`'s block at `start`, 0 when there is
    /// no block there.
    fn nz(&self, k: usize, start: usize) -> u64;
    /// Run `f` on component `k`'s block at `start`, None when there is no
    /// block there. `dc_only`: `f` changes only coefficient 0.
    fn block<R>(&mut self, k: usize, start: usize, dc_only: bool, f: impl FnOnce(&mut [i16; 64]) -> R) -> Option<R>;
    /// Run `f` on coefficient `position` (a block's first) of component
    /// `k`, None when there is none.
    fn dc<R>(&mut self, k: usize, position: usize, f: impl FnOnce(&mut i16) -> R) -> Option<R>;
    /// A scan's entropy data starts: its parameters are set and its bit
    /// reader and predictions are reset.
    fn scan_start<T: ZByteReaderTrait>(
        &mut self, _d: &mut JpegDecoder<T>, _stream: &BitStream
    ) -> Result<(), DecodeErrors> {
        Ok(())
    }
}

impl ProgStore for [Vec<i16>; MAX_COMPONENTS] {
    #[inline(always)]
    fn nz(&self, k: usize, start: usize) -> u64 {
        match self[k].get(start..start + 64) {
            Some(b) => crate::bitstream::nz_from_block(b.try_into().unwrap()),
            None => 0
        }
    }
    #[inline(always)]
    fn block<R>(&mut self, k: usize, start: usize, _dc_only: bool, f: impl FnOnce(&mut [i16; 64]) -> R) -> Option<R> {
        let data: &mut [i16; 64] = self.get_mut(k).unwrap().get_mut(start..start + 64)?.try_into().unwrap();
        Some(f(data))
    }
    #[inline(always)]
    fn dc<R>(&mut self, k: usize, position: usize, f: impl FnOnce(&mut i16) -> R) -> Option<R> {
        self[k].get_mut(position).map(f)
    }
}

///Get a marker from the bit-stream.
///
/// This reads until it gets a marker or end of file is encountered
pub fn get_marker<T>(
    reader: &mut ZReader<T>, stream: &mut BitStream
) -> Result<Marker, DecodeErrors>
where
    T: ZByteReaderTrait
{
    if let Some(marker) = stream.marker {
        stream.marker = None;
        return Ok(marker);
    }

    // read until we get a marker

    while !reader.eof()? {
        let marker = reader.read_u8_err()?;

        if marker == 255 {
            let mut r = reader.read_u8_err()?;
            // 0xFF 0XFF(some images may be like that)
            while r == 0xFF {
                r = reader.read_u8_err()?;
            }

            if r != 0 {
                return Marker::from_u8(r)
                    .ok_or_else(|| DecodeErrors::Format(format!("Unknown marker 0xFF{r:X}")));
            }
        }
    }
    return Err(DecodeErrors::ExhaustedData);
}

#[cfg(test)]
mod tests{
    use zune_core::bytestream::ZCursor;
    use crate::JpegDecoder;

    #[test]
    fn test_progressive_dri_420_color() {
        // 16x16 progressive 4:2:0 JPEG with DRI (restart markers)
        // Original: R=x*16, G=y*16, B=128
        // Bug: all three conditions (progressive + DRI + 4:2:0) produced grayscale
        const JPEG: &[u8] = &[
            0xff, 0xd8, 0xff, 0xdb, 0x00, 0xc5, 0x00, 0x03, 0x04, 0x04, 0x06, 0x04, 0x06, 0x06,
            0x06, 0x06, 0x06, 0x07, 0x06, 0x06, 0x06, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07,
            0x08, 0x07, 0x08, 0x07, 0x08, 0x07, 0x08, 0x08, 0x09, 0x08, 0x09, 0x09, 0x08, 0x09,
            0x08, 0x09, 0x08, 0x0a, 0x0a, 0x0a, 0x08, 0x09, 0x09, 0x0a, 0x0a, 0x0a, 0x0a, 0x09,
            0x0a, 0x0c, 0x0c, 0x0c, 0x0a, 0x0c, 0x0b, 0x0b, 0x0c, 0x0d, 0x0c, 0x0d, 0x0b, 0x0b,
            0x09, 0x01, 0x02, 0x04, 0x04, 0x07, 0x06, 0x07, 0x08, 0x07, 0x07, 0x08, 0x07, 0x08,
            0x08, 0x08, 0x07, 0x0a, 0x0b, 0x0d, 0x0d, 0x0b, 0x0a, 0x0d, 0x0b, 0x0b, 0x0c, 0x0b,
            0x0b, 0x0d, 0x15, 0x18, 0x13, 0x0c, 0x0c, 0x13, 0x18, 0x15, 0x10, 0x49, 0x12, 0x0d,
            0x12, 0x49, 0x10, 0x12, 0x15, 0x0b, 0x0b, 0x15, 0x12, 0x1d, 0x0b, 0x15, 0x0b, 0x1d,
            0x2a, 0x20, 0x20, 0x2a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x50, 0x02, 0x03, 0x03, 0x03,
            0x05, 0x04, 0x05, 0x05, 0x05, 0x05, 0x05, 0x06, 0x04, 0x05, 0x04, 0x06, 0x05, 0x05,
            0x05, 0x05, 0x05, 0x05, 0x06, 0x05, 0x05, 0x04, 0x05, 0x05, 0x06, 0x07, 0x06, 0x05,
            0x06, 0x06, 0x05, 0x06, 0x07, 0x06, 0x06, 0x06, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06,
            0x07, 0x07, 0x06, 0x06, 0x07, 0x05, 0x06, 0x05, 0x07, 0x07, 0x07, 0x07, 0x07, 0x0a,
            0x0b, 0x0a, 0x0a, 0x0a, 0x52, 0xff, 0xc2, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10,
            0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x02, 0xff, 0xc4, 0x00, 0x17,
            0x00, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x07, 0x02, 0x05, 0x08, 0xff, 0xdd, 0x00, 0x04, 0x00, 0x04, 0xff,
            0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0xca, 0xac, 0xcc, 0x4c, 0xdf,
            0xff, 0xda, 0x00, 0x08, 0x01, 0x02, 0x00, 0x00, 0x00, 0x00, 0xb0, 0xff, 0xda, 0x00,
            0x08, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00, 0x8f, 0xff, 0xc4, 0x00, 0x1f, 0x10, 0x00,
            0x01, 0x04, 0x02, 0x02, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x05, 0x06, 0x21, 0x31, 0x07, 0xf1, 0x20, 0x61, 0xa1, 0xc1, 0xe1, 0xff,
            0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x02, 0x00, 0x49, 0x6a, 0x24, 0xb5, 0x12,
            0x5a, 0x89, 0x2d, 0x4f, 0xff, 0xda, 0x00, 0x08, 0x01, 0x02, 0x00, 0x01, 0x02, 0x00,
            0x59, 0x78, 0x7f, 0xff, 0xda, 0x00, 0x08, 0x01, 0x03, 0x00, 0x01, 0x02, 0x00, 0xc3,
            0xd9, 0x47, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x03, 0x3f, 0x02, 0xe1, 0xff,
            0xda, 0x00, 0x08, 0x01, 0x02, 0x00, 0x03, 0x3f, 0x02, 0x3f, 0xff, 0xda, 0x00, 0x08,
            0x01, 0x03, 0x00, 0x03, 0x3f, 0x02, 0xa9, 0x3f, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01,
            0x00, 0x03, 0x3f, 0x21, 0xa8, 0x3a, 0x2a, 0x0a, 0x83, 0xff, 0xda, 0x00, 0x08, 0x01,
            0x02, 0x00, 0x03, 0x3f, 0x21, 0xec, 0xff, 0xda, 0x00, 0x08, 0x01, 0x03, 0x00, 0x03,
            0x3f, 0x21, 0xf1, 0x1f, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x03, 0x3f, 0x10,
            0xd2, 0x57, 0xa9, 0xa4, 0xd2, 0x7f, 0xff, 0xda, 0x00, 0x08, 0x01, 0x02, 0x00, 0x03,
            0x3f, 0x10, 0xb3, 0xff, 0xda, 0x00, 0x08, 0x01, 0x03, 0x00, 0x03, 0x3f, 0x10, 0xfa,
            0x8f, 0xff, 0xd9,
        ];

        let mut decoder = JpegDecoder::new(ZCursor::new(JPEG));
        let pixels = decoder.decode().unwrap();
        let (w, h) = decoder.dimensions().unwrap();
        assert_eq!((w, h), (16, 16));

        // The image has color — R varies 0-240, G varies 0-240, B≈128
        // If the decoder produces R==G==B for every pixel, it's outputting grayscale
        let all_gray = pixels.chunks(3).all(|p| p[0] == p[1] && p[1] == p[2]);
        assert!(
            !all_gray,
            "Output is grayscale (R==G==B for all pixels). \
             Expected color output for progressive 4:2:0 JPEG with DRI."
        );

        // Verify first pixel is close to expected (R≈0, G≈0, B≈128)
        assert!(pixels[2] > 100, "Blue channel should be around 128, got {}", pixels[2]);
    }

    #[test]
    fn make_test(){
        let data = ZCursor::new([255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 0, 2, 0, 28, 0, 28, 0, 0, 255, 219, 0, 67, 0, 40, 28, 30, 20, 30, 25, 40, 35, 33, 35, 45, 43, 40, 48, 60, 100, 65, 60, 55, 55, 60, 123, 88, 93, 65, 100, 145, 128, 153, 150, 143, 128, 140, 138, 160, 180, 230, 195, 160, 170, 218, 173, 138, 140, 200, 255, 203, 218, 255, 238, 245, 255, 101, 0, 62, 8, 255, 255, 250, 255, 230, 253, 255, 17, 255, 219, 0, 67, 1, 43, 45, 45, 42, 60, 48, 60, 118, 65, 65, 118, 248, 165, 140, 165, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 241, 255, 255, 255, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 255, 192, 0, 17, 8, 0, 32, 0, 32, 3, 2, 17, 0, 1, 34, 1, 3, 17, 1, 255, 196, 0, 24, 0, 1, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 3, 0, 1, 4, 255, 196, 0, 37, 16, 0, 2, 2, 1, 4, 1, 3, 5, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 17, 0, 4, 18, 33, 48, 34, 65, 81, 113, 19, 20, 51, 97, 161, 255, 196, 0, 22, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 255, 196, 0, 26, 17, 1, 0, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 17, 18, 38, 65, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17, 0, 63, 0, 175, 119, 49, 197, 184, 2, 0, 0, 0, 16, 13, 129, 103, 161, 102, 178, 115, 125, 202, 68, 236, 173, 25, 42, 164, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 38, 0, 0, 0, 0, 250, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 67, 1, 43, 45, 45, 60, 48, 60, 118, 65, 65, 118, 248, 165, 140, 165, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 241, 255, 255, 255, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 255, 192, 0, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 248, 255, 192, 0, 17, 8, 0, 32, 0, 32, 3, 1, 34, 0, 2, 17, 1, 3, 17, 1, 255, 196, 0, 24, 0, 1, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 126, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 198]);
        let mut decoder = JpegDecoder::new(data);
        decoder.decode().unwrap();

    }
}

/// The transform of a block whose AC coefficients are all zero, as the full
/// transforms compute it: `(dc + 4 + 1024) >> 3` clamped, on all 64 pixels.
#[inline(always)]
#[allow(clippy::cast_possible_truncation)]
fn idct_dc_only<T: crate::sample::Sample>(dc: i32, out: &mut [T], stride: usize) {
    let v = T::from_clamped((dc.wrapping_add(4).wrapping_add(1024) >> 3).clamp(0, 255) as i16);
    let mut pos = 0;
    for _ in 0..8 {
        let mut tmp = [T::default(); 8];
        out.get_mut(pos..pos + 8).unwrap_or(&mut tmp).fill(v);
        pos += stride;
    }
}


/// Transform class of a natural-order block from its coefficients: 0 when
/// every AC coefficient is zero, 1 when all nonzero ones lie in the top-left
/// 4x4, else 2.
#[inline(always)]
fn class_from_coeffs(q: &[i16]) -> u8 {
    let q: &[i16; 64] = q.try_into().unwrap();
    #[cfg(any(feature = "x86", feature = "neon"))]
    let w = {
        let p = q.as_ptr().cast::<u64>();
        // SAFETY: 16 unaligned u64 reads inside the 128-byte block.
        move |i: usize| unsafe { p.add(i).read_unaligned() }
    };
    #[cfg(not(any(feature = "x86", feature = "neon")))]
    let w = |i: usize| {
        let c = &q[4 * i..4 * i + 4];
        u64::from_ne_bytes([
            c[0].to_ne_bytes()[0], c[0].to_ne_bytes()[1], c[1].to_ne_bytes()[0], c[1].to_ne_bytes()[1],
            c[2].to_ne_bytes()[0], c[2].to_ne_bytes()[1], c[3].to_ne_bytes()[0], c[3].to_ne_bytes()[1]
        ])
    };
    let outside = w(1) | w(3) | w(5) | w(7) | (w(8) | w(9) | w(10) | w(11)) | (w(12) | w(13) | w(14) | w(15));
    let inside = (w(0) & !0xFFFF_u64.to_le()) | w(2) | w(4) | w(6);
    if outside != 0 {
        2
    } else if inside != 0 {
        1
    } else {
        0
    }
}

/// Dequantize what the transform of `class` reads into `tmp`.
#[allow(dead_code)]
#[inline(always)]
fn dequant_class(class: u8, qt_slice: &[i16], qt_table: &[i32; 64], tmp: &mut [i32; 64]) {
    if class == 1 {
        for r in 0..4 {
            for c in 0..4 {
                tmp[r * 8 + c] = i32::from(qt_slice[r * 8 + c]) * qt_table[r * 8 + c];
            }
        }
    } else if class == 2 {
        for ((x, out), qt_val) in qt_slice.iter().zip(tmp.iter_mut()).zip(qt_table.iter()) {
            *out = i32::from(*x) * qt_val;
        }
    }
}
