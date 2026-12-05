//! Progressive decoding into rows one MCU row (band) at a time, without the
//! whole-image coefficient planes.
//!
//! Pass one runs the usual scan loop (`prog_scans`) over a store that keeps
//! only what a later scan's parse depends on: each block's nonzero map and
//! DC coefficient (10 bytes a block, against 128). It reports every error
//! the whole-plane decode would, before any row is output, and records each
//! scan's starting state: bit reader, input position, restart counter,
//! parameters and the Huffman tables it uses.
//!
//! Pass two decodes the entropy data again, band by band: for each scan it
//! resumes from where that scan's previous band stopped, decodes the
//! scan's block rows in the band, and keeps its state for the next band.
//! The band's coefficients are then transformed and output exactly as the
//! whole-plane path does for that MCU row.
//!
//! The stream is decoded twice; in exchange the coefficient memory is a
//! twelfth of the planes plus one MCU row.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::min;
use core::mem::size_of;

use zune_core::bytestream::ZByteReaderTrait;

use crate::bitstream::{nz_from_block, BitStream};
use crate::decoder::{JpegDecoder, MAX_COMPONENTS};
use crate::errors::DecodeErrors;
use crate::huffman::HuffmanTable;
use crate::mcu_prog::ProgStore;
use crate::misc::UN_ZIGZAG;
use crate::sink::Sink;

/// A scan's decoding state: where its next band starts.
pub(crate) struct ScanCursor {
    bits:             BitStream,
    pos:              usize,
    todo:             usize,
    restart_interval: usize,
    dc_pred:          [i32; MAX_COMPONENTS],
    z_order:          [usize; MAX_COMPONENTS],
    num_scans:        u8,
    spec_start:       u8,
    succ_high:        u8,
    /// Each component's table slots during the scan.
    dc_huff:          [usize; MAX_COMPONENTS],
    ac_huff:          [usize; MAX_COMPONENTS],
    /// The scan's tables, by slot, as indices into `BandPlan::tables`.
    dc_tab:           [Option<usize>; MAX_COMPONENTS],
    ac_tab:           [Option<usize>; MAX_COMPONENTS],
}

/// Pass one's store.
struct MapStore {
    nz:     [Vec<u64>; MAX_COMPONENTS],
    dc:     [Vec<i16>; MAX_COMPONENTS],
    scans:  Vec<ScanCursor>,
    tables: Vec<HuffmanTable>,
    /// The last table kept per class (DC, AC) and slot.
    last:   [[Option<usize>; MAX_COMPONENTS]; 2],
}

impl MapStore {
    /// Index of a copy of `t` in `tables`, reusing the last one kept for
    /// this slot when equal.
    fn keep(&mut self, class: usize, slot: usize, t: Option<&HuffmanTable>) -> Option<usize> {
        let t = t?;
        if let Some(id) = self.last[class][slot] {
            if self.tables[id] == *t {
                return Some(id);
            }
        }
        self.tables.push(t.clone());
        let id = self.tables.len() - 1;
        self.last[class][slot] = Some(id);
        Some(id)
    }
}

impl ProgStore for MapStore {
    #[inline(always)]
    fn nz(&self, k: usize, start: usize) -> u64 {
        self.nz[k].get(start / 64).copied().unwrap_or(0)
    }

    #[inline(always)]
    fn block<R>(&mut self, k: usize, start: usize, dc_only: bool, f: impl FnOnce(&mut [i16; 64]) -> R) -> Option<R> {
        let b = start / 64;
        let nz = self.nz[k].get_mut(b)?;
        let dc = self.dc[k].get_mut(b)?;
        // The parse reads coefficients only for being zero or not, so a
        // nonzero one stands in as 1.
        let mut s = [0_i16; 64];
        s[0] = *dc;
        if !dc_only {
            let mut m = *nz & !1;
            while m != 0 {
                s[UN_ZIGZAG[m.trailing_zeros() as usize] & 63] = 1;
                m &= m - 1;
            }
        }
        let r = f(&mut s);
        *dc = s[0];
        *nz = if dc_only { (*nz & !1) | u64::from(s[0] != 0) } else { nz_from_block(&s) };
        Some(r)
    }

    #[inline(always)]
    fn dc<R>(&mut self, k: usize, position: usize, f: impl FnOnce(&mut i16) -> R) -> Option<R> {
        let b = position / 64;
        let dc = self.dc[k].get_mut(b)?;
        let r = f(dc);
        let nz = &mut self.nz[k][b];
        *nz = (*nz & !1) | u64::from(*dc != 0);
        Some(r)
    }

    fn scan_start<T: ZByteReaderTrait>(
        &mut self, d: &mut JpegDecoder<T>, stream: &BitStream
    ) -> Result<(), DecodeErrors> {
        let pos = d.stream.position()? as usize;
        let mut cur = ScanCursor {
            bits: stream.clone(),
            pos,
            todo: d.todo,
            restart_interval: d.restart_interval,
            dc_pred: [0; MAX_COMPONENTS],
            z_order: d.z_order,
            num_scans: d.num_scans,
            spec_start: d.spec_start,
            succ_high: d.succ_high,
            dc_huff: [0; MAX_COMPONENTS],
            ac_huff: [0; MAX_COMPONENTS],
            dc_tab: [None; MAX_COMPONENTS],
            ac_tab: [None; MAX_COMPONENTS]
        };
        for (c, comp) in d.components.iter().enumerate().take(MAX_COMPONENTS) {
            cur.dc_pred[c] = comp.dc_pred;
            cur.dc_huff[c] = comp.dc_huff_table;
            cur.ac_huff[c] = comp.ac_huff_table;
        }
        // The tables the scan's parse looks up, by the same slots.
        let comps = d.components.len();
        if d.num_scans == 1 {
            let k = d.z_order[0];
            if k < comps {
                if d.spec_start == 0 {
                    let s = d.components[k].dc_huff_table & (MAX_COMPONENTS - 1);
                    cur.dc_tab[s] = self.keep(0, s, d.dc_huffman_tables[s].as_ref());
                } else {
                    let s = d.components[k].ac_huff_table;
                    if s < MAX_COMPONENTS {
                        cur.ac_tab[s] = self.keep(1, s, d.ac_huffman_tables[s].as_ref());
                    }
                }
            }
        } else {
            for &n in d.z_order.iter().take(usize::from(d.num_scans)) {
                if n < comps {
                    let s = d.components[n].dc_huff_table;
                    if s < MAX_COMPONENTS {
                        cur.dc_tab[s] = self.keep(0, s, d.dc_huffman_tables[s].as_ref());
                    }
                }
            }
        }
        self.scans.push(cur);
        Ok(())
    }
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Whether `decode_mcu_ycbcr_progressive` takes the band path: rows
    /// out with truncated images refused, a frame whose every scan's block
    /// grid sits inside one band per MCU row, an input position that can be
    /// read and set, and pass one's worst case below the planes' memory.
    /// Everything else, and every stream when this is false, takes the
    /// whole-plane path.
    pub(crate) fn bands_fit(&mut self, pixels: &Sink<'_>, mcu_width: usize, mcu_height: usize) -> bool {
        #[cfg(test)]
        if self.band_mode == Some(false) {
            return false;
        }
        if !self.progressive_bands || !self.refuse_truncated || !pixels.is_rows() {
            return false;
        }
        let n = self.input_colorspace.num_components();
        if n == 0 || n > MAX_COMPONENTS || n != self.components.len() || mcu_height == 0 {
            return false;
        }
        // An interleaved scan's MCU row i is band i.
        if self.mcu_y > mcu_height || self.h_max == 0 || self.v_max == 0 {
            return false;
        }
        let (w, h) = (usize::from(self.info.width), usize::from(self.info.height));
        let blocks_w = mcu_width / 64;
        let mut planes = 0_usize;
        let mut aux = 0_usize;
        for c in &self.components {
            let (hs, vs) = (c.horizontal_sample, c.vertical_sample);
            let bw = c.width_stride / 8;
            // The transform reads band i as `vs` block rows of `bw` blocks.
            if hs == 0 || vs == 0 || c.width_stride % 8 != 0 || bw != blocks_w.saturating_mul(hs) {
                return false;
            }
            // Interleaved scans' blocks and a single-component scan's grid
            // stay within their row.
            let cols = (w * hs).div_ceil(self.h_max * 8);
            let rows = (h * vs).div_ceil(self.v_max * 8);
            if self.mcu_x.saturating_mul(hs) > bw || cols > bw || rows > mcu_height.saturating_mul(vs) {
                return false;
            }
            let blocks = bw.saturating_mul(vs).saturating_mul(mcu_height);
            planes = planes.saturating_add(blocks.saturating_mul(128));
            // Pass one's map and DC, and pass two's band.
            aux = aux.saturating_add(blocks.saturating_mul(10)).saturating_add(bw.saturating_mul(vs).saturating_mul(128));
        }
        // A cursor and at most four tables a scan; at most `max_scans + 1`
        // scans are read.
        let per_scan = size_of::<ScanCursor>() + 4 * size_of::<HuffmanTable>();
        aux = aux.saturating_add(self.options.jpeg_get_max_scans().saturating_add(1).saturating_mul(per_scan));
        #[cfg(test)]
        let forced = self.band_mode == Some(true);
        #[cfg(not(test))]
        let forced = false;
        if aux >= planes && !forced {
            return false;
        }
        match self.stream.position() {
            Ok(p) => self.stream.set_position(p as usize).is_ok(),
            Err(_) => false
        }
    }

    /// Decode a progressive image in bands (see the module documentation).
    pub(crate) fn decode_progressive_bands(
        &mut self, pixels: &mut Sink<'_>, mcu_width: usize, mcu_height: usize
    ) -> Result<(), DecodeErrors> {
        #[cfg(test)]
        {
            self.band_used = true;
        }
        let n = self.input_colorspace.num_components();
        let mut store = MapStore {
            nz:     [vec![], vec![], vec![], vec![]],
            dc:     [vec![], vec![], vec![], vec![]],
            scans:  Vec::new(),
            tables: Vec::new(),
            last:   [[None; MAX_COMPONENTS]; 2]
        };
        for i in 0..n {
            let comp = &self.components[i];
            let blocks = mcu_width / 64 * comp.vertical_sample * comp.horizontal_sample * mcu_height;
            store.nz[i] = vec![0; blocks];
            store.dc[i] = vec![0; blocks];
        }

        let mut stream = BitStream::new_progressive(self.succ_low, self.spec_start, self.spec_end);
        stream.set_fast(self.options.use_unsafe());
        self.prog_scans(&mut stream, &mut store)?;

        let MapStore { nz, dc, mut scans, tables, .. } = store;
        drop((nz, dc));

        // Pass one's end state, put back once the bands are out.
        let end_pos = self.stream.position()?;
        let (end_todo, end_interval) = (self.todo, self.restart_interval);
        let end_pred: Vec<i32> = self.components.iter().map(|c| c.dc_pred).collect();

        let mut f = self.finish_begin();
        let mut band: [Vec<i16>; MAX_COMPONENTS] = [vec![], vec![], vec![], vec![]];
        for i in 0..n {
            let comp = &self.components[i];
            band[i] = vec![0; mcu_width * comp.vertical_sample * comp.horizontal_sample];
        }
        let mut rowmap = Vec::new();
        for i in 0..mcu_height {
            for b in &mut band {
                b.fill(0);
            }
            for cur in &mut scans {
                self.band_scan(cur, &tables, &mut band, &mut rowmap, i)?;
            }
            let rows: [&[i16]; MAX_COMPONENTS] = core::array::from_fn(|p| band[p].as_slice());
            self.finish_row(i, &rows, &mut f, pixels)?;
        }

        self.stream.set_position(end_pos as usize)?;
        self.todo = end_todo;
        self.restart_interval = end_interval;
        for (c, p) in self.components.iter_mut().zip(end_pred) {
            c.dc_pred = p;
        }
        Ok(())
    }

    /// Decode scan `cur`'s block rows in band `i` into `band`, from where
    /// its previous band stopped.
    fn band_scan(
        &mut self, cur: &mut ScanCursor, tables: &[HuffmanTable], band: &mut [Vec<i16>; MAX_COMPONENTS],
        rowmap: &mut Vec<u64>, i: usize
    ) -> Result<(), DecodeErrors> {
        if cur.num_scans == 1 {
            let k = cur.z_order[0];
            let Some(c) = self.components.get(k) else {
                return Err(DecodeErrors::FormatStatic("Cannot find component, corrupt image"));
            };
            let cols = (usize::from(self.info.width) * c.horizontal_sample).div_ceil(self.h_max * 8);
            let rows = (usize::from(self.info.height) * c.vertical_sample).div_ceil(self.v_max * 8);
            let (vs, bw) = (c.vertical_sample, c.width_stride / 8);
            let (r0, r1) = (i * vs, min((i + 1) * vs, rows));
            if r0 >= r1 {
                return Ok(());
            }
            self.band_enter(cur)?;
            let r = self.band_rows(cur, tables, &mut band[k], rowmap, k, r0, r1, cols, bw);
            self.band_leave(cur)?;
            r
        } else {
            if i >= self.mcu_y {
                return Ok(());
            }
            self.band_enter(cur)?;
            let r = self.band_mcu_row(cur, tables, band);
            self.band_leave(cur)?;
            r
        }
    }

    fn band_enter(&mut self, cur: &ScanCursor) -> Result<(), DecodeErrors> {
        self.stream.set_position(cur.pos)?;
        self.todo = cur.todo;
        self.restart_interval = cur.restart_interval;
        for (c, &p) in self.components.iter_mut().zip(&cur.dc_pred) {
            c.dc_pred = p;
        }
        Ok(())
    }

    fn band_leave(&mut self, cur: &mut ScanCursor) -> Result<(), DecodeErrors> {
        cur.bits.fast_end(&mut self.stream);
        cur.pos = self.stream.position()? as usize;
        cur.todo = self.todo;
        for (c, p) in self.components.iter().zip(&mut cur.dc_pred) {
            *p = c.dc_pred;
        }
        Ok(())
    }

    /// A single-component scan's block rows `r0..r1` (of `cols` blocks),
    /// the first of which is the band's first row. As in
    /// `parse_entropy_coded_data_inner`.
    #[allow(clippy::too_many_arguments)]
    fn band_rows(
        &mut self, cur: &mut ScanCursor, tables: &[HuffmanTable], buf: &mut [i16], rowmap: &mut Vec<u64>,
        k: usize, r0: usize, r1: usize, cols: usize, bw: usize
    ) -> Result<(), DecodeErrors> {
        let (spec_start, succ_high) = (cur.spec_start, cur.succ_high);
        let refine = spec_start != 0 && succ_high != 0;
        let stream = &mut cur.bits;
        rowmap.clear();
        if refine {
            rowmap.resize(cols, 0);
        }
        for r in r0..r1 {
            let lr = r - r0;
            if refine {
                for (j, m) in rowmap.iter_mut().enumerate() {
                    let start = 64 * (j + lr * bw);
                    *m = match buf.get(start..start + 64) {
                        Some(b) => nz_from_block(b.try_into().unwrap()),
                        None => 0
                    };
                }
            }
            for j in 0..cols {
                if spec_start != 0 && succ_high == 0 && stream.eob_run > 0 {
                    stream.eob_run -= 1;
                } else {
                    stream.fast_begin_prog(&mut self.stream, refine);
                    let start = 64 * (j + lr * bw);
                    let data: &mut [i16; 64] = buf
                        .get_mut(start..start + 64)
                        .ok_or(DecodeErrors::FormatStatic("Slice to Small"))?
                        .try_into()
                        .unwrap();
                    if spec_start == 0 {
                        let table = cur.dc_tab[cur.dc_huff[k] & (MAX_COMPONENTS - 1)]
                            .and_then(|id| tables.get(id))
                            .ok_or(DecodeErrors::FormatStatic("No huffman table for DC component"))?;
                        if succ_high == 0 {
                            stream.decode_prog_dc_first_any(
                                &mut self.stream,
                                table,
                                &mut data[0],
                                &mut self.components[k].dc_pred
                            )?;
                        } else {
                            stream.decode_prog_dc_refine_any(&mut self.stream, &mut data[0])?;
                        }
                    } else {
                        let table = cur
                            .ac_tab
                            .get(cur.ac_huff[k])
                            .copied()
                            .flatten()
                            .and_then(|id| tables.get(id))
                            .ok_or(DecodeErrors::FormatStatic("No huffman table for AC component"))?;
                        if succ_high == 0 {
                            stream.decode_mcu_ac_first_any(&mut self.stream, table, data)?;
                        } else {
                            let mut unused = 0_u64;
                            let nz = rowmap.get_mut(j).unwrap_or(&mut unused);
                            stream.decode_mcu_ac_refine(&mut self.stream, table, data, nz)?;
                        }
                    }
                }
                self.todo -= 1;
                self.handle_rst_main(stream)?;
            }
        }
        Ok(())
    }

    /// An interleaved (DC) scan's MCU row for the band. As in
    /// `parse_entropy_coded_data_inner`.
    fn band_mcu_row(
        &mut self, cur: &mut ScanCursor, tables: &[HuffmanTable], band: &mut [Vec<i16>; MAX_COMPONENTS]
    ) -> Result<(), DecodeErrors> {
        let succ_high = cur.succ_high;
        let stream = &mut cur.bits;
        for j in 0..self.mcu_x {
            stream.fast_begin_prog(&mut self.stream, false);
            for k in 0..cur.num_scans {
                let n = cur.z_order[usize::from(k)];
                let Some(component) = self.components.get_mut(n) else {
                    return Err(DecodeErrors::FormatStatic("Cannot find component, corrupt image"));
                };
                let huff_table = cur
                    .dc_tab
                    .get(cur.dc_huff[n])
                    .copied()
                    .flatten()
                    .and_then(|id| tables.get(id))
                    .ok_or(DecodeErrors::FormatStatic("No huffman table for component"))?;
                for v_samp in 0..component.vertical_sample {
                    for h_samp in 0..component.horizontal_sample {
                        let x2 = j * component.horizontal_sample + h_samp;
                        let position = 64 * (x2 + v_samp * component.width_stride / 8);
                        let Some(data) = band[n].get_mut(position) else {
                            return Err(DecodeErrors::FormatStatic("Invalid image"));
                        };
                        if succ_high == 0 {
                            stream.decode_prog_dc_first_any(
                                &mut self.stream,
                                huff_table,
                                data,
                                &mut component.dc_pred
                            )?;
                        } else {
                            stream.decode_prog_dc_refine_any(&mut self.stream, data)?;
                        }
                    }
                }
            }
            self.todo -= 1;
            self.handle_rst_main(stream)?;
        }
        Ok(())
    }
}
