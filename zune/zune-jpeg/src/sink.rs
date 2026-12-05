//! Where decoded pixels go: one whole-image buffer, or a callback that
//! receives each output row as soon as it is colour converted.

use alloc::vec;
use alloc::vec::Vec;

use crate::components::SampleRatios;
use crate::errors::DecodeErrors;
use crate::JpegDecoder;
use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;

pub(crate) enum Sink<'a> {
    Whole(WholeSink<'a>),
    Rows(RowSink<'a>),
}

/// The pixel written where the stream gave no data: mid grey, with an
/// opaque alpha byte when the output has one.
#[derive(Clone, Copy)]
pub(crate) struct Fill {
    px: [u8; 4],
    n:  usize,
}

impl Fill {
    pub(crate) fn new(colorspace: ColorSpace) -> Fill {
        let n = colorspace.num_components().clamp(1, 4);
        let mut px = [128_u8; 4];
        if let Some(a) = colorspace.alpha_position() {
            if a < n {
                px[a] = 255;
            }
        }
        Fill { px, n }
    }

    /// Fill `out`, whose first byte is byte `offset` of the image.
    fn paint(&self, out: &mut [u8], offset: usize) {
        for (k, b) in out.iter_mut().enumerate() {
            *b = self.px[(offset + k) % self.n];
        }
    }
}

pub(crate) struct WholeSink<'a> {
    pub(crate) buf:  &'a mut [u8],
    /// Bytes from the start of `buf` that hold decoded (or filled) output.
    pub(crate) done: usize,
    pub(crate) fill: Fill,
}

pub(crate) struct RowSink<'a> {
    /// One MCU row of output, allocated on first use (row count is only
    /// known once the component parameters are set up).
    pub(crate) window: Vec<u8>,
    pub(crate) row_bytes: usize,
    pub(crate) rows_left: usize,
    pub(crate) fill: Fill,
    pub(crate) f: &'a mut dyn FnMut(&[u8]),
    /// With truncated images refused: the rows of the last MCU row
    /// processed, held until the next MCU row decodes without running out
    /// of data (or the whole decode succeeds), since the upsampling of an
    /// MCU row's lower rows reads the next MCU row. `None` hands rows over
    /// as soon as they are written.
    pub(crate) held: Option<Vec<u8>>,
}

impl RowSink<'_> {
    /// Hand over the held rows: the data after them decoded.
    pub(crate) fn release(&mut self) {
        if let Some(held) = &mut self.held {
            if self.row_bytes > 0 {
                for row in held.chunks_exact(self.row_bytes) {
                    (self.f)(row);
                }
            }
            held.clear();
        }
    }

    /// Hand over `row`, or hold it.
    fn emit(&mut self, row: &[u8]) {
        match &mut self.held {
            Some(held) => held.extend_from_slice(row),
            None => (self.f)(row),
        }
    }
}

impl Sink<'_> {
    pub(crate) fn is_rows(&self) -> bool {
        matches!(self, Sink::Rows(_))
    }

    /// Fill everything not yet output with the `Fill` pixel: the whole
    /// buffer from byte `written` (or from what was already output, if
    /// further), or every row not yet handed over.
    pub(crate) fn fill_rest(&mut self, written: usize) {
        match self {
            Sink::Whole(w) => {
                let from = written.max(w.done);
                if let Some(v) = w.buf.get_mut(from..) {
                    w.fill.paint(v, from);
                }
                w.done = w.buf.len();
            }
            Sink::Rows(r) => {
                r.release();
                if r.rows_left == 0 {
                    return;
                }
                let mut row = vec![0_u8; r.row_bytes];
                r.fill.paint(&mut row, 0);
                for _ in 0..r.rows_left {
                    (r.f)(&row);
                }
                r.rows_left = 0;
            }
        }
    }

    /// Every byte (or every row) has been output.
    pub(crate) fn complete(&self) -> bool {
        match self {
            Sink::Whole(w) => w.done >= w.buf.len(),
            Sink::Rows(r) => r.rows_left == 0,
        }
    }

    /// End of a successful decode: whatever the stream did not reach is
    /// filled, so the whole image (or every row) has been output.
    pub(crate) fn finish(&mut self) {
        match self {
            Sink::Whole(w) => {
                let done = w.done;
                self.fill_rest(done);
            }
            Sink::Rows(_) => self.fill_rest(0),
        }
    }
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// `post_process` into the sink: straight into the whole buffer, or into
    /// the one-MCU-row window, whose rows then go to the callback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn post_process_into(
        &mut self, sink: &mut Sink<'_>, i: usize, mcu_height: usize, width: usize,
        padded_width: usize, pixels_written: &mut usize, upsampler_scratch_space: &mut crate::worker::Scratch
    ) -> Result<(), DecodeErrors> {
        match sink {
            Sink::Whole(w) => {
                let r = self.post_process(
                    w.buf,
                    i,
                    mcu_height,
                    width,
                    padded_width,
                    pixels_written,
                    upsampler_scratch_space,
                    None
                );
                w.done = w.done.max(*pixels_written).min(w.buf.len());
                r
            }
            Sink::Rows(r) => {
                // This MCU row decoded, so the rows of the one before it are
                // final.
                r.release();
                let v = match self.info.sample_ratio {
                    SampleRatios::Generic(_, v) => v.max(self.v_max),
                    _ => self.v_max
                };
                // One MCU row, plus the row(s) a vertically upsampled
                // image holds back from the previous MCU row and emits
                // with the last one.
                let held_back = self.components.iter().any(|c| {
                    c.sample_ratio == SampleRatios::HV || c.sample_ratio == SampleRatios::V
                });
                let rows = (8 + usize::from(held_back)) * self.coeff.max(1) * v.max(1);
                if let Some(held) = &mut r.held {
                    // Sized once to what one MCU row writes, so it never
                    // grows by doubling past it.
                    held.reserve_exact(r.rows_left.min(rows) * r.row_bytes);
                }
                if self.fused != 0 {
                    // The fused paths hand each row over as it is written.
                    if r.window.len() < r.row_bytes {
                        r.window = vec![0; r.row_bytes];
                    }
                    let mut written = 0;
                    let rows_left = r.rows_left;
                    let deferring = r.held.is_some();
                    let mut hold = |row: &[u8]| {
                        if let Some(held) = &mut r.held {
                            held.extend_from_slice(row);
                        }
                    };
                    let to: &mut dyn FnMut(&[u8]) = if deferring { &mut hold } else { &mut *r.f };
                    self.post_process(
                        &mut r.window,
                        i,
                        mcu_height,
                        width,
                        padded_width,
                        &mut written,
                        upsampler_scratch_space,
                        Some((to, rows_left))
                    )?;
                    r.rows_left -= written / r.row_bytes;
                    *pixels_written += written;
                    return Ok(());
                }
                if r.window.len() < rows * r.row_bytes {
                    r.window = vec![0; rows * r.row_bytes];
                }
                let n = r.rows_left.min(r.window.len() / r.row_bytes);
                let mut written = 0;
                self.post_process(
                    &mut r.window[..n * r.row_bytes],
                    i,
                    mcu_height,
                    width,
                    padded_width,
                    &mut written,
                    upsampler_scratch_space,
                    None
                )?;
                let window = core::mem::take(&mut r.window);
                for row in window[..written].chunks_exact(r.row_bytes) {
                    r.emit(row);
                }
                r.window = window;
                r.rows_left -= written / r.row_bytes;
                *pixels_written += written;
                Ok(())
            }
        }
    }
}
