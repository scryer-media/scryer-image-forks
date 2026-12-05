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
                if self.fused != 0 {
                    // The fused paths hand each row over as it is written.
                    if r.window.len() < r.row_bytes {
                        r.window = vec![0; r.row_bytes];
                    }
                    let mut written = 0;
                    self.post_process(
                        &mut r.window,
                        i,
                        mcu_height,
                        width,
                        padded_width,
                        &mut written,
                        upsampler_scratch_space,
                        Some((&mut *r.f, r.rows_left))
                    )?;
                    r.rows_left -= written / r.row_bytes;
                    *pixels_written += written;
                    return Ok(());
                }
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
                for row in r.window[..written].chunks_exact(r.row_bytes) {
                    (r.f)(row);
                }
                r.rows_left -= written / r.row_bytes;
                *pixels_written += written;
                Ok(())
            }
        }
    }
}
