//! `set_refuse_truncated`: every way image data can end before the last
//! pixel gives `DecodeErrors::Truncated` from `decode_into` and
//! `decode_rows`, with no fill row handed over, while complete images decode
//! exactly as they do without the option.
//!
//! The fixtures are synthetic (`test-images/truncation/make.bash`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;

use crate::errors::DecodeErrors;
use crate::JpegDecoder;

macro_rules! fixture {
    ($name:literal) => {
        ($name, include_bytes!(concat!("../test-images/truncation/", $name, ".jpg")).as_slice())
    };
}

/// 48x40 baseline (one scan holding every component).
const BASELINE: &[(&str, &[u8])] = &[
    fixture!("grey"),
    fixture!("grey_rst"),
    fixture!("c444"),
    fixture!("c422"),
    fixture!("c420"),
    fixture!("c420_rst"),
];
/// 48x40 progressive.
const PROGRESSIVE: &[(&str, &[u8])] = &[
    fixture!("grey_prog"),
    fixture!("c444_prog"),
    fixture!("c422_prog"),
    fixture!("c420_prog"),
    fixture!("c420_prog_rst"),
];
/// 48x40 sequential with one scan per component.
const MULTISCAN: (&str, &[u8]) = fixture!("c420_multiscan");
const RESTART: &[(&str, &[u8])] = &[fixture!("grey_rst"), fixture!("c420_rst"), fixture!("c420_prog_rst")];
/// 64x48 4:2:0 baseline: three MCU rows of 16.
const C420_64X48: (&str, &[u8]) = fixture!("c420_64x48");
/// 8x8 frames: one MCU of data.
const ONE_MCU: &[(&str, &[u8])] = &[fixture!("grey_8x8"), fixture!("c420_8x8"), fixture!("c420_prog_8x8")];

fn all_48x40() -> Vec<(&'static str, &'static [u8])> {
    let mut v: Vec<_> = BASELINE.iter().chain(PROGRESSIVE).copied().collect();
    v.push(MULTISCAN);
    v
}

/// Every output colorspace, with and without the unsafe (SIMD and
/// direct-window) paths.
fn ways() -> Vec<DecoderOptions> {
    let mut v = Vec::new();
    for unsafe_on in [true, false] {
        for cs in [ColorSpace::Luma, ColorSpace::RGB, ColorSpace::RGBA] {
            v.push(DecoderOptions::default().set_use_unsafe(unsafe_on).jpeg_set_out_colorspace(cs));
        }
    }
    v
}

fn label(name: &str, how: &str, o: DecoderOptions) -> String {
    format!("{name} {how} ({:?}, use_unsafe {})", o.jpeg_get_out_colorspace(), o.use_unsafe())
}

fn into(b: &[u8], o: DecoderOptions, refuse: bool) -> Result<Vec<u8>, DecodeErrors> {
    let mut d = JpegDecoder::new_with_options(ZCursor::new(b), o);
    d.set_refuse_truncated(refuse);
    assert_eq!(d.refuse_truncated(), refuse);
    d.decode_headers()?;
    let mut out = vec![0; d.output_buffer_size().unwrap()];
    d.decode_into(&mut out)?;
    Ok(out)
}

/// The rows handed over, and the result. A progressive image goes through
/// both the band path and the whole-plane path, which must agree.
fn rows(b: &[u8], o: DecoderOptions, refuse: bool) -> (Vec<u8>, Result<(), DecodeErrors>) {
    let run = |mode: Option<bool>| {
        let mut d = JpegDecoder::new_with_options(ZCursor::new(b), o);
        d.set_refuse_truncated(refuse);
        d.band_mode = mode;
        let mut out = Vec::new();
        let r = d.decode_rows(&mut |r| out.extend_from_slice(r));
        (out, r, d.band_used)
    };
    let (out, r, _) = run(Some(false));
    let (band, band_r, used) = run(Some(true));
    if used {
        assert_eq!(band, out, "band rows differ from whole-plane rows");
        assert_eq!(format!("{band_r:?}"), format!("{r:?}"), "band result differs from whole-plane result");
    }
    (out, r)
}

/// Whether `decode_rows` with truncated images refused takes the band
/// path when allowed to.
fn takes_bands(b: &[u8], o: DecoderOptions) -> bool {
    let mut d = JpegDecoder::new_with_options(ZCursor::new(b), o);
    d.set_refuse_truncated(true);
    d.band_mode = Some(true);
    let _ = d.decode_rows(&mut |_| {});
    d.band_used
}

/// Byte ranges of each scan: (SOS marker, first entropy byte, the byte after
/// its last entropy byte).
fn scans(b: &[u8]) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let mut p = 2;
    while p + 4 <= b.len() {
        assert_eq!(b[p], 0xFF, "segment at {p}");
        let m = b[p + 1];
        if m == 0xD9 {
            break;
        }
        let next = p + 2 + usize::from(u16::from_be_bytes([b[p + 2], b[p + 3]]));
        if m == 0xDA {
            let mut q = next;
            while !(b[q] == 0xFF && b[q + 1] != 0 && !(0xD0..=0xD7).contains(&b[q + 1])) {
                q += 1;
            }
            out.push((p, next, q));
            p = q;
        } else {
            p = next;
        }
    }
    out
}

fn with_eoi(b: &[u8]) -> Vec<u8> {
    let mut v = b.to_vec();
    v.extend_from_slice(&[0xFF, 0xD9]);
    v
}

/// `b` is refused in every way. Rows handed over before the refusal are the
/// same as the complete image's first rows (`full`, when it has the same
/// frame).
fn assert_refused(name: &str, how: &str, b: &[u8], full: Option<&[u8]>) {
    for o in ways() {
        let what = label(name, how, o);
        let r = into(b, o, true).err();
        assert!(matches!(r, Some(DecodeErrors::Truncated)), "{what}: decode_into gave {r:?}");
        let (got, r) = rows(b, o, true);
        assert!(matches!(r, Err(DecodeErrors::Truncated)), "{what}: decode_rows gave {r:?}");
        if let Some(full) = full {
            let want = into(full, o, false).unwrap();
            assert!(got.len() < want.len(), "{what}: every row handed over");
            assert_eq!(got, want[..got.len()], "{what}: a handed-over row differs from the complete image");
        }
    }
}

/// `b` decodes with refusal on, to the same bytes as with it off.
fn assert_accepted(name: &str, how: &str, b: &[u8]) {
    assert_accepted_in(name, how, b, &ways());
}

fn assert_accepted_in(name: &str, how: &str, b: &[u8], ways: &[DecoderOptions]) {
    for &o in ways {
        let what = label(name, how, o);
        let off = into(b, o, false).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let on = into(b, o, true).unwrap_or_else(|e| panic!("{what}: refused: {e:?}"));
        assert_eq!(on, off, "{what}: decode_into differs");
        let (got, r) = rows(b, o, true);
        r.unwrap_or_else(|e| panic!("{what}: decode_rows refused: {e:?}"));
        assert_eq!(got, off, "{what}: decode_rows differs");
    }
}

#[test]
fn complete_images_are_accepted_unchanged() {
    for (name, b) in all_48x40().into_iter().chain(ONE_MCU.iter().copied()) {
        assert_accepted(name, "complete", b);
    }
    assert_accepted("SMALL_420", "complete", crate::rows_tests::SMALL_420);
    assert_accepted("PROG_1X1_2X2_1X1", "complete", crate::rows_tests::PROG_1X1_2X2_1X1);
    // Four components have no grey output.
    let colour: Vec<_> = ways().into_iter().filter(|o| o.jpeg_get_out_colorspace() != ColorSpace::Luma).collect();
    assert_accepted_in("CMYK_ADOBE", "complete", crate::rows_tests::CMYK_ADOBE, &colour);
    assert_accepted_in("YCCK_ADOBE", "complete", crate::rows_tests::YCCK_ADOBE, &colour);
}

#[test]
fn entropy_data_cut_at_any_point_is_refused() {
    for (name, b) in all_48x40() {
        let s = scans(b);
        let (start, end) = (s[0].1, s[s.len() - 1].2);
        for at in [0.1, 0.4, 0.7, 0.95] {
            let cut = start + ((end - start) as f64 * at) as usize;
            let how = format!("cut at {at}");
            assert_refused(name, &format!("{how}, no EOI"), &b[..cut], Some(b));
            // A cut between scans with EOI after it is a complete image with
            // fewer scans; `progressive_cut_between_scans` covers that.
            if s.iter().any(|&(_, d, e)| (d..e).contains(&cut)) {
                assert_refused(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]), Some(b));
            }
        }
    }
}

#[test]
fn a_last_mcu_row_cut_mid_row_is_refused() {
    for &(name, b) in BASELINE {
        let s = scans(b);
        let (start, end) = (s[0].1, s[0].2);
        // 40 rows: the last MCU row is at least the last fifth of the data.
        for cut in [end - (end - start) / 12, end - 4, end - 1] {
            let how = format!("cut {} bytes before the end", end - cut);
            assert_refused(name, &format!("{how}, no EOI"), &b[..cut], Some(b));
            assert_refused(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]), Some(b));
        }
    }
}

#[test]
fn a_frame_claiming_more_rows_than_the_scan_holds_is_refused() {
    for &(name, b) in ONE_MCU {
        let sof = (2..b.len() - 1).find(|&i| b[i] == 0xFF && matches!(b[i + 1], 0xC0 | 0xC2)).unwrap();
        for (w, h) in [(100_u16, 100_u16), (4000, 4000), (8, 100), (100, 8)] {
            let mut v = b.to_vec();
            v[sof + 5..sof + 7].copy_from_slice(&h.to_be_bytes());
            v[sof + 7..sof + 9].copy_from_slice(&w.to_be_bytes());
            let how = format!("header {w}x{h}");
            assert_refused(name, &format!("{how}, with EOI"), &v, None);
            assert_refused(name, &format!("{how}, no EOI"), &v[..v.len() - 2], None);
        }
    }
}

#[test]
fn restart_interval_cut_inside_an_interval_is_refused() {
    for &(name, b) in RESTART {
        // Restart markers, by scan.
        let mut pairs = Vec::new();
        for (_, d, e) in scans(b) {
            let rst: Vec<usize> = (d..e - 1).filter(|&i| b[i] == 0xFF && (0xD0..=0xD7).contains(&b[i + 1])).collect();
            pairs.extend(rst.windows(2).map(|w| (w[0] + 2, w[1])));
            if let (Some(&f), Some(&l)) = (rst.first(), rst.last()) {
                pairs.push((d, f));
                pairs.push((l + 2, e));
            }
        }
        assert!(pairs.len() >= 3, "{name} has restart intervals");
        for (from, to) in pairs {
            let cut = (from + to) / 2;
            let how = format!("cut at {cut} inside the interval {from}..{to}");
            assert_refused(name, &format!("{how}, no EOI"), &b[..cut], Some(b));
            assert_refused(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]), Some(b));
        }
    }
}

#[test]
fn progressive_cut_between_scans() {
    for &(name, b) in PROGRESSIVE {
        let s = scans(b);
        assert!(s.len() > 2);
        for k in 1..s.len() {
            let cut = s[k - 1].2;
            let how = format!("cut after scan {k} of {}", s.len());
            // The input ends between scans: no EOI.
            assert_refused(name, &format!("{how}, no EOI"), &b[..cut], None);
            // Every scan present is complete and EOI follows: a coarser
            // image, accepted.
            assert_accepted(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]));
        }
    }
    // A sequential image with a component in no scan.
    let (name, b) = MULTISCAN;
    let s = scans(b);
    assert_eq!(s.len(), 3);
    for k in 1..s.len() {
        let cut = s[k - 1].2;
        let how = format!("cut after scan {k} of 3");
        assert_refused(name, &format!("{how}, no EOI"), &b[..cut], None);
        assert_refused(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]), None);
    }
}

#[test]
fn progressive_cut_inside_a_scan_is_refused() {
    for &(name, b) in PROGRESSIVE.iter().chain([&MULTISCAN]) {
        for (k, (_, d, e)) in scans(b).into_iter().enumerate() {
            for cut in [d + (e - d) / 2, e - 1] {
                let how = format!("cut at {cut} inside scan {k} ({d}..{e})");
                assert_refused(name, &format!("{how}, no EOI"), &b[..cut], None);
                assert_refused(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]), None);
            }
        }
    }
}

#[test]
fn without_refusal_cut_images_still_fill() {
    for (name, b) in all_48x40() {
        let s = scans(b);
        let cut = s[0].1 + (s[s.len() - 1].2 - s[0].1) / 2;
        for o in ways() {
            let what = label(name, "cut at 0.5", o);
            let whole = into(&b[..cut], o, false).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let (got, r) = rows(&b[..cut], o, false);
            r.unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(got, whole, "{what}");
        }
    }
}


/// Cut at every byte of the data, `decode_rows` hands over only rows that
/// match the complete image: an MCU row's lower rows are upsampled with the
/// next MCU row's chroma, so they wait until that row decodes.
#[test]
fn rows_handed_over_before_any_cut_are_the_complete_images_rows() {
    let (name, b) = C420_64X48;
    let s = scans(b);
    assert_eq!(s.len(), 1);
    let (_, start, end) = s[0];
    for cut in start..end {
        let how = format!("cut at {cut} of {start}..{end}");
        assert_refused(name, &format!("{how}, no EOI"), &b[..cut], Some(b));
        assert_refused(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]), Some(b));
    }
}

/// The progressive fixtures go through the band path when allowed to (so
/// `rows` compares it with the whole-plane path), and not by default: their
/// planes are smaller than the band path's worst case.
#[test]
fn progressive_rows_take_the_band_path() {
    for &(name, b) in PROGRESSIVE.iter().chain(&ONE_MCU[2..]) {
        for o in ways() {
            assert!(takes_bands(b, o), "{}", label(name, "complete", o));
            let mut d = JpegDecoder::new_with_options(ZCursor::new(b), o);
            d.set_refuse_truncated(true);
            d.decode_rows(&mut |_| {}).unwrap();
            assert!(!d.band_used, "{}: band path by default", label(name, "complete", o));
        }
    }
    for (name, b) in [("PROG_1X1_2X2_1X1", crate::rows_tests::PROG_1X1_2X2_1X1)] {
        for o in ways() {
            assert!(takes_bands(b, o), "{}", label(name, "complete", o));
        }
    }
}

/// With progressive bands off, `decode_rows` never takes the band path,
/// even where it would be forced, and hands over the same rows and result
/// as with them on, for complete images and for images cut short.
#[test]
fn progressive_bands_off_never_takes_the_band_path() {
    let run = |b: &[u8], o: DecoderOptions, bands: bool| {
        let mut d = JpegDecoder::new_with_options(ZCursor::new(b), o);
        d.set_refuse_truncated(true);
        d.set_progressive_bands(bands);
        d.band_mode = Some(true);
        let mut out = Vec::new();
        let r = d.decode_rows(&mut |r| out.extend_from_slice(r));
        (out, format!("{r:?}"), d.band_used)
    };
    let images = PROGRESSIVE
        .iter()
        .chain(&ONE_MCU[2..])
        .copied()
        .chain([("PROG_1X1_2X2_1X1", crate::rows_tests::PROG_1X1_2X2_1X1)]);
    for (name, b) in images {
        for o in ways() {
            for (what, cut) in [("complete", b.len()), ("cut", b.len() * 2 / 3)] {
                let b = &b[..cut];
                let (on, on_r, on_used) = run(b, o, true);
                let (off, off_r, off_used) = run(b, o, false);
                assert!(!off_used, "{}: band path with bands off", label(name, what, o));
                assert!(on_used || what == "cut", "{}: band path not taken", label(name, what, o));
                assert_eq!(off, on, "{}: rows differ", label(name, what, o));
                assert_eq!(off_r, on_r, "{}: result differs", label(name, what, o));
            }
        }
    }
    let d = JpegDecoder::new(ZCursor::new(PROGRESSIVE[0].1));
    assert!(d.progressive_bands(), "bands are on by default");
}

/// Cut at every byte of a progressive image's data, both paths refuse it
/// and hand over no row.
#[test]
fn progressive_cut_at_every_byte_is_refused() {
    for &(name, b) in PROGRESSIVE.iter().chain(&ONE_MCU[2..]) {
        let s = scans(b);
        let (start, end) = (s[0].1, s[s.len() - 1].2);
        for cut in start..end {
            let how = format!("cut at {cut} of {start}..{end}");
            assert_refused(name, &format!("{how}, no EOI"), &b[..cut], Some(b));
            // A cut between scans with EOI after it is a coarser image.
            if s.iter().any(|&(_, d, e)| (d..e).contains(&cut)) {
                assert_refused(name, &format!("{how}, then EOI"), &with_eoi(&b[..cut]), Some(b));
            }
        }
    }
}

/// A stream missing only EOI is refused before its last MCU row is handed
/// over.
#[test]
fn a_stream_missing_only_eoi_hands_over_no_last_mcu_row() {
    let (name, b) = C420_64X48;
    assert_eq!(b[b.len() - 2..], [0xFF, 0xD9]);
    let cut = &b[..b.len() - 2];
    assert_refused(name, "no EOI", cut, Some(b));
    for o in ways() {
        let (got, _) = rows(cut, o, true);
        let row_bytes = 64 * o.jpeg_get_out_colorspace().num_components();
        assert!(got.len() <= 32 * row_bytes, "{}: {} rows handed over", label(name, "no EOI", o), got.len() / row_bytes);
    }
    assert_accepted(name, "complete", b);
}
