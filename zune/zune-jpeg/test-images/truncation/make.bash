#!/usr/bin/env bash
# Builds the synthetic truncation fixtures: a 48x40 (and an 8x8) pattern (gradients plus
# pseudo-random texture, so blocks carry AC data) encoded with libjpeg-turbo's
# cjpeg in each layout the truncation tests cut up.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

pattern() {
  perl -e '
  my ($w, $h, $s) = ($ARGV[2], $ARGV[3], 12345);
  open my $c, ">", $ARGV[0] or die; binmode $c;
  open my $g, ">", $ARGV[1] or die; binmode $g;
  print $c "P6\n$w $h\n255\n";
  print $g "P5\n$w $h\n255\n";
  for my $y (0 .. $h - 1) {
    for my $x (0 .. $w - 1) {
      $s = ($s * 1103515245 + 12345) % 2147483648;
      my $n = ($s >> 16) % 64;
      my ($r, $gg, $b) = (($x * 5 + $n) % 256, ($y * 6 + $n) % 256, (($x * $y * 7) + $n * 2) % 256);
      print $c pack("C3", $r, $gg, $b);
      print $g pack("C", ($x * 3 + $y * 2 + $n) % 256);
    }
  }
' "$@"
}
pattern "$tmp/rgb.ppm" "$tmp/grey.pgm" 48 40
pattern "$tmp/rgb8.ppm" "$tmp/grey8.pgm" 8 8
pattern "$tmp/rgb64.ppm" "$tmp/grey64.pgm" 64 48

# Sequential: one scan per component, each over the whole frame.
cat > "$tmp/seq.scans" <<'S'
0: 0 63 0 0;
1: 0 63 0 0;
2: 0 63 0 0;
S

cjpeg -quality 90 -grayscale "$tmp/grey.pgm" > grey.jpg
cjpeg -quality 90 -restart 2B -grayscale "$tmp/grey.pgm" > grey_rst.jpg
cjpeg -quality 90 -sample 1x1 "$tmp/rgb.ppm" > c444.jpg
cjpeg -quality 90 -sample 2x1 "$tmp/rgb.ppm" > c422.jpg
cjpeg -quality 90 -sample 2x2 "$tmp/rgb.ppm" > c420.jpg
cjpeg -quality 90 -sample 2x2 -restart 2B "$tmp/rgb.ppm" > c420_rst.jpg
cjpeg -quality 90 -sample 2x2 -scans "$tmp/seq.scans" "$tmp/rgb.ppm" > c420_multiscan.jpg
cjpeg -quality 90 -progressive -grayscale "$tmp/grey.pgm" > grey_prog.jpg
cjpeg -quality 90 -progressive -sample 1x1 "$tmp/rgb.ppm" > c444_prog.jpg
cjpeg -quality 90 -progressive -sample 2x1 "$tmp/rgb.ppm" > c422_prog.jpg
cjpeg -quality 90 -progressive -sample 2x2 "$tmp/rgb.ppm" > c420_prog.jpg
cjpeg -quality 90 -progressive -sample 2x2 -restart 2B "$tmp/rgb.ppm" > c420_prog_rst.jpg
# 8x8: one MCU, for frames whose header claims more than the scan holds.
cjpeg -quality 90 -grayscale "$tmp/grey8.pgm" > grey_8x8.jpg
cjpeg -quality 90 -sample 2x2 "$tmp/rgb8.ppm" > c420_8x8.jpg
cjpeg -quality 90 -progressive -sample 2x2 "$tmp/rgb8.ppm" > c420_prog_8x8.jpg
# 64x48 4:2:0: three MCU rows, for cuts in every byte of the data.
cjpeg -quality 90 -sample 2x2 "$tmp/rgb64.ppm" > c420_64x48.jpg
