//! The four rotary tables, each with its own arithmetic.
//!
//! They are not variations on one function and are deliberately not unified. The DiT's angle is a
//! `float` and goes through `cosf`; the other three accumulate in `f64` and narrow once at the end. The
//! frequency bases differ (5e6 for the text encoder, 1e4 for the vision tower, 1e2 for the VAE), as do
//! the layouts: three interleaved axes of sixteen for the DiT, Qwen3-VL's interleaved [24, 20, 20]
//! sections for the text encoder, two halves of eighteen for the vision tower, three axes of eight over
//! normalised coordinates for the VAE.
use crate::model::*;

/// The DiT's table: three axes of sixteen frequencies from the checkpoint's `rope.inv_freq`.
///
/// The angle is computed and passed as `float`, so this is `cosf`, not `cos` narrowed. That is the
/// difference between this and every other table here.
pub fn dit(pos: &[f64], inv_freq: &[f32], cos: &mut [f32], sin: &mut [f32]) {
    // Grid rows repeat the same axis coordinates. Cache after narrowing to float so the
    // angles retain the checkpoint's arithmetic; bit keys also distinguish signed zero.
    let mut axes = std::collections::HashMap::new();
    let rows = pos.len() / 3;
    for r in 0..rows {
        for ax in 0..3 {
            let p = pos[3 * r + ax] as f32;
            let (c, s) = axes.entry(p.to_bits()).or_insert_with(|| {
                let (mut c, mut s) = ([0.0; 16], [0.0; 16]);
                for j in 0..16 {
                    let ang = p * inv_freq[j];
                    c[j] = ang.cos();
                    s[j] = ang.sin();
                }
                (c, s)
            });
            let start = r * ROPE_HALF + ax * 16;
            cos[start..start + 16].copy_from_slice(c);
            sin[start..start + 16].copy_from_slice(s);
        }
    }
}

/// One image's rows in the text encoder's presentation.
#[derive(Clone, Copy, Debug)]
pub struct VisionSpan {
    pub start: usize,
    pub count: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

/// Qwen2-VL's mrope position ids: text runs sequentially, each image span takes its grid, and the rest
/// of the sequence is offset by how much wider the grid was than the rows it occupied.
pub fn mrope_positions(n: usize, spans: &[VisionSpan]) -> Vec<f64> {
    let mut pos = vec![0.0f64; n * 3];
    let mut ordered = spans.to_vec();
    ordered.sort_by_key(|s| s.start);
    let (mut cursor, mut offset) = (0usize, 0.0f64);
    for sp in &ordered {
        for i in cursor..sp.start {
            for ax in 0..3 {
                pos[i * 3 + ax] = i as f64 + offset;
            }
        }
        for k in 0..sp.count {
            pos[(sp.start + k) * 3] = sp.start as f64 + offset;
            pos[(sp.start + k) * 3 + 1] = sp.start as f64 + offset + (k / sp.merged_w) as f64;
            pos[(sp.start + k) * 3 + 2] = sp.start as f64 + offset + (k % sp.merged_w) as f64;
        }
        let len_max = sp.merged_h.max(sp.merged_w) as f64;
        offset += len_max - sp.count as f64;
        cursor = sp.start + sp.count;
    }
    for i in cursor..n {
        for ax in 0..3 {
            pos[i * 3 + ax] = i as f64 + offset;
        }
    }
    pos
}

/// The text encoder's table: theta 5e6 over the head dimension, each pair reading its mrope axis.
/// Each input row is `[t, h, w]`; each cosine and sine output row has 64 values.
pub fn te(pos: &[f64], cos: &mut [f32], sin: &mut [f32]) {
    let rows = pos.as_chunks::<3>().0;
    if rows.is_empty() {
        return;
    }
    let inv: [f64; TE_ROPE_HALF] =
        std::array::from_fn(|j| 5_000_000.0f64.powf(-((2 * j) as f64) / HEAD_DIM as f64));
    let evaluate = |p: f64| {
        let (mut c, mut s) = ([0.0; TE_ROPE_HALF], [0.0; TE_ROPE_HALF]);
        for (j, &freq) in inv.iter().enumerate() {
            let ang = p * freq;
            c[j] = ang.cos() as f32;
            s[j] = ang.sin() as f32;
        }
        (c, s)
    };
    let mut axes = std::collections::HashMap::new();
    for (t, pos) in rows.iter().enumerate() {
        let start = t * TE_ROPE_HALF;
        let (c, s) = (
            &mut cos[start..start + TE_ROPE_HALF],
            &mut sin[start..start + TE_ROPE_HALF],
        );
        let bits = pos.map(f64::to_bits);
        // Text advances all three axes together, so retain no cache for its unique positions.
        if bits[0] == bits[1] && bits[0] == bits[2] {
            let (pc, ps) = evaluate(pos[0]);
            c.copy_from_slice(&pc);
            s.copy_from_slice(&ps);
            continue;
        }
        // Image grids repeat coordinates. Keep double bit keys, including signed zero.
        for ax in 0..3 {
            let (pc, ps) = axes.entry(bits[ax]).or_insert_with(|| evaluate(pos[ax]));
            for j in (ax..60).step_by(3) {
                c[j] = pc[j];
                s[j] = ps[j];
            }
            if ax == 0 {
                c[60..].copy_from_slice(&pc[60..]);
                s[60..].copy_from_slice(&ps[60..]);
            }
        }
    }
}

/// The vision tower's 2-D table over a `gh` by `gw` patch grid.
///
/// Pairs below eighteen take the row coordinate and the rest the column, theta 1e4 over dimension 36.
/// The row a patch lands on is the merge order: 2x2 blocks, row-major within the block.
pub fn vision(gh: usize, gw: usize, cos: &mut [f32], sin: &mut [f32]) {
    if gh == 0 || gw == 0 {
        return;
    }
    // Both axes use the same frequencies. Evaluate each distinct integer coordinate
    // once, keeping the original FP64 angle/trigonometry and final FP32 narrowing.
    let inv: [f64; 18] = std::array::from_fn(|j| 10_000.0f64.powf(-((2 * j) as f64) / 36.0));
    let axes: Vec<_> = (0..gh.max(gw))
        .map(|p| {
            let (mut c, mut s) = ([0.0f32; 18], [0.0f32; 18]);
            for (j, &freq) in inv.iter().enumerate() {
                let ang = p as f64 * freq;
                c[j] = ang.cos() as f32;
                s[j] = ang.sin() as f32;
            }
            (c, s)
        })
        .collect();
    for (hy, (cy, sy)) in axes.iter().take(gh).enumerate() {
        for (wx, (cx, sx)) in axes.iter().take(gw).enumerate() {
            let pi = (((hy / 2) * (gw / 2) + wx / 2) * 2 + hy % 2) * 2 + wx % 2;
            let start = pi * 36;
            cos[start..start + 18].copy_from_slice(cy);
            sin[start..start + 18].copy_from_slice(sy);
            cos[start + 18..start + 36].copy_from_slice(cx);
            sin[start + 18..start + 36].copy_from_slice(sx);
        }
    }
}

/// The VAE decoder's table over normalised coordinates.
///
/// Each axis maps its index to `2 (i + 0.5) / size - 1`, so a tile's angles depend on the tile's own
/// extent rather than on where it sits. Rows past the grid — the register and cls rows — keep the
/// identity rotation the caller filled in. Each output row has 24 values, ordered t/y/x.
pub fn vae(ft: usize, h: usize, w: usize, cos: &mut [f32], sin: &mut [f32]) {
    if ft == 0 || h == 0 || w == 0 {
        return;
    }
    let inv: [f64; 8] = std::array::from_fn(|j| 100.0f64.powf(-(j as f64) * 6.0 / 48.0));
    // Cache each axis at its own normalised extent. Retain the FP64 operation order
    // and narrow only the final sine/cosine, as in the per-voxel calculation.
    let mut axes = Vec::with_capacity(ft + h + w);
    for size in [ft, h, w] {
        for i in 0..size {
            let pos = 2.0 * ((i as f64 + 0.5) / size as f64) - 1.0;
            let (mut c, mut s) = ([0.0f32; 8], [0.0f32; 8]);
            for (j, &freq) in inv.iter().enumerate() {
                let ang = 2.0 * std::f64::consts::PI * pos * freq;
                c[j] = ang.cos() as f32;
                s[j] = ang.sin() as f32;
            }
            axes.push((c, s));
        }
    }
    let (ts, spatial) = axes.split_at(ft);
    let (ys, xs) = spatial.split_at(h);
    for (t, (ct, st)) in ts.iter().enumerate() {
        for (y, (cy, sy)) in ys.iter().enumerate() {
            for (x, (cx, sx)) in xs.iter().enumerate() {
                let r = (t * h + y) * w + x;
                let start = r * VAE_ROPE_HALF;
                cos[start..start + 8].copy_from_slice(ct);
                sin[start..start + 8].copy_from_slice(st);
                cos[start + 8..start + 16].copy_from_slice(cy);
                sin[start + 8..start + 16].copy_from_slice(sy);
                cos[start + 16..start + 24].copy_from_slice(cx);
                sin[start + 16..start + 24].copy_from_slice(sx);
            }
        }
    }
}

/// Image decoder: two axes, eight frequency pairs each, over half of a 64-wide head.
pub(crate) fn image_vae(h: usize, w: usize, cos: &mut [f32], sin: &mut [f32]) {
    for y in 0..h {
        for x in 0..w {
            for (axis, (i, size)) in [(y, h), (x, w)].into_iter().enumerate() {
                let pos = 2.0 * ((i as f64 + 0.5) / size as f64) - 1.0;
                for j in 0..8 {
                    let angle = 2.0 * std::f64::consts::PI * pos * 100.0f64.powf(-(j as f64) / 8.0);
                    let k = (y * w + x) * 16 + axis * 8 + j;
                    cos[k] = angle.cos() as f32;
                    sin[k] = angle.sin() as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which of (t, h, w) pair `j` reads, for Qwen3-VL's interleaved mrope sections.
    fn mrope_axis(pair: usize) -> usize {
        if pair < 60 {
            pair % 3
        } else {
            0
        }
    }

    #[test]
    fn the_mrope_sections_are_interleaved_then_all_temporal() {
        // [24, 20, 20] interleaved: pairs 0..60 cycle t, h, w; the remaining four are temporal
        assert_eq!(mrope_axis(0), 0);
        assert_eq!(mrope_axis(1), 1);
        assert_eq!(mrope_axis(2), 2);
        assert_eq!(mrope_axis(59), 2);
        assert_eq!(mrope_axis(60), 0);
        assert_eq!(mrope_axis(63), 0);
        assert_eq!((0..60).filter(|j| mrope_axis(*j) == 0).count(), 20);
        assert_eq!(
            (0..TE_ROPE_HALF).filter(|j| mrope_axis(*j) == 0).count(),
            24
        );
    }

    #[test]
    fn positions_run_sequentially_without_images() {
        let pos = mrope_positions(5, &[]);
        for i in 0..5 {
            assert_eq!(&pos[i * 3..i * 3 + 3], &[i as f64; 3]);
        }
    }

    fn assert_te_matches_scalar(pos: &[f64]) {
        let len = pos.len() / 3 * TE_ROPE_HALF;
        let (mut cos, mut sin) = (vec![9.0; len + 16], vec![9.0; len + 16]);
        te(pos, &mut cos, &mut sin);
        for t in 0..pos.len() / 3 {
            for j in 0..TE_ROPE_HALF {
                let inv = 5_000_000.0f64.powf(-((2 * j) as f64) / HEAD_DIM as f64);
                let ang = pos[t * 3 + mrope_axis(j)] * inv;
                let i = t * TE_ROPE_HALF + j;
                assert_eq!(cos[i].to_bits(), (ang.cos() as f32).to_bits(), "cos at {i}");
                assert_eq!(sin[i].to_bits(), (ang.sin() as f32).to_bits(), "sin at {i}");
            }
        }
        assert!(cos[len..].iter().chain(&sin[len..]).all(|&v| v == 9.0));
    }

    #[test]
    fn text_rotary_tables_match_scalar_for_text_and_reference_grids() {
        for tokens in [0, 1, 128, 4096] {
            assert_te_matches_scalar(&mrope_positions(tokens, &[]));
        }
        for (images, h, w) in [(1, 1, 1), (1, 24, 42), (2, 42, 24), (16, 24, 42)] {
            let spans: Vec<_> = (0..images)
                .map(|i| VisionSpan {
                    start: 64 + i * (h * w + 8),
                    count: h * w,
                    merged_h: h,
                    merged_w: w,
                })
                .collect();
            assert_te_matches_scalar(&mrope_positions(128 + images * (h * w + 8), &spans));
        }
    }

    #[test]
    fn text_rotary_tables_preserve_double_coordinates_and_signed_zero() {
        let mut pos = Vec::new();
        for p in [
            0.0,
            -0.0,
            1.0,
            1.0 + f64::EPSILON,
            -0.125,
            1e7,
            1e20,
            1e300,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_1234_5678_9000),
        ] {
            pos.extend_from_slice(&[p, p, p]);
            pos.extend_from_slice(&[p, -p, p]);
            pos.extend_from_slice(&[1.0, p, -p]);
            pos.extend_from_slice(&[p, -p, p]);
        }
        pos.extend_from_slice(&[42.0, 43.0]);
        assert_te_matches_scalar(&pos);
    }

    #[test]
    fn an_image_span_takes_its_grid_and_offsets_what_follows() {
        // two text rows, then a 2x3 grid over six rows, then two more text rows
        let span = VisionSpan {
            start: 2,
            count: 6,
            merged_h: 2,
            merged_w: 3,
        };
        let pos = mrope_positions(10, &[span]);
        assert_eq!(&pos[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&pos[3..6], &[1.0, 1.0, 1.0]);
        // the span's rows share a temporal position and walk the grid
        assert_eq!(&pos[6..9], &[2.0, 2.0, 2.0]); // k = 0
        assert_eq!(&pos[9..12], &[2.0, 2.0, 3.0]); // k = 1
        assert_eq!(&pos[15..18], &[2.0, 3.0, 2.0]); // k = 3, second grid row
                                                    // max(2, 3) - 6 = -3, so the tail resumes three behind its row index
        assert_eq!(&pos[24..27], &[5.0, 5.0, 5.0]); // row 8
        assert_eq!(&pos[27..30], &[6.0, 6.0, 6.0]);
    }

    #[test]
    fn the_dit_table_is_cosf_of_a_float_angle() {
        // A position and frequency whose product differs between float and double multiplication makes
        // the two visible; the table must take the float path.
        let mut inv = [0.0f32; 16];
        inv[0] = 1.0f32 / 3.0;
        let pos = [1e7f64, 0.0, 0.0];
        let (mut c, mut s) = (vec![0.0f32; ROPE_HALF], vec![0.0f32; ROPE_HALF]);
        dit(&pos, &inv, &mut c, &mut s);
        let angle_f32 = 1e7f32 * (1.0f32 / 3.0);
        assert_eq!(c[0], angle_f32.cos());
        let angle_f64 = 1e7f64 * f64::from(1.0f32 / 3.0);
        assert_ne!(c[0], angle_f64.cos() as f32, "the angle must stay in f32");
    }

    fn assert_dit_matches_scalar(pos: &[f64], inv: &[f32]) {
        let len = pos.len() / 3 * ROPE_HALF;
        let (mut c, mut s) = (vec![9.0; len + ROPE_HALF], vec![9.0; len + ROPE_HALF]);
        dit(pos, inv, &mut c, &mut s);
        for r in 0..pos.len() / 3 {
            for ax in 0..3 {
                for (j, &freq) in inv.iter().enumerate() {
                    let angle = pos[r * 3 + ax] as f32 * freq;
                    let i = r * ROPE_HALF + ax * 16 + j;
                    assert_eq!(c[i].to_bits(), angle.cos().to_bits(), "cos at {i}");
                    assert_eq!(s[i].to_bits(), angle.sin().to_bits(), "sin at {i}");
                }
            }
        }
        assert!(c[len..].iter().chain(&s[len..]).all(|&v| v == 9.0));
    }

    #[test]
    fn dit_tables_match_scalar_for_packed_media() {
        use crate::layout::{Keyframe, Layout, Ref};

        let refs = [
            Ref {
                kind: 0,
                latent_t: 1,
                lat_h: 8,
                lat_w: 12,
                audio_t: 0,
                has_audio: false,
            },
            Ref {
                kind: 1,
                latent_t: 0,
                lat_h: 0,
                lat_w: 0,
                audio_t: 23,
                has_audio: true,
            },
            Ref {
                kind: 2,
                latent_t: 7,
                lat_h: 12,
                lat_w: 8,
                audio_t: 37,
                has_audio: true,
            },
        ];
        let kfs = [
            Keyframe {
                frame_index: 0,
                audio_t: 0,
                has_audio: false,
            },
            Keyframe {
                frame_index: 123,
                audio_t: 19,
                has_audio: true,
            },
        ];
        for (ft, h, w, audio) in [(2, 4, 4, 8), (7, 12, 20, 40), (37, 48, 84, 208)] {
            let layout = Layout::new(512, ft, h, w, audio, &refs, &kfs).unwrap();
            let inv: Vec<_> = (0..16)
                .map(|j| 10_000.0f32.powf(-(j as f32) / 16.0))
                .collect();
            assert_dit_matches_scalar(&layout.pos, &inv);
        }
    }

    #[test]
    fn dit_tables_preserve_float_rounding_and_signed_zero() {
        // Repeated coordinates, distinct doubles that narrow to the same float, and values
        // outside the usual media grids must retain the original float-angle arithmetic.
        let mut pos = Vec::new();
        for p in [0.0, -0.0, 1.0, 1.0 + f64::EPSILON, -0.125, 1e7, 1e20, 1e-40] {
            pos.extend_from_slice(&[p, p, p]);
        }
        pos.extend((0..4096 * 3).map(|i| i as f64 * 0.123456789));
        for freq in [1.0 / 3.0, -0.25, 0.0] {
            assert_dit_matches_scalar(&pos, &[freq; 16]);
            assert_dit_matches_scalar(&[], &[freq; 16]);
        }
    }

    #[test]
    fn every_table_starts_at_the_identity_rotation() {
        // position zero is angle zero on every axis, whatever the base
        let (mut c, mut s) = (vec![9.0f32; ROPE_HALF], vec![9.0f32; ROPE_HALF]);
        dit(&[0.0, 0.0, 0.0], &[0.5f32; 16], &mut c, &mut s);
        assert!(c.iter().all(|v| *v == 1.0) && s.iter().all(|v| *v == 0.0));

        let (mut c, mut s) = (vec![9.0f32; TE_ROPE_HALF], vec![9.0f32; TE_ROPE_HALF]);
        te(&[0.0, 0.0, 0.0], &mut c, &mut s);
        assert!(c.iter().all(|v| *v == 1.0) && s.iter().all(|v| *v == 0.0));

        let (mut c, mut s) = (vec![9.0f32; 36], vec![9.0f32; 36]);
        vision(1, 1, &mut c, &mut s);
        assert!(c.iter().all(|v| *v == 1.0) && s.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn vae_tables_match_scalar_bits_and_preserve_special_rows() {
        for (ft, h, w) in [
            (0, 0, 0),
            (0, 2, 3),
            (2, 0, 3),
            (2, 3, 0),
            (1, 1, 1),
            (1, 1, 7),
            (1, 7, 1),
            (7, 1, 1),
            (1, 16, 16),
            (2, 4, 4),
            (7, 8, 16),
            (7, 16, 16),
            (7, 13, 16),
            (7, 16, 13),
            (3, 11, 17),
            (1, 1, 1024),
        ] {
            let len = ft * h * w * VAE_ROPE_HALF;
            let end = VAE_ROPE_HALF + len + 5 * VAE_ROPE_HALF;
            let (mut cos, mut sin) = (
                vec![9.0; end + VAE_ROPE_HALF],
                vec![9.0; end + VAE_ROPE_HALF],
            );
            vae(
                ft,
                h,
                w,
                &mut cos[VAE_ROPE_HALF..end],
                &mut sin[VAE_ROPE_HALF..end],
            );
            for t in 0..ft {
                for y in 0..h {
                    for x in 0..w {
                        let r = (t * h + y) * w + x;
                        for (ax, (i, size)) in [(t, ft), (y, h), (x, w)].into_iter().enumerate() {
                            for j in 0..8 {
                                let pos = 2.0 * ((i as f64 + 0.5) / size as f64) - 1.0;
                                let inv = 100.0f64.powf(-(j as f64) * 6.0 / 48.0);
                                let ang = 2.0 * std::f64::consts::PI * pos * inv;
                                let at = VAE_ROPE_HALF + r * VAE_ROPE_HALF + ax * 8 + j;
                                assert_eq!(
                                    cos[at].to_bits(),
                                    (ang.cos() as f32).to_bits(),
                                    "cos at {at}, grid {ft}x{h}x{w}"
                                );
                                assert_eq!(
                                    sin[at].to_bits(),
                                    (ang.sin() as f32).to_bits(),
                                    "sin at {at}, grid {ft}x{h}x{w}"
                                );
                            }
                        }
                    }
                }
            }
            for table in [&cos, &sin] {
                assert!(table[..VAE_ROPE_HALF]
                    .iter()
                    .chain(&table[VAE_ROPE_HALF + len..])
                    .all(|&v| v == 9.0));
            }
        }
    }

    #[test]
    fn the_vae_table_is_symmetric_about_the_centre_of_each_axis() {
        // coordinates are 2 (i + 0.5) / size - 1, so index i and size - 1 - i are negatives
        let (ft, h, w) = (4usize, 2usize, 2usize);
        let n = ft * h * w;
        let (mut c, mut s) = (
            vec![0.0f32; n * VAE_ROPE_HALF],
            vec![0.0f32; n * VAE_ROPE_HALF],
        );
        vae(ft, h, w, &mut c, &mut s);
        let row = |t: usize, y: usize, x: usize| ((t * h + y) * w + x) * VAE_ROPE_HALF;
        for j in 0..8 {
            let (a, b) = (row(0, 0, 0) + j, row(3, 0, 0) + j);
            assert!((c[a] - c[b]).abs() < 1e-6, "cos is even");
            assert!((s[a] + s[b]).abs() < 1e-6, "sin is odd");
        }
        // the first frequency of each axis is inv = 1, so the angle is 2 pi times the coordinate
        let want = (2.0 * std::f64::consts::PI * (2.0 * (0.5 / 4.0) - 1.0)).cos() as f32;
        assert_eq!(c[row(0, 0, 0)], want);
    }

    #[test]
    fn the_vision_grid_merges_in_two_by_two_blocks() {
        // a 2x4 grid: patch (0,2) is the first of the second block, so it lands on row 4
        let (gh, gw) = (2usize, 4usize);
        let (mut c, mut s) = (vec![0.0f32; gh * gw * 36], vec![0.0f32; gh * gw * 36]);
        vision(gh, gw, &mut c, &mut s);
        // pair 18 is the first column frequency with inv = 1, so it reads wx directly
        let at = |r: usize| c[r * 36 + 18];
        assert_eq!(at(0), 0.0f64.cos() as f32); // (hy, wx) = (0, 0)
        assert_eq!(at(1), 1.0f64.cos() as f32); // (0, 1)
        assert_eq!(at(4), 2.0f64.cos() as f32); // (0, 2) starts the next block
    }

    #[test]
    fn vision_tables_match_scalar_bits_and_preserve_surrounding_rows() {
        for (gh, gw) in [
            (0, 0),
            (0, 8),
            (8, 0),
            (1, 1),
            (1, 2),
            (2, 2),
            (4, 6),
            (30, 54),
            (48, 84),
            (84, 48),
            (224, 224),
            (2, 25088),
            (25088, 2),
        ] {
            let len = gh * gw * 36;
            let (mut cos, mut sin) = (vec![9.0f32; len + 72], vec![9.0f32; len + 72]);
            let (mut expected_cos, mut expected_sin) = (cos.clone(), sin.clone());
            vision(gh, gw, &mut cos[36..len + 36], &mut sin[36..len + 36]);
            // Original per-patch formula, independent of coordinate caching.
            for hy in 0..gh {
                for wx in 0..gw {
                    let pi = (((hy / 2) * (gw / 2) + wx / 2) * 2 + hy % 2) * 2 + wx % 2;
                    for j in 0..36 {
                        let inv = 10_000.0f64.powf(-((2 * (j % 18)) as f64) / 36.0);
                        let ang = if j < 18 { hy as f64 } else { wx as f64 } * inv;
                        expected_cos[36 + pi * 36 + j] = ang.cos() as f32;
                        expected_sin[36 + pi * 36 + j] = ang.sin() as f32;
                    }
                }
            }
            assert_eq!(
                crate::vvae::as_bytes(&cos),
                crate::vvae::as_bytes(&expected_cos),
                "cos grid {gh}x{gw}"
            );
            assert_eq!(
                crate::vvae::as_bytes(&sin),
                crate::vvae::as_bytes(&expected_sin),
                "sin grid {gh}x{gw}"
            );
        }
    }
}
