//! Still-image requests and the MiniMax H3 Image distilled schedule.
use crate::{error::invalid, Error, Result};

/// One borrowed RGB image, interleaved floats in [0, 1].
#[derive(Clone, Copy, Debug)]
pub struct ImageReference<'a> {
    pub pixels: &'a [f32],
    pub width: usize,
    pub height: usize,
}

/// Image generation controls. A missing dimension follows the first processed
/// reference, or 2048 when generating from text alone.
#[derive(Clone, Debug)]
pub struct ImageGenerationParams {
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub seed: u64,
    pub steps: usize,
}
impl Default for ImageGenerationParams {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            seed: 0,
            steps: 6,
        }
    }
}

/// A completed image, interleaved RGB8 pixels.
#[derive(Debug)]
pub struct GeneratedImage {
    pub pixels: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

impl ImageGenerationParams {
    pub(crate) fn dimensions(&self, refs: &[ImageReference<'_>]) -> Result<(usize, usize)> {
        if !(1..=1000).contains(&self.steps) {
            return invalid("image steps must be 1..1000");
        }
        if refs.len() > 100 {
            return invalid("at most 100 image references are supported");
        }
        for r in refs {
            let len = r.width.checked_mul(r.height).and_then(|n| n.checked_mul(3));
            if r.width == 0
                || r.height == 0
                || len != Some(r.pixels.len())
                || r.pixels
                    .iter()
                    .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            {
                return invalid("image references require positive dimensions and matching RGB floats in [0, 1]");
            }
        }
        let (dw, dh) = refs
            .first()
            .map(|r| reference_size(r.width, r.height, 2048))
            .transpose()?
            .unwrap_or((2048, 2048));
        let (w, h) = (self.width.unwrap_or(dw), self.height.unwrap_or(dh));
        if w == 0 || h == 0 || !w.is_multiple_of(32) || !h.is_multiple_of(32) {
            return invalid("image width and height must be positive multiples of 32");
        }
        if w.checked_mul(h).is_none_or(|n| n / 1024 > 65536) {
            return invalid("image canvas exceeds the image request limit of 65536 rows");
        }
        Ok((w, h))
    }
}

/// Validate prepared members before any image model is loaded. Borrowing keeps
/// copies cheap and preserves the exact strength-adjusted latent values.
pub(crate) fn refmod_references(
    mods: &[crate::refmod::PreparedRefMod],
    raw_count: usize,
) -> Result<Vec<crate::Reference<'_>>> {
    let mut refs = Vec::new();
    let mut tokens = 0usize;
    for member in mods.iter().flat_map(|m| m.members()) {
        if member.is_audio() {
            return invalid("H3 Image RefMods must be visual; prepare with audio_strength = 0");
        }
        if raw_count + refs.len() >= 100 {
            return invalid(
                "at most 100 image references including RefMod members and copies are supported",
            );
        }
        tokens = tokens
            .checked_add(member.token_count())
            .filter(|&n| n <= 65536)
            .ok_or_else(|| Error::Invalid("image RefMods exceed 65536 attention rows".into()))?;
        refs.push(member.reference());
    }
    Ok(refs)
}

pub(crate) fn reference_size(w: usize, h: usize, high: usize) -> Result<(usize, usize)> {
    if w == 0 || h == 0 {
        return invalid("empty reference image");
    }
    let short = w.min(h);
    let scale = short.clamp(1024, high) as f64 / short as f64;
    let size = |v| {
        ((v as f64 * scale / 32.0).round_ties_even() as usize)
            .max(1)
            .checked_mul(32)
    };
    let (Some(w), Some(h)) = (size(w), size(h)) else {
        return invalid("reference dimensions overflow");
    };
    if w.checked_mul(h).is_none_or(|n| n / 1024 > 65536) {
        return invalid("reference image exceeds the image request limit of 65536 rows");
    }
    Ok((w, h))
}

#[derive(Clone, Debug)]
pub(crate) struct ImageModel {
    pub grid: Vec<f32>,
}
impl ImageModel {
    pub fn from_checkpoint(ck: &crate::checkpoint::Checkpoint) -> Result<Self> {
        use std::io::Read;
        let mut f = std::fs::File::open(ck.path()).map_err(|e| Error::Other(e.to_string()))?;
        let mut len = [0; 8];
        f.read_exact(&mut len)
            .map_err(|e| Error::Other(e.to_string()))?;
        let len = u64::from_le_bytes(len);
        if len > 16 * 1024 * 1024 {
            return invalid("image checkpoint header exceeds 16 MiB");
        }
        let mut header = vec![0; len as usize];
        f.read_exact(&mut header)
            .map_err(|e| Error::Other(e.to_string()))?;
        let header: serde_json::Value =
            serde_json::from_slice(&header).map_err(|e| Error::Invalid(e.to_string()))?;
        let config = header["__metadata__"]["config"]
            .as_str()
            .ok_or_else(|| Error::Invalid("image checkpoint lacks config metadata".into()))?;
        Self::from_config(&serde_json::from_str(config).map_err(|e| Error::Invalid(e.to_string()))?)
    }
    pub fn from_config(config: &serde_json::Value) -> Result<Self> {
        let t = &config["transformer"];
        let steps = t["pdd_steps"].as_u64().unwrap_or(0) as usize;
        let grid: Vec<f32> = t["pdd_sigmas"]
            .as_array()
            .ok_or_else(|| Error::Invalid("image checkpoint lacks pdd_sigmas".into()))?
            .iter()
            .map(|x| x.as_f64().unwrap_or(f64::NAN) as f32)
            .collect();
        if steps == 0
            || steps > 32
            || grid.len() != steps + 1
            || grid[0] != 1.0
            || grid[steps] != 0.0
            || grid.windows(2).any(|p| !p[0].is_finite() || p[0] <= p[1])
        {
            return invalid("invalid image PDD head count or descending sigma grid");
        }
        Ok(Self { grid })
    }
    /// ComfyUI's 1000-point discrete flow table, indexed by BasicScheduler/simple.
    pub fn schedule(&self, steps: usize) -> Vec<f32> {
        let n = self.grid.len() - 1;
        let mut out: Vec<_> = (0..steps)
            .map(|i| {
                let index = 999 - (i as f64 * 1000.0 / steps as f64) as usize;
                let pos = (1000 - (index + 1)) as f32 / 1000.0 * n as f32;
                let j = (pos.floor() as usize).min(n - 1);
                self.grid[j] + (self.grid[j + 1] - self.grid[j]) * (pos - j as f32)
            })
            .collect();
        out.push(0.0);
        out
    }
    pub fn heads(&self, sigma: f32, next: f32) -> (usize, usize) {
        let closest = |v: f32| {
            self.grid
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - v).abs().total_cmp(&(*b - v).abs()))
                .unwrap()
                .0
        };
        let start = closest(sigma).min(self.grid.len() - 2);
        (start, closest(next).max(start + 1))
    }
}

pub(crate) fn lcm_step(
    x: &mut [f32],
    velocity: &[f32],
    noise: &[f32],
    sigma: f32,
    next: f32,
    step: usize,
    steps: usize,
) {
    let strength = 1.1 + (0.9 - 1.1) * step as f32 / steps.saturating_sub(1).max(1) as f32;
    for (i, (x, v)) in x.iter_mut().zip(velocity).enumerate() {
        let denoised = *x + sigma * v;
        *x = if next == 0.0 {
            denoised
        } else {
            next * (noise[i] * strength) + (1.0 - next) * denoised
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refmods_preserve_visual_stacks_and_copies_and_reject_audio() {
        use crate::refmod::{ApplyOptions, RefMod};
        let source = RefMod::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/refmod/combined.safetensors"),
        )
        .unwrap();
        let all = source.prepare(ApplyOptions::default()).unwrap();
        assert!(refmod_references(&[all], 0)
            .unwrap_err()
            .to_string()
            .contains("audio_strength"));
        let mods = [source
            .prepare(ApplyOptions {
                audio_strength: 0.0,
                copies: 2,
                ..Default::default()
            })
            .unwrap()];
        let refs = refmod_references(&mods, 1).unwrap();
        assert_eq!(refs.len(), 2);
        let member = mods[0].members().next().unwrap();
        for r in &refs {
            assert!(matches!(r, crate::Reference::Video { audio: None, .. }));
            assert_eq!(r.grid().frames, member.shape()[2]);
            assert_eq!(
                r.video_latents().unwrap().as_ptr(),
                member.values().as_ptr()
            );
        }
        assert!(refmod_references(&mods, 98).is_ok());
        assert!(refmod_references(&mods, 99).is_err());
    }

    #[test]
    fn refmods_enforce_image_row_budget_before_loading_models() {
        use crate::refmod::{ApplyOptions, RefMod, RefModMember};
        let member = RefModMember::visual(
            "large",
            vec![0.0; 24 * 256 * 256],
            crate::LatentGrid {
                frames: 1,
                height: 256,
                width: 256,
            },
        )
        .unwrap();
        let source = RefMod::new("large", vec![member]).unwrap();
        let mods = [source
            .prepare(ApplyOptions {
                copies: 5,
                ..Default::default()
            })
            .unwrap()];
        assert!(refmod_references(&mods, 0)
            .unwrap_err()
            .to_string()
            .contains("65536"));
    }

    fn fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../tests/fixtures/image/host.json")).unwrap()
    }
    fn model() -> ImageModel {
        ImageModel::from_config(&serde_json::json!({"transformer":{"pdd_steps":6,"pdd_sigmas":[1.0,0.9675236940383911,0.8875485062599182,0.75,0.5327739119529724,0.23200887441635132,0.0]}})).unwrap()
    }
    #[test]
    fn schedules_match_comfy_discrete_simple_and_select_head_intervals() {
        let f = fixture();
        let m = model();
        for n in [1, 3, 6, 9] {
            let actual = m.schedule(n);
            for (a, e) in actual
                .iter()
                .zip(f["schedules"][n.to_string()].as_array().unwrap())
            {
                assert!(
                    (a - e.as_f64().unwrap() as f32).abs() < 2e-7,
                    "{n}: {a} vs {e}"
                );
            }
        }
        let s = m.schedule(6);
        for i in 0..6 {
            assert_eq!(m.heads(s[i], s[i + 1]), (i, i + 1));
        }
        assert_eq!(m.heads(1.0, 0.0), (0, 6));
    }
    #[test]
    fn reference_layout_matches_upstream_without_audio_rows() {
        let references = [(4, 6), (8, 4)].map(|(h, w)| crate::layout::Ref {
            kind: 0,
            latent_t: 1,
            lat_h: h,
            lat_w: w,
            audio_t: 0,
            has_audio: false,
        });
        let layout = crate::layout::Layout::new(7, 1, 8, 12, 0, &references, &[]).unwrap();
        assert_eq!(layout.audio_rows, 0);
        assert_eq!(layout.seq_len, 45);
        for (a, e) in layout
            .pos
            .iter()
            .zip(fixture()["positions"].as_array().unwrap())
        {
            assert!((a - e.as_f64().unwrap()).abs() < 1e-12);
        }
        assert_eq!(&layout.adaln_rows[7..21], &[6; 14]);
        assert_eq!(&layout.adaln_rows[21..], &[0; 24]);
    }
    #[test]
    fn rejects_bad_metadata_before_head_loading() {
        for grid in [
            vec![1.0, 0.5],
            vec![1.0, 0.2, 0.4, 0.0],
            vec![0.9, 0.0],
            vec![1.0, 1.0, 0.0],
        ] {
            assert!(ImageModel::from_config(
                &serde_json::json!({"transformer":{"pdd_steps":grid.len()-1,"pdd_sigmas":grid}})
            )
            .is_err());
        }
        assert!(ImageModel::from_config(&serde_json::json!({})).is_err());
    }
    #[test]
    fn posterior_noise_matches_torch_and_resizing_matches_pillow() {
        let f = fixture();
        for (i, (a, e)) in crate::noise::torch_image_noise(96)
            .iter()
            .zip(f["posterior_noise"].as_array().unwrap())
            .enumerate()
        {
            assert!(
                (a - e.as_f64().unwrap() as f32).abs() < 1e-6,
                "noise {i}: {a} vs {e}"
            );
        }
        let source: Vec<f32> = (0..37 * 53 * 3)
            .map(|i| ((i * 71 + i / 17 * 13) % 256) as f32 / 255.0)
            .collect();
        let actual = crate::resize::image_lanczos(&source, 37, 53, 64, 96);
        for (i, (a, e)) in actual
            .iter()
            .zip(f["lanczos"].as_array().unwrap())
            .enumerate()
        {
            assert_eq!((a * 255.0).round() as u64, e.as_u64().unwrap(), "pixel {i}");
        }
    }
    #[test]
    fn canvas_reference_validation_and_default_sizing() {
        let p = ImageGenerationParams::default();
        assert_eq!(p.dimensions(&[]).unwrap(), (2048, 2048));
        assert_eq!(reference_size(3000, 2000, 2048).unwrap(), (3008, 1984));
        assert_eq!(reference_size(3000, 2000, 1024).unwrap(), (1536, 1024));
        assert!(ImageGenerationParams {
            width: Some(513),
            ..p.clone()
        }
        .dimensions(&[])
        .is_err());
        assert!(p
            .dimensions(&[ImageReference {
                pixels: &[],
                width: 32,
                height: 32
            }])
            .is_err());
        assert!(ImageGenerationParams {
            width: Some(usize::MAX - 31),
            height: Some(32),
            ..p
        }
        .dimensions(&[])
        .is_err());
    }
    #[test]
    fn lcm_uses_flow_noise_scaling_and_finishes_without_noise() {
        let mut x = [2.0, -1.0];
        lcm_step(&mut x, &[1.0, 2.0], &[0.5, -0.5], 1.0, 0.5, 0, 6);
        assert_eq!(x, [1.775, 0.225]);
        lcm_step(&mut x, &[1.0, 2.0], &[], 0.5, 0.0, 5, 6);
        assert_eq!(x, [2.275, 1.225]);
    }
}
