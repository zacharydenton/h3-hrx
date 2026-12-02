use super::*;
use crate::{GeneratedImage, ImageGenerationParams, ImageReference};

impl Session {
    /// Generate a still image from text and optional ordered reference pictures.
    /// References are presented as `Picture n: ` and anchored through the image VAE.
    pub fn generate_image(
        &mut self,
        prompt: &str,
        params: &ImageGenerationParams,
        references: &[ImageReference<'_>],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<GeneratedImage> {
        self.generate_image_with_refmods(prompt, params, references, &[], progress)
    }

    /// Generate an image with raw pictures followed by prepared visual RefMods.
    /// RefMods retain their latent grids, strengths and copies without re-encoding.
    /// Prepare mixed bundles with `ApplyOptions::audio_strength = 0.0`;
    /// H3 Image has no audio conditioning. RefMods use latent-only presentation.
    pub fn generate_image_with_refmods(
        &mut self,
        prompt: &str,
        params: &ImageGenerationParams,
        references: &[ImageReference<'_>],
        refmods: &[crate::refmod::PreparedRefMod],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<GeneratedImage> {
        let (width, height) = params.dimensions(references)?;
        let encoded = crate::image::refmod_references(refmods, references.len())?;
        if prompt.trim().is_empty() {
            return invalid("image prompt must not be empty");
        }
        self.scheduled(|state| {
            if !state.config.loras.is_empty()
                || state.options.turbo.is_some()
                || state.options.cache != crate::CachePolicy::Off
                || state.config.attention_pattern != crate::AttentionPattern::Dense
            {
                return invalid(
                    "H3 Image requires dense attention, no video LoRAs, Turbo or step cache",
                );
            }
            let result = state.generate_image(
                prompt, params, references, &encoded, width, height, progress,
            );
            // Complete native uses before returning budgeted units, including cancellation.
            state.release_completed(true, true, true)?;
            result
        })
    }
}

impl State {
    fn image_vae(&mut self) -> Result<()> {
        if let Some(units) = &mut self.units {
            units.image_vae.checkout(&mut self.image_vae)?;
        }
        if self.image_vae.is_none() {
            let path = match &self.config.image_vae {
                Some(p) => p.clone(),
                None => crate::models::Resolver::new()
                    .repository(crate::models::REPO_OWNER, crate::models::IMAGE_REPO)
                    .find(crate::models::IMAGE_VAE)?,
            };
            crate::trace::checkpoint("image_vae", &path);
            // SAFETY: covered by the Session checkpoint immutability contract.
            let mut model = unsafe { VideoVae::open_image(&mut self.stream, path) }?;
            model.set_weight_io(self.config.weight_io, &self.compiler)?;
            self.image_vae = Some(model);
        }
        Ok(())
    }
    fn image_dit(&mut self) -> Result<()> {
        if let Some(units) = &mut self.units {
            units.image_dit.checkout(&mut self.image_dit)?;
        }
        if self.image_dit.is_none() {
            let path = match &self.config.image_dit {
                Some(p) => p.clone(),
                None => crate::models::Resolver::new()
                    .repository(crate::models::REPO_OWNER, crate::models::IMAGE_REPO)
                    .find(crate::models::IMAGE_DIT)?,
            };
            crate::trace::checkpoint("image_dit", &path);
            // SAFETY: covered by the Session checkpoint immutability contract.
            let mut model = unsafe { Dit::open(&mut self.stream, path) }?;
            if !model.is_image() {
                return invalid("H3 Image requires an image DiT checkpoint");
            }
            model.set_weight_io(self.config.weight_io, &self.compiler)?;
            self.image_dit = Some(model);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_image(
        &mut self,
        prompt: &str,
        p: &ImageGenerationParams,
        references: &[ImageReference<'_>],
        encoded: &[Reference<'_>],
        width: usize,
        height: usize,
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<GeneratedImage> {
        self.release_completed(true, true, true)?;
        let tokenizer = crate::Tokenizer::new()?;
        let mut ids = Vec::new();
        let mut prepared = Vec::new();
        let mut visuals = Vec::new();
        // Preflight all token counts before loading model weights.
        for (i, r) in references.iter().enumerate() {
            let (w, h) = crate::image::reference_size(r.width, r.height, 2048)?;
            let visual = reference_visual(r)?;
            let (vw, vh) = (visual.first.width, visual.first.height);
            visuals.push(visual);
            tokenizer.encode_into(&format!("Picture {}: ", i + 1), &mut ids)?;
            ids.push(151652);
            ids.extend(std::iter::repeat_n(-1, vw * vh / 1024));
            ids.push(151653);
            prepared.push((w, h, vw, vh));
        }
        tokenizer.encode_into(prompt, &mut ids)?;
        let total = ids.len()
            + encoded
                .iter()
                .map(|r| {
                    let g = r.grid();
                    g.frames * (g.height / 2) * (g.width / 2)
                })
                .sum::<usize>()
            + width * height / 1024
            + prepared
                .iter()
                .map(|(w, h, _, _)| w * h / 1024)
                .sum::<usize>();
        if total > 65536 {
            return invalid("image text, references and canvas exceed 65536 attention rows");
        }
        let mut latents = Vec::new();
        if !references.is_empty() {
            self.image_vae()?;
        }
        for (r, &(w, h, _, _)) in references.iter().zip(&prepared) {
            let pixels = crate::resize::image_lanczos(r.pixels, r.width, r.height, w, h);
            let (z, _) = self.image_vae.as_mut().unwrap().encode_video(
                &mut self.stream,
                &self.compiler,
                &mut self.prof,
                crate::Clip {
                    pixels: &pixels,
                    width: w,
                    height: h,
                    frames: 1,
                },
            )?;
            latents.push(z);
        }
        self.release_completed(false, false, true)?;
        let mut refs: Vec<_> = prepared
            .iter()
            .enumerate()
            .map(|(i, &(w, h, vw, vh))| Reference::Image {
                latents: &latents[i],
                grid: crate::LatentGrid {
                    frames: 1,
                    height: h / 16,
                    width: w / 16,
                },
                presented: Some(crate::Presented {
                    pixels: &visuals[i].first.pixels,
                    width: vw,
                    height: vh,
                }),
            })
            .collect();
        refs.extend_from_slice(encoded);
        self.image_dit()?;
        self.te()?;
        let dp = DenoiseParams {
            width: width as i32,
            height: height as i32,
            frames: 1,
            steps: p.steps,
            seed: p.seed,
            ..Default::default()
        };
        let layout = self.image_dit.as_mut().unwrap().prepare_denoise(
            &mut self.stream,
            &self.compiler,
            &mut self.prof,
            self.te.as_mut().unwrap(),
            &ids,
            &dp,
            &refs,
            &[],
            Some(&visuals),
            None,
        )?;
        self.release_completed(true, false, true)?;
        let z = self.image_dit.as_mut().unwrap().sample_image(
            &mut self.stream,
            &self.compiler,
            &mut self.prof,
            layout,
            p,
            self.config.attention.bits(),
            &refs,
            progress,
        )?;
        self.release_completed(true, true, false)?;
        self.image_vae()?;
        let shape = crate::Shape {
            frames: 1,
            latent_t: 1,
            lat_h: (height / 16) as i32,
            lat_w: (width / 16) as i32,
            audio_t: 0,
            text_rows_max: 65536,
        };
        let mut pixels = vec![0; width * height * 3];
        self.image_vae.as_mut().unwrap().decode_video(
            &mut self.stream,
            &self.compiler,
            &mut self.prof,
            &shape,
            &z,
            &mut pixels,
        )?;
        Ok(GeneratedImage {
            pixels,
            width,
            height,
        })
    }
}

/// Qwen3-VL treats a still as a pair of identical frames and normalizes both with
/// mean/std 0.5 through `vision_blocks`, rather than the legacy CLIP image path.
fn reference_visual(r: &ImageReference<'_>) -> Result<crate::media_context::VisualBlock> {
    let (width, height) = crate::image::reference_size(r.width, r.height, 1024)?;
    let frame = crate::media_context::Frame {
        pixels: crate::resize::image_lanczos(r.pixels, r.width, r.height, width, height).into(),
        width,
        height,
    }
    .for_vision()?;
    Ok(crate::media_context::VisualBlock {
        video: false,
        first: frame.clone(),
        second: frame,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_reference_visual_uses_qwen_still_patches() {
        // No resize is needed, so the exact midpoint stays 0.5 in the green channel.
        let pixels = [0.0, 0.5, 1.0].repeat(1024 * 1024);
        let block = reference_visual(&ImageReference {
            pixels: &pixels,
            width: 1024,
            height: 1024,
        })
        .unwrap();
        assert!(!block.video);
        assert!(std::sync::Arc::ptr_eq(
            &block.first.pixels,
            &block.second.pixels
        ));
        let patches = crate::pixels::vision_pair_patches(
            &block.first.pixels,
            &block.second.pixels,
            block.first.height / 16,
            block.first.width / 16,
            block.first.width,
        );
        for patch in patches.as_chunks::<{ 3 * 2 * 16 * 16 }>().0 {
            for (channel, expected) in patch
                .as_chunks::<{ 2 * 16 * 16 }>()
                .0
                .iter()
                .zip([-1.0, 0.0, 1.0])
            {
                assert!(channel.iter().all(|v| *v == expected));
            }
        }
    }
}
