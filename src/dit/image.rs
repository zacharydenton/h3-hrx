//! The single-stream image sampler. Shared blocks retain their video arithmetic.
use super::*;

impl Dit {
    pub(crate) fn is_image(&self) -> bool {
        self.image_model.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_image(
        &mut self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        lay: crate::layout::Layout,
        p: &crate::ImageGenerationParams,
        qk_bits: usize,
        refs: &[Reference<'_>],
        mut progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<Vec<f32>> {
        let model = self
            .image_model
            .clone()
            .ok_or_else(|| crate::Error::Invalid("expected an H3 Image DiT checkpoint".into()))?;
        let mut sigmas = model.schedule(p.steps);
        let prefix = lay.text_len + lay.ref_rows;
        let rows = lay.video_rows;
        self.ensure_blocks(stream, c, lay.seq_len, prefix, qk_bits)?;
        let mut rng = crate::noise::Noise::new(p.seed);
        let mut tensor = vec![0.0; rows * VIDEO_PATCH];
        rng.fill(&mut tensor);
        let mut x = vec![0.0; tensor.len()];
        crate::sampler::tensor_to_rows(&tensor, &mut x, 1, lay.lat_h, lay.lat_w);
        let mut velocity = vec![0.0; x.len()];
        let mut noise = vec![0.0; x.len()];
        let mut injection =
            vec![0.0; lay.ref_segs.iter().map(|r| r.rows).max().unwrap_or(0) * VIDEO_PATCH];
        self.inject_references(stream, prof, &lay, refs, &[], p.seed, &mut injection)?;
        {
            let seq = self.seq.as_ref().unwrap();
            let b = self.blocks.as_ref().unwrap();
            stream.copy(b.text_copy.binding(), seq.x.slice(0, prefix * HID * 4))?;
        }
        let curve = self.cond.as_ref().unwrap().curve.clone();
        let started = std::time::Instant::now();
        let mut step = 0;
        while step + 1 < sigmas.len() {
            let (sigma, next) = (sigmas[step], sigmas[step + 1]);
            let (start, stop) = model.heads(sigma, next);
            let head = Projection::build(
                c,
                stream,
                &self.weights,
                &format!("h3.image_head.{start}.{stop}"),
                HID,
                VIDEO_PATCH,
            )?;
            let t = 1.0 - sigma;
            let tv = crate::conditioning::temb(&curve, t);
            let tr = crate::conditioning::temb(&curve, t.max(VISUAL_COND_AUG));
            self.build_mods(stream, (&tv, &tv, &tr, &tr))?;
            {
                let seq = self.seq.as_ref().unwrap();
                let b = self.blocks.as_ref().unwrap();
                stream.copy(seq.x.slice(0, prefix * HID * 4), b.text_copy.binding())?;
                stream.upload_at(&seq.in32, 0, crate::vvae::as_bytes(&x))?;
            }
            self.embed_f32(stream, prof, "image in", prefix, rows, false, None)?;
            self.run_blocks(stream, c, prof, &lay, step, p.steps, None)?;
            {
                let seq = self.seq.as_ref().unwrap();
                let b = self.blocks.as_ref().unwrap();
                let cond = self.cond.as_ref().unwrap();
                b.final_norm.run(
                    stream,
                    Some(prof),
                    "image final norm",
                    rows,
                    seq.x.slice(prefix * HID * 4, rows * HID * 4),
                    b.final_norm_scale.binding(),
                    cond.final_table.binding(),
                    seq.tcls.slice(0, rows),
                )?;
                head.run(
                    stream,
                    prof,
                    "image output",
                    rows,
                    seq.x.slice(prefix * HID * 4, rows * HID * 4),
                    seq.out32.binding(),
                )?;
                stream.read_blocking(
                    seq.out32.slice(0, velocity.len() * 4),
                    crate::vvae::as_bytes_mut(&mut velocity),
                )?;
            }
            if next > 0.0 {
                rng.fill(&mut tensor);
                crate::sampler::tensor_to_rows(&tensor, &mut noise, 1, lay.lat_h, lay.lat_w);
            }
            crate::image::lcm_step(&mut x, &velocity, &noise, sigma, next, step, p.steps);
            if let Some(cb) = progress.as_deref_mut() {
                match cb(step + 1, p.steps, started.elapsed().as_secs_f64()) {
                    Control::Cancel => return Err(crate::Error::Cancelled),
                    Control::Finish if next > 0.0 => {
                        sigmas.truncate(step + 2);
                        sigmas.push(0.0);
                    }
                    _ => {}
                }
            }
            step += 1;
        }
        crate::sampler::rows_to_tensor(&x, &mut tensor, 1, lay.lat_h, lay.lat_w);
        crate::error::finite_output("image sampling", "latents", &tensor)?;
        Ok(tensor)
    }
}
