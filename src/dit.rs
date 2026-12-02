//! The DiT side of the pipeline: the packed sequence buffer, the token refiner, and the pieces that
//! write into the sequence before the blocks run.
//!
//! The sequence buffer is one allocation shared by everything — text rows, keyframes, references,
//! audio and video all live in it at offsets the layout decides — so it is sized once for the longest
//! sequence a session will see and reused. That is also why `text_in` lands here rather than in the
//! text encoder: the encoder produces 5120-wide rows, and it is the DiT that projects them to 5376 and
//! refines them in place at the front of its own sequence.
mod image;

use crate::compile::{Cfg, Compiler};
use crate::dispatch::{axpy, checked, Classes, Matmul16, NormMod, Profile};
use crate::error::{invalid, Result};
use crate::model::*;
use crate::rope::VisionSpan;
use crate::stack::{Constants, MixedStack, StackDims};
use crate::te::{Span, TextEncoder};
use crate::weights::Weights;

/// Await resident sampler work and retire its staging and budget leases.
fn wait_for_step(stream: &mut hrx::Stream) -> Result<()> {
    let started = std::time::Instant::now();
    let mut completion = stream.submit()?;
    while !completion.is_complete()? {
        // Short tails finish promptly; long steps should not occupy a CPU core.
        if started.elapsed() < std::time::Duration::from_micros(100) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    Ok(())
}

/// The refiner: two H3-shaped blocks with no rope, then a modulated norm.
/// MixedStack selects the weight precision from each block's recipes.
fn refiner_dims() -> StackDims {
    StackDims {
        hidden: HID,
        heads: HEADS,
        kv_heads: HEADS,
        head_dim: HEAD_DIM,
        ffn: FFN,
        rope_dim: ROPE_DIM,
        classes: 1,
        wbits: 16,
        eps: 1e-5,
        bias: false,
        gate_first: true,
        causal: false,
        attn_i4: false,
        attn_qk_bits: 16,
        bf16: true,
    }
}

/// How many rows a sequence of `seq` gets: rounded to 256, plus the 32 the attention kernels read
/// past the end of a sequence.
pub fn seq_capacity(seq: usize) -> usize {
    seq.div_ceil(256) * 256 + 32
}

/// The sequence buffers, sized for the longest sequence asked for so far.
///
/// Several of these are written only by the denoise loop; they are allocated together because they are
/// all functions of the same capacity and reallocating them apart would be a way to get them out of
/// step.
struct Seq {
    capacity: usize,
    x: hrx::Buffer,
    /// the per-row timestep class the modulated kernels index with
    cls: Classes,
    /// all zeros: what the single-class GEMMs index their gate table with
    cls0: Classes,
    tcls: Classes,
    cos: hrx::Buffer,
    sin: hrx::Buffer,
    /// the embedders' f32 input rows, `[rows][96]` at the widest
    in32: hrx::Buffer,
    /// the final layer's f32 output rows, `[rows][128]`
    out32: hrx::Buffer,
}

struct Refiner {
    stack: MixedStack,
    tokens: usize,
    cos: hrx::Buffer,
    sin: hrx::Buffer,
    norm: NormMod,
}

/// Resident DiT state and recordings, used only on the stream passed to `open`.
pub struct Dit {
    image_model: Option<crate::image::ImageModel>,
    adapter: Option<crate::adapter::Adapter>,
    world_codes: Option<Vec<i32>>,
    stream_id: usize,
    weights: Weights,
    constants: Constants,
    seq: Option<Seq>,
    refiner: Option<Refiner>,
    cond: Option<Conditioning>,
    blocks: Option<Blocks>,
    /// The recording binds both `seq` and `blocks`; replacing either invalidates it.
    block_graph: Option<Vec<hrx::GraphExec>>,
    /// Blocks 1..49, replayed only when the host step cache misses.
    suffix_graph: Option<Vec<hrx::GraphExec>>,
    sparse_graph: Option<Vec<hrx::GraphExec>>,
    sparse_suffix_graph: Option<Vec<hrx::GraphExec>>,
    attention_pattern: crate::AttentionPattern,
    vsa: Option<std::sync::Arc<crate::vsa::device::Runtime>>,
    vsa_active: bool,
    cache: Option<CacheBuffers>,
    euler: Option<crate::sampler::device::Euler>,
    multistep: Option<crate::sampler::resident::Multistep>,
}

impl Dit {
    /// Native loading counters for this model's current weights.
    pub fn weight_io_statistics(&self) -> Option<crate::weights::WeightStatistics> {
        self.weights.io_statistics()
    }

    /// Select the weight loading route before preparing model tensors.
    pub fn set_weight_io(
        &mut self,
        io: crate::weights::WeightIo,
        compiler: &crate::compile::Compiler,
    ) -> Result<()> {
        self.weights.set_io(io, compiler)?;
        Ok(())
    }

    /// # Safety
    ///
    /// Maps the checkpoint; see [`crate::Session::new`].
    pub unsafe fn open(
        stream: &mut hrx::Stream,
        path: impl AsRef<std::path::Path>,
    ) -> Result<Self> {
        let mut image_model = None;
        let weights = unsafe {
            Weights::open(path, |ck, out| {
                if !ck.has("audio_patch_proj.weight") {
                    image_model = Some(
                        crate::image::ImageModel::from_checkpoint(ck)
                            .map_err(|e| crate::weights::Error::Layout(e.to_string()))?,
                    );
                }
                crate::plan::dit::plan(ck, out)
            })
        }?;
        Ok(Self {
            image_model,
            adapter: None,
            world_codes: None,
            stream_id: stream.id(),
            weights,
            constants: Constants::new(stream)?,
            seq: None,
            refiner: None,
            cond: None,
            blocks: None,
            block_graph: None,
            suffix_graph: None,
            sparse_graph: None,
            sparse_suffix_graph: None,
            attention_pattern: Default::default(),
            vsa: None,
            vsa_active: false,
            cache: None,
            euler: None,
            multistep: None,
        })
    }

    pub(crate) fn set_attention_pattern(&mut self, pattern: crate::AttentionPattern) {
        self.attention_pattern = pattern;
    }

    pub(crate) fn set_adapter(&mut self, adapter: crate::adapter::Adapter) {
        assert!(
            self.blocks.is_none() && self.refiner.is_none(),
            "attach before preparing the DiT"
        );
        self.adapter = Some(adapter);
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    fn check_stream(&self, stream: &hrx::Stream) -> Result<()> {
        if stream.id() != self.stream_id {
            return invalid("a DiT must use the stream that created it");
        }
        Ok(())
    }

    /// Grows the sequence buffers if this length does not fit. The capacity is rounded to 256 rows
    /// plus 32, which is the slack the attention kernels read past the end of a sequence.
    pub fn ensure_seq(&mut self, stream: &mut hrx::Stream, seq: usize) -> Result<()> {
        self.check_stream(stream)?;
        if self.seq.as_ref().is_some_and(|s| seq <= s.capacity) {
            return Ok(());
        }
        self.block_graph = None;
        self.suffix_graph = None;
        self.sparse_graph = None;
        self.sparse_suffix_graph = None;
        self.seq = None;
        let t = seq_capacity(seq);
        let zeroed = |bytes: usize| -> Result<hrx::Buffer> {
            let b = stream.allocate_zeroed(bytes)?;
            Ok(b)
        };
        self.seq = Some(Seq {
            capacity: t,
            x: zeroed(t * HID * 4)?,
            cls: Classes::zeroed(stream, t)?,
            cls0: Classes::zeroed(stream, t)?,
            tcls: Classes::zeroed(stream, t)?,
            cos: stream.allocate(t * ROPE_HALF * 4)?,
            sin: stream.allocate(t * ROPE_HALF * 4)?,
            in32: stream.allocate(t * VIDEO_PATCH * 4)?,
            out32: stream.allocate(t * FINAL_N * 4)?,
        });
        Ok(())
    }

    fn ensure_refiner(&mut self, stream: &mut hrx::Stream, c: &Compiler, n: usize) -> Result<()> {
        if self.refiner.as_ref().is_some_and(|r| r.tokens == n) {
            return Ok(());
        }
        self.refiner = None;
        let mut stack = MixedStack::new(
            c,
            stream,
            refiner_dims(),
            n,
            REFINER_BLOCKS,
            &self.weights,
            |i| format!("h3.refiner.{i}."),
            true,
            self.constants.ones.clone(),
            "refiner",
            false,
        )?;
        if let Some(adapter) = &self.adapter {
            stack.attach_adapter(c, stream, adapter, true)?;
        }
        // no rope: the identity rotation at every row
        let cos = stream.allocate(n * ROPE_HALF * 4)?;
        let sin = stream.allocate(n * ROPE_HALF * 4)?;
        stream.upload(
            cos.binding(),
            crate::vvae::as_bytes(&vec![1.0f32; n * ROPE_HALF]),
        )?;
        stream.fill(sin.slice(0, n * ROPE_HALF * 4), 0)?;
        self.refiner = Some(Refiner {
            stack,
            tokens: n,
            cos,
            sin,
            norm: NormMod::build(c, stream, HID, 1e-5, 1)?,
        });
        Ok(())
    }

    /// The prompt into the front of the sequence: the encoder, `condition_proj` to the DiT's width,
    /// then the refiner and its final norm, all landing in `x` rows `[0, n)`.
    pub fn text_in(
        &mut self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        te: &mut TextEncoder,
        ids: &[i32],
        spans: &[Span<'_>],
    ) -> Result<()> {
        let n = ids.len();
        self.ensure_seq(stream, n)?;
        let hidden = te.encode(stream, c, prof, ids, spans)?;

        let seq = self.seq.as_ref().expect("sized above");
        let held_1 = self.weights.at(stream, "h3.cond.w", HID * TEXT_DIM * 2)?;
        let held_2 = self.weights.at(stream, "h3.cond.b", HID * 4)?;
        Matmul16::build(c, stream, "bias", TEXT_DIM, HID)?.run(
            stream,
            Some(prof),
            "condition proj",
            n,
            hidden,
            held_1.binding(),
            held_2.binding(),
            seq.x.binding(),
            None,
        )?;

        self.ensure_refiner(stream, c, n)?;
        let r = self.refiner.as_mut().expect("built above");
        let seq = self.seq.as_ref().expect("sized above");
        let cond = self.constants.identity();
        let cond_fn = |_: usize| crate::stack::LayerCond { ..cond };
        r.stack.forward(
            stream,
            prof,
            seq.x.binding(),
            seq.cls0.slice(0, n),
            r.cos.binding(),
            r.sin.binding(),
            &cond_fn,
            0,
            None,
        )?;
        // the refiner modulates with a single class, so its table is the two zero rows
        let held_1 = self.weights.at(stream, "h3.refiner.final_norm", HID * 4)?;
        r.norm.run(
            stream,
            Some(prof),
            "refiner final norm",
            n,
            seq.x.binding(),
            held_1.binding(),
            self.constants.zeros.binding(),
            seq.cls0.slice(0, n),
        )?;
        Ok(())
    }

    /// The sequence's first `rows` rows, `[rows][5376]` f32 — what `h3_text_in` hands back.
    pub fn read_rows(&self, stream: &mut hrx::Stream, rows: usize, out: &mut [f32]) -> Result<()> {
        self.check_stream(stream)?;
        let seq = self.seq.as_ref().expect("a sequence has been sized");
        stream.read_blocking(
            seq.x.slice(0, rows * HID * 4),
            crate::vvae::as_bytes_mut(out),
        )?;
        crate::error::finite_output("text conditioning", "embeddings", out)
    }
}

/// The QK operands' width. The stack is built for it, so it belongs to the session, not a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Attention {
    /// f16 operands: the widest, and what the reference comparison uses
    F16,
    /// int8: the parity path, and the default
    #[default]
    I8,
    /// int4: least operand traffic, and it ghosts conditioned clips
    I4,
}

impl Attention {
    pub fn bits(self) -> usize {
        match self {
            Self::F16 => 16,
            Self::I8 => 8,
            Self::I4 => 4,
        }
    }

    /// The three the kernels exist for; anything else is a caller's mistake.
    pub fn from_bits(bits: usize) -> Option<Self> {
        match bits {
            16 => Some(Self::F16),
            8 => Some(Self::I8),
            4 => Some(Self::I4),
            _ => None,
        }
    }
}

/// How a step advances.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Sampler {
    /// Euler on each stream's own schedule, as diffusers does it
    Euler,
    /// ComfyUI's res_multistep over the pack on the video sigma grid, which the stock workflows use
    #[default]
    ResMultistep,
}

/// What a denoising progress callback wants after a step. The callback is
/// given the steps done, the steps the run will take and the seconds spent.
///
/// `Finish` keeps the work done so far: the next step lands both schedules at
/// sigma zero and is the last, so the latents are the model's estimate of the
/// clean clip from where the run had got to, ready to decode as usual.
/// `Cancel` stops with `Error::Cancelled` after draining native work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    /// Take the next step.
    Continue,
    /// Make the next step the last, landing at zero.
    Finish,
    /// Stop with `Error::Cancelled`.
    Cancel,
}

/// What a run asks for. The shifts and the sampler are the schedule's, the threshold the step cache's.
#[derive(Clone, Copy, Debug)]
pub struct DenoiseParams {
    pub height: i32,
    pub width: i32,
    pub frames: i32,
    /// Sigma points: normally one more than the number of model evaluations.
    pub steps: usize,
    pub seed: u64,
    pub sampler: Sampler,
    pub scheduler: crate::sampling::Scheduler,
    pub video_shift: f64,
    pub audio_shift: f64,
    pub cache_threshold: f32,
}

impl Default for DenoiseParams {
    fn default() -> Self {
        Self {
            height: 480,
            width: 864,
            frames: 90,
            steps: 30,
            seed: 0,
            sampler: Sampler::ResMultistep,
            scheduler: Default::default(),
            video_shift: 12.0,
            audio_shift: 3.0,
            cache_threshold: 0.0,
        }
    }
}

/// Explicit noise, so a run can be reproduced without depending on the generator.
#[derive(Clone, Copy, Default)]
pub struct Noise<'a> {
    pub video: Option<&'a [f32]>,
    pub audio: Option<&'a [f32]>,
}

/// The small host interpolation curve and prepared device conditioning tables.
struct Conditioning {
    curve: Vec<f32>,
    inv_freq: Vec<f32>,
    adaln: crate::conditioning::device::Projection,
    final_adaln: crate::conditioning::device::Projection,
    mods: hrx::Buffer,
    final_table: hrx::Buffer,
}

/// The 50-block stack and the buffers that depend on the sequence length.
struct Blocks {
    stack: MixedStack,
    tokens: usize,
    qk_bits: usize,
    final_norm: NormMod,
    final_norm_scale: std::sync::Arc<hrx::Buffer>,
    audio_in: Option<Projection>,
    video_in: Projection,
    final_out: Projection,
    /// the text rows, kept so they can be restored each step
    text_copy: hrx::Buffer,
    prefix_rows: usize,
}

/// A projection and its resident operands, prepared outside the denoise loop.
struct Projection {
    op: crate::dispatch::MatmulF32,
    weight: std::sync::Arc<hrx::Buffer>,
    bias: std::sync::Arc<hrx::Buffer>,
}

impl Projection {
    fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        weights: &Weights,
        name: &str,
        k: usize,
        n: usize,
    ) -> Result<Self> {
        Ok(Self {
            op: crate::dispatch::MatmulF32::build_packed_tiled(c, stream, k, n)?,
            weight: weights.at(stream, &format!("{name}.w"), n * k * 4)?,
            bias: weights.at(stream, &format!("{name}.b"), n * 4)?,
        })
    }

    fn run(
        &self,
        stream: &mut hrx::Stream,
        prof: &mut Profile,
        stage: &str,
        rows: usize,
        input: hrx::View<'_>,
        output: hrx::View<'_>,
    ) -> Result<()> {
        Ok(self.op.run(
            stream,
            Some(prof),
            stage,
            rows,
            input,
            self.weight.binding(),
            self.bias.binding(),
            output,
        )?)
    }
}

/// The step cache's device side.
struct CacheBuffers {
    n: usize,
    xb0: hrx::Buffer,
    prev: hrx::Buffer,
    resid: hrx::Buffer,
    partials: hrx::Buffer,
    metric: crate::compile::Kernel,
}

/// A latent grid: the extent of a reference's own latents.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LatentGrid {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

impl LatentGrid {
    /// The latents this grid holds, or `None` if the extents overflow.
    ///
    /// Checked, because a validator that computes its requirement by wrapping accepts whatever it
    /// wrapped to: a height of 2^63 becomes a small number of floats and any buffer passes.
    pub fn elements(&self) -> Option<usize> {
        [LATENT_CH, self.frames, self.height, self.width]
            .into_iter()
            .try_fold(1usize, |a, b| a.checked_mul(b))
    }
}

/// An image as the text encoder is shown it, alongside a visual reference's latents.
#[derive(Clone, Copy, Debug)]
pub struct Presented<'a> {
    pub pixels: &'a [f32],
    pub height: usize,
    pub width: usize,
}

/// A reference the pack conditions on, in presentation order.
///
/// An enum rather than a kind tag with optional fields: an audio reference has no latent grid and an
/// image has no soundtrack, and the combinations that used to be constructible — a kind of 1 carrying
/// video latents, a visual kind carrying none — cannot be written down here at all.
#[derive(Clone, Copy, Debug)]
pub enum Reference<'a> {
    /// One latent frame, optionally presented to the text encoder as pixels
    Image {
        latents: &'a [f32],
        grid: LatentGrid,
        presented: Option<Presented<'a>>,
    },
    /// `[2][32][frames]`
    Audio { latents: &'a [f32], frames: usize },
    /// A clip, with its own soundtrack if it has one
    Video {
        latents: &'a [f32],
        grid: LatentGrid,
        audio: Option<(&'a [f32], usize)>,
    },
}

impl Reference<'_> {
    /// The tag the packed layout orders by: 0 image, 1 audio, 2 video.
    pub(crate) fn kind(&self) -> i32 {
        match self {
            Self::Image { .. } => 0,
            Self::Audio { .. } => 1,
            Self::Video { .. } => 2,
        }
    }

    pub(crate) fn grid(&self) -> LatentGrid {
        match self {
            Self::Image { grid, .. } => LatentGrid { frames: 1, ..*grid },
            Self::Video { grid, .. } => *grid,
            Self::Audio { .. } => LatentGrid {
                frames: 0,
                height: 0,
                width: 0,
            },
        }
    }

    pub(crate) fn video_latents(&self) -> Option<&[f32]> {
        match self {
            Self::Image { latents, .. } | Self::Video { latents, .. } => Some(latents),
            Self::Audio { .. } => None,
        }
    }

    pub(crate) fn audio_latents(&self) -> Option<(&[f32], usize)> {
        match self {
            Self::Audio { latents, frames } => Some((latents, *frames)),
            Self::Video { audio, .. } => *audio,
            Self::Image { .. } => None,
        }
    }

    pub(crate) fn presented(&self) -> Option<Presented<'_>> {
        match self {
            Self::Image { presented, .. } => *presented,
            _ => None,
        }
    }

    /// The buffers against the extents they claim.
    pub fn check(&self, i: usize) -> crate::error::Result<()> {
        let at = |what: String| crate::error::Error::Invalid(format!("reference {i}: {what}"));
        if let Some(z) = self.video_latents() {
            let g = self.grid();
            // the latents are packed as 2x2 patches, four spatial neighbours to a row, so an odd
            // extent has a half patch at its edge and the packing indexes past the rows it sized
            if !g.height.is_multiple_of(2) || !g.width.is_multiple_of(2) {
                return Err(at(format!(
                    "a {}x{} latent grid is not whole 2x2 patches",
                    g.height, g.width
                )));
            }
            let Some(need) = g.elements() else {
                return Err(at(format!("latents for {g:?} overflow a usize")));
            };
            if need == 0 || z.len() < need {
                return Err(at(format!(
                    "latents for {g:?} need {need} floats, {} given",
                    z.len()
                )));
            }
        }
        if let Some((z, frames)) = self.audio_latents() {
            let Some(need) = frames.checked_mul(2 * crate::avae::AUDIO_CH) else {
                return Err(at(format!("{frames} audio frames overflow a usize")));
            };
            if need == 0 || z.len() < need {
                return Err(at(format!(
                    "audio latents for {frames} frames need {need} floats, {} given",
                    z.len()
                )));
            }
        }
        if let Some(p) = self.presented() {
            let Some(need) = p.height.checked_mul(p.width).and_then(|n| n.checked_mul(3)) else {
                return Err(at(format!(
                    "pixels of {}x{} overflow a usize",
                    p.height, p.width
                )));
            };
            if need == 0 || p.pixels.len() < need {
                return Err(at(format!(
                    "pixels of {}x{} need {need} floats, {} given",
                    p.height,
                    p.width,
                    p.pixels.len()
                )));
            }
        }
        Ok(())
    }
}

/// A keyframe: one latent frame pinned at a frame index, on the generation's own latent grid.
#[derive(Clone, Copy, Debug)]
pub struct Keyframe<'a> {
    /// 0 for the first frame, or `frames - 1` after snapping for the last
    pub frame_index: i32,
    /// `[24][1][lat_h][lat_w]`, on the grid the run itself uses
    pub latents: &'a [f32],
    /// the same frame as pixels, for the encoder's presentation
    pub presented: Option<Presented<'a>>,
    /// optional, and never denoised
    pub audio: Option<(&'a [f32], usize)>,
}

impl Keyframe<'_> {
    /// The buffers against the generation's grid, which is what a keyframe sits on.
    pub fn check(&self, i: usize, lat_h: i32, lat_w: i32) -> crate::error::Result<()> {
        let at = |what: String| crate::error::Error::Invalid(format!("keyframe {i}: {what}"));
        let need = LATENT_CH * (lat_h.max(0) as usize) * (lat_w.max(0) as usize);
        if need == 0 || self.latents.len() < need {
            return Err(at(format!(
                "latents on the {lat_h}x{lat_w} grid need {need} floats, {} given",
                self.latents.len()
            )));
        }
        if let Some((z, frames)) = self.audio {
            let Some(want) = frames.checked_mul(2 * crate::avae::AUDIO_CH) else {
                return Err(at(format!("{frames} audio frames overflow a usize")));
            };
            if want == 0 || z.len() < want {
                return Err(at(format!(
                    "audio latents for {frames} frames need {want} floats, {} given",
                    z.len()
                )));
            }
        }
        if let Some(p) = self.presented {
            let Some(want) = p.height.checked_mul(p.width).and_then(|n| n.checked_mul(3)) else {
                return Err(at(format!(
                    "pixels of {}x{} overflow a usize",
                    p.height, p.width
                )));
            };
            if want == 0 || p.pixels.len() < want {
                return Err(at(format!(
                    "pixels of {}x{} need {want} floats, {} given",
                    p.height,
                    p.width,
                    p.pixels.len()
                )));
            }
        }
        Ok(())
    }
}

/// What a run produces.
pub struct Latents {
    /// `[24][latent_t][lat_h][lat_w]`
    pub video: Vec<f32>,
    /// `[2][32][audio_t]`
    pub audio: Vec<f32>,
}

impl Dit {
    /// Upload conditioning weights and prepare both table projections once.
    fn ensure_conditioning(&mut self, stream: &mut hrx::Stream, c: &Compiler) -> Result<()> {
        if self.cond.is_some() {
            return Ok(());
        }
        let w = &self.weights;
        let mut adaln_w = Vec::with_capacity(BLOCKS);
        let mut adaln_b = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            adaln_w.push(w.host_f32(&format!("h3.blocks.{i}.adaln.w"), MODALITIES * 6 * HID * 8)?);
            adaln_b.push(w.host_f32(&format!("h3.blocks.{i}.adaln.b"), MODALITIES * 6 * HID)?);
        }
        self.cond = Some(Conditioning {
            curve: w.host_f32("h3.adaln_t_table", 1025 * 8)?,
            inv_freq: w.host_f32("h3.rope_inv_freq", 16)?,
            adaln: crate::conditioning::device::Projection::blocks(stream, c, &adaln_w, &adaln_b)?,
            final_adaln: crate::conditioning::device::Projection::final_layer(
                stream,
                c,
                w.host_f32("h3.final.adaln.w", 2 * HID * 8)?,
                w.host_f32("h3.final.adaln.b", 2 * HID)?,
            )?,
            mods: stream.allocate(BLOCKS * MODS_ROWS * HID * 4)?,
            final_table: stream.allocate(4 * HID * 4)?,
        });
        Ok(())
    }

    /// The 50 blocks and the final layer's norm, for one sequence length.
    fn ensure_blocks(
        &mut self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        tokens: usize,
        prefix_rows: usize,
        qk_bits: usize,
    ) -> Result<()> {
        if self.blocks.as_ref().is_some_and(|b| {
            b.tokens == tokens && b.qk_bits == qk_bits && b.prefix_rows == prefix_rows
        }) {
            return Ok(());
        }
        self.block_graph = None;
        self.suffix_graph = None;
        self.sparse_graph = None;
        self.sparse_suffix_graph = None;
        self.blocks = None;
        let d = StackDims {
            hidden: HID,
            heads: HEADS,
            kv_heads: HEADS,
            head_dim: HEAD_DIM,
            ffn: FFN,
            rope_dim: ROPE_DIM,
            classes: CLASSES,
            wbits: 8,
            eps: 1e-5,
            bias: false,
            gate_first: true,
            causal: false,
            attn_i4: qk_bits == 4,
            attn_qk_bits: qk_bits,
            bf16: false,
        };
        let qk = d.attn_qk_bits;
        let mut stack = MixedStack::new(
            c,
            stream,
            d,
            tokens,
            BLOCKS,
            &self.weights,
            |i| format!("blocks.{i}."),
            true,
            self.constants.ones.clone(),
            "dit",
            matches!(self.attention_pattern, crate::AttentionPattern::Vsa(_)),
        )?;
        if let Some(adapter) = &self.adapter {
            stack.attach_adapter(c, stream, adapter, false)?;
        }
        self.blocks = Some(Blocks {
            stack,
            tokens,
            qk_bits: qk,
            // the final head has only the video and audio timestep classes
            final_norm: NormMod::build(c, stream, HID, 1e-5, 2)?,
            final_norm_scale: self.weights.at(stream, "h3.final.norm", HID * 4)?,
            audio_in: if self.image_model.is_some() {
                None
            } else {
                Some(Projection::build(
                    c,
                    stream,
                    &self.weights,
                    "h3.audio_in",
                    AUDIO_CH,
                    HID,
                )?)
            },
            video_in: Projection::build(c, stream, &self.weights, "h3.video_in", VIDEO_PATCH, HID)?,
            final_out: if self.image_model.is_some() {
                Projection::build(
                    c,
                    stream,
                    &self.weights,
                    "h3.image_head.0.1",
                    HID,
                    VIDEO_PATCH,
                )?
            } else {
                Projection::build(c, stream, &self.weights, "h3.final.out", HID, FINAL_N)?
            },
            text_copy: stream.allocate(prefix_rows * HID * 4)?,
            prefix_rows,
        });
        Ok(())
    }

    /// The two modulation tables for one step's four timestep embeddings.
    fn build_mods(
        &self,
        stream: &mut hrx::Stream,
        te: (&[f32; 8], &[f32; 8], &[f32; 8], &[f32; 8]),
    ) -> Result<()> {
        let cond = self.cond.as_ref().expect("conditioning is ready");
        let (tv, ta, tcv, tca) = te;
        cond.adaln
            .run(stream, &[*tv, *ta, *tcv, *tca], &cond.mods)?;
        cond.final_adaln
            .run(stream, &[*tv, *ta], &cond.final_table)?;
        Ok(())
    }

    /// `x` rows `[row0, row0 + rows)` from the f32 patch projection the checkpoint stores.
    #[allow(clippy::too_many_arguments)]
    fn embed_f32(
        &self,
        stream: &mut hrx::Stream,
        prof: &mut Profile,
        stage: &str,
        row0: usize,
        rows: usize,
        audio: bool,
        input: Option<hrx::View<'_>>,
    ) -> Result<()> {
        let seq = self.seq.as_ref().expect("a sequence has been sized");
        let blocks = self.blocks.as_ref().expect("projections prepared");
        let projection = if audio {
            blocks
                .audio_in
                .as_ref()
                .ok_or_else(|| crate::Error::Invalid("image DiT has no audio stream".into()))?
        } else {
            &blocks.video_in
        };
        projection.run(
            stream,
            prof,
            stage,
            rows,
            input.unwrap_or_else(|| seq.in32.binding()),
            seq.x.slice(row0 * HID * 4, rows * HID * 4),
        )
    }

    /// The whole denoising run: prompt in, model-space latents out.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        te: &mut TextEncoder,
        ids: &[i32],
        p: &DenoiseParams,
        // the QK operands' width, from the session's configuration: 16, 8 or 4
        qk_bits: usize,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<Latents> {
        if self.image_model.is_some() {
            return invalid("use Session::generate_image with an H3 Image checkpoint");
        }
        crate::cache::CachePolicy::Off
            .validate(p.cache_threshold)
            .map_err(|e| crate::Error::Invalid(e.into()))?;
        let prepared = self.prepare_denoise(stream, c, prof, te, ids, p, refs, kfs, None, None)?;
        self.sample_prepared(
            stream,
            c,
            prof,
            prepared,
            p,
            qk_bits,
            noise,
            refs,
            kfs,
            progress,
            crate::cache::CachePolicy::Off,
            None,
        )
    }

    /// Materialize conditioning before the sampling stack is loaded. No encoder views escape.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_denoise(
        &mut self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        te: &mut TextEncoder,
        ids: &[i32],
        p: &DenoiseParams,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        visuals: Option<&[crate::media_context::VisualBlock]>,
        world: Option<&crate::WorldRequest>,
    ) -> Result<crate::layout::Layout> {
        self.check_stream(stream)?;
        let action_spans = world.map(|w| w.spans(ids.len()));
        let n = action_spans
            .as_ref()
            .and_then(|s| s.last())
            .map_or(ids.len(), |r| r.end);
        let mut lay = denoise_layout(self.image_model.is_some(), n, p, refs, kfs)?;
        let lr = n + lay.ref_rows;
        let (na, nv, s) = (lay.audio_rows, lay.video_rows, lay.seq_len);
        self.ensure_conditioning(stream, c)?;
        self.ensure_seq(stream, s)?;

        // the images this prompt presents, through the tower, in the order of the placeholder runs
        let embeddings = if let Some(blocks) = visuals {
            self.vision_blocks(stream, c, prof, te, ids, blocks)?
        } else {
            self.vision_for(stream, c, prof, te, ids, refs, kfs)?
        };
        let spans: Vec<crate::te::Span<'_>> = embeddings
            .iter()
            .map(|(at, e)| crate::te::Span {
                at: *at,
                merged: &e.merged,
                deepstack: &e.deepstack,
            })
            .collect();
        for sp in &spans {
            lay.mark_vision(sp.at.start, sp.at.count)
                .map_err(crate::error::Error::Invalid)?;
        }
        self.text_in(stream, c, prof, te, ids, &spans)?;
        self.world_codes = None;
        if let Some(world) = world {
            // Encode and refine each unique sentence independently. Host staging bounds device
            // residency and prevents the shared text scratch from overwriting previous segments.
            let mut packed = vec![0.0f32; ids.len() * HID];
            self.read_rows(stream, ids.len(), &mut packed)?;
            let mut cache = std::collections::HashMap::<Vec<i32>, Vec<f32>>::new();
            for tokens in &world.tokens {
                if !cache.contains_key(tokens) {
                    self.text_in(stream, c, prof, te, tokens, &[])?;
                    let mut rows = vec![0.0; tokens.len() * HID];
                    self.read_rows(stream, tokens.len(), &mut rows)?;
                    cache.insert(tokens.clone(), rows);
                }
                packed.extend_from_slice(&cache[tokens]);
            }
            stream.upload_at(
                &self.seq.as_ref().expect("sized").x,
                0,
                crate::vvae::as_bytes(&packed),
            )?;
            self.world_codes = Some(crate::world::configure(
                &mut lay,
                action_spans.as_ref().expect("world spans"),
            )?);
        }

        // the packed layout's per-row tables
        {
            let inv = &self.cond.as_ref().expect("ready").inv_freq;
            let (cos, sin) = lay.rotary_tables(inv);
            let seq = self.seq.as_mut().expect("sized above");
            seq.cls.write(stream, &lay.adaln_rows, CLASSES)?;
            // The final head runs on the generated rows alone, and has only the video and audio
            // timestep classes. The rows before them carry conditioning classes its two-row table
            // has no place for — 2 for a reference's video, 3 for its audio — so only the generated
            // span goes up, and the head binds it from row zero.
            seq.tcls.write(stream, &lay.tclass[lr..lr + na + nv], 2)?;
            stream.upload_at(&seq.cos, 0, crate::vvae::as_bytes(&cos))?;
            stream.upload_at(&seq.sin, 0, crate::vvae::as_bytes(&sin))?;
        }
        Ok(lay)
    }

    /// Run sampling with the already materialized conditioning in this DiT's sequence buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_prepared(
        &mut self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        lay: crate::layout::Layout,
        p: &DenoiseParams,
        qk_bits: usize,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        mut progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
        cache_policy: crate::cache::CachePolicy,
        refinement: Option<(&Latents, &crate::RefinementSettings)>,
    ) -> Result<Latents> {
        self.check_stream(stream)?;
        let sh = crate::layout::shape_for(p.height, p.width, p.frames)
            .ok_or_else(|| crate::error::Error::Invalid("no such shape".into()))?;
        let lr = lay.text_len + lay.ref_rows;
        let (na, nv, s) = (lay.audio_rows, lay.video_rows, lay.seq_len);
        let qk_bits = if self.world_codes.is_some() {
            16
        } else {
            qk_bits
        };
        self.ensure_blocks(stream, c, s, lr, qk_bits)?;
        if let crate::AttentionPattern::Vsa(options) = &self.attention_pattern {
            if self.world_codes.is_some()
                || p.cache_threshold > 0.0
                || matches!(cache_policy, crate::CachePolicy::Conservative(_))
            {
                return invalid("VSA does not support World or residual cache reuse");
            }
            options.validate()?;
            if qk_bits == 4 {
                return invalid("VSA requires f16 or i8 attention");
            }
            let plan = crate::vsa::Plan::new(&lay);
            // Reset recordings and state on each request. No routing/statistics escape
            // cancellation, changes of layout, or model eviction.
            self.block_graph = None;
            self.suffix_graph = None;
            self.sparse_graph = None;
            self.sparse_suffix_graph = None;
            self.vsa_active = false;
            if self.vsa.as_ref().is_none_or(|v| v.plan != plan) {
                self.blocks
                    .as_mut()
                    .expect("built")
                    .stack
                    .set_vsa(None, None);
                self.vsa = None;
                self.vsa = Some(std::sync::Arc::new(crate::vsa::device::Runtime::new(
                    c, stream, plan, options, HEADS, qk_bits, BLOCKS,
                )?));
            }
            self.vsa.as_ref().unwrap().reset(stream)?;
            self.blocks
                .as_mut()
                .expect("built")
                .stack
                .set_vsa(self.vsa.clone(), Some(options));
        }
        // Graphs own the old routing buffers. Drop them before replacing routing, including
        // when returning to ordinary generation. Leave ordinary graph reuse untouched.
        if self.world_codes.is_some()
            || self
                .blocks
                .as_ref()
                .expect("built")
                .stack
                .has_world_routing()
        {
            self.block_graph = None;
            self.suffix_graph = None;
            self.sparse_graph = None;
            self.sparse_suffix_graph = None;
            self.blocks.as_mut().expect("built").stack.world_routing(
                c,
                stream,
                self.world_codes.as_deref(),
            )?;
        }
        crate::trace::event("attention_options", || {
            let options = match &self.attention_pattern {
                crate::AttentionPattern::Dense => serde_json::json!({"pattern":"dense"}),
                crate::AttentionPattern::Vsa(o) => {
                    serde_json::json!({"pattern":"vsa", "keep_percent":o.keep_percent,"start":o.start,"end":o.end,"min_tokens":o.min_tokens,"dense_blocks":o.dense_blocks,"block_size":64,"cube":[4,4,4]})
                }
            };
            format!(
                ",\"options\":{options},\"precision_bits\":{qk_bits},\"compression_gates\":{}",
                self.blocks.as_ref().expect("built").stack.vsa_gate_count()
            )
        });
        crate::trace::event("sampling_loaded", || {
            format!(
            ",\"text_rows\":{},\"reference_rows\":{},\"audio_rows\":{},\"video_rows\":{},\"total_rows\":{},\"sequence_capacity\":{},\"attention_capacity\":{},\"prefix_copy_bytes\":{},\"qk_bits\":{}",
            lay.text_len, lay.ref_rows, na, nv, s, self.seq.as_ref().expect("sized").capacity,
            self.blocks.as_ref().expect("loaded").stack.capacity(), lr * HID * 4, qk_bits,
        )
        });

        // the latents, as rows
        let generated = na + nv;
        let (t_len, h, w, a) = (
            sh.latent_t as usize,
            sh.lat_h as usize,
            sh.lat_w as usize,
            sh.audio_t as usize,
        );
        let res = refinement.is_some() || p.sampler == Sampler::ResMultistep;
        let host_sampler = refinement.is_some();
        let resident_multistep = res && !host_sampler;
        crate::sampling::validate(p)?;
        let (shift_v, shift_a) = (p.video_shift, p.audio_shift);
        let ascale = shift_v / shift_a;

        let mut rng = crate::noise::Noise::new(p.seed);
        let mut vrows = vec![0.0f32; nv * VIDEO_PATCH];
        let mut arows = vec![0.0f32; na * AUDIO_CH];
        match noise.video {
            Some(z) => crate::sampler::tensor_to_rows(z, &mut vrows, t_len, h, w),
            None => {
                let mut lat = vec![0.0f32; LATENT_CH * t_len * h * w];
                rng.fill(&mut lat);
                crate::sampler::tensor_to_rows(&lat, &mut vrows, t_len, h, w);
            }
        }
        match noise.audio {
            Some(z) => crate::sampler::audio_tensor_to_rows(z, &mut arows, a),
            None => rng.fill(&mut arows),
        }
        let mut sv = match refinement {
            Some((_, settings)) => settings.schedule()?,
            None => p.scheduler.schedule(p.steps, shift_v),
        };
        if refinement.is_some() && sv.sigmas[0] >= 1.0 {
            let base = 1.0 - 1e-4;
            sv.sigmas[0] = ((shift_v * base / (1.0 + (shift_v - 1.0) * base)) as f32)
                .min(f32::from_bits(1.0f32.to_bits() - 1));
            sv.timesteps[0] = 1.0 - sv.sigmas[0];
        }
        let _refinement_host_reservation = if refinement.is_some() {
            // Evolving rows, clean estimates, solver history and head readback coexist.
            stream
                .memory_budget()
                .map(|budget| {
                    budget.reserve(
                        (nv * VIDEO_PATCH * 10 + na * AUDIO_CH * 7 + generated * FINAL_N) * 4,
                    )
                })
                .transpose()?
        } else {
            None
        };
        let mut sa = if refinement.is_some() {
            crate::layout::Schedule {
                sigmas: vec![0.0; sv.sigmas.len()],
                timesteps: vec![1.0; sv.timesteps.len()],
            }
        } else {
            p.scheduler.audio_schedule(p.steps, shift_v, shift_a)
        };
        if let Some((initial, _)) = refinement {
            let mut clean = vec![0.0; vrows.len()];
            crate::sampler::tensor_to_rows(&initial.video, &mut clean, t_len, h, w);
            let sigma = sv.sigmas[0];
            for (x, z) in vrows.iter_mut().zip(clean) {
                *x = sigma * *x + (1.0 - sigma) * z;
            }
            crate::sampler::audio_tensor_to_rows(&initial.audio, &mut arows, a);
        }
        let mut er = refinement
            .map(|_| crate::sampler::er_sde::ErSde::new(vrows.len(), p.seed.wrapping_add(1)));
        // carry = sigma_a / sigma_v is one at sigma_v = 1, so the carried variable starts as the noise
        let mut yrows = if res { arows.clone() } else { Vec::new() };
        // ErSDE retains its CPU noise sequence. Ordinary samplers keep evolving
        // latents and, for ResMultistep, denoised history on the device.
        let host_v = if host_sampler { vrows.len() } else { 0 };
        let mut den_v = vec![0.0; host_v];
        let mut vout = vec![0.0; host_v];
        if resident_multistep {
            self.euler = None;
            if !self.multistep.as_ref().is_some_and(|e| e.matches(na, nv)) {
                self.multistep = None;
                self.multistep = Some(crate::sampler::resident::Multistep::new(stream, c, na, nv)?);
            }
            self.multistep
                .as_ref()
                .expect("ResMultistep prepared")
                .upload(stream, &arows, &vrows, sa.sigmas[0] / sv.sigmas[0])?;
        } else if !res {
            self.multistep = None;
            if !self.euler.as_ref().is_some_and(|e| e.matches(na, nv)) {
                self.euler = None;
                self.euler = Some(crate::sampler::device::Euler::new(stream, c, na, nv)?);
            }
            self.euler
                .as_ref()
                .expect("Euler prepared")
                .upload(stream, &arows, &vrows)?;
        } else {
            self.euler = None;
            self.multistep = None;
        }

        crate::trace::event("schedule", || {
            use crate::cache::CachePolicy;
            let (mode, thresholds) = match cache_policy {
                CachePolicy::Off if p.cache_threshold > 0.0 => {
                    ("conservative", vec![p.cache_threshold; 3])
                }
                CachePolicy::Off => ("off", vec![]),
                CachePolicy::Observe => ("observe", vec![]),
                CachePolicy::Conservative(t) => {
                    ("conservative", vec![t.conditioning, t.audio, t.video])
                }
            };
            format!(
                ",\"evaluations\":{},\"video_sigmas\":{:?},\"audio_sigmas\":{:?},\"seed\":{},\"sampler\":\"{}\",\"scheduler\":\"{:?}\",\"video_shift\":{},\"audio_shift\":{},\"cache_mode\":\"{mode}\",\"cache_thresholds\":{:?}",
                sv.timesteps.len(), sv.sigmas, sa.sigmas, p.seed, if refinement.is_some() { "ErSde" } else { match p.sampler {Sampler::Euler=>"Euler",Sampler::ResMultistep=>"ResMultistep"} }, p.scheduler, shift_v, shift_a, thresholds,
            )
        });
        if sv.timesteps.len() != sa.timesteps.len() {
            return crate::error::other("the two schedules differ in length");
        }
        let mut cache = crate::cache::StepCache::configured(cache_policy, p.cache_threshold)
            .map_err(|e| crate::Error::Invalid(e.into()))?;
        if cache.is_some() {
            self.ensure_cache(stream, c, s * HID)?;
        }

        let mut in_rows = na.max(nv);
        for sg in &lay.ref_segs {
            in_rows = in_rows.max(sg.rows);
        }
        let started = std::time::Instant::now();
        let mut in32 = vec![0.0f32; in_rows * VIDEO_PATCH];
        let mut out32 = vec![0.0f32; if host_sampler { generated * FINAL_N } else { 0 }];
        // Retain the curve independently across the mutable block execution below.
        let curve = self.cond.as_ref().expect("ready").curve.clone();

        let mut step = 0;
        while step < sv.timesteps.len() {
            if let crate::AttentionPattern::Vsa(options) = &self.attention_pattern {
                let reason = if refinement.is_some() {
                    Some("refinement")
                } else if (0..BLOCKS).all(|b| options.dense_blocks.contains(&b)) {
                    Some("excluded_blocks")
                } else {
                    options.dense_reason(s, sv.sigmas[step], shift_v)
                };
                let active = reason.is_none();
                if active != self.vsa_active {
                    std::mem::swap(&mut self.block_graph, &mut self.sparse_graph);
                    std::mem::swap(&mut self.suffix_graph, &mut self.sparse_suffix_graph);
                    self.vsa_active = active;
                }
                self.blocks
                    .as_mut()
                    .expect("built")
                    .stack
                    .vsa_active(active);
                crate::trace::event("attention_pattern", || {
                    format!(",\"step\":{step},\"pattern\":\"{}\",\"dense_reason\":\"{}\",\"sparse_blocks\":{}", if active {"vsa"} else {"dense"}, reason.unwrap_or(""), if active {(0..BLOCKS).filter(|b|!options.dense_blocks.contains(b)).count()} else {0})
                });
            }

            // the four timestep embeddings: video, audio, and the two conditioning classes, which
            // sit at least at the augmentation timestep so a reference never reads as fully denoised
            let tv = crate::conditioning::temb(&curve, sv.timesteps[step]);
            let ta = crate::conditioning::temb(&curve, sa.timesteps[step]);
            let tcv = crate::conditioning::temb(&curve, sv.timesteps[step].max(VISUAL_COND_AUG));
            let tca = crate::conditioning::temb(&curve, sa.timesteps[step].max(1.0));
            self.build_mods(stream, (&tv, &ta, &tcv, &tca))?;

            // audio rows then video rows, each through its f32 patch projection
            if host_sampler {
                let seq = self.seq.as_ref().expect("sized above");
                stream.upload_at(&seq.in32, 0, crate::vvae::as_bytes(&arows))?;
            }
            let input = self
                .euler
                .as_ref()
                .filter(|_| !res)
                .map(|e| e.audio.binding())
                .or_else(|| {
                    self.multistep
                        .as_ref()
                        .filter(|_| resident_multistep)
                        .map(|e| e.audio.binding())
                });
            self.embed_f32(stream, prof, "audio in", lr, na, true, input)?;
            if host_sampler {
                let seq = self.seq.as_ref().expect("sized above");
                stream.upload_at(&seq.in32, 0, crate::vvae::as_bytes(&vrows))?;
            }
            let input = self
                .euler
                .as_ref()
                .filter(|_| !res)
                .map(|e| e.video.binding())
                .or_else(|| {
                    self.multistep
                        .as_ref()
                        .filter(|_| resident_multistep)
                        .map(|e| e.video.binding())
                });
            self.embed_f32(stream, prof, "video in", lr + na, nv, false, input)?;

            if step == 0 {
                self.inject_references(stream, prof, &lay, refs, kfs, p.seed, &mut in32)?;
                let seq = self.seq.as_ref().expect("sized above");
                let b = self.blocks.as_ref().expect("built above");
                stream.copy(
                    b.text_copy.slice(0, lr * HID * 4),
                    seq.x.slice(0, lr * HID * 4),
                )?;
            } else {
                let seq = self.seq.as_ref().expect("sized above");
                let b = self.blocks.as_ref().expect("built above");
                // the blocks update x in place, so the text and reference rows are restored each step
                stream.copy(
                    seq.x.slice(0, lr * HID * 4),
                    b.text_copy.slice(0, lr * HID * 4),
                )?;
            }

            self.run_blocks(
                stream,
                c,
                prof,
                &lay,
                step,
                sv.timesteps.len(),
                cache.as_mut(),
            )?;

            // the final layer: the modulated norm on the generated rows, then the two f32 heads
            {
                let seq = self.seq.as_ref().expect("sized above");
                let b = self.blocks.as_ref().expect("built above");
                let cond = self.cond.as_ref().expect("ready");
                // two classes here, the video and audio timesteps, so four table rows
                b.final_norm.run(
                    stream,
                    Some(prof),
                    "final norm",
                    generated,
                    seq.x.slice(lr * HID * 4, generated * HID * 4),
                    b.final_norm_scale.binding(),
                    cond.final_table.binding(),
                    seq.tcls.slice(0, generated),
                )?;
            }
            {
                let seq = self.seq.as_ref().expect("sized above");
                let b = self.blocks.as_ref().expect("built above");
                b.final_out.run(
                    stream,
                    prof,
                    "final out",
                    generated,
                    seq.x.slice(lr * HID * 4, generated * HID * 4),
                    seq.out32.binding(),
                )?;
                if host_sampler {
                    stream.read_blocking(
                        seq.out32.slice(0, generated * FINAL_N * 4),
                        crate::vvae::as_bytes_mut(&mut out32),
                    )?;
                } else if resident_multistep {
                    self.multistep
                        .as_ref()
                        .expect("ResMultistep prepared")
                        .step(
                            stream,
                            seq.out32.binding(),
                            &sv.sigmas,
                            &sa.sigmas,
                            step,
                            ascale,
                        )?;
                } else {
                    self.euler.as_ref().expect("Euler prepared").step(
                        stream,
                        seq.out32.binding(),
                        (sa.sigmas[step], sa.sigmas[step + 1] / sa.sigmas[step]),
                        (sv.sigmas[step], sv.sigmas[step + 1] / sv.sigmas[step]),
                    )?;
                }
            }

            if let Some(er) = &mut er {
                for (i, value) in vout.iter_mut().enumerate() {
                    *value = out32[(na + i / VIDEO_PATCH) * FINAL_N + i % VIDEO_PATCH];
                }
                crate::sampler::denoised_video_into(&vrows, &vout, sv.sigmas[step], &mut den_v);
                er.advance(&mut vrows, &den_v, &sv.sigmas, step);
            }
            if let Some(cb) = progress.as_deref_mut() {
                // Progress reports completed steps, including resident samplers.
                if !host_sampler {
                    wait_for_step(stream)?;
                }
                match cb(
                    step + 1,
                    sv.timesteps.len(),
                    started.elapsed().as_secs_f64(),
                ) {
                    Control::Continue => {}
                    Control::Finish => {
                        sv.finish_after(step + 1);
                        sa.finish_after(step + 1);
                    }
                    Control::Cancel => return Err(crate::error::Error::Cancelled),
                }
            }
            step += 1;
        }

        if let Some(c) = cache.as_ref() {
            if crate::stack::env_once("H3_CACHE_TRACE").is_some() {
                eprintln!(
                    "  step cache: {} of {} evaluations skipped",
                    c.skipped(),
                    sv.timesteps.len()
                );
            }
        }

        // Callers without progress callbacks also wait before reading device state.
        if !host_sampler {
            wait_for_step(stream)?;
        }
        if resident_multistep {
            self.multistep
                .as_ref()
                .expect("ResMultistep prepared")
                .download(stream, &mut yrows, &mut vrows)?;
        } else if !res {
            self.euler
                .as_ref()
                .expect("Euler prepared")
                .download(stream, &mut arows, &mut vrows)?;
        }
        let mut video = vec![0.0f32; LATENT_CH * t_len * h * w];
        let mut audio = vec![0.0f32; 2 * AUDIO_CH * a];
        crate::sampler::rows_to_tensor(&vrows, &mut video, t_len, h, w);
        crate::sampler::audio_rows_to_tensor(
            if res { &yrows } else { &arows },
            &mut audio,
            a,
            res.then_some(ascale),
        );
        if let Some((initial, _)) = refinement {
            audio.copy_from_slice(&initial.audio);
        }
        crate::error::finite_output("denoise", "video latents", &video)?;
        crate::error::finite_output("denoise", "audio latents", &audio)?;
        Ok(Latents { video, audio })
    }
}

impl Dit {
    #[allow(clippy::too_many_arguments)]
    fn vision_blocks(
        &self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        te: &TextEncoder,
        ids: &[i32],
        blocks: &[crate::media_context::VisualBlock],
    ) -> Result<Vec<(VisionSpan, crate::vision::Embedding)>> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (i, id) in ids.iter().enumerate() {
            if *id < 0 {
                match runs.last_mut() {
                    Some(r) if r.0 + r.1 == i => r.1 += 1,
                    _ => runs.push((i, 1)),
                }
            }
        }
        if runs.len() != blocks.len() {
            return invalid("visual blocks do not match presentation spans");
        }
        blocks
            .iter()
            .zip(runs)
            .map(|(b, (start, count))| {
                let (h, w) = (b.first.height, b.first.width);
                if count != (h / 32) * (w / 32) {
                    return invalid("visual block does not match token span");
                }
                let e = te.vision_pair(stream, c, prof, &b.first.pixels, &b.second.pixels, h, w)?;
                Ok((
                    VisionSpan {
                        start,
                        count,
                        merged_h: h / 32,
                        merged_w: w / 32,
                    },
                    e,
                ))
            })
            .collect()
    }

    /// The tower's output for every image this prompt presents, paired with the rows it fills.
    ///
    /// A run of negative ids is a placeholder for an image; the images are matched to those runs in
    /// presentation order — keyframes first, then image references — and each must be exactly the size
    /// its run reserved.
    #[allow(clippy::too_many_arguments)]
    fn vision_for(
        &self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        te: &TextEncoder,
        ids: &[i32],
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
    ) -> Result<Vec<(VisionSpan, crate::vision::Embedding)>> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (i, id) in ids.iter().enumerate() {
            if *id >= 0 {
                continue;
            }
            match runs.last_mut() {
                Some(r) if r.0 + r.1 == i => r.1 += 1,
                _ => runs.push((i, 1)),
            }
        }
        let mut pics: Vec<(&[f32], usize, usize)> = Vec::new();
        for kf in kfs {
            if let Some(p) = kf.presented {
                pics.push((p.pixels, p.height, p.width));
            }
        }
        for rf in refs {
            if let Some(p) = rf.presented() {
                pics.push((p.pixels, p.height, p.width));
            }
        }
        if pics.len() > runs.len() {
            return invalid("more images than placeholder runs in the ids");
        }
        if pics.len() < runs.len() {
            return invalid("placeholder runs in the ids without an image reference with pixels");
        }
        let mut out = Vec::with_capacity(pics.len());
        for (ri, (px, ph, pw)) in pics.into_iter().enumerate() {
            let (mh, mw) = (ph / 32, pw / 32);
            if runs[ri].1 != mh * mw {
                return invalid(format!(
                    "placeholder run {ri} has {} ids, the image needs {}",
                    runs[ri].1,
                    mh * mw
                ));
            }
            let e = crate::vision::embed(stream, c, prof, te.weights(), px, ph, pw)?;
            out.push((
                VisionSpan {
                    start: runs[ri].0,
                    count: runs[ri].1,
                    merged_h: mh,
                    merged_w: mw,
                },
                e,
            ));
        }
        Ok(out)
    }

    /// The reference rows, written once at the first step and restored from the copy thereafter.
    ///
    /// Visual references are mixed with seeded noise at 0.999 — ComfyUI's condition augmentation —
    /// from a generator seeded per segment, so a reference's augmentation does not depend on how many
    /// latents preceded it.
    #[allow(clippy::too_many_arguments)]
    fn inject_references(
        &self,
        stream: &mut hrx::Stream,
        prof: &mut Profile,
        lay: &crate::layout::Layout,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        seed: u64,
        in32: &mut [f32],
    ) -> Result<()> {
        for sg in &lay.ref_segs {
            // a keyframe presents as a one-frame image reference
            let (video_latent, audio_latent) = if sg.kind == 3 {
                let kf = &kfs[sg.index];
                (Some(kf.latents), kf.audio.map(|(z, _)| z))
            } else {
                let rf = &refs[sg.index];
                (rf.video_latents(), rf.audio_latents().map(|(z, _)| z))
            };
            if sg.audio {
                let Some(al) = audio_latent else {
                    return invalid("an audio reference segment without audio latents");
                };
                let at = sg.audio_t as usize;
                for ch in 0..2 {
                    for t in 0..at {
                        for k in 0..AUDIO_CH {
                            in32[(ch * at + t) * AUDIO_CH + k] = al[(ch * AUDIO_CH + k) * at + t];
                        }
                    }
                }
                let seq = self.seq.as_ref().expect("sized above");
                stream.upload_at(
                    &seq.in32,
                    0,
                    crate::vvae::as_bytes(&in32[..sg.rows * AUDIO_CH]),
                )?;
                self.embed_f32(stream, prof, "ref audio in", sg.row0, sg.rows, true, None)?;
            } else {
                let Some(vl) = video_latent else {
                    return invalid("a visual reference segment without video latents");
                };
                crate::noise::augment_ref(
                    vl,
                    &mut in32[..sg.rows * VIDEO_PATCH],
                    sg.latent_t as usize,
                    sg.lat_h as usize,
                    sg.lat_w as usize,
                    seed,
                );
                let seq = self.seq.as_ref().expect("sized above");
                stream.upload_at(
                    &seq.in32,
                    0,
                    crate::vvae::as_bytes(&in32[..sg.rows * VIDEO_PATCH]),
                )?;
                self.embed_f32(stream, prof, "ref video in", sg.row0, sg.rows, false, None)?;
            }
        }
        Ok(())
    }

    fn ensure_cache(&mut self, stream: &mut hrx::Stream, c: &Compiler, n: usize) -> Result<()> {
        if self.cache.as_ref().is_some_and(|b| b.n >= n) {
            return Ok(());
        }
        self.cache = None;
        self.cache = Some(CacheBuffers {
            n,
            xb0: stream.allocate(n * 4)?,
            prev: stream.allocate(n * 4)?,
            resid: stream.allocate(n * 4)?,
            partials: stream.allocate(crate::cache::groups(n) * 8)?,
            metric: c.get(stream, "absdiff_sum_f32", "h3_absdiff_sum_f32", &Cfg::new())?,
        });
        Ok(())
    }

    /// The 50 blocks, either straight through or with the first-block cache deciding.
    #[allow(clippy::too_many_arguments)]
    fn run_blocks(
        &mut self,
        stream: &mut hrx::Stream,
        c: &Compiler,
        prof: &mut Profile,
        lay: &crate::layout::Layout,
        step: usize,
        total: usize,
        cache: Option<&mut crate::cache::StepCache>,
    ) -> Result<()> {
        let s = lay.seq_len;
        // The table is one field and the buffers another, so they are taken apart before the views
        // are made: a view borrows its allocation, and borrowing all of `self` to build them would
        // conflict with the mutable borrow the stack needs.
        let Dit {
            seq,
            blocks,
            block_graph,
            suffix_graph,
            cache: cbuf,
            cond,
            ..
        } = self;
        let mods = &cond.as_ref().expect("conditioning is ready").mods;
        let conds: Vec<crate::stack::LayerCond> =
            (0..BLOCKS).map(|i| layer_cond(mods, i)).collect();
        let cond_fn = |i: usize| conds[i];
        let seq = seq.as_ref().expect("sized above");
        let b = blocks.as_mut().expect("built above");
        let (x, cls, cos, sin) = (
            seq.x.binding(),
            seq.cls.slice(0, s),
            seq.cos.binding(),
            seq.sin.binding(),
        );
        let Some(cache) = cache else {
            b.stack.forward_cached(
                stream,
                prof,
                block_graph,
                x,
                cls,
                cos,
                sin,
                &cond_fn,
                0,
                None,
            )?;
            return Ok(());
        };

        let cb = cbuf.as_ref().expect("cache buffers");
        let n = s * HID;
        b.stack
            .forward(stream, prof, x, cls, cos, sin, &cond_fn, 0, Some(1))?;
        let mut metrics = [[0.0f64; 2]; 3];
        if step > 0 {
            let mut row0 = 0;
            for (slot, rows) in [lay.text_len + lay.ref_rows, lay.audio_rows, lay.video_rows]
                .into_iter()
                .enumerate()
            {
                let count = rows * HID;
                if count == 0 {
                    continue;
                }
                let groups = crate::cache::groups(count);
                checked(
                    stream,
                    &cb.metric,
                    Some(prof),
                    "cache metric",
                    &[count as u32],
                    &[count as u32],
                    &[
                        seq.x.slice(row0 * HID * 4, count * 4),
                        cb.prev.slice(row0 * HID * 4, count * 4),
                        cb.partials.binding(),
                    ],
                    &[count * 4, count * 4, groups * 8],
                )?;
                let mut ps = vec![0.0f32; groups * 2];
                stream.read_blocking(
                    cb.partials.slice(0, groups * 8),
                    crate::vvae::as_bytes_mut(&mut ps),
                )?;
                for pair in ps.as_chunks::<2>().0 {
                    metrics[slot][0] += f64::from(pair[0]);
                    metrics[slot][1] += f64::from(pair[1]);
                }
                row0 += rows;
            }
        }
        let change = cache.consider(step, total, metrics);
        crate::trace::event("cache_decision", || {
            let numbers = |xs: [f64; 3]| {
                xs.map(|x| {
                    if x.is_finite() {
                        x.to_string()
                    } else {
                        "null".into()
                    }
                })
                .join(",")
            };
            format!(",\"evaluation\":{},\"skipped\":{},\"relative_conditioning_audio_video\":[{}],\"accumulated_conditioning_audio_video\":[{}]",
                step + 1, change.skip, numbers(change.relative), numbers(change.accumulated))
        });
        // H3_CACHE_TRACE: the decision per step, as the C printed it. Without it the threshold is
        // impossible to choose — the useful range is narrow and depends on the prompt.
        if crate::stack::env_once("H3_CACHE_TRACE").is_some() {
            eprintln!(
                "  step {}: block-0 change [conditioning,audio,video] {:?}, accumulated {:?} -> {}",
                step + 1,
                change.relative,
                change.accumulated,
                if change.skip { "cached" } else { "full" }
            );
        }
        stream.copy(cb.prev.slice(0, n * 4), seq.x.slice(0, n * 4))?;
        if change.skip {
            axpy(
                c,
                stream,
                Some(prof),
                "cache add",
                1.0,
                1.0,
                n,
                cb.resid.binding(),
                x,
            )?;
        } else {
            stream.copy(cb.xb0.slice(0, n * 4), seq.x.slice(0, n * 4))?;
            // The host decision stays outside the recording. A miss replays
            // the same suffix; a hit only adds the cached residual.
            b.stack.forward_cached(
                stream,
                prof,
                suffix_graph,
                x,
                cls,
                cos,
                sin,
                &cond_fn,
                1,
                None,
            )?;
            // the residual of blocks 1..49, which a skipped step adds instead of running them
            stream.copy(cb.resid.slice(0, n * 4), seq.x.slice(0, n * 4))?;
            axpy(
                c,
                stream,
                Some(prof),
                "cache resid",
                -1.0,
                1.0,
                n,
                cb.xb0.binding(),
                cb.resid.binding(),
            )?;
            cache.recorded();
        }
        Ok(())
    }
}

/// Build and validate the host layout before allocating model conditioning or sequence storage.
fn denoise_layout(
    image: bool,
    n: usize,
    p: &DenoiseParams,
    refs: &[Reference<'_>],
    kfs: &[Keyframe<'_>],
) -> Result<crate::layout::Layout> {
    let sh = if image {
        crate::Shape {
            frames: 1,
            latent_t: 1,
            lat_h: p.height / 16,
            lat_w: p.width / 16,
            audio_t: 0,
            text_rows_max: 65536,
        }
    } else {
        crate::layout::shape_for(p.height, p.width, p.frames)
            .ok_or_else(|| crate::error::Error::Invalid("no such shape".into()))?
    };
    if !(if image { 1 } else { 2 }..=1000).contains(&p.steps) {
        return invalid("steps must be 2..1000");
    }
    if n > sh.text_rows_max as usize {
        return invalid("world presentation exceeds text budget");
    }
    let lay_refs: Vec<crate::layout::Ref> = refs
        .iter()
        .map(|r| {
            let g = r.grid();
            crate::layout::Ref {
                kind: r.kind(),
                latent_t: g.frames as i32,
                lat_h: g.height as i32,
                lat_w: g.width as i32,
                audio_t: r.audio_latents().map_or(0, |(_, n)| n as i32),
                has_audio: r.audio_latents().is_some(),
            }
        })
        .collect();
    let lay_kfs: Vec<crate::layout::Keyframe> = kfs
        .iter()
        .map(|k| crate::layout::Keyframe {
            frame_index: k.frame_index,
            audio_t: k.audio.map_or(0, |(_, n)| n as i32),
            has_audio: k.audio.is_some(),
        })
        .collect();
    let lay = crate::layout::Layout::new(
        n,
        sh.latent_t as usize,
        sh.lat_h as usize,
        sh.lat_w as usize,
        sh.audio_t as usize,
        &lay_refs,
        &lay_kfs,
    )
    .map_err(crate::error::Error::Invalid)?;

    if image && lay.seq_len > 65536 {
        return invalid("image packed sequence exceeds the limit of 65536 rows");
    }
    Ok(lay)
}

/// One layer's slice of the modulation table: rows [0, 2C) are (scale, shift) per class for the
/// attention, [2C, 3C) its gate, [3C, 5C) and [5C, 6C) the same for the MLP.
fn layer_cond(mods: &hrx::Buffer, i: usize) -> crate::stack::LayerCond<'_> {
    let row = |r: usize| mods.slice((i * MODS_ROWS + r) * HID * 4, (MODS_ROWS - r) * HID * 4);
    crate::stack::LayerCond {
        table_msa: row(0),
        gate_msa: row(2 * CLASSES),
        table_mlp: row(3 * CLASSES),
        gate_mlp: row(5 * CLASSES),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_sequence_limit_preserves_large_video_layouts() {
        let video = DenoiseParams {
            width: 1920,
            height: 1088,
            frames: 124,
            ..Default::default()
        };
        let layout = denoise_layout(false, 32, &video, &[], &[]).unwrap();
        assert_eq!(layout.video_rows, 75480);
        assert!(layout.audio_rows > 0);
        assert_eq!(layout.seq_len, 32 + layout.audio_rows + layout.video_rows);

        let image = DenoiseParams {
            width: 8192,
            height: 8192,
            frames: 1,
            steps: 6,
            ..Default::default()
        };
        let layout = denoise_layout(true, 0, &image, &[], &[]).unwrap();
        assert_eq!(layout.seq_len, 65536);
        assert_eq!(layout.audio_rows, 0);
        // The image cap covers the packed sequence, including the prompt.
        let error = denoise_layout(true, 1, &image, &[], &[]).unwrap_err();
        assert!(error.to_string().contains("image packed sequence"));
    }

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires gfx1151; no model checkpoints or Loom compiler"
    )]
    fn growing_sequence_storage_invalidates_its_recording() {
        let device = hrx::Device::open(0).unwrap();
        let mut stream = device.stream().unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        // An empty checkpoint suffices: resizing sequence storage loads no weights.
        std::fs::write(
            file.path(),
            [8u64.to_le_bytes().as_slice(), b"{}      "].concat(),
        )
        .unwrap();
        // Safety: this test owns the file and leaves it unchanged while mapped.
        let weights = unsafe { Weights::open(file.path(), |_, _| Ok(())) }.unwrap();
        let mut dit = Dit {
            image_model: None,
            adapter: None,
            world_codes: None,
            stream_id: stream.id(),
            weights,
            constants: Constants::new(&mut stream).unwrap(),
            seq: None,
            refiner: None,
            cond: None,
            blocks: None,
            block_graph: None,
            suffix_graph: None,
            sparse_graph: None,
            sparse_suffix_graph: None,
            attention_pattern: Default::default(),
            vsa: None,
            vsa_active: false,
            cache: None,
            euler: None,
            multistep: None,
        };
        dit.ensure_seq(&mut stream, 1).unwrap();
        let capacity = dit.seq.as_ref().unwrap().capacity;
        let mut graph = stream.graph().unwrap();
        graph
            .fill(&[], dit.seq.as_ref().unwrap().x.binding(), 1)
            .unwrap();
        dit.block_graph = Some(vec![graph.finish().unwrap()]);
        stream
            .launch(&mut dit.block_graph.as_mut().unwrap()[0])
            .unwrap();
        let mut graph = stream.graph().unwrap();
        graph
            .fill(&[], dit.seq.as_ref().unwrap().x.binding(), 2)
            .unwrap();
        dit.suffix_graph = Some(vec![graph.finish().unwrap()]);
        stream
            .launch(&mut dit.suffix_graph.as_mut().unwrap()[0])
            .unwrap();

        let mut other = device.stream().unwrap();
        assert!(dit.ensure_seq(&mut other, capacity + 1).is_err());
        assert!(dit.block_graph.is_some());
        assert!(dit.suffix_graph.is_some());
        assert_eq!(dit.seq.as_ref().unwrap().capacity, capacity);

        dit.ensure_seq(&mut stream, 1).unwrap();
        assert!(
            dit.block_graph.is_some(),
            "unchanged storage keeps the recording"
        );
        assert!(
            dit.suffix_graph.is_some(),
            "unchanged storage keeps the suffix"
        );
        // This is the allocation change caused by an intervening, longer text_in.
        dit.ensure_seq(&mut stream, capacity + 1).unwrap();
        assert!(
            dit.block_graph.is_none(),
            "replacement storage needs a new recording"
        );
        assert!(
            dit.suffix_graph.is_none(),
            "replacement storage invalidates the suffix"
        );
        // Returning to the original token count must not revive the old bindings.
        dit.ensure_seq(&mut stream, 1).unwrap();
        assert!(dit.block_graph.is_none());
        let mut graph = stream.graph().unwrap();
        graph
            .fill(&[], dit.seq.as_ref().unwrap().x.binding(), 7)
            .unwrap();
        dit.block_graph = Some(vec![graph.finish().unwrap()]);
        stream
            .launch(&mut dit.block_graph.as_mut().unwrap()[0])
            .unwrap();
        let mut actual = [0u8; 16];
        stream
            .read_blocking(dit.seq.as_ref().unwrap().x.slice(0, 16), &mut actual)
            .unwrap();
        assert_eq!(actual, [7; 16]);
    }

    #[test]
    fn a_reference_grid_is_whole_patches() {
        let grid = |height, width| LatentGrid {
            frames: 1,
            height,
            width,
        };
        let lat = vec![0.0f32; LATENT_CH * 8 * 8];
        let of = |g| Reference::Image {
            latents: &lat,
            grid: g,
            presented: None,
        };
        of(grid(4, 4)).check(0).expect("an even grid");
        // 3x2 sizes its rows as (3/2)*(2/2) = 1 and then packs a second row of patches into it
        assert!(of(grid(3, 2)).check(0).is_err(), "an odd height");
        assert!(of(grid(4, 3)).check(0).is_err(), "an odd width");
    }

    #[test]
    fn the_refiner_has_no_rope_and_one_class() {
        let d = refiner_dims();
        assert!(d.bf16, "its rows are bf16 as stored");
        assert_eq!(d.classes, 1);
        assert_eq!(d.kv_heads, d.heads, "no grouped-query attention here");
        assert!(!d.causal);
    }

    #[test]
    fn the_sequence_capacity_leaves_the_attention_its_slack() {
        assert_eq!(seq_capacity(1), 288);
        assert_eq!(seq_capacity(256), 288);
        assert_eq!(seq_capacity(257), 544);
        assert_eq!(seq_capacity(30_000), 30_240);
        // it is monotonic and always leaves room, which is what makes "does it fit" a valid test
        let mut prev = 0;
        for n in (1..4000).step_by(7) {
            let cap = seq_capacity(n);
            assert!(cap >= n + 32, "{n} fits in {cap} with slack");
            assert!(cap >= prev);
            prev = cap;
        }
    }
}

#[cfg(all(test, feature = "gpu-tests"))]
mod qualification;
