//! A session: the checkpoints, the compiler and the device, opened lazily and reused.
//!
//! The CLI and application adapters use this API directly.
//! Checkpoints open on first use because most callers want one or two of them: decoding a clip needs
//! the video VAE alone, and opening the 32B text encoder to do it would cost two minutes for nothing.
use crate::avae::AudioVae;
use crate::compile::Compiler;
use crate::dispatch::Profile;
use crate::dit::{Control, DenoiseParams, Dit, Keyframe, Latents, Noise, Reference};
use crate::error::{invalid, Result};
use crate::layout::{shape_for, Shape};
use crate::te::TextEncoder;
use crate::vvae::{Clip, VideoVae};
mod image;
mod residency;

/// How long a session keeps completed models on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidencyPolicy {
    /// Keep weights for subsequent requests.
    #[default]
    Retain,
    /// Release completed stages before loading the next model.
    StageScoped,
    /// Keep idle units in the shared budget's LRU cache. Requires `new_in` with
    /// a live ResidencyManager-backed memory budget. Active stages are pinned.
    Budgeted,
}

/// Optional session behavior. Existing callers retain weights by default.
#[derive(Clone, Copy, Debug, Default)]
pub struct SessionOptions {
    pub residency: ResidencyPolicy,
    pub cache: crate::cache::CachePolicy,
    /// Experimental native Turbo path; requires its matching parameters and qualification.
    pub turbo: Option<crate::adapter::TurboPreset>,
}

/// Where the checkpoints live, and how kernels are built.
#[derive(Clone, Debug)]
pub struct Config {
    /// H3 Image checkpoints; resolved separately from video models.
    pub image_dit: Option<std::path::PathBuf>,
    pub image_vae: Option<std::path::PathBuf>,
    /// Explicit checkpoint paths override automatic resolution through the Hugging Face cache.
    /// `None` selects Ref2VA for denoising with references and FL2VA otherwise
    /// (including keyframes and standalone text refinement). Reused sessions
    /// switch checkpoints when the request changes; `base_weights` forces FL2VA.
    /// An explicit path always wins.
    pub dit: Option<std::path::PathBuf>,
    /// Use FL2VA even with raw or RefMod references, matching CLI `--base-weights`.
    /// References still participate in conditioning. An explicit `dit` path wins.
    pub base_weights: bool,
    pub te: Option<std::path::PathBuf>,
    pub video_vae: Option<std::path::PathBuf>,
    pub audio_vae: Option<std::path::PathBuf>,
    pub latent_upscaler: Option<std::path::PathBuf>,
    /// Weighted H3 LoRAs. Their files share the checkpoint immutability contract.
    pub loras: Vec<crate::adapter::Lora>,
    /// Empty selects the sources embedded in this model package.
    pub kernel_sources: std::path::PathBuf,
    pub loom_library: Option<std::path::PathBuf>,
    /// Compilation modes and optional bounded runtime diagnostics.
    pub compiler: crate::compile::Options,
    /// the DiT attention's QK operands
    pub attention: crate::dit::Attention,
    /// Dense or video cube sparsity, independent of QK precision.
    pub attention_pattern: crate::AttentionPattern,
    /// Explicit checkpoint loading route; mapped loading remains the default.
    pub weight_io: crate::weights::WeightIo,
}

impl Default for Config {
    /// Checkpoints resolved on demand through the Hugging Face cache, embedded kernel sources,
    /// a shared per-user compiler cache, and int8 attention.
    fn default() -> Self {
        Self {
            image_dit: None,
            image_vae: None,
            dit: None,
            base_weights: false,
            te: None,
            video_vae: None,
            audio_vae: None,
            latent_upscaler: None,
            loras: Vec::new(),
            kernel_sources: std::path::PathBuf::new(),
            loom_library: None,
            compiler: Default::default(),
            attention: crate::dit::Attention::default(),
            attention_pattern: Default::default(),
            weight_io: Default::default(),
        }
    }
}

impl Config {
    fn dit_checkpoint(&self, references: bool) -> Result<std::path::PathBuf> {
        let relative = if references && !self.base_weights {
            crate::models::DIT_REF2VA
        } else {
            crate::models::DIT_FL2VA
        };
        checkpoint_path(&self.dit, relative)
    }
}

/// Resolve only the checkpoint needed by a stage; constructing a config does no I/O.
fn checkpoint_path(
    explicit: &Option<std::path::PathBuf>,
    relative: &str,
) -> Result<std::path::PathBuf> {
    match explicit {
        Some(path) => Ok(path.clone()),
        None => Ok(crate::models::Resolver::new().find(relative)?),
    }
}

/// One model, held open: the checkpoints mapped, the weights uploaded as stages ask for them, and
/// the kernels compiled for the shapes seen so far. Reuse a session across requests rather than
/// opening one per request — that is what keeps the weights resident and the kernels compiled.
///
/// Every method takes `&mut self`, serializing native calls. Budgeted idle units
/// can be evicted independently by other users of the shared allocation ceiling.
pub struct Session {
    context: hrx::inference::ModelContext,
    options: SessionOptions,
    attention: crate::dit::Attention,
    native: hrx::execution::NativeSession<State>,
}

struct State {
    image_dit: Option<Dit>,
    image_vae: Option<VideoVae>,
    stream: hrx::Stream,
    compiler: Compiler,
    config: Config,
    options: SessionOptions,
    prof: Profile,
    dit: Option<LoadedDit>,
    te: Option<TextEncoder>,
    vvae: Option<VideoVae>,
    avae: Option<AudioVae>,
    upscaler: Option<crate::upscale::Upscaler>,
    last_world: bool,
    units: Option<residency::Units>,
}

/// Keep checkpoint identity with the model when a budgeted unit is checked in
/// or evicted. A session may alternate between reference and keyframe requests.
struct LoadedDit {
    path: std::path::PathBuf,
    model: Dit,
}

impl Session {
    /// Opens a session. Checkpoints are read lazily, on the first call that needs one.
    ///
    /// # Safety
    ///
    /// The checkpoint files named in `config` or resolved from the cache are memory-mapped, not copied — a 30 GB checkpoint has
    /// to be — and stay mapped for as long as this session lives. The caller must ensure that none of
    /// them is modified or truncated in that time:
    ///
    /// - Modifying one changes bytes already validated: the header said a tensor was `[5376][14336]`
    ///   of bf16, and everything after trusts it.
    /// - Truncating one turns a mapped page into `SIGBUS`, which no `Result` can carry. The process
    ///   dies at the read.
    ///
    /// Nothing in the filesystem enforces this and nothing here can check it, which is why this
    /// function is `unsafe` rather than documentation asking nicely. Point a session at files you
    /// control.
    pub unsafe fn new(config: Config) -> Result<Self> {
        // Safety: forwarded unchanged from this constructor's contract.
        unsafe { Self::new_with_options(config, SessionOptions::default()) }
    }

    /// Opens a session with explicit model residency behavior.
    ///
    /// # Safety
    /// The checkpoint immutability requirements of [`Session::new`] apply for the
    /// entire session, including files temporarily released and reopened later.
    pub unsafe fn new_with_options(config: Config, options: SessionOptions) -> Result<Self> {
        config.attention_pattern.validate(config.attention)?;
        let context = hrx::inference::ModelContext::new(hrx::execution::RuntimeOptions {
            native_lifetime: config.weight_io.native_lifetime(),
            ..Default::default()
        })?;
        // SAFETY: forwarded unchanged from this constructor's contract.
        unsafe { Self::new_in(config, options, &context) }
    }

    /// Open against an application's selected GPU and shared allocation budget.
    /// All lazy model units, growing workspaces and transfer staging use
    /// that ceiling before allocating. StageScoped drains and releases finished
    /// units; Retain pins them for reuse and Budgeted caches each idle unit until
    /// allocation pressure evicts it. Each stage reserves the context's compute
    /// lane while replaying private stream-bound graphs. Fenced checkpoints
    /// between transformer blocks let queued components run before resuming.
    /// Borrowed inputs and progress callbacks stay on the calling thread.
    ///
    /// # Safety
    /// The immutable checkpoint requirements of [`Session::new`] apply.
    pub unsafe fn new_in(
        config: Config,
        options: SessionOptions,
        context: &hrx::inference::ModelContext,
    ) -> Result<Self> {
        config.attention_pattern.validate(config.attention)?;
        if matches!(config.attention_pattern, crate::AttentionPattern::Vsa(_))
            && (options.turbo.is_some()
                || matches!(options.cache, crate::CachePolicy::Conservative(_)))
        {
            return invalid("VSA requires Turbo off and residual cache reuse off");
        }
        if config.weight_io.mode != crate::weights::WeightIoMode::Mapped
            && context.runtime().native_lifetime() != hrx::fabric::NativeLifetime::Process
        {
            return invalid("native weight I/O requires a process-lifetime HRX context");
        }
        if config.loras.iter().any(|l| !l.strength.is_finite()) {
            return invalid("LoRA strength must be finite");
        }
        if options.turbo.is_some() && config.loras.iter().any(|l| l.strength != 0.0) {
            return invalid("custom LoRAs cannot be combined with Turbo presets");
        }
        // SAFETY: checkpoint immutability is forwarded from the caller.
        let state = unsafe { State::new_in(config, options, context) }?;
        let attention = state.config.attention;
        // SAFETY: State exclusively owns its stream, models and graph executions;
        // construction submits no work. Every public stage uses `scheduled`.
        let native = unsafe {
            hrx::execution::NativeSession::new(context.runtime(), state, |state| {
                state.stream.synchronize()
            })
        };
        Ok(Self {
            context: context.clone(),
            options,
            attention,
            native,
        })
    }

    fn scheduled<T>(&mut self, stage: impl FnOnce(&mut State) -> Result<T>) -> Result<T> {
        // SAFETY: stages use only State's private stream/owners; synchronous host
        // outputs never expose device pointers. NativeSession fences on success,
        // errors and panic, retaining all owners if completion is uncertain.
        unsafe {
            self.native.run_cooperative(|state, cooperator| {
                let _scope = crate::scheduling::Scope::enter(&state.stream, cooperator);
                let result = stage(state);
                state.compiler.check_sanitizers(&mut state.stream)?;
                result
            })
        }?
    }

    /// Shared scheduling and allocation domain. Native bytes appear in the
    /// residency budget; native stage latency appears in the runtime trace.
    pub fn context(&self) -> &hrx::inference::ModelContext {
        &self.context
    }

    /// The lifetime policy selected when this session was opened.
    pub fn residency(&self) -> ResidencyPolicy {
        self.options.residency
    }

    /// Drain and reset optional `H3_PROFILE` diagnostic stage timings.
    pub fn profile_report(&mut self) -> Result<Option<String>> {
        self.scheduled(|state| Ok(state.profile_report()))
    }

    /// Loading counters for currently checked-out model units. Evicted or cached
    /// units are absent; querying does not reload them or reserve the compute lane.
    pub fn weight_io_statistics(
        &self,
    ) -> Result<Vec<(&'static str, crate::weights::WeightStatistics)>> {
        let state = self.native.state()?;
        Ok([
            (
                "image_dit",
                state.image_dit.as_ref().and_then(Dit::weight_io_statistics),
            ),
            (
                "image_vae",
                state
                    .image_vae
                    .as_ref()
                    .and_then(VideoVae::weight_io_statistics),
            ),
            (
                "dit",
                state
                    .dit
                    .as_ref()
                    .and_then(|m| m.model.weight_io_statistics()),
            ),
            (
                "text",
                state
                    .te
                    .as_ref()
                    .and_then(TextEncoder::weight_io_statistics),
            ),
            (
                "video",
                state.vvae.as_ref().and_then(VideoVae::weight_io_statistics),
            ),
            (
                "audio",
                state.avae.as_ref().and_then(AudioVae::weight_io_statistics),
            ),
            (
                "upscaler",
                state
                    .upscaler
                    .as_ref()
                    .and_then(crate::upscale::Upscaler::weight_io_statistics),
            ),
        ]
        .into_iter()
        .filter_map(|(name, stats)| stats.map(|stats| (name, stats)))
        .collect())
    }

    /// Attention width selected when this session was opened.
    pub fn attention(&self) -> crate::dit::Attention {
        self.attention
    }

    /// The shapes a request produces, or `None` for an unsupported request.
    pub fn shape_for(height: i32, width: i32, frames: i32) -> Option<Shape> {
        shape_for(height, width, frames)
    }

    /// Refined text rows `[ids.len()][5376]`; trailing output is unchanged.
    pub fn text_in(&mut self, ids: &[i32], out: &mut [f32]) -> Result<()> {
        self.scheduled(|state| state.text_in(ids, out))
    }

    /// Denoise on the shared compute lane. The borrowed progress callback runs
    /// on the calling thread and answers a `Control` after each step.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        ids: &[i32],
        p: &DenoiseParams,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<Latents> {
        self.validate(ids, p, noise, refs, kfs)?;
        self.scheduled(|state| state.denoise(ids, p, noise, refs, kfs, progress, None, None))
    }

    /// Denoise with an explicit, upstream-compatible text/vision presentation.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_presented(
        &mut self,
        presentation: &crate::PreparedPresentation,
        p: &DenoiseParams,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<Latents> {
        let sh = self.validate(presentation.ids(), p, noise, refs, kfs)?;
        if presentation.ids().len() > sh.text_rows_max as usize {
            return invalid("presentation exceeds text budget");
        }
        self.scheduled(|state| {
            state.denoise(
                presentation.ids(),
                p,
                noise,
                refs,
                kfs,
                progress,
                Some(presentation.blocks()),
                None,
            )
        })
    }

    /// Generate a fixed-horizon H3-World clip. The session must have exactly the released
    /// world adapter at strength one; action encoding never passes through an LLM.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_world(
        &mut self,
        presentation: &crate::PreparedPresentation,
        world: &crate::WorldRequest,
        p: &DenoiseParams,
        noise: Noise<'_>,
        first_frame: &Keyframe<'_>,
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<Latents> {
        let kfs = std::slice::from_ref(first_frame);
        let shape = self.validate(presentation.ids(), p, noise, &[], kfs)?;
        if presentation.labels().len() != 1
            || presentation.labels()[0].role != "first_frame"
            || presentation.blocks().len() != 1
            || presentation.blocks()[0].video
        {
            return invalid("world presentation requires exactly one first-frame picture");
        }
        if first_frame.frame_index != 0
            || first_frame.audio.is_some()
            || p.frames as usize != world.frames
            || p.scheduler != crate::Scheduler::Uniform
            || p.sampler != crate::Sampler::Euler
            || p.cache_threshold != 0.0
        {
            return invalid("world mode requires a first frame, matching action duration, Euler and no step cache");
        }
        let text_rows = presentation.ids().len() + world.token_count();
        if text_rows > shape.text_rows_max as usize {
            return invalid("world presentation exceeds text budget");
        }
        let frame_rows = (shape.lat_h as usize / 2) * (shape.lat_w as usize / 2);
        let rows =
            text_rows + (shape.latent_t as usize + 1) * frame_rows + shape.audio_t as usize * 2;
        if rows > 65536 {
            return invalid("world sequence exceeds the native attention limit of 65536 rows");
        }
        self.scheduled(|state| {
            if state.config.attention_pattern != crate::AttentionPattern::Dense
                || p.scheduler != crate::Scheduler::Uniform
                || state.options.turbo.is_some()
                || state.options.cache != crate::CachePolicy::Off
                || state.config.loras.len() != 1
                || state.config.loras[0].strength != 1.0
            {
                return invalid("world mode requires exactly one H3-World adapter at strength one, without Turbo or step caching");
            }
            // Safety: the session's checkpoint immutability contract covers this validation.
            unsafe { crate::adapter::validate_world(&state.config.loras[0].path) }?;
            state.denoise(
                presentation.ids(), p, noise, &[], kfs, progress,
                Some(presentation.blocks()), Some(world),
            )
        })
    }

    pub(crate) fn world_adapter_identity(&self) -> Result<String> {
        let state = self.native.state()?;
        if state.config.attention_pattern != crate::AttentionPattern::Dense
            || state.options.turbo.is_some()
            || state.options.cache != crate::CachePolicy::Off
            || state.config.loras.len() != 1
            || state.config.loras[0].strength != 1.0
        {
            return invalid("world mode requires exactly one H3-World adapter at strength one, without Turbo or step caching");
        }
        // SAFETY: the session's checkpoint immutability contract applies.
        unsafe { crate::adapter::validate_world(&state.config.loras[0].path) }?;
        hrx::bundle::file_digest(&state.config.loras[0].path).map_err(Into::into)
    }

    /// Reconstruct effective reference latents as interleaved RGB floats in `[0,1]`,
    /// returning pixels and frame count, without imposing the output canvas or duration.
    pub fn decode_reference_visual(
        &mut self,
        grid: crate::LatentGrid,
        latents: &[f32],
    ) -> Result<(Vec<f32>, usize)> {
        Reference::Video {
            latents,
            grid,
            audio: None,
        }
        .check(0)?;
        let frames = grid
            .frames
            .checked_mul(4)
            .and_then(|n| n.checked_sub(3))
            .and_then(|n| n.checked_sub(3 * ((grid.frames - 1) / 5)))
            .ok_or_else(|| crate::Error::Invalid("reference frame count overflows".into()))?;
        let cv = |n| {
            i32::try_from(n)
                .map_err(|_| crate::Error::Invalid("reference dimensions overflow".into()))
        };
        let sh = Shape {
            frames: cv(frames)?,
            latent_t: cv(grid.frames)?,
            lat_h: cv(grid.height)?,
            lat_w: cv(grid.width)?,
            audio_t: 0,
            text_rows_max: 4096,
        };
        let elements = frames
            .checked_mul(grid.height)
            .and_then(|n| n.checked_mul(grid.width))
            .and_then(|n| n.checked_mul(16 * 16 * 3))
            .ok_or_else(|| crate::Error::Invalid("reference pixel buffer overflows".into()))?;
        let mut out = vec![0.0; elements];
        self.scheduled(|state| {
            state.release_completed(true, true, false)?;
            state.vvae()?;
            let result = state.vvae.as_mut().expect("opened").decode_video_pixels(
                &mut state.stream,
                &state.compiler,
                &mut state.prof,
                &sh,
                latents,
                &mut out,
            );
            state.release_completed(false, false, true)?;
            result
        })?;
        Ok((out, frames))
    }

    /// Check request metadata without reserving a lane or loading models.
    pub fn validate(
        &self,
        ids: &[i32],
        p: &DenoiseParams,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
    ) -> Result<Shape> {
        self.native.state()?.validate(ids, p, noise, refs, kfs)
    }

    /// The vision tower over one image, with borrowed host pixels.
    pub fn vision_embed(
        &mut self,
        pixels: &[f32],
        height: usize,
        width: usize,
    ) -> Result<crate::vision::Embedding> {
        self.scheduled(|state| state.vision_embed(pixels, height, width))
    }

    /// Enlarge normalized video latents; audio is returned unchanged.
    /// Applies the ComfyUI upscaler node's separate per-channel transform internally.
    pub fn upscale_latents(
        &mut self,
        input: &Latents,
        shape: &Shape,
        settings: &crate::UpscaleSettings,
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<crate::UpscaledLatents> {
        settings.output_shape(shape)?;
        if input.video.len()
            != 24 * shape.latent_t as usize * shape.lat_h as usize * shape.lat_w as usize
            || input.audio.len() != 64 * shape.audio_t as usize
        {
            return invalid("upscale latent lengths do not match shape");
        }
        if self.options.turbo.is_some() || self.native.state()?.last_world {
            return invalid("latent upscaling is not supported with Turbo or World");
        }
        self.scheduled(|state| {
            state.release_completed(true, true, true)?;
            if let Some(units) = &mut state.units {
                units.upscaler.checkout(&mut state.upscaler)?;
            }
            let result = (|| {
                if state.upscaler.is_none() {
                    let path = match &state.config.latent_upscaler {
                        Some(p) => p.clone(),
                        None => crate::models::Resolver::new()
                            .repository("LBH-123-AI", "Minimax_h3_latent_Upscaler")
                            .find(crate::upscale::CHECKPOINT)?,
                    };
                    crate::trace::checkpoint("latent_upscaler", &path);
                    // SAFETY: Session's immutable checkpoint contract includes this model.
                    let mut model = unsafe { crate::upscale::Upscaler::open(path) }?;
                    model.set_weight_io(state.config.weight_io, &state.compiler)?;
                    state.upscaler = Some(model);
                }
                let (shape, video) = state.upscaler.as_ref().expect("opened").run(
                    &mut state.stream,
                    &state.compiler,
                    &mut state.prof,
                    &input.video,
                    shape,
                    settings,
                    progress,
                )?;
                Ok(crate::UpscaledLatents {
                    shape,
                    latents: Latents {
                        video,
                        audio: input.audio.clone(),
                    },
                })
            })();
            state.release_completed(false, false, false)?;
            result
        })
    }

    /// ER-SDE refinement of clean latents with fixed audio and unchanged reference conditioning.
    /// Keyframes must use the target grid. An explicit presentation retains RefMod/vision spans.
    #[allow(clippy::too_many_arguments)]
    pub fn refine(
        &mut self,
        ids: &[i32],
        presentation: Option<&crate::PreparedPresentation>,
        p: &DenoiseParams,
        initial: &Latents,
        settings: &crate::RefinementSettings,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
    ) -> Result<Latents> {
        let schedule = settings.schedule()?;
        let mut p = *p;
        p.steps = settings.steps.max(2);
        p.seed = settings.seed.unwrap_or(p.seed);
        let ids = presentation.map_or(ids, |v| v.ids());
        let shape = self.validate(ids, &p, Noise::default(), refs, kfs)?;
        if initial.video.len()
            != 24 * shape.latent_t as usize * shape.lat_h as usize * shape.lat_w as usize
            || initial.audio.len() != 64 * shape.audio_t as usize
        {
            return invalid("refinement latent lengths do not match target shape");
        }
        crate::error::finite_output("refine", "initial video", &initial.video)?;
        crate::error::finite_output("refine", "initial audio", &initial.audio)?;
        if self.options.turbo.is_some() || self.native.state()?.last_world {
            return invalid("refinement is not supported with Turbo or World");
        }
        if schedule.timesteps.is_empty() {
            return Ok(Latents {
                video: initial.video.clone(),
                audio: initial.audio.clone(),
            });
        }
        crate::trace::event("refinement_start", String::new);
        let result = self.scheduled(|state| {
            state.denoise_refinement(
                ids,
                &p,
                Noise::default(),
                refs,
                kfs,
                progress,
                presentation.map(|v| v.blocks()),
                None,
                Some((initial, settings)),
            )
        });
        crate::trace::event("refinement_finished", String::new);
        result
    }

    /// Decode into borrowed RGB8 storage. Invalid arguments leave output intact;
    /// a failure during execution can leave partially written temporal chunks.
    pub fn decode_video(&mut self, shape: &Shape, latents: &[f32], out: &mut [u8]) -> Result<()> {
        self.scheduled(|state| state.decode_video(shape, latents, out))
    }

    /// Encode a borrowed host clip into model-space latents.
    pub fn encode_video(&mut self, clip: Clip<'_>) -> Result<(Vec<f32>, usize)> {
        self.scheduled(|state| state.encode_video(clip))
    }

    /// Decode model-space audio latents into borrowed host storage.
    pub fn decode_audio(
        &mut self,
        latents: &[f32],
        audio_t: usize,
        samples: &mut [f32],
    ) -> Result<()> {
        self.scheduled(|state| state.decode_audio(latents, audio_t, samples))
    }

    /// Encode borrowed host samples into model-space latents.
    pub fn encode_audio(&mut self, samples: &[f32], n: usize) -> Result<(Vec<f32>, usize)> {
        self.scheduled(|state| state.encode_audio(samples, n))
    }
}

impl State {
    unsafe fn new_in(
        config: Config,
        options: SessionOptions,
        context: &hrx::inference::ModelContext,
    ) -> Result<Self> {
        // An empty `kernel_sources` selects the sources embedded in this package. Compiled
        // artifacts go wherever HRX keeps them, which is one cache per user for every consumer.
        let compiler = Compiler::with_options(
            config.loom_library.clone(),
            config.kernel_sources.clone(),
            config.compiler.clone(),
        );
        let units = if options.residency == ResidencyPolicy::Budgeted {
            let manager = context
                .runtime()
                .memory_budget()
                .and_then(hrx::residency::MemoryBudget::manager)
                .ok_or_else(|| {
                    crate::Error::Invalid(
                        "budgeted residency requires a live shared residency manager".into(),
                    )
                })?;
            Some(residency::Units::new(&manager))
        } else {
            None
        };
        let stream = context.runtime().stream(
            config
                .compiler
                .sanitized()
                .then(|| config.compiler.sanitizer_runtime.clone()),
        )?;
        Ok(Self {
            image_dit: None,
            image_vae: None,
            stream,
            compiler,
            config,
            options,
            prof: Profile::from_env(),
            dit: None,
            te: None,
            vvae: None,
            avae: None,
            upscaler: None,
            last_world: false,
            units,
        })
    }

    /// Fence before dropping model owners and the graph executions they contain.
    fn release_completed(&mut self, encoder: bool, dit: bool, vaes: bool) -> Result<()> {
        if self.options.residency == ResidencyPolicy::Retain {
            return Ok(());
        }
        self.stream.synchronize()?;
        if let Some(units) = &mut self.units {
            units.upscaler.checkin(&mut self.upscaler);
            if encoder {
                units.te.checkin(&mut self.te);
            }
            if dit {
                units.dit.checkin(&mut self.dit);
                units.image_dit.checkin(&mut self.image_dit);
            }
            if vaes {
                units.image_vae.checkin(&mut self.image_vae);
                units.video.checkin(&mut self.vvae);
                units.audio.checkin(&mut self.avae);
            }
            return Ok(());
        }
        self.upscaler = None;
        if encoder {
            self.te = None;
        }
        if dit {
            self.image_dit = None;
            self.dit = None;
        }
        if vaes {
            self.image_vae = None;
            self.vvae = None;
            self.avae = None;
        }
        Ok(())
    }

    /// The stage timings gathered since the last call, and a reset.
    ///
    /// Empty unless `H3_PROFILE` is set, which is what turns on the synchronise around each launch.
    pub fn profile_report(&mut self) -> Option<String> {
        if !self.prof.on {
            return None;
        }
        let report = self.prof.report(0.01);
        self.prof.take();
        (!report.is_empty()).then_some(report)
    }

    fn dit(&mut self, references: bool) -> Result<&mut Dit> {
        let path = self.config.dit_checkpoint(references)?;
        if let Some(units) = &mut self.units {
            units.dit.checkout(&mut self.dit)?;
        }
        if self.dit.as_ref().is_some_and(|dit| dit.path != path) {
            // The previous model's recorded graphs own its buffers. Fence before
            // replacing it, even when residency otherwise retains model owners.
            self.stream.synchronize()?;
            self.dit = None;
        }
        if self.dit.is_none() {
            crate::trace::checkpoint("dit", &path);
            // Safety: the caller's, taken at Session::new.
            let adapter = if let Some(preset) = self.options.turbo {
                let adapter_path = preset.resolve(false)?;
                crate::trace::checkpoint("adapter", &adapter_path);
                // Safety: session constructor also requires adapter cache files to remain immutable.
                Some(unsafe { crate::adapter::Adapter::open(&adapter_path) }?)
            } else {
                // Safety: custom adapters share the session's immutable-file contract.
                for lora in &self.config.loras {
                    if lora.strength != 0.0 {
                        crate::trace::checkpoint("lora", &lora.path);
                    }
                }
                unsafe { crate::adapter::Adapter::open_loras(&self.config.loras) }?
            };
            let mut dit = unsafe { Dit::open(&mut self.stream, &path) }?;
            if dit.is_image() {
                return invalid(
                    "video generation requires a video DiT; use generate_image for H3 Image",
                );
            }
            dit.set_weight_io(self.config.weight_io, &self.compiler)?;
            dit.set_attention_pattern(self.config.attention_pattern.clone());
            if let Some(adapter) = adapter {
                dit.set_adapter(adapter);
            }
            self.dit = Some(LoadedDit { path, model: dit });
        }
        Ok(&mut self.dit.as_mut().expect("opened above").model)
    }

    fn te(&mut self) -> Result<&mut TextEncoder> {
        if let Some(units) = &mut self.units {
            units.te.checkout(&mut self.te)?;
        }
        if self.te.is_none() {
            let path = checkpoint_path(&self.config.te, crate::models::TE)?;
            crate::trace::checkpoint("te", &path);
            // Safety: the caller's, taken at Session::new.
            let mut model = unsafe { TextEncoder::open(&mut self.stream, &path) }?;
            model.set_weight_io(self.config.weight_io, &self.compiler)?;
            self.te = Some(model);
        }
        Ok(self.te.as_mut().expect("opened above"))
    }

    fn vvae(&mut self) -> Result<&mut VideoVae> {
        if let Some(units) = &mut self.units {
            units.video.checkout(&mut self.vvae)?;
        }
        if self.vvae.is_none() {
            let path = checkpoint_path(&self.config.video_vae, crate::models::VIDEO_VAE)?;
            crate::trace::checkpoint("video_vae", &path);
            // Safety: the caller's, taken at Session::new.
            let mut model = unsafe { VideoVae::open(&mut self.stream, &path) }?;
            model.set_weight_io(self.config.weight_io, &self.compiler)?;
            self.vvae = Some(model);
        }
        Ok(self.vvae.as_mut().expect("opened above"))
    }

    fn avae(&mut self) -> Result<&mut AudioVae> {
        if let Some(units) = &mut self.units {
            units.audio.checkout(&mut self.avae)?;
        }
        if self.avae.is_none() {
            let path = checkpoint_path(&self.config.audio_vae, crate::models::AUDIO_VAE)?;
            crate::trace::checkpoint("audio_vae", &path);
            // Safety: the caller's, taken at Session::new.
            let mut model = unsafe { AudioVae::open(&mut self.stream, &path) }?;
            model.set_weight_io(self.config.weight_io, &self.compiler)?;
            self.avae = Some(model);
        }
        Ok(self.avae.as_mut().expect("opened above"))
    }

    /// Both checkpoints the prompt path needs, borrowed at once.
    fn prompt_pair(
        &mut self,
        references: bool,
    ) -> Result<(
        &mut hrx::Stream,
        &Compiler,
        &mut Profile,
        &mut Dit,
        &mut TextEncoder,
    )> {
        self.dit(references)?;
        self.te()?;
        let Self {
            stream,
            compiler,
            prof,
            dit,
            te,
            ..
        } = self;
        Ok((
            stream,
            compiler,
            prof,
            &mut dit.as_mut().expect("opened").model,
            te.as_mut().expect("opened"),
        ))
    }

    /// The refined text rows the blocks see, `[n][5376]`.
    ///
    /// `out` must hold at least that many floats; a longer one — a pooled buffer, say — is accepted
    /// and only the rows the request needs are written. Inputs are read from the caller's memory
    /// rather than copied, so `ids` and `out` must not overlap.
    pub fn text_in(&mut self, ids: &[i32], out: &mut [f32]) -> Result<()> {
        // checked before a checkpoint is opened: a bad request should cost nothing
        if ids.is_empty() {
            return invalid("ids must hold at least one token");
        }
        if out.len() < ids.len() * crate::model::HID {
            return invalid(format!(
                "text_in needs {} floats for {} tokens, {} given",
                ids.len() * crate::model::HID,
                ids.len(),
                out.len()
            ));
        }
        self.release_completed(false, false, true)?;
        let result = (|| {
            let (stream, c, prof, dit, te) = self.prompt_pair(false)?;
            dit.text_in(stream, c, prof, te, ids, &[])?;
            dit.read_rows(stream, ids.len(), out)
        })();
        self.release_completed(true, true, false)?;
        result
    }

    /// The whole denoising run.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        ids: &[i32],
        p: &DenoiseParams,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
        visuals: Option<&[crate::media_context::VisualBlock]>,
        world: Option<&crate::WorldRequest>,
    ) -> Result<Latents> {
        self.denoise_refinement(ids, p, noise, refs, kfs, progress, visuals, world, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn denoise_refinement(
        &mut self,
        ids: &[i32],
        p: &DenoiseParams,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
        progress: Option<&mut dyn FnMut(usize, usize, f64) -> Control>,
        visuals: Option<&[crate::media_context::VisualBlock]>,
        world: Option<&crate::WorldRequest>,
        refinement: Option<(&Latents, &crate::RefinementSettings)>,
    ) -> Result<Latents> {
        self.last_world = world.is_some();
        // Everything cheap, before a checkpoint opens or a kernel compiles. This was written once,
        // lost in a refactor, and not missed — because the tests called the validators rather than
        // this path. There is a test below that calls `denoise` itself now.
        let sh = self.validate(ids, p, noise, refs, kfs)?;
        let _ = sh;
        // the attention width is the session's, set once at creation: the stack is built for it
        let qk_bits = self.config.attention.bits();
        let cache_policy = self.options.cache;
        self.release_completed(false, false, true)?;
        crate::trace::event("conditioning_start", String::new);
        let result = (|| {
            let (stream, c, prof, dit, te) = self.prompt_pair(!refs.is_empty())?;
            let prepared =
                dit.prepare_denoise(stream, c, prof, te, ids, p, refs, kfs, visuals, world)?;
            crate::trace::event("conditioning_ready", String::new);
            self.release_completed(true, false, false)?;
            crate::trace::event("encoder_released", || {
                format!(",\"released\":{}", self.te.is_none())
            });
            self.dit
                .as_mut()
                .expect("conditioning prepared")
                .model
                .sample_prepared(
                    &mut self.stream,
                    &self.compiler,
                    &mut self.prof,
                    prepared,
                    p,
                    qk_bits,
                    noise,
                    refs,
                    kfs,
                    progress,
                    cache_policy,
                    refinement,
                )
        })();
        // Cleanup also runs after cancellation or a failed preparation. A failed fence
        // retains owners so in-flight work cannot observe freed allocations.
        self.release_completed(true, true, false)?;
        crate::trace::event("denoise_finished", || {
            format!(
                ",\"success\":{},\"dit_released\":{}",
                result.is_ok(),
                self.dit.is_none()
            )
        });
        result
    }

    /// Every cheap property of a request, checked before anything expensive happens.
    ///
    /// Separate so it can be tested directly, and so a caller can ask whether a request is well
    /// formed without running it.
    pub fn validate(
        &self,
        ids: &[i32],
        p: &DenoiseParams,
        noise: Noise<'_>,
        refs: &[Reference<'_>],
        kfs: &[Keyframe<'_>],
    ) -> Result<Shape> {
        self.options
            .cache
            .validate(p.cache_threshold)
            .map_err(|e| crate::Error::Invalid(e.into()))?;
        if let Some(preset) = self.options.turbo {
            if (p.width, p.height, p.frames) != (1344, 768, 124)
                || !refs.is_empty()
                || kfs.len() > 1
                || kfs.iter().any(|k| k.frame_index != 0 || k.audio.is_some())
            {
                return invalid(
                    "768p Turbo supports 1344x768, 124 frames, and at most one first-frame image",
                );
            }
            if p.steps != preset.evaluations() + 1
                || p.scheduler != crate::Scheduler::Uniform
                || p.sampler != crate::Sampler::Euler
                || p.video_shift != 6.0
                || p.audio_shift != 3.0
            {
                return invalid("Turbo requires its trained evaluation count, Euler, and video/audio shifts 6/3");
            }
            if self.config.dit.is_some()
                || self.config.attention != crate::Attention::I8
                || p.cache_threshold > 0.0
                || self.options.cache != crate::CachePolicy::Off
            {
                return invalid(
                    "Turbo requires the default quantized base, i8 attention, and cache off",
                );
            }
        }
        if ids.is_empty() {
            return invalid("ids must hold at least one token");
        }
        let Some(sh) = shape_for(p.height, p.width, p.frames) else {
            return invalid(format!(
                "no shape for {}x{} at {} frames",
                p.height, p.width, p.frames
            ));
        };
        crate::sampling::validate(p)?;
        self.config
            .attention_pattern
            .validate(self.config.attention)?;
        if matches!(
            self.config.attention_pattern,
            crate::AttentionPattern::Vsa(_)
        ) && (self.options.turbo.is_some()
            || p.cache_threshold > 0.0
            || matches!(self.options.cache, crate::CachePolicy::Conservative(_)))
        {
            return invalid(
                "VSA requires Turbo off and residual cache reuse off (observe is allowed)",
            );
        }
        if !(2..=1000).contains(&p.steps) {
            return invalid(format!("steps must be 2..1000, not {}", p.steps));
        }
        let video = crate::model::LATENT_CH
            * (sh.latent_t as usize)
            * (sh.lat_h as usize)
            * (sh.lat_w as usize);
        let audio = 2 * crate::avae::AUDIO_CH * sh.audio_t as usize;
        if let Some(z) = noise.video {
            if z.len() < video {
                return invalid(format!(
                    "video noise needs {video} floats, {} given",
                    z.len()
                ));
            }
        }
        if let Some(z) = noise.audio {
            if z.len() < audio {
                return invalid(format!(
                    "audio noise needs {audio} floats, {} given",
                    z.len()
                ));
            }
        }
        for (i, r) in refs.iter().enumerate() {
            r.check(i)?;
        }
        for (i, k) in kfs.iter().enumerate() {
            k.check(i, sh.lat_h, sh.lat_w)?;
        }
        Ok(sh)
    }

    /// The vision tower over one image.
    pub fn vision_embed(
        &mut self,
        pixels: &[f32],
        height: usize,
        width: usize,
    ) -> Result<crate::vision::Embedding> {
        self.release_completed(false, true, true)?;
        self.te()?;
        let Self {
            stream,
            compiler,
            prof,
            te,
            ..
        } = self;
        let te = te.as_ref().expect("opened");
        let result =
            crate::vision::embed(stream, compiler, prof, te.weights(), pixels, height, width);
        self.release_completed(true, false, false)?;
        result
    }

    /// Model-space latents to `[frames][height][width][3]` RGB8.
    ///
    /// Arguments are checked before anything is written, so an [`crate::Error::Invalid`] leaves `out` as it
    /// was. A failure raised once the decode is under way — a device error, or a cancelled run —
    /// can leave it *partly* written, because the decoder commits each temporal chunk as it
    /// finishes rather than staging a whole clip. Read `out` only after this returns `Ok`.
    ///
    /// `latents` and `out` must not overlap.
    pub fn decode_video(&mut self, shape: &Shape, latents: &[f32], out: &mut [u8]) -> Result<()> {
        self.release_completed(true, true, false)?;
        crate::trace::event("video_decode_start", String::new);
        self.vvae()?;
        let Self {
            stream,
            compiler,
            prof,
            vvae,
            ..
        } = self;
        let result = vvae
            .as_mut()
            .expect("opened")
            .decode_video(stream, compiler, prof, shape, latents, out);
        self.release_completed(false, false, true)?;
        crate::trace::event("video_decode_finished", || {
            format!(",\"success\":{}", result.is_ok())
        });
        result
    }

    pub fn encode_video(&mut self, clip: Clip<'_>) -> Result<(Vec<f32>, usize)> {
        self.release_completed(true, true, false)?;
        self.vvae()?;
        let Self {
            stream,
            compiler,
            prof,
            vvae,
            ..
        } = self;
        let result = vvae
            .as_mut()
            .expect("opened")
            .encode_video(stream, compiler, prof, clip);
        self.release_completed(false, false, true)?;
        result
    }

    pub fn decode_audio(
        &mut self,
        latents: &[f32],
        audio_t: usize,
        samples: &mut [f32],
    ) -> Result<()> {
        self.release_completed(true, true, false)?;
        crate::trace::event("audio_decode_start", String::new);
        self.avae()?;
        let Self {
            stream,
            compiler,
            prof,
            avae,
            ..
        } = self;
        let result = avae
            .as_mut()
            .expect("opened")
            .decode(stream, compiler, prof, latents, audio_t, samples);
        self.release_completed(false, false, true)?;
        crate::trace::event("audio_decode_finished", || {
            format!(",\"success\":{}", result.is_ok())
        });
        result
    }

    pub fn encode_audio(&mut self, samples: &[f32], n: usize) -> Result<(Vec<f32>, usize)> {
        self.release_completed(true, true, false)?;
        self.avae()?;
        let Self {
            stream,
            compiler,
            prof,
            avae,
            ..
        } = self;
        let result = avae
            .as_mut()
            .expect("opened")
            .encode(stream, compiler, prof, samples, n);
        self.release_completed(false, false, true)?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "requires native GPU")]
    fn cooperative_stage_serves_tracked_work_and_recovers_after_callback_panic() {
        let context = hrx::inference::ModelContext::new(Default::default()).unwrap();
        // SAFETY: this fixture never opens or changes checkpoint files.
        let mut session =
            unsafe { Session::new_in(Config::default(), SessionOptions::default(), &context) }
                .unwrap();
        let output = context
            .runtime()
            .allocate(64, hrx::execution::MemoryPlacement::HostVisible)
            .unwrap();
        let mut graph = context.runtime().graph();
        graph.fill(output.view(), 0x5a).unwrap();
        let graph = graph.prepare().unwrap();
        for boundary in [false, true] {
            session
                .scheduled(|state| {
                    let done = graph.submit()?;
                    assert!(!done.is_complete(), "stage lost exclusive compute");
                    if boundary {
                        crate::scheduling::boundary(&mut state.stream)?;
                    } else {
                        crate::scheduling::yield_if_waiting(&mut state.stream)?;
                    }
                    assert!(done.is_complete());
                    assert_eq!(&*output.map_read()?, &[0x5a; 64]);
                    Ok(())
                })
                .unwrap();
        }
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            session.scheduled::<()>(|_| panic!("application callback"))
        }))
        .is_err());
        // The H3 scope must be gone, rather than using an expired stage handle.
        let mut other = context.runtime().stream(None).unwrap();
        crate::scheduling::boundary(&mut other).unwrap();
        session
            .scheduled(|state| {
                let done = graph.submit()?;
                crate::scheduling::boundary(&mut state.stream)?;
                assert!(done.is_complete());
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn existing_sessions_retain_models_by_default() {
        assert_eq!(SessionOptions::default().residency, ResidencyPolicy::Retain);
    }

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires gfx1151 and cached FL2VA/Ref2VA checkpoints"
    )]
    fn automatic_dit_selection_follows_requests_across_residency_policies() {
        let resolver = crate::models::Resolver::new();
        let base = resolver.find(crate::models::DIT_FL2VA).unwrap();
        let reference = resolver.find(crate::models::DIT_REF2VA).unwrap();
        let manager = hrx::residency::ResidencyManager::new(80 << 30).unwrap();
        let context = hrx::inference::ModelContext::new(hrx::execution::RuntimeOptions {
            memory_budget: Some(manager.budget()),
            ..Default::default()
        })
        .unwrap();
        for residency in [
            ResidencyPolicy::Retain,
            ResidencyPolicy::StageScoped,
            ResidencyPolicy::Budgeted,
        ] {
            for (explicit, base_weights) in
                [(None, false), (None, true), (Some(base.clone()), false)]
            {
                // Safety: cached checkpoints remain immutable throughout this test.
                let mut session = unsafe {
                    Session::new_in(
                        Config {
                            image_dit: None,
                            image_vae: None,
                            dit: explicit.clone(),
                            base_weights,
                            ..Default::default()
                        },
                        SessionOptions {
                            residency,
                            ..Default::default()
                        },
                        &context,
                    )
                }
                .unwrap();
                for references in [false, true, true, false] {
                    session
                        .scheduled(|state| {
                            state.dit(references)?;
                            let expected = if references && explicit.is_none() && !base_weights {
                                &reference
                            } else {
                                &base
                            };
                            assert_eq!(
                                &state.dit.as_ref().unwrap().path,
                                expected,
                                "{residency:?}, references={references}, explicit={explicit:?}"
                            );
                            state.release_completed(false, true, false)
                        })
                        .unwrap();
                }
            }
        }
        assert_eq!(manager.statistics().resources, 0);
    }

    #[test]
    fn budgeted_residency_requires_a_manager_before_opening_hardware() {
        let context = hrx::inference::ModelContext::new(Default::default()).unwrap();
        // SAFETY: the missing budget is rejected before any checkpoint is mapped.
        let result = unsafe {
            Session::new_in(
                Config::default(),
                SessionOptions {
                    residency: ResidencyPolicy::Budgeted,
                    ..Default::default()
                },
                &context,
            )
        };
        assert!(matches!(result, Err(crate::Error::Invalid(_))));
    }

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires an idle gfx1151 and the DiT/text encoder checkpoints"
    )]
    fn stage_scoped_denoise_releases_models_and_recovers_after_cancellation() {
        let ids = crate::Tokenizer::new()
            .unwrap()
            .encode("a red fox in snow")
            .unwrap();
        let p = DenoiseParams {
            height: 256,
            width: 256,
            frames: 5,
            steps: 4,
            sampler: crate::Sampler::ResMultistep,
            seed: 7,
            ..DenoiseParams::default()
        };
        let config = match std::env::var_os("H3_QUALIFICATION_SNAPSHOT") {
            Some(snapshot) => {
                let snapshot = std::path::PathBuf::from(snapshot);
                Config {
                    image_dit: None,
                    image_vae: None,
                    dit: Some(snapshot.join(crate::models::DIT_FL2VA)),
                    te: Some(snapshot.join(crate::models::TE)),
                    video_vae: Some(snapshot.join(crate::models::VIDEO_VAE)),
                    audio_vae: Some(snapshot.join(crate::models::AUDIO_VAE)),
                    ..Config::default()
                }
            }
            None => Config::default(),
        };
        let residency = hrx::residency::ResidencyManager::new(80 << 30).unwrap();
        let context = hrx::inference::ModelContext::new(hrx::execution::RuntimeOptions {
            memory_budget: Some(residency.budget()),
            ..Default::default()
        })
        .unwrap();
        // Safety: the fixture never modifies checkpoint files.
        let mut session =
            unsafe { Session::new_in(config, SessionOptions::default(), &context) }.unwrap();
        let expected = session
            .denoise(&ids, &p, Noise::default(), &[], &[], None)
            .unwrap();
        assert!(
            session.native.state().unwrap().te.is_some()
                && session.native.state().unwrap().dit.is_some()
        );
        let retained = residency.statistics().reserved_bytes;
        assert!(retained > 1 << 30);
        // Cancellation leaves retained solver buffers in place; a new request
        // must overwrite latents and restart without consuming stale history.
        let cancelled = session.denoise(
            &ids,
            &p,
            Noise::default(),
            &[],
            &[],
            Some(&mut |_, _, _| Control::Cancel),
        );
        assert!(matches!(cancelled, Err(crate::Error::Cancelled)));
        let restarted = session
            .denoise(&ids, &p, Noise::default(), &[], &[], None)
            .unwrap();
        assert_eq!(
            crate::vvae::as_bytes(&restarted.video),
            crate::vvae::as_bytes(&expected.video)
        );
        assert_eq!(
            crate::vvae::as_bytes(&restarted.audio),
            crate::vvae::as_bytes(&expected.audio)
        );
        session
            .scheduled(|state| {
                state.options.residency = ResidencyPolicy::StageScoped;
                state.release_completed(true, true, true)
            })
            .unwrap();
        assert!(residency.statistics().reserved_bytes < retained);
        for cancel in [true, false] {
            let result = session.denoise(
                &ids,
                &p,
                Noise::default(),
                &[],
                &[],
                Some(&mut |_, _, _| {
                    if cancel {
                        Control::Cancel
                    } else {
                        Control::Continue
                    }
                }),
            );
            let state = session.native.state().unwrap();
            assert!(state.te.is_none() && state.dit.is_none());
            assert!(state.vvae.is_none() && state.avae.is_none());
            assert!(
                residency.statistics().reserved_bytes < 256 << 20,
                "only the bounded native staging cache may survive a completed stage"
            );
            if cancel {
                assert!(matches!(result, Err(crate::Error::Cancelled)));
            } else {
                let actual = result.unwrap();
                assert_eq!(
                    crate::vvae::as_bytes(&actual.video),
                    crate::vvae::as_bytes(&expected.video)
                );
                assert_eq!(
                    crate::vvae::as_bytes(&actual.audio),
                    crate::vvae::as_bytes(&expected.audio)
                );
            }
        }
        drop(session);
        assert_eq!(residency.statistics().reserved_bytes, 0);
    }

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires an idle gfx1151 and the DiT/text encoder checkpoints"
    )]
    fn observing_and_forcing_full_cache_evaluations_preserve_the_trajectory() {
        use crate::{CachePolicy, CacheThresholds};
        let ids = crate::Tokenizer::new()
            .unwrap()
            .encode("a fox running through snow")
            .unwrap();
        let p = DenoiseParams {
            height: 256,
            width: 256,
            frames: 22,
            steps: 6,
            seed: 7,
            ..DenoiseParams::default()
        };
        // Safety: the fixture never modifies checkpoint files.
        let mut session = unsafe { Session::new(Config::default()) }.unwrap();
        let expected = session
            .denoise(&ids, &p, Noise::default(), &[], &[], None)
            .unwrap();
        // Five evaluations include one eligible interior skip. A very small threshold
        // forces its suffix to run, exercising the split graph and metric reductions.
        for policy in [
            CachePolicy::Observe,
            CachePolicy::Conservative(CacheThresholds {
                conditioning: f32::MIN_POSITIVE,
                audio: f32::MIN_POSITIVE,
                video: f32::MIN_POSITIVE,
            }),
        ] {
            session
                .scheduled(|state| {
                    state.options.cache = policy;
                    Ok(())
                })
                .unwrap();
            let actual = session
                .denoise(&ids, &p, Noise::default(), &[], &[], None)
                .unwrap();
            assert_eq!(
                crate::vvae::as_bytes(&actual.video),
                crate::vvae::as_bytes(&expected.video)
            );
            assert_eq!(
                crate::vvae::as_bytes(&actual.audio),
                crate::vvae::as_bytes(&expected.audio)
            );
        }
        // The legacy scalar maps to the hardened policy. Its old digest intentionally
        // no longer applies: evaluation one and consecutive suffix skips are forbidden.
        session
            .scheduled(|state| {
                state.options.cache = CachePolicy::Off;
                Ok(())
            })
            .unwrap();
        let cached = session
            .denoise(
                &ids,
                &DenoiseParams {
                    cache_threshold: f32::MAX,
                    ..p
                },
                Noise::default(),
                &[],
                &[],
                None,
            )
            .unwrap();
        assert!(cached
            .video
            .iter()
            .chain(&cached.audio)
            .all(|v| v.is_finite()));
        assert_ne!(
            crate::vvae::as_bytes(&cached.video),
            crate::vvae::as_bytes(&expected.video)
        );
    }

    #[test]
    fn default_checkpoints_reuse_the_standard_hub_cache() {
        const CHILD: &str = "H3_TEST_CACHED_CHECKPOINT";
        if let Some(expected) = std::env::var_os(CHILD) {
            let config = Config::default();
            let expected = std::path::PathBuf::from(expected);
            assert_eq!(
                checkpoint_path(&config.video_vae, crate::models::VIDEO_VAE).unwrap(),
                expected
            );
            // A caller's explicit file must still win over a cached checkpoint.
            let explicit = expected.with_file_name("explicit.safetensors");
            assert_eq!(
                checkpoint_path(&Some(explicit.clone()), crate::models::VIDEO_VAE).unwrap(),
                explicit
            );
            let snapshot = expected.parent().unwrap().parent().unwrap();
            for base_weights in [false, true] {
                for references in [false, true] {
                    let config = Config {
                        base_weights,
                        ..Default::default()
                    };
                    let relative = if references && !base_weights {
                        crate::models::DIT_REF2VA
                    } else {
                        crate::models::DIT_FL2VA
                    };
                    assert_eq!(
                        config.dit_checkpoint(references).unwrap(),
                        snapshot.join(relative)
                    );
                    let config = Config {
                        dit: Some(explicit.clone()),
                        ..config
                    };
                    assert_eq!(config.dit_checkpoint(references).unwrap(), explicit);
                }
            }
            return;
        }

        // Isolate environment changes in subprocesses so parallel tests cannot race on them.
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("huggingface/hub");
        let repo = cache.join("models--Comfy-Org--MiniMax-H3");
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let checkpoint = repo
            .join("snapshots")
            .join(revision)
            .join(crate::models::VIDEO_VAE);
        std::fs::create_dir_all(checkpoint.parent().unwrap()).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), revision).unwrap();
        std::fs::write(&checkpoint, b"cached checkpoint fixture").unwrap();
        for relative in [crate::models::DIT_FL2VA, crate::models::DIT_REF2VA] {
            let dit = repo.join("snapshots").join(revision).join(relative);
            std::fs::create_dir_all(dit.parent().unwrap()).unwrap();
            std::fs::write(dit, b"cached checkpoint fixture").unwrap();
        }

        // The retired model-directory override must not shadow the Hub cache.
        let legacy = dir.path().join("legacy-models");
        let legacy_checkpoint = legacy.join(crate::models::VIDEO_VAE);
        std::fs::create_dir_all(legacy_checkpoint.parent().unwrap()).unwrap();
        std::fs::write(legacy_checkpoint, b"legacy checkpoint fixture").unwrap();

        for (variable, value) in [
            ("HF_HUB_CACHE", cache.clone()),
            ("HF_HOME", dir.path().join("huggingface")),
            ("XDG_CACHE_HOME", dir.path().to_path_buf()),
        ] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "session::tests::default_checkpoints_reuse_the_standard_hub_cache",
                    "--nocapture",
                ])
                .env("H3_MODELS", &legacy)
                .env_remove("HF_HUB_CACHE")
                .env_remove("HUGGINGFACE_HUB_CACHE")
                .env_remove("HF_HOME")
                .env_remove("XDG_CACHE_HOME")
                .env("HF_ENDPOINT", "http://127.0.0.1:1")
                .env(variable, value)
                .env(CHILD, &checkpoint)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{variable}: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
    use crate::dit::{Keyframe, LatentGrid, Reference};
    use crate::vvae::Clip;

    fn config(attention: crate::dit::Attention) -> Config {
        Config {
            image_dit: None,
            image_vae: None,
            weight_io: Default::default(),
            loras: Vec::new(),
            dit: None,
            base_weights: false,
            te: None,
            video_vae: None,
            audio_vae: None,
            latent_upscaler: None,
            kernel_sources: "kernels".into(),
            loom_library: None,
            compiler: Default::default(),
            attention,
            attention_pattern: Default::default(),
        }
    }

    #[test]
    fn a_clip_must_match_the_buffer_it_names() {
        let pixels = vec![0.0f32; 2 * 32 * 32 * 3];
        let ok = Clip {
            pixels: &pixels,
            frames: 2,
            height: 32,
            width: 32,
        };
        assert!(ok.check().is_ok());
        // no frames at all: this reached a temporal underflow inside the encoder
        assert!(Clip { frames: 0, ..ok }.check().is_err());
        assert!(Clip { height: 0, ..ok }.check().is_err());
        // a shape the buffer cannot cover
        assert!(Clip { frames: 3, ..ok }.check().is_err());
        assert!(Clip {
            height: 64,
            width: 64,
            ..ok
        }
        .check()
        .is_err());
        // and one that is not a whole number of patches
        assert!(Clip { height: 40, ..ok }.check().is_err());
    }

    #[test]
    fn a_reference_must_match_the_buffers_it_names() {
        let z = vec![0.0f32; crate::model::LATENT_CH * 4 * 4];
        let grid = LatentGrid {
            frames: 1,
            height: 4,
            width: 4,
        };
        assert!(Reference::Image {
            latents: &z,
            grid,
            presented: None
        }
        .check(0)
        .is_ok());
        // latents that do not cover the grid claimed
        assert!(Reference::Image {
            latents: &z,
            grid: LatentGrid { height: 8, ..grid },
            presented: None
        }
        .check(0)
        .is_err());
        // an audio reference whose latents are short of its frame count
        assert!(Reference::Audio {
            latents: &z,
            frames: 10_000
        }
        .check(0)
        .is_err());
        // A video reference with a soundtrack is expressible; an image with one is not, and an audio
        // reference carrying video latents is not either. Those were the combinations a kind tag with
        // optional fields allowed.
        assert!(Reference::Video {
            latents: &z,
            grid,
            audio: None
        }
        .check(0)
        .is_ok());
    }

    #[test]
    fn a_keyframe_must_sit_on_the_generations_grid() {
        let z = vec![0.0f32; crate::model::LATENT_CH * 16 * 16];
        let kf = Keyframe {
            frame_index: 0,
            latents: &z,
            presented: None,
            audio: None,
        };
        assert!(kf.check(0, 16, 16).is_ok());
        assert!(
            kf.check(0, 32, 32).is_err(),
            "a larger grid needs more latents"
        );
        assert!(kf.check(0, 0, 16).is_err(), "an empty grid is not a grid");
    }

    #[test]
    fn only_the_three_attention_widths_exist() {
        use crate::dit::Attention;
        // the type is the check now: a width that has no kernels cannot be named
        for bad in [0usize, 1, 2, 7, 9, 32] {
            assert_eq!(Attention::from_bits(bad), None, "{bad} bits");
        }
        for (bits, want) in [(16, Attention::F16), (8, Attention::I8), (4, Attention::I4)] {
            assert_eq!(Attention::from_bits(bits), Some(want));
            assert_eq!(want.bits(), bits);
        }
        assert_eq!(Attention::default(), Attention::I8);
        let _ = config(Attention::F16);
    }
}
