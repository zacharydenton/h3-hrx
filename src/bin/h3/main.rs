//! `h3`: the MiniMax H3 pipeline from the shell, powered by Loom and HRX.
//!
//! ```text
//! h3 [ref1.jpg ref2.png voice.wav ...] [-p "prompt"] [options] < prompt
//! ```
//!
//! Positional files are references by extension: images are presented as `<Picture i>` and encoded by the
//! video VAE's encoder, audio as `<Audio j>` through the audio VAE's encoder. The prompt is read from stdin
//! unless `-p` is given; `docs/prompting.md` is the format the model expects. ffmpeg decodes the inputs and
//! muxes the output.
//!
//! The CLI owns a Rust `Session`; application adapters call that same API.
mod image;
mod media;
mod prompting;
mod refmod_sources;
mod refmods;
mod world_session;

use h3_hrx::resize;

mod runtime;

use h3_hrx::{
    Attention as Attn16, Clip, Config, DenoiseParams, Keyframe, LatentGrid, Noise, Presented,
    Reference, Sampler as Sampler16, Session, Tokenizer,
};

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// Usage errors follow clap (2); runtime failures exit 1.
const EXIT_USAGE: u8 = 2;

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum Attn {
    F16,
    I8,
    I4,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum Sampler {
    /// ComfyUI's stock workflow sampler; the underscore spelling is the documented one
    #[value(name = "res_multistep", alias = "res-multistep")]
    ResMultistep,
    Euler,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum Residency {
    StageScoped,
    Retain,
    Budgeted,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum Preset {
    Base,
    #[value(name = "fasth3")]
    FastH3,
    #[value(name = "turbo-768p-4")]
    TurboFour,
    #[value(name = "turbo-768p-8")]
    TurboEight,
}

impl Preset {
    fn turbo(self) -> Option<h3_hrx::adapter::TurboPreset> {
        match self {
            Self::Base | Self::FastH3 => None,
            Self::TurboFour => Some(h3_hrx::adapter::TurboPreset::Four),
            Self::TurboEight => Some(h3_hrx::adapter::TurboPreset::Eight),
        }
    }
}

#[derive(Parser)]
#[command(
    name = "h3",
    version,
    about = "MiniMax H3 image, video and audio generation on AMD Strix Halo, powered by Loom and HRX",
    disable_help_subcommand = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    generation: GenerationArgs,
}
impl std::ops::Deref for Cli {
    type Target = GenerationArgs;
    fn deref(&self) -> &Self::Target {
        &self.generation
    }
}
impl std::ops::DerefMut for Cli {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.generation
    }
}
#[derive(clap::Args)]
struct GenerationArgs {
    #[command(flatten)]
    runtime: runtime::RuntimeArgs,
    /// Learned 3D latent upscale followed by reference-conditioned ER-SDE refinement
    #[arg(long)]
    upscale: bool,
    #[arg(long, requires = "upscale")]
    upscale_model: Option<PathBuf>,
    #[arg(long, requires="upscale", conflicts_with_all=["upscale_megapixels","upscale_width","upscale_height"])]
    upscale_scale: Option<f64>,
    /// Target size in 1024² pixels (default 1.2)
    #[arg(long, requires="upscale", conflicts_with_all=["upscale_scale","upscale_width","upscale_height"])]
    upscale_megapixels: Option<f64>,
    #[arg(long, requires_all=["upscale","upscale_height"])]
    upscale_width: Option<i32>,
    #[arg(long, requires_all=["upscale","upscale_width"])]
    upscale_height: Option<i32>,
    #[arg(long, default_value_t = 4)]
    upscale_steps: usize,
    #[arg(long, default_value_t = 0.4)]
    upscale_denoise: f64,
    #[arg(long, requires = "upscale")]
    upscale_seed: Option<u64>,
    #[arg(long, requires = "upscale")]
    upscale_no_chunking: bool,
    #[arg(skip)]
    prompt_only: bool,
    /// Rewrite the instruction through the configured prompt endpoint
    #[arg(long)]
    generate_prompt: bool,
    /// Chat API prefix (otherwise H3_PROMPT_BASE_URL)
    #[arg(long)]
    prompt_base_url: Option<String>,
    /// Endpoint model (otherwise H3_PROMPT_MODEL)
    #[arg(long)]
    prompt_model: Option<String>,
    /// Endpoint supports image_url inputs, including sampled video frames
    #[arg(long)]
    prompt_images: bool,
    /// Endpoint supports input_audio WAV inputs
    #[arg(long)]
    prompt_audio: bool,
    /// Save final prompt and a companion .json provenance record
    #[arg(long, value_name = "FILE")]
    save_prompt: Option<PathBuf>,
    /// RefMod text/vision presentation (generated prompts require upstream)
    #[arg(long, value_enum)]
    refmod_presentation: Option<RefmodPresentation>,
    /// Reconstructed RefMod playback rate; stack timing is synthetic
    #[arg(long, default_value_t = 24.0)]
    reference_fps: f64,
    /// Host float-media budget for RefMod sources/reconstruction, excluding models and codecs
    #[arg(long, default_value_t = 1024)]
    refmod_media_budget_mib: usize,
    /// Include audio from a one-based positional video reference (repeatable)
    #[arg(long, value_name = "INDEX")]
    video_audio: Vec<usize>,
    /// Pre-encoded v4 reference or v5 visual/audio bundle (repeatable)
    #[arg(long = "refmod", value_name = "FILE")]
    refmods: Vec<PathBuf>,
    /// Original presentation media for a RefMod member; repeat for ordered stack images
    #[arg(long, value_name = "SLOT:MEMBER=PATH")]
    refmod_source: Vec<String>,
    /// Visual strength for a one-based refmod slot: INDEX=VALUE (0..1)
    #[arg(long, value_name = "INDEX=VALUE")]
    refmod_visual_strength: Vec<String>,
    /// Audio strength for a one-based refmod slot: INDEX=VALUE (0..1)
    #[arg(long, value_name = "INDEX=VALUE")]
    refmod_audio_strength: Vec<String>,
    /// Reference repetitions for a one-based slot: INDEX=COUNT
    #[arg(long, value_name = "INDEX=COUNT")]
    refmod_copies: Vec<String>,
    /// Limit effective refmod tokens after modality filtering and copies
    #[arg(long)]
    refmod_max_total_tokens: Option<usize>,
    /// Image, audio or video references, numbered independently as Picture, Audio and Video
    #[arg(value_name = "FILE")]
    files: Vec<PathBuf>,

    /// Generation preset (Turbo is experimental until qualification completes)
    #[arg(long, value_enum, default_value = "base")]
    preset: Preset,

    /// The prompt (otherwise read from stdin)
    #[arg(short = 'p', value_name = "TEXT", allow_hyphen_values = true)]
    prompt: Option<String>,

    /// fl2va keyframe: the generated clip starts from this image
    #[arg(long, value_name = "IMG")]
    first_frame: Option<PathBuf>,

    /// Last keyframe (use the first image again to request a loop)
    #[arg(long, value_name = "IMG", requires = "first_frame")]
    last_frame: Option<PathBuf>,

    /// H3 LoRA checkpoint; repeat to combine adapters
    #[arg(long = "lora", value_name = "FILE")]
    loras: Vec<PathBuf>,

    /// Signed strength for a one-based LoRA slot: INDEX=VALUE (default 1)
    #[arg(long, value_name = "INDEX=VALUE")]
    lora_strength: Vec<String>,

    /// Output clip; `<out>.wav` is kept next to it
    #[arg(long, default_value = "h3_out.mp4", value_name = "CLIP")]
    out: PathBuf,

    /// Frame count (base default: 124)
    #[arg(long, value_parser = clap::value_parser!(i32).range(1..=1 << 20))]
    frames: Option<i32>,

    /// Sigma grid points; one fewer model evaluations (base default: 31)
    #[arg(long, value_parser = clap::value_parser!(i32).range(2..=1000))]
    steps: Option<i32>,

    /// Number of model evaluations (one fewer than legacy --steps)
    #[arg(long, conflicts_with = "steps", value_parser = clap::value_parser!(i32).range(1..=999))]
    evaluations: Option<i32>,

    /// Sigma schedule (FastH3: simple; base: uniform)
    #[arg(long, value_parser = ["uniform", "simple"])]
    scheduler: Option<String>,

    #[arg(long)]
    video_shift: Option<f64>,
    #[arg(long)]
    audio_shift: Option<f64>,

    /// Output width (base default: 864)
    #[arg(long, value_parser = clap::value_parser!(i32).range(32..=8192))]
    width: Option<i32>,

    /// Output height (base default: 480)
    #[arg(long, value_parser = clap::value_parser!(i32).range(32..=8192))]
    height: Option<i32>,

    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// The DiT attention's QK^T operands (i8 is the parity path)
    #[arg(long, value_enum, default_value = "i8")]
    attn: Attn,

    /// Dense attention or VSA cube routing; independent of --attn precision
    #[arg(long, value_parser = ["dense", "vsa"], default_value = "dense")]
    attention_pattern: String,
    #[arg(long)]
    vsa_keep_percent: Option<f64>,
    #[arg(long)]
    vsa_start: Option<f64>,
    #[arg(long)]
    vsa_end: Option<f64>,
    #[arg(long)]
    vsa_min_tokens: Option<usize>,
    /// Comma-separated global zero-based blocks that always run dense
    #[arg(long, value_delimiter = ',')]
    vsa_dense_blocks: Vec<usize>,

    /// Sampler (base default: res_multistep)
    #[arg(long, value_enum)]
    sampler: Option<Sampler>,

    /// Use only checkpoints already on disk; never download
    #[arg(long)]
    offline: bool,

    /// Release completed models, retain them, or cache idle units under a budget
    #[arg(long, value_enum, default_value = "stage-scoped")]
    residency: Residency,

    /// Shared native allocation ceiling in MiB (required for budgeted residency)
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    memory_budget_mib: Option<u64>,

    /// Record modality-specific cache changes while running every block
    #[arg(long, hide = true)]
    cache_observe: bool,

    /// Experimental conditioning/audio/video cache thresholds; requires quality calibration
    #[arg(long, hide = true, num_args = 3, conflicts_with = "cache_observe")]
    cache_thresholds: Vec<f32>,

    #[arg(long, value_name = "FILE")]
    dit: Option<PathBuf>,
    #[arg(long, value_name = "FILE")]
    te: Option<PathBuf>,
    #[arg(long, value_name = "FILE")]
    video_vae: Option<PathBuf>,
    #[arg(long, value_name = "FILE")]
    audio_vae: Option<PathBuf>,

    /// Optional developer source tree; defaults to embedded kernels
    #[arg(long, value_name = "DIR")]
    root: Option<PathBuf>,

    /// Denoise only, decode nothing
    #[arg(long)]
    no_decode: bool,

    /// Voice and sound only: skip the video decoder and write `<out>.wav` (use a 32x32 canvas)
    #[arg(long)]
    audio_only: bool,

    /// Write one frame as an image; any format ffmpeg writes by extension
    #[arg(long, value_name = "IMG")]
    still: Option<PathBuf>,

    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(i32).range(0..=1 << 20))]
    still_frame: i32,

    /// Write the raw latents as `<prefix>.video.f32` and `<prefix>.audio.f32`
    #[arg(long, value_name = "PREFIX")]
    latents: Option<PathBuf>,

    /// Use FL2VA for raw references and RefMods instead of Ref2VA
    #[arg(long)]
    base_weights: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum RefmodPresentation {
    Upstream,
    LatentOnly,
}

#[derive(clap::Args)]
struct WorldArgs {
    #[command(flatten)]
    generation: GenerationArgs,
    /// Held keyboard action for the whole clip
    #[arg(long, conflicts_with = "actions", required_unless_present = "actions")]
    action_preset: Option<String>,
    /// JSON array containing one array of held keys per output frame
    #[arg(long, conflicts_with = "action_preset")]
    actions: Option<PathBuf>,
    /// Released step-10000.safetensors (otherwise resolved through the Hub cache)
    #[arg(long)]
    world_adapter: Option<PathBuf>,
}

#[derive(clap::Subcommand)]
enum Command {
    /// Generate a still image with MiniMax H3 Image
    Image(Box<image::Args>),
    /// Generate prompt text only; shares generation inputs and shape options
    Prompt(Box<GenerationArgs>),
    /// H3-World action-controlled generation from a first frame
    World(Box<WorldArgs>),
    /// Continue an observation-conditioned world, with save/resume and turn-by-turn controls
    WorldSession(Box<world_session::Args>),
    /// Create or inspect portable encoded references
    Refmod {
        #[command(subcommand)]
        command: refmods::Command,
    },
}

fn lower_ext(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

fn is_image(e: &str) -> bool {
    matches!(
        e,
        "jpg" | "jpeg" | "png" | "webp" | "bmp" | "gif" | "tif" | "tiff"
    )
}

fn is_audio(e: &str) -> bool {
    matches!(e, "wav" | "mp3" | "flac" | "ogg" | "m4a" | "aac" | "opus")
}

/// The directory a path would be written into exists and is writable, checked before the long run begins.
fn dir_writable(path: &Path) -> bool {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    dir.metadata().map(|m| m.is_dir()).unwrap_or(false) && tempfile_probe(dir)
}

/// `access(dir, W_OK)` without libc: creating and removing a uniquely named entry.
///
/// Exclusive creation, and a fresh name if that collides. `File::create` on a predictable name would
/// truncate whatever is already there — and through a symlink, truncate somewhere else entirely — for
/// a probe whose whole purpose is to touch nothing.
fn tempfile_probe(dir: &Path) -> bool {
    for attempt in 0..8 {
        let probe = dir.join(format!(
            ".h3-write-probe-{}-{attempt}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        match std::fs::File::options()
            .write(true)
            .create_new(true)
            .open(&probe)
        {
            Ok(_) => {
                let _ = std::fs::remove_file(&probe);
                return true;
            }
            // taken: try another name rather than touching what is there
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return false,
        }
    }
    false
}

struct Image {
    pixels: Vec<f32>,
    w: i32,
    h: i32,
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            let help = matches!(
                e.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            );
            let _ = e.print();
            return if help {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(EXIT_USAGE)
            };
        }
    };
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("h3: {e:#}");
            ExitCode::from(if e.downcast_ref::<UsageError>().is_some() {
                EXIT_USAGE
            } else {
                1
            })
        }
    }
}

/// Marks the failures that are the caller's mistake rather than the run's, so they exit 2.
#[derive(Debug)]
struct UsageError(String);
impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for UsageError {}

macro_rules! usage {
    ($($arg:tt)*) => { return Err(UsageError(format!($($arg)*)).into()) };
}

fn cache_policy(cli: &Cli) -> Result<h3_hrx::CachePolicy> {
    use h3_hrx::{CachePolicy, CacheThresholds};
    let policy = match cli.cache_thresholds.as_slice() {
        [] if cli.cache_observe => CachePolicy::Observe,
        [] => CachePolicy::Off,
        &[conditioning, audio, video] => CachePolicy::Conservative(CacheThresholds {
            conditioning,
            audio,
            video,
        }),
        _ => usage!("pass three cache thresholds: conditioning audio video"),
    };
    if let Err(message) = policy.validate(0.0) {
        usage!("{message}");
    }
    Ok(policy)
}

fn memory_budget_bytes(cli: &Cli) -> Result<Option<usize>> {
    let Some(mib) = cli.memory_budget_mib else {
        if cli.residency == Residency::Budgeted {
            usage!("--residency budgeted requires --memory-budget-mib");
        }
        return Ok(None);
    };
    let Some(bytes) = usize::try_from(mib)
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
    else {
        usage!("--memory-budget-mib overflows the allocation address space");
    };
    Ok(Some(bytes))
}

fn attention_pattern(cli: &Cli) -> Result<h3_hrx::AttentionPattern> {
    let pattern = if cli.attention_pattern == "vsa" {
        h3_hrx::AttentionPattern::Vsa(h3_hrx::VsaOptions {
            keep_percent: cli.vsa_keep_percent.unwrap_or(10.0),
            start: cli.vsa_start.unwrap_or(0.2),
            end: cli.vsa_end.unwrap_or(1.0),
            min_tokens: cli.vsa_min_tokens.unwrap_or(12288),
            dense_blocks: cli.vsa_dense_blocks.clone(),
        })
    } else {
        if cli.vsa_keep_percent.is_some()
            || cli.vsa_start.is_some()
            || cli.vsa_end.is_some()
            || cli.vsa_min_tokens.is_some()
            || !cli.vsa_dense_blocks.is_empty()
        {
            usage!("VSA options require --attention-pattern vsa");
        }
        h3_hrx::AttentionPattern::Dense
    };
    pattern
        .validate(match cli.attn {
            Attn::F16 => h3_hrx::Attention::F16,
            Attn::I8 => h3_hrx::Attention::I8,
            Attn::I4 => h3_hrx::Attention::I4,
        })
        .map_err(|e| UsageError(e.to_string()))?;
    if matches!(pattern, h3_hrx::AttentionPattern::Vsa(_))
        && (cli.preset.turbo().is_some()
            || matches!(cache_policy(cli)?, h3_hrx::CachePolicy::Conservative(_)))
    {
        usage!("VSA requires Turbo off and residual cache reuse off");
    }
    Ok(pattern)
}

fn parameters(cli: &Cli) -> Result<DenoiseParams> {
    memory_budget_bytes(cli)?;
    attention_pattern(cli)?;
    let cache = cache_policy(cli)?;
    let mut params = DenoiseParams {
        width: cli.width.unwrap_or(864),
        height: cli.height.unwrap_or(480),
        frames: cli.frames.unwrap_or(124),
        steps: cli.steps.unwrap_or(31) as usize,
        seed: cli.seed,
        sampler: match cli.sampler.unwrap_or(Sampler::ResMultistep) {
            Sampler::Euler => Sampler16::Euler,
            Sampler::ResMultistep => Sampler16::ResMultistep,
        },
        ..DenoiseParams::default()
    };
    params = h3_hrx::SamplingOptions {
        preset: (cli.preset == Preset::FastH3).then_some(h3_hrx::SamplingPreset::FastH3),
        steps: cli.steps.map(|n| n as usize),
        evaluations: cli.evaluations.map(|n| n as usize),
        sampler: cli.sampler.map(|s| match s {
            Sampler::Euler => Sampler16::Euler,
            Sampler::ResMultistep => Sampler16::ResMultistep,
        }),
        scheduler: cli.scheduler.as_deref().map(|s| {
            if s == "simple" {
                h3_hrx::Scheduler::Simple
            } else {
                h3_hrx::Scheduler::Uniform
            }
        }),
        video_shift: cli.video_shift,
        audio_shift: cli.audio_shift,
    }
    .resolve(params, cli.dit.is_some())
    .map_err(|e| UsageError(e.to_string()))?;
    if let Some(preset) = cli.preset.turbo() {
        if cli
            .evaluations
            .is_some_and(|n| n as usize != preset.evaluations())
            || cli.scheduler.as_deref().is_some_and(|s| s != "uniform")
            || cli.video_shift.is_some_and(|s| s != 6.0)
            || cli.audio_shift.is_some_and(|s| s != 3.0)
        {
            usage!(
                "Turbo requires its trained evaluation count, uniform scheduling and shifts 6/3"
            );
        }
        for (name, given, expected) in [
            ("width", cli.width, 1344),
            ("height", cli.height, 768),
            ("frames", cli.frames, 124),
            ("steps", cli.steps, preset.evaluations() as i32 + 1),
        ] {
            if given.is_some_and(|v| v != expected) {
                usage!("Turbo requires --{name} {expected}");
            }
        }
        if cli.sampler.is_some_and(|s| s != Sampler::Euler)
            || cli.dit.is_some()
            || !cli.files.is_empty()
            || cli.last_frame.is_some()
            || cli.audio_only
            || cli.attn != Attn::I8
            || cache != h3_hrx::CachePolicy::Off
        {
            usage!("Turbo requires Euler, the default i8 base, cache off, and text or --first-frame conditioning");
        }
        preset.configure(&mut params);
    }
    Ok(params)
}

fn lora_options(cli: &Cli) -> Result<Vec<h3_hrx::adapter::Lora>> {
    let mut loras = cli
        .loras
        .iter()
        .map(|p| h3_hrx::adapter::Lora::new(p, 1.0))
        .collect::<Vec<_>>();
    for (i, strength) in refmods::indexed::<f32>(&cli.lora_strength, loras.len(), "lora-strength")?
    {
        if !strength.is_finite() {
            usage!("LoRA strength must be finite");
        }
        loras[i].strength = strength;
    }
    Ok(loras)
}

fn run(mut cli: Cli) -> Result<()> {
    let mut world_schedule = None;
    match cli.command.take() {
        Some(Command::Image(args)) => return image::run(*args),
        Some(Command::WorldSession(args)) => return world_session::run(*args),
        Some(Command::World(args)) => {
            let WorldArgs {
                generation,
                action_preset,
                actions,
                world_adapter,
            } = *args;
            cli.generation = generation;
            if cli.first_frame.is_none() || cli.prompt.as_ref().is_none_or(|p| p.trim().is_empty())
            {
                usage!("world requires --first-frame and -p with a static scene description");
            }
            if cli.last_frame.is_some()
                || !cli.files.is_empty()
                || !cli.refmods.is_empty()
                || cli.attention_pattern != "dense"
                || cli.preset != Preset::Base
                || cli.scheduler.as_deref().is_some_and(|s| s != "uniform")
                || cli.video_shift.is_some_and(|s| s != 12.0)
                || cli.audio_shift.is_some_and(|s| s != 3.0)
                || !cli.loras.is_empty()
                || !cli.lora_strength.is_empty()
                || cache_policy(&cli)? != h3_hrx::CachePolicy::Off
                || cli.sampler.is_some_and(|s| s != Sampler::Euler)
            {
                usage!("world supports one first frame and its released adapter, without references, Turbo, adapter composition or step caching");
            }
            cli.width = Some(cli.width.unwrap_or(832));
            cli.height = Some(cli.height.unwrap_or(480));
            cli.frames = Some(cli.frames.unwrap_or(124));
            cli.steps = Some(
                cli.steps
                    .unwrap_or_else(|| cli.evaluations.map_or(51, |n| n + 1)),
            );
            cli.evaluations = None;
            cli.sampler = Some(Sampler::Euler);
            cli.attn = Attn::F16;
            cli.refmod_presentation = Some(RefmodPresentation::Upstream);
            let frames = cli.frames.unwrap() as usize;
            let schedule = if let Some(path) = actions {
                h3_hrx::ActionSchedule::from_json(&std::fs::read_to_string(path)?)?
            } else {
                h3_hrx::ActionSchedule::preset(
                    action_preset.as_deref().unwrap_or("forward"),
                    frames,
                )?
            };
            schedule.sentences(frames)?;
            let adapter = match world_adapter {
                Some(path) => path,
                None => h3_hrx::models::Resolver::new()
                    .repository("DANNY621", "H3-World")
                    .revision(Some(h3_hrx::world::ADAPTER_REVISION.into()))
                    .offline(cli.offline)
                    .find(h3_hrx::world::ADAPTER_FILE)?,
            };
            unsafe { h3_hrx::adapter::validate_world(&adapter) }?;
            cli.loras.push(adapter);
            world_schedule = Some(schedule);
        }
        Some(Command::Refmod { command }) => return refmods::run(command),
        Some(Command::Prompt(args)) => {
            cli.generation = *args;
            cli.prompt_only = true;
            cli.generate_prompt = true;
        }
        None => {}
    }
    cli.runtime
        .options(None)
        .map_err(|error| UsageError(error.to_string()))?;
    let generator = prompting::generator(&cli)?;
    let upstream = cli.refmod_presentation == Some(RefmodPresentation::Upstream)
        || cli.generate_prompt
        || !cli.refmod_source.is_empty();
    if (cli.generate_prompt || !cli.refmod_source.is_empty())
        && cli.refmod_presentation == Some(RefmodPresentation::LatentOnly)
    {
        usage!(
            "generated prompts and original RefMod sources require --refmod-presentation upstream"
        );
    }
    if !cli.reference_fps.is_finite() || !(1.0..=120.0).contains(&cli.reference_fps) {
        usage!("--reference-fps must be 1..120");
    }
    let mut params = parameters(&cli)?;
    if cli.upscale && (world_schedule.is_some() || cli.preset.turbo().is_some() || cli.audio_only) {
        usage!("--upscale requires ordinary video generation without World or Turbo");
    }
    let upscale_settings = h3_hrx::UpscaleSettings {
        target: if let Some(scale) = cli.upscale_scale {
            h3_hrx::UpscaleTarget::Scale(scale)
        } else if let (Some(width), Some(height)) = (cli.upscale_width, cli.upscale_height) {
            h3_hrx::UpscaleTarget::Dimensions { width, height }
        } else {
            h3_hrx::UpscaleTarget::Megapixels(cli.upscale_megapixels.unwrap_or(1.2))
        },
        temporal_chunking: !cli.upscale_no_chunking,
    };
    let refinement_settings = h3_hrx::RefinementSettings {
        steps: cli.upscale_steps,
        denoise: cli.upscale_denoise,
        seed: cli.upscale_seed,
    };
    if cli.upscale {
        refinement_settings.validate()?;
    }
    let loras = lora_options(&cli)?;
    if cli.preset.turbo().is_some() && loras.iter().any(|l| l.strength != 0.0) {
        usage!("custom LoRAs cannot be combined with Turbo presets");
    }
    // Safety: as with model checkpoints, this CLI never changes adapter files.
    if let Some(adapter) = unsafe { h3_hrx::adapter::Adapter::open_loras(&loras) }? {
        eprintln!(
            "LoRAs: {} active projection branches",
            adapter.projections.len()
        );
    }
    let prepared_refmods = refmods::prepare(&cli)?;
    let refmod_sources = refmod_sources::parse(&cli, &prepared_refmods)?;
    let active_refmods = prepared_refmods.iter().any(|r| r.token_count() > 0);
    if active_refmods && cli.preset.turbo().is_some() {
        usage!("Turbo does not support active refmods");
    }
    let (mut image_files, mut audio_files, mut video_files) = (Vec::new(), Vec::new(), Vec::new());
    for f in &cli.files {
        let e = lower_ext(f);
        if is_image(&e) {
            image_files.push(f.clone());
        } else if is_audio(&e) {
            audio_files.push(f.clone());
        } else if matches!(e.as_str(), "mp4" | "mov" | "mkv" | "webm") {
            video_files.push(f.clone());
        } else {
            usage!(
                "{}: not an image, audio, or video file by extension",
                f.display()
            );
        }
    }

    if cli
        .video_audio
        .iter()
        .any(|i| *i == 0 || *i > video_files.len())
    {
        usage!("--video-audio must name a positional video reference (one-based)");
    }
    let mut prompt = match &cli.prompt {
        Some(p) => p.clone(),
        None => std::io::read_to_string(std::io::stdin())
            .context("cannot read the prompt from stdin")?,
    };
    while prompt.ends_with(['\n', '\r', ' ']) {
        prompt.pop();
    }
    if prompt.is_empty() {
        usage!("no prompt (give -p \"...\" or pipe it on stdin)");
    }

    if params.height % 32 != 0 || params.width % 32 != 0 {
        usage!("--width and --height must be multiples of 32");
    }
    if cli.audio_only && cli.still.is_some() {
        usage!("--audio-only decodes no frames; it cannot be combined with --still");
    }
    if cli.no_decode && (cli.still.is_some() || cli.audio_only) {
        usage!("--no-decode decodes nothing; it cannot be combined with --still or --audio-only");
    }

    let mut out = cli.out.clone();
    if lower_ext(&out) != "mp4" {
        out.set_extension("mp4");
    }
    let out_stem = out.with_extension("");
    let wav_path = out.with_extension("wav");
    if !cli.prompt_only && !cli.no_decode && !dir_writable(&out) {
        usage!(
            "cannot write {}: the directory is missing or not writable",
            out.display()
        );
    }
    if let Some(prefix) = &cli.latents {
        if !dir_writable(prefix) {
            usage!(
                "cannot write {}.video.f32: the directory is missing or not writable",
                prefix.display()
            );
        }
    }
    if let Some(still) = &cli.still {
        if !dir_writable(still) {
            usage!(
                "cannot write {}: the directory is missing or not writable",
                still.display()
            );
        }
    }

    // Preserve direct-generation checkpoint selection and its early download errors.
    // Prompt generation deliberately defers these heavyweight checkpoints until validation.
    let early_dit = if !cli.generate_prompt {
        let name = if (!image_files.is_empty()
            || !audio_files.is_empty()
            || !video_files.is_empty()
            || active_refmods)
            && !cli.base_weights
        {
            h3_hrx::models::DIT_REF2VA
        } else {
            h3_hrx::models::DIT_FL2VA
        };
        Some(match &cli.dit {
            Some(path) => path.clone(),
            None => h3_hrx::models::Resolver::new()
                .offline(cli.offline)
                .find(name)?,
        })
    } else {
        None
    };

    let mut shape = Session::shape_for(params.height, params.width, params.frames)
        .ok_or_else(|| UsageError("no such shape".into()))?;

    if cli.upscale {
        upscale_settings.output_shape(&shape)?;
    }

    // inputs first: they are cheap and they fail fast. The keyframe fills the canvas; references are
    // scaled to at most the canvas' pixel count on a 32-pixel grid.
    if cli.last_frame.is_some() && shape.frames <= 1 {
        usage!("--last-frame requires more than one output frame");
    }
    let mut keyframe_images = Vec::new();
    for (index, path) in [(0, &cli.first_frame), (shape.frames - 1, &cli.last_frame)] {
        if let Some(path) = path {
            let (rgb, w, h) = media::decode_image(path)
                .with_context(|| format!("cannot decode {}", path.display()))?;
            keyframe_images.push((
                index,
                Image {
                    pixels: if world_schedule.is_some() {
                        resize::world_first_frame(&rgb, w, h, params.width, params.height)
                    } else {
                        resize::pil_bilinear(&rgb, w, h, params.width, params.height)
                    },
                    w: params.width,
                    h: params.height,
                },
            ));
        }
    }
    let mut ref_images = Vec::new();
    for path in &image_files {
        let (rgb, w, h) = media::decode_image(path)
            .with_context(|| format!("cannot decode {}", path.display()))?;
        let (tw, th) = resize::fit(w, h, params.width, params.height);
        ref_images.push(Image {
            pixels: resize::pil_bilinear(&rgb, w, h, tw, th),
            w: tw,
            h: th,
        });
    }
    let mut ref_audio = Vec::new();
    for path in &audio_files {
        ref_audio.push(
            media::decode_audio(path)
                .with_context(|| format!("cannot decode {}", path.display()))?,
        );
    }

    let mut raw_videos = Vec::new();
    for (i, path) in video_files.iter().enumerate() {
        raw_videos.push(prompting::load_video(
            path,
            params.width,
            params.height,
            cli.video_audio.contains(&(i + 1)),
        )?);
    }
    let mut entries =
        prompting::raw_entries(&keyframe_images, &ref_images, &ref_audio, &raw_videos);
    if upstream && active_refmods {
        entries.extend(prompting::refmod_entries(
            &cli,
            &prepared_refmods,
            &refmod_sources,
        )?);
    }
    let tok = Tokenizer::new()?;
    let world = world_schedule
        .as_ref()
        .map(|schedule| h3_hrx::WorldRequest::new(&tok, schedule, params.frames as usize))
        .transpose()?;
    let mut prompt_shape = shape;
    if let Some(world) = &world {
        prompt_shape.text_rows_max = prompt_shape
            .text_rows_max
            .checked_sub(i32::try_from(world.token_count())?)
            .filter(|n| *n > 0)
            .context("actions exhaust the text token budget")?;
    }
    if let Some(generator) = generator {
        prompt = prompting::generate(
            generator,
            &cli,
            &entries,
            &prompt_shape,
            &prompt,
            world.is_some(),
        )?;
    } else if cli.save_prompt.is_some() {
        prompting::save(&cli, &prompt, serde_json::json!({"generated":false}))?;
    }
    let presentation = if upstream || !raw_videos.is_empty() {
        Some(
            h3_hrx::PreparedPresentation::new(&tok, &entries, &prompt, &shape)
                .map_err(|e| UsageError(e.to_string()))?,
        )
    } else {
        None
    };
    if cli.prompt_only {
        println!("{prompt}");
        return Ok(());
    }
    let ids = if let Some(p) = &presentation {
        p.ids().to_vec()
    } else {
        let mut p = h3_hrx::Presentation::new(&tok);
        for (_, image) in &keyframe_images {
            p.picture(image.w, image.h)?;
        }
        for image in &ref_images {
            p.picture(image.w, image.h)?;
        }
        for _ in &ref_audio {
            p.audio()?;
        }
        p.finish(&prompt, &shape)
            .map_err(|e| UsageError(e.to_string()))?
    };
    // Reuse the standard Hub cache before downloading missing checkpoints.
    // --offline stops at what is already on disk instead of downloading.
    let resolver = h3_hrx::models::Resolver::new().offline(cli.offline);
    let want_refs = !image_files.is_empty()
        || !audio_files.is_empty()
        || !raw_videos.is_empty()
        || active_refmods;
    let ref2va = want_refs && !cli.base_weights;
    let resolve = |explicit: &Option<PathBuf>, relative: &str| -> Result<PathBuf> {
        match explicit {
            Some(path) => Ok(path.clone()),
            None => Ok(resolver.find(relative)?),
        }
    };
    let dit = resolve(
        &early_dit.or_else(|| cli.dit.clone()),
        if ref2va {
            h3_hrx::models::DIT_REF2VA
        } else {
            h3_hrx::models::DIT_FL2VA
        },
    )?;
    let te = resolve(&cli.te, h3_hrx::models::TE)?;
    let video_vae = if cli.first_frame.is_some()
        || !image_files.is_empty()
        || !raw_videos.is_empty()
        || (!cli.no_decode && !cli.audio_only)
    {
        Some(resolve(&cli.video_vae, h3_hrx::models::VIDEO_VAE)?)
    } else {
        cli.video_vae.clone()
    };
    let audio_vae = if !audio_files.is_empty()
        || raw_videos.iter().any(|v| v.audio.is_some())
        || !cli.no_decode
    {
        Some(resolve(&cli.audio_vae, h3_hrx::models::AUDIO_VAE)?)
    } else {
        cli.audio_vae.clone()
    };
    if !dit.exists() {
        usage!("{} not found (README, Weights; --dit)", dit.display());
    }

    eprintln!(
        "{} frames at {}x{}; {} prompt tokens",
        shape.frames,
        params.width,
        params.height,
        ids.len()
    );

    // Installed binaries use their packaged kernel sources; --root opts into a working tree's
    // instead. Compiled artifacts always go to the one per-user HRX cache, whoever built them.
    let sources = cli
        .root
        .as_ref()
        .map(|root| root.join("kernels"))
        .unwrap_or_default();
    let loom_library = std::env::var_os("HRX_LOOM_LIBRARY").map(std::path::PathBuf::from);
    let config = Config {
        image_dit: None,
        image_vae: None,
        latent_upscaler: cli.upscale_model.clone(),
        base_weights: cli.base_weights,
        dit: if cli.preset.turbo().is_some() {
            None
        } else {
            Some(dit.clone())
        },
        te: Some(te),
        video_vae,
        audio_vae,
        loras,
        kernel_sources: sources,
        loom_library,
        compiler: cli.runtime.compiler(),
        weight_io: cli.runtime.weight_io(),
        attention_pattern: attention_pattern(&cli)?,
        attention: match cli.attn {
            Attn::F16 => Attn16::F16,
            Attn::I8 => Attn16::I8,
            Attn::I4 => Attn16::I4,
        },
    };

    let t0 = Instant::now();
    // Safety: the checkpoints are the files this command was pointed at, and it does not write to
    // them. A user who edits a checkpoint mid-run gets what the documentation says they get.
    let residency_manager = memory_budget_bytes(&cli)?
        .map(hrx::residency::ResidencyManager::new)
        .transpose()?;
    let context = hrx::inference::ModelContext::new(
        cli.runtime
            .options(residency_manager.as_ref().map(|manager| manager.budget()))?,
    )?;
    let mut session = unsafe {
        Session::new_in(
            config,
            h3_hrx::SessionOptions {
                residency: match cli.residency {
                    Residency::StageScoped => h3_hrx::ResidencyPolicy::StageScoped,
                    Residency::Retain => h3_hrx::ResidencyPolicy::Retain,
                    Residency::Budgeted => h3_hrx::ResidencyPolicy::Budgeted,
                },
                cache: cache_policy(&cli)?,
                turbo: cli.preset.turbo(),
            },
            &context,
        )
    }?;
    eprintln!(
        "session in {:.1} s ({}, {} attention)",
        t0.elapsed().as_secs_f64(),
        dit.file_name().unwrap_or_default().to_string_lossy(),
        match cli.attn {
            Attn::F16 => "f16",
            Attn::I8 => "i8",
            Attn::I4 => "i4",
        }
    );

    if let Some(preset) = cli.preset.turbo() {
        eprintln!(
            "experimental Turbo: {} Euler evaluations, video/audio shifts 6/3",
            preset.evaluations()
        );
    }

    // encoders: latents for the keyframe and the references, encoded before the run so a bad input
    // fails early. Each reference borrows its own latents, which live until the denoise returns.
    let (keyframe_latents, image_latents, audio_latents, video_latents) = encode_prompt_inputs(
        &mut session,
        &keyframe_images,
        &ref_images,
        &ref_audio,
        &raw_videos,
    )?;

    let keyframes: Vec<Keyframe<'_>> = keyframe_images
        .iter()
        .zip(keyframe_latents.iter())
        .map(|((index, k), z)| Keyframe {
            frame_index: *index,
            latents: z,
            presented: Some(Presented {
                pixels: &k.pixels,
                height: k.h as usize,
                width: k.w as usize,
            }),
            audio: None,
        })
        .collect();
    let mut refs: Vec<Reference<'_>> = ref_images
        .iter()
        .zip(image_latents.iter())
        .map(|(im, z)| Reference::Image {
            latents: z,
            grid: LatentGrid {
                frames: 1,
                height: (im.h / 16) as usize,
                width: (im.w / 16) as usize,
            },
            presented: Some(Presented {
                pixels: &im.pixels,
                height: im.h as usize,
                width: im.w as usize,
            }),
        })
        .collect();
    for (z, t) in &audio_latents {
        refs.push(Reference::Audio {
            latents: z,
            frames: *t,
        });
    }
    for (video, (z, t, audio)) in raw_videos.iter().zip(&video_latents) {
        refs.push(Reference::Video {
            latents: z,
            grid: LatentGrid {
                frames: *t,
                height: video.height / 16,
                width: video.width / 16,
            },
            audio: None,
        });
        if let Some((samples, t)) = audio {
            refs.push(Reference::Audio {
                latents: samples,
                frames: *t,
            });
        }
    }
    for prepared in &prepared_refmods {
        refs.extend(prepared.references());
    }

    let t0 = Instant::now();
    let trace = std::env::var_os("H3_STAGE_TRACE").is_some_and(|v| !v.is_empty() && v != "0");
    let mut show = |step: usize, steps: usize, seconds: f64| {
        if trace {
            eprintln!("  step {step}/{steps}  {seconds:5.1} s");
        } else {
            eprint!("\r  step {step}/{steps}  {seconds:5.1} s");
        }
        let _ = std::io::Write::flush(&mut std::io::stderr());
        h3_hrx::Control::Continue
    };
    let mut latents = if let Some(world) = &world {
        session.denoise_world(
            presentation.as_ref().expect("world presentation"),
            world,
            &params,
            Noise::default(),
            &keyframes[0],
            Some(&mut show),
        )?
    } else if let Some(presentation) = &presentation {
        session.denoise_presented(
            presentation,
            &params,
            Noise::default(),
            &refs,
            &keyframes,
            Some(&mut show),
        )?
    } else {
        session.denoise(
            &ids,
            &params,
            Noise::default(),
            &refs,
            &keyframes,
            Some(&mut show),
        )?
    };
    eprintln!();
    if let Some(world) = &world {
        let metadata = serde_json::json!({
            "upstream_revision": h3_hrx::world::UPSTREAM_REVISION,
            "adapter": cli.loras[0], "adapter_sha256": hrx::bundle::file_digest(&cli.loras[0])?, "adapter_source_revision": h3_hrx::world::ADAPTER_REVISION, "scene_prompt": prompt, "seed": params.seed,
            "frames": params.frames,"width":params.width,"height":params.height,"fps":24,
            "evaluations":params.steps-1,"sampler":"euler","video_shift":12,"audio_shift":3,
            "attention":"f16","action_sentences":world.sentences(),
            "frame_keys_bits":world_schedule.as_ref().unwrap().0.iter().map(|a|a.0).collect::<Vec<_>>()
        });
        std::fs::write(
            cli.out.with_extension("world.json"),
            serde_json::to_vec_pretty(&metadata)?,
        )?;
    }
    if cli.upscale {
        eprintln!("upscaling video latents");
        let upscaled =
            session.upscale_latents(&latents, &shape, &upscale_settings, Some(&mut show))?;
        eprintln!();
        shape = upscaled.shape;
        (params.width, params.height) = shape.size();
        let mut target_latents = Vec::new();
        for path in [&cli.first_frame, &cli.last_frame].into_iter().flatten() {
            let (pixels, w, h) = media::decode_image(path)?;
            let pixels = resize::pil_bilinear(&pixels, w, h, params.width, params.height);
            target_latents.push(
                session
                    .encode_video(Clip {
                        pixels: &pixels,
                        frames: 1,
                        height: params.height as usize,
                        width: params.width as usize,
                    })?
                    .0,
            );
        }
        // Keep the original presentation pixels and spans; only keyframe latent grids change.
        let target_keyframes = keyframes
            .iter()
            .zip(&target_latents)
            .map(|(kf, z)| Keyframe { latents: z, ..*kf })
            .collect::<Vec<_>>();
        eprintln!(
            "refining {}x{} with {} steps (audio fixed)",
            params.width, params.height, refinement_settings.steps
        );
        latents = session.refine(
            &ids,
            presentation.as_ref(),
            &params,
            &upscaled.latents,
            &refinement_settings,
            &refs,
            &target_keyframes,
            Some(&mut show),
        )?;
        eprintln!();
    }
    let (video, audio) = (latents.video, latents.audio);
    eprintln!("denoised in {:.1} s", t0.elapsed().as_secs_f64());
    cli.runtime.report_storage(&session)?;
    if let Some(report) = session.profile_report()? {
        eprintln!("  denoise stages ({report})");
    }

    if let Some(prefix) = &cli.latents {
        for (suffix, data) in [("video.f32", &video), ("audio.f32", &audio)] {
            // appended, not substituted: `with_extension` on `run.seed7` would drop `.seed7` and
            // write `run.video.f32`, so two different prefixes could name one file
            let mut name = prefix.clone().into_os_string();
            name.push(".");
            name.push(suffix);
            let path = PathBuf::from(name);
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&path, &bytes)
                .with_context(|| format!("cannot write {}", path.display()))?;
        }
        eprintln!(
            "wrote {p}.video.f32 and {p}.audio.f32",
            p = prefix.display()
        );
    }
    if cli.no_decode {
        return Ok(());
    }

    let t0 = Instant::now();
    let mut frames = vec![
        0u8;
        if cli.audio_only {
            0
        } else {
            shape.frames as usize * params.height as usize * params.width as usize * 3
        }
    ];
    if !cli.audio_only {
        session.decode_video(&shape, &video, &mut frames)?;
    }
    let mut samples = vec![0.0f32; shape.audio_samples()];
    session.decode_audio(&audio, shape.audio_t as usize, &mut samples)?;
    eprintln!("decoded in {:.1} s", t0.elapsed().as_secs_f64());
    cli.runtime.report_storage(&session)?;
    if let Some(report) = session.profile_report()? {
        eprintln!("  decode stages ({report})");
    }
    // the weights are released before muxing, which is where the memory is wanted
    drop(session);

    let n = shape.audio_t as u32 * 800;
    std::fs::write(&wav_path, media::wav_bytes(&samples, n))
        .with_context(|| format!("cannot write {}", wav_path.display()))?;

    if let Some(still) = &cli.still {
        let idx = (shape.frames - 1).min(cli.still_frame) as usize;
        let fb = params.height as usize * params.width as usize * 3;
        media::write_still(
            still,
            &frames[idx * fb..(idx + 1) * fb],
            params.width,
            params.height,
        )?;
        eprintln!("wrote {} (frame {idx})", still.display());
    }
    if cli.audio_only {
        eprintln!(
            "wrote {}.wav ({:.2} s, 32 kHz stereo)",
            out_stem.display(),
            f64::from(n) / f64::from(media::RATE)
        );
        println!("{}.wav", out_stem.display());
        return Ok(());
    }

    media::mux(&out, &wav_path, &frames, params.width, params.height)?;
    eprintln!(
        "wrote {} ({} frames, {}x{}, {:.2} s) and {}.wav",
        out.display(),
        shape.frames,
        params.width,
        params.height,
        f64::from(shape.frames) / f64::from(media::FPS),
        out_stem.display()
    );
    println!("{}", out.display());
    Ok(())
}

type EncodedPromptInputs = (
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<(Vec<f32>, usize)>,
    Vec<(Vec<f32>, usize, Option<(Vec<f32>, usize)>)>,
);
fn encode_prompt_inputs(
    session: &mut Session,
    keyframe_images: &[(i32, Image)],
    ref_images: &[Image],
    ref_audio: &[(Vec<f32>, i32)],
    raw_videos: &[prompting::RawVideo],
) -> Result<EncodedPromptInputs> {
    let mut keyframe_latents = Vec::new();
    for (_, k) in keyframe_images {
        keyframe_latents.push(
            session
                .encode_video(Clip {
                    pixels: &k.pixels,
                    frames: 1,
                    height: k.h as usize,
                    width: k.w as usize,
                })
                .context("encode keyframe")?
                .0,
        );
    }
    let mut image_latents = Vec::with_capacity(ref_images.len());
    for im in ref_images {
        image_latents.push(
            session
                .encode_video(Clip {
                    pixels: &im.pixels,
                    frames: 1,
                    height: im.h as usize,
                    width: im.w as usize,
                })
                .context("encode reference image")?
                .0,
        );
    }
    let mut audio_latents = Vec::with_capacity(ref_audio.len());
    for (samples, n) in ref_audio {
        audio_latents.push(
            session
                .encode_audio(samples, *n as usize)
                .context("encode reference audio")?,
        );
    }

    let mut video_latents = Vec::new();
    for video in raw_videos {
        let (z, t) = session.encode_video(Clip {
            pixels: &video.pixels,
            frames: video.frames,
            height: video.height,
            width: video.width,
        })?;
        let audio = video
            .audio
            .as_ref()
            .map(|(samples, n)| session.encode_audio(samples, *n as usize))
            .transpose()?;
        video_latents.push((z, t, audio));
    }

    Ok((
        keyframe_latents,
        image_latents,
        audio_latents,
        video_latents,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn lora_strengths_and_last_keyframe_are_explicit() {
        let cli = Cli::try_parse_from([
            "h3",
            "--first-frame",
            "input.png",
            "--last-frame",
            "input.png",
            "--lora",
            "a.safetensors",
            "--lora",
            "b.safetensors",
            "--lora-strength",
            "2=-0.5",
        ])
        .unwrap();
        let loras = lora_options(&cli).unwrap();
        assert_eq!(loras[0].strength, 1.0);
        assert_eq!(loras[1].strength, -0.5);
        assert!(Cli::try_parse_from(["h3", "--last-frame", "input.png"]).is_err());
        let cli = Cli::try_parse_from(["h3", "--lora", "a", "--lora-strength", "2=1"]).unwrap();
        assert!(lora_options(&cli).is_err());
        let cli = Cli::try_parse_from(["h3", "--lora", "a", "--lora-strength", "1=NaN"]).unwrap();
        assert!(lora_options(&cli).is_err());
        let cli = Cli::try_parse_from([
            "h3",
            "--preset",
            "turbo-768p-4",
            "--first-frame",
            "a",
            "--last-frame",
            "a",
        ])
        .unwrap();
        assert!(parameters(&cli).is_err());
    }

    #[test]
    fn the_command_is_well_formed() {
        Cli::command().debug_assert();
    }

    #[test]
    fn defaults_match_the_documented_ones() {
        let c = Cli::try_parse_from(["h3"]).unwrap();
        let p = parameters(&c).unwrap();
        assert_eq!(
            (p.frames, p.steps, p.width, p.height, p.seed),
            (124, 31, 864, 480, 0)
        );
        assert!(matches!(c.attn, Attn::I8) && matches!(p.sampler, Sampler16::ResMultistep));
        assert_eq!(c.out, PathBuf::from("h3_out.mp4"));
        assert!(matches!(c.residency, Residency::StageScoped));
        assert!(c.preset.turbo().is_none());
    }

    #[test]
    fn budgeted_residency_requires_an_explicit_representable_ceiling() {
        let parse = |args: &[&str]| Cli::try_parse_from(args).unwrap();
        assert!(memory_budget_bytes(&parse(&["h3", "--residency", "budgeted"])).is_err());
        assert!(Cli::try_parse_from(["h3", "--memory-budget-mib", "0"]).is_err());
        assert!(memory_budget_bytes(&parse(&[
            "h3",
            "--memory-budget-mib",
            "18446744073709551615"
        ]))
        .is_err());
        let cli = parse(&[
            "h3",
            "--residency",
            "budgeted",
            "--memory-budget-mib",
            "81920",
        ]);
        assert_eq!(memory_budget_bytes(&cli).unwrap(), Some(80 << 30));
    }

    #[test]
    fn cache_thresholds_are_complete_positive_and_finite() {
        for values in [
            ["0", "0.1", "0.1"],
            ["0.1", "NaN", "0.1"],
            ["0.1", "0.1", "inf"],
        ] {
            let cli =
                Cli::try_parse_from(["h3", "--cache-thresholds", values[0], values[1], values[2]])
                    .unwrap();
            assert!(parameters(&cli).is_err());
        }
        assert!(Cli::try_parse_from(["h3", "--cache-thresholds", "0.1", "0.1"]).is_err());
        assert!(Cli::try_parse_from([
            "h3",
            "--cache-observe",
            "--cache-thresholds",
            "0.1",
            "0.1",
            "0.1"
        ])
        .is_err());
        let cli = Cli::try_parse_from(["h3", "--cache-thresholds", "0.1", "0.2", "0.3"]).unwrap();
        assert_eq!(
            cache_policy(&cli).unwrap(),
            h3_hrx::CachePolicy::Conservative(h3_hrx::CacheThresholds {
                conditioning: 0.1,
                audio: 0.2,
                video: 0.3
            })
        );
    }

    #[test]
    fn turbo_selects_all_trained_parameters_together() {
        for (name, evaluations) in [("turbo-768p-4", 4), ("turbo-768p-8", 8)] {
            let cli = Cli::try_parse_from(["h3", "--preset", name]).unwrap();
            let p = parameters(&cli).unwrap();
            assert_eq!((p.width, p.height, p.frames), (1344, 768, 124));
            assert_eq!(p.steps, evaluations + 1);
            assert_eq!(p.sampler, Sampler16::Euler);
            assert_eq!((p.video_shift, p.audio_shift), (6.0, 3.0));
        }
    }

    #[test]
    fn turbo_conflicts_fail_before_model_resolution() {
        for extra in [
            vec!["--steps", "4"],
            vec!["--width", "864"],
            vec!["--sampler", "res_multistep"],
            vec!["--dit", "custom.safetensors"],
            vec!["ref.jpg"],
            vec!["--audio-only"],
            vec!["--cache-observe"],
            vec!["--cache-thresholds", "0.1", "0.1", "0.1"],
            vec!["--attn", "i4"],
        ] {
            let mut args = vec!["h3", "--preset", "turbo-768p-4"];
            args.extend(extra);
            let cli = Cli::try_parse_from(args).unwrap();
            assert!(parameters(&cli).is_err());
        }
        let cli = Cli::try_parse_from([
            "h3",
            "--preset",
            "turbo-768p-4",
            "--steps",
            "5",
            "--sampler",
            "euler",
            "--first-frame",
            "alien.png",
        ])
        .unwrap();
        assert!(parameters(&cli).is_ok());
    }

    #[test]
    fn a_prompt_may_look_like_an_option() {
        let c = Cli::try_parse_from(["h3", "-p", "--help", "ref.jpg", "--no-decode"]).unwrap();
        assert_eq!(c.prompt.as_deref(), Some("--help"));
        assert_eq!(c.files, vec![PathBuf::from("ref.jpg")]);
        assert!(c.no_decode);
    }

    #[test]
    fn unknown_options_and_missing_values_are_rejected() {
        assert!(Cli::try_parse_from(["h3", "--precison", "int8"]).is_err());
        assert!(Cli::try_parse_from(["h3", "-p"]).is_err());
    }

    #[test]
    fn numeric_ranges_are_enforced() {
        assert!(Cli::try_parse_from(["h3", "--steps", "12x"]).is_err());
        assert!(Cli::try_parse_from(["h3", "--width", "0"]).is_err());
        assert!(Cli::try_parse_from(["h3", "--steps", "1"]).is_err());
        assert_eq!(
            Cli::try_parse_from(["h3", "--height", "480"])
                .unwrap()
                .height,
            Some(480)
        );
        assert_eq!(
            Cli::try_parse_from(["h3", "--frames", "124"])
                .unwrap()
                .frames,
            Some(124)
        );
    }

    #[test]
    fn choices_are_closed() {
        assert!(Cli::try_parse_from(["h3", "--attn", "int7"]).is_err());
        assert!(Cli::try_parse_from(["h3", "--sampler", "heun"]).is_err());
        assert!(matches!(
            Cli::try_parse_from(["h3", "--attn", "f16"]).unwrap().attn,
            Attn::F16
        ));
        assert!(matches!(
            Cli::try_parse_from(["h3", "--sampler", "euler"])
                .unwrap()
                .sampler,
            Some(Sampler::Euler)
        ));
        // the documented spelling is the underscore one; the kebab spelling is accepted as an alias
        assert!(matches!(
            Cli::try_parse_from(["h3", "--sampler", "res_multistep"])
                .unwrap()
                .sampler,
            Some(Sampler::ResMultistep)
        ));
        assert!(matches!(
            Cli::try_parse_from(["h3", "--sampler", "res-multistep"])
                .unwrap()
                .sampler,
            Some(Sampler::ResMultistep)
        ));
    }

    #[test]
    fn extensions_classify_references() {
        assert!(is_image("jpg") && is_image("PNG".to_lowercase().as_str()) && is_image("webp"));
        assert!(is_audio("wav") && is_audio("opus"));
        assert!(!is_image("txt") && !is_audio("mp4"));
        assert_eq!(lower_ext(Path::new("a/b/REF.JPG")), "jpg");
        assert_eq!(lower_ext(Path::new("noext")), "");
    }

    #[test]
    fn output_locations_are_checked_before_the_long_run() {
        let dir = std::env::temp_dir();
        assert!(dir_writable(&dir.join("clip.mp4")));
        assert!(dir_writable(Path::new("clip.mp4")));
        assert!(!dir_writable(&dir.join("missing-dir-for-h3-test/clip.mp4")));
    }
}

#[cfg(test)]
mod upscale_options {
    use super::*;
    #[test]
    fn upscale_targets_are_exclusive_and_require_the_second_pass() {
        assert!(Cli::try_parse_from(["h3", "--upscale-scale", "2"]).is_err());
        assert!(Cli::try_parse_from(["h3", "--upscale", "--upscale-width", "128"]).is_err());
        assert!(Cli::try_parse_from([
            "h3",
            "--upscale",
            "--upscale-scale",
            "2",
            "--upscale-megapixels",
            "1.2"
        ])
        .is_err());
        let cli = Cli::try_parse_from([
            "h3",
            "--upscale",
            "--upscale-width",
            "128",
            "--upscale-height",
            "64",
        ])
        .unwrap();
        assert_eq!(cli.upscale_steps, 4);
        assert_eq!(cli.upscale_denoise, 0.4);
        assert!(!cli.upscale_no_chunking);
    }
}

#[cfg(test)]
mod sampling_options {
    use super::*;
    #[test]
    fn fasth3_is_explicit_and_overrides_are_respected() {
        let parse = |args: &[&str]| Cli::try_parse_from(args).unwrap();
        assert!(parameters(&parse(&["h3", "--preset", "fasth3"])).is_err());
        let p = parameters(&parse(&["h3", "--preset", "fasth3", "--dit", "b6"])).unwrap();
        assert_eq!((p.steps, p.video_shift, p.audio_shift), (11, 10.0, 3.0));
        assert_eq!(p.scheduler, h3_hrx::Scheduler::Simple);
        let p = parameters(&parse(&[
            "h3",
            "--preset",
            "fasth3",
            "--dit",
            "b6",
            "--evaluations",
            "12",
            "--sampler",
            "euler",
            "--video-shift",
            "12",
        ]))
        .unwrap();
        assert_eq!(
            (p.steps, p.video_shift, p.sampler),
            (13, 12.0, Sampler16::Euler)
        );
        assert!(Cli::try_parse_from(["h3", "--steps", "12", "--evaluations", "12"]).is_err());
        assert!(parameters(&parse(&["h3", "--video-shift", "NaN"])).is_err());
        let p = parameters(&parse(&["h3", "--steps", "12"])).unwrap();
        assert_eq!((p.steps, p.scheduler), (12, h3_hrx::Scheduler::Uniform));
    }
}

#[cfg(test)]
mod vsa_options {
    use super::*;
    #[test]
    fn sparse_settings_fail_early_and_are_independent_of_precision() {
        let parse = |args: &[&str]| Cli::try_parse_from(args).unwrap();
        for args in [
            vec!["h3", "--attention-pattern", "vsa", "--attn", "i4"],
            vec!["h3", "--vsa-keep-percent", "10"],
            vec![
                "h3",
                "--attention-pattern",
                "vsa",
                "--vsa-start",
                "0.9",
                "--vsa-end",
                "0.2",
            ],
            vec![
                "h3",
                "--attention-pattern",
                "vsa",
                "--vsa-dense-blocks",
                "50",
            ],
            vec![
                "h3",
                "--attention-pattern",
                "vsa",
                "--vsa-keep-percent",
                "NaN",
            ],
            vec![
                "h3",
                "--attention-pattern",
                "vsa",
                "--preset",
                "turbo-768p-4",
            ],
        ] {
            assert!(parameters(&parse(&args)).is_err());
        }
        let cli = parse(&[
            "h3",
            "--attention-pattern",
            "vsa",
            "--attn",
            "f16",
            "--vsa-min-tokens",
            "0",
            "--vsa-dense-blocks",
            "0,49",
        ]);
        let h3_hrx::AttentionPattern::Vsa(o) = attention_pattern(&cli).unwrap() else {
            panic!()
        };
        assert_eq!(
            (o.keep_percent, o.start, o.end, o.min_tokens),
            (10.0, 0.2, 1.0, 0)
        );
        assert_eq!(o.dense_blocks, vec![0, 49]);
    }
}
