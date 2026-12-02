use anyhow::{Context, Result};
use h3_hrx::{Config, ImageGenerationParams, ImageReference, Session, SessionOptions};
use std::{io::Read, path::PathBuf};

#[derive(clap::Args)]
pub(super) struct Args {
    #[command(flatten)]
    runtime: super::runtime::RuntimeArgs,
    /// Ordered reference pictures, addressed as <Picture 1>, <Picture 2>, ...
    references: Vec<PathBuf>,
    /// Prompt (otherwise read stdin)
    #[arg(short = 'p', long)]
    prompt: Option<String>,
    /// Output width, a positive multiple of 32; default follows reference or 2048
    #[arg(long)]
    width: Option<usize>,
    /// Output height, a positive multiple of 32; default follows reference or 2048
    #[arg(long)]
    height: Option<usize>,
    #[arg(long, default_value_t = 6)]
    steps: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value = "image.png")]
    out: PathBuf,
    #[arg(long)]
    image_dit: Option<PathBuf>,
    #[arg(long)]
    image_vae: Option<PathBuf>,
    #[arg(long)]
    te: Option<PathBuf>,
    /// Shared native allocation ceiling in MiB
    #[arg(long)]
    memory_budget_mib: Option<usize>,
}

pub(super) fn run(args: Args) -> Result<()> {
    let mut prompt = args.prompt.unwrap_or_default();
    if prompt.is_empty() {
        std::io::stdin().read_to_string(&mut prompt)?;
    }
    anyhow::ensure!(!prompt.trim().is_empty(), "image prompt must not be empty");
    anyhow::ensure!(
        (1..=1000).contains(&args.steps),
        "image steps must be 1..1000"
    );
    for value in [args.width, args.height].into_iter().flatten() {
        anyhow::ensure!(
            value > 0 && value.is_multiple_of(32),
            "image dimensions must be positive multiples of 32"
        );
    }
    anyhow::ensure!(
        args.out
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png")),
        "image output must have a .png extension"
    );
    let mut images = Vec::new();
    for path in &args.references {
        let (rgb, w, h) = super::media::decode_image(path)?;
        images.push((
            rgb.into_iter()
                .map(|x| x as f32 / 255.0)
                .collect::<Vec<_>>(),
            w as usize,
            h as usize,
        ));
    }
    let refs: Vec<_> = images
        .iter()
        .map(|(pixels, width, height)| ImageReference {
            pixels,
            width: *width,
            height: *height,
        })
        .collect();
    let budget = args
        .memory_budget_mib
        .map(|n| n.checked_mul(1 << 20).context("memory budget overflow"))
        .transpose()?;
    let manager = budget
        .map(hrx::residency::ResidencyManager::new)
        .transpose()?;
    let context = hrx::inference::ModelContext::new(
        args.runtime.options(manager.as_ref().map(|m| m.budget()))?,
    )?;
    let config = Config {
        image_dit: args.image_dit,
        image_vae: args.image_vae,
        te: args.te,
        compiler: args.runtime.compiler(),
        weight_io: args.runtime.weight_io(),
        ..Default::default()
    };
    let options = SessionOptions {
        residency: if budget.is_some() {
            h3_hrx::ResidencyPolicy::Budgeted
        } else {
            h3_hrx::ResidencyPolicy::StageScoped
        },
        ..Default::default()
    };
    // SAFETY: this command only reads its resolved checkpoint files.
    let mut session = unsafe { Session::new_in(config, options, &context) }?;
    let params = ImageGenerationParams {
        width: args.width,
        height: args.height,
        seed: args.seed,
        steps: args.steps,
    };
    let image = session.generate_image(
        &prompt,
        &params,
        &refs,
        Some(&mut |step, total, seconds| {
            eprintln!("image step {step}/{total} ({seconds:.1}s)");
            h3_hrx::dit::Control::Continue
        }),
    )?;
    super::media::write_still(
        &args.out,
        &image.pixels,
        image.width as i32,
        image.height as i32,
    )?;
    eprintln!(
        "wrote {} ({}x{})",
        args.out.display(),
        image.width,
        image.height
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Cli, Command};
    use clap::Parser;
    #[test]
    fn image_cli_defaults_and_references_are_separate_from_video() {
        let cli = Cli::try_parse_from([
            "h3",
            "image",
            "one.png",
            "two.png",
            "-p",
            "Edit <Picture 1>",
        ])
        .unwrap();
        let Some(Command::Image(args)) = cli.command else {
            panic!("image command")
        };
        assert_eq!(args.references.len(), 2);
        assert_eq!(args.steps, 6);
        assert_eq!(args.seed, 0);
        assert!(args.width.is_none() && args.height.is_none());
        for flag in ["--frames", "--video-vae", "--upscale", "--generate-prompt"] {
            assert!(Cli::try_parse_from(["h3", "image", flag, "12"]).is_err());
        }
    }
}
