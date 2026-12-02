//! Independent image decoder dumps and native request lifecycle coverage.
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "driven by scripts/image_reference.py; requires cached image weights"]
fn dump_image_decoder() {
    use h3_hrx::{
        compile::Compiler,
        dispatch::Profile,
        models,
        vvae::{Grid, VideoVae},
    };
    let path = models::Resolver::new()
        .repository(models::REPO_OWNER, models::IMAGE_REPO)
        .offline(true)
        .find(models::IMAGE_VAE)
        .unwrap();
    let mut stream = hrx::Stream::open().unwrap();
    let compiler = Compiler::new(
        None,
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels"),
    );
    let mut vae = unsafe { VideoVae::open_image(&mut stream, path) }.unwrap();
    let grid = Grid { ft: 1, h: 4, w: 6 };
    let z: Vec<f32> = (0..24 * grid.voxels())
        .map(|i| ((i * 13 % 97) as f32 - 48.0) / 48.0)
        .collect();
    let mut pixels = Vec::new();
    vae.decode_clip(
        &mut stream,
        &compiler,
        &mut Profile::default(),
        &z,
        grid,
        &mut pixels,
    )
    .unwrap();
    assert_eq!(pixels.len(), 3 * 64 * 96);
    assert!(pixels.iter().all(|v| v.is_finite()));
    let input: Vec<f32> = (0..64 * 96 * 3)
        .map(|i| ((i * 17 + i / 13) % 256) as f32 / 255.0)
        .collect();
    let (encoded, t) = vae
        .encode_video(
            &mut stream,
            &compiler,
            &mut Profile::default(),
            h3_hrx::Clip {
                pixels: &input,
                frames: 1,
                width: 96,
                height: 64,
            },
        )
        .unwrap();
    assert_eq!(t, 1);
    assert_eq!(encoded.len(), 24 * 4 * 6);
    let dir = std::env::var_os("H3_IMAGE_DUMP").expect("H3_IMAGE_DUMP directory");
    std::fs::write(
        std::path::Path::new(&dir).join("encoder.f32"),
        bytemuck::cast_slice(&encoded),
    )
    .unwrap();
    std::fs::write(
        std::path::Path::new(&dir).join("decoder.f32"),
        bytemuck::cast_slice(&pixels),
    )
    .unwrap();
}

#[test]
fn image_model_resolution_uses_its_own_repository() {
    use h3_hrx::models;
    let error = models::Resolver::new()
        .repository(models::REPO_OWNER, models::IMAGE_REPO)
        .offline(true)
        .find("nonexistent-image.safetensors")
        .unwrap_err()
        .to_string();
    assert!(error.contains("MiniMax-H3-Image"));
}

#[test]
#[ignore = "driven by scripts/image_reference.py; requires cached image weights"]
fn dump_image_heads() {
    use h3_hrx::{models, weights::Weights};
    let path = models::Resolver::new()
        .repository(models::REPO_OWNER, models::IMAGE_REPO)
        .offline(true)
        .find(models::IMAGE_DIT)
        .unwrap();
    let weights = unsafe { Weights::open(path, h3_hrx::plan::dit::plan) }.unwrap();
    assert!(!weights.has("h3.audio_in.w"));
    let dir = std::env::var_os("H3_IMAGE_DUMP").unwrap();
    for (start, stop) in [(0, 1), (3, 4), (1, 4), (0, 6)] {
        let prefix = format!("h3.image_head.{start}.{stop}");
        let packed = weights.host_f32(&format!("{prefix}.w"), 96 * 5376).unwrap();
        let mut rows = vec![0.0f32; packed.len()];
        for r in 0..96 {
            for c in 0..5376 {
                rows[r * 5376 + c] = packed[(r / 32 * 5376 + c) * 32 + r % 32];
            }
        }
        std::fs::write(
            std::path::Path::new(&dir).join(format!("head-{start}-{stop}.f32")),
            bytemuck::cast_slice(&rows),
        )
        .unwrap();
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "manual full-model qualification; H3_IMAGE_DUMP holds reference.rgb at 1024x768"]
fn qualify_image_session_lifecycle_and_references() {
    use h3_hrx::dit::Control;
    use h3_hrx::*;
    let dir = std::path::PathBuf::from(std::env::var_os("H3_IMAGE_DUMP").unwrap());
    let manager = hrx::residency::ResidencyManager::new(65536usize << 20).unwrap();
    let context = hrx::inference::ModelContext::new(hrx::execution::RuntimeOptions {
        memory_budget: Some(manager.budget()),
        ..Default::default()
    })
    .unwrap();
    let mut session = unsafe {
        Session::new_in(
            Config::default(),
            SessionOptions {
                residency: ResidencyPolicy::Budgeted,
                ..Default::default()
            },
            &context,
        )
    }
    .unwrap();
    let params = ImageGenerationParams {
        width: Some(256),
        height: Some(256),
        ..Default::default()
    };
    let prompt = "A red ceramic cup on a wooden table, daylight, photograph.";
    let first = session.generate_image(prompt, &params, &[], None).unwrap();
    let cancelled =
        session.generate_image(prompt, &params, &[], Some(&mut |_, _, _| Control::Cancel));
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    let repeated = session.generate_image(prompt, &params, &[], None).unwrap();
    assert_eq!(
        first.pixels, repeated.pixels,
        "cancelled requests must not poison later generation"
    );
    let mut calls = 0;
    session
        .generate_image(
            prompt,
            &params,
            &[],
            Some(&mut |_, _, _| {
                calls += 1;
                Control::Finish
            }),
        )
        .unwrap();
    assert_eq!(calls, 2);
    // Use the same Session for a video VAE stage, then return to image generation.
    let shape = shape_for(64, 64, 5).unwrap();
    let z = vec![0.0; 24 * shape.latent_t as usize * 4 * 4];
    let mut rgb = vec![0; shape.frames as usize * 64 * 64 * 3];
    session.decode_video(&shape, &z, &mut rgb).unwrap();
    let source = std::fs::read(dir.join("reference.rgb"))
        .unwrap()
        .into_iter()
        .map(|v| v as f32 / 255.0)
        .collect::<Vec<_>>();
    let reference = ImageReference {
        pixels: &source,
        width: 1024,
        height: 768,
    };
    let params = ImageGenerationParams {
        width: Some(1024),
        height: Some(1024),
        ..Default::default()
    };
    let one = session
        .generate_image(
            "Edit <Picture 1>. Change the red cup to blue. Preserve the rest of the photograph.",
            &params,
            &[reference],
            Some(&mut |s, n, t| {
                eprintln!("one reference: {s}/{n}, {t:.1}s");
                Control::Continue
            }),
        )
        .unwrap();
    std::fs::write(dir.join("reference-one.rgb"), &one.pixels).unwrap();
    let blue = one
        .pixels
        .iter()
        .map(|v| *v as f32 / 255.0)
        .collect::<Vec<_>>();
    let second = ImageReference {
        pixels: &blue,
        width: 1024,
        height: 1024,
    };
    let prompt = "Show the red ceramic cup from <Picture 1> next to the blue ceramic cup from <Picture 2> on a wooden table. Photograph.";
    let two = session
        .generate_image(
            prompt,
            &params,
            &[reference, second],
            Some(&mut |s, n, t| {
                eprintln!("two references: {s}/{n}, {t:.1}s");
                Control::Continue
            }),
        )
        .unwrap();
    std::fs::write(dir.join("reference-two.rgb"), &two.pixels).unwrap();
    drop(session);
    assert_eq!(
        manager.statistics().reserved_bytes,
        0,
        "session drop releases cached image units"
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "manual 20 MP render and sampled native budget high-water measurement"]
fn qualify_image_20mp() {
    use h3_hrx::*;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };
    let dir = std::path::PathBuf::from(std::env::var_os("H3_IMAGE_DUMP").unwrap());
    let manager = hrx::residency::ResidencyManager::new(65536usize << 20).unwrap();
    let context = hrx::inference::ModelContext::new(hrx::execution::RuntimeOptions {
        memory_budget: Some(manager.budget()),
        ..Default::default()
    })
    .unwrap();
    let mut session = unsafe {
        Session::new_in(
            Config::default(),
            SessionOptions {
                residency: ResidencyPolicy::Budgeted,
                ..Default::default()
            },
            &context,
        )
    }
    .unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let peak = Arc::new(AtomicUsize::new(0));
    let monitor = {
        let done = done.clone();
        let peak = peak.clone();
        let manager = manager.clone();
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                peak.fetch_max(manager.statistics().reserved_bytes, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        })
    };
    let started = std::time::Instant::now();
    let result = session.generate_image(
        "A red ceramic cup on a wooden table, daylight, photograph.",
        &ImageGenerationParams {
            width: Some(5120),
            height: Some(3840),
            ..Default::default()
        },
        &[],
        Some(&mut |s, n, t| {
            eprintln!("20 MP: {s}/{n}, {t:.1}s");
            dit::Control::Continue
        }),
    );
    done.store(true, Ordering::Relaxed);
    monitor.join().unwrap();
    let image = result.unwrap();
    let elapsed = started.elapsed().as_secs_f64();
    let peak = peak.load(Ordering::Relaxed);
    assert!(peak > 0 && peak <= 65536usize << 20);
    assert_eq!(image.pixels.len(), 5120 * 3840 * 3);
    std::fs::write(dir.join("20mp.rgb"), &image.pixels).unwrap();
    let metrics = serde_json::json!({
        "elapsed_seconds": elapsed,
        "sampled_peak_reserved_bytes": peak,
        "budget_bytes": 65536usize << 20,
        "sample_period_ms": 10,
    });
    std::fs::write(dir.join("20mp-metrics.json"), metrics.to_string()).unwrap();
    eprintln!(
        "20 MP complete: {elapsed:.1}s, sampled peak budget {:.1} MiB",
        peak as f64 / 1048576.0
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "manual H3 Image RefMod qualification; requires cached image weights"]
fn qualify_image_refmods() {
    use h3_hrx::refmod::{ApplyOptions, RefMod};
    use h3_hrx::*;
    let source = RefMod::load(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/refmod/combined.safetensors"),
    )
    .unwrap();
    let mods = [source
        .prepare(ApplyOptions {
            audio_strength: 0.0,
            visual_strength: 0.5,
            copies: 2,
            ..Default::default()
        })
        .unwrap()];
    let manager = hrx::residency::ResidencyManager::new(65536usize << 20).unwrap();
    let context = hrx::inference::ModelContext::new(hrx::execution::RuntimeOptions {
        memory_budget: Some(manager.budget()),
        ..Default::default()
    })
    .unwrap();
    let mut session = unsafe {
        Session::new_in(
            Config::default(),
            SessionOptions {
                residency: ResidencyPolicy::Budgeted,
                ..Default::default()
            },
            &context,
        )
    }
    .unwrap();
    // Canvas alone fits, but its prompt and RefMods must fail preflight.
    let error = session
        .generate_image_with_refmods(
            "A cup",
            &ImageGenerationParams {
                width: Some(8192),
                height: Some(8192),
                ..Default::default()
            },
            &[],
            &mods,
            None,
        )
        .unwrap_err();
    assert!(error.to_string().contains("65536"));
    let params = ImageGenerationParams {
        width: Some(256),
        height: Some(256),
        steps: 1,
        ..Default::default()
    };
    let baseline = session.generate_image("A cup", &params, &[], None).unwrap();
    let conditioned = session
        .generate_image_with_refmods("A cup", &params, &[], &mods, None)
        .unwrap();
    assert_eq!(conditioned.pixels.len(), 256 * 256 * 3);
    assert_ne!(baseline.pixels, conditioned.pixels);
    let disabled = [source
        .prepare(ApplyOptions {
            visual_strength: 0.0,
            audio_strength: 0.0,
            ..Default::default()
        })
        .unwrap()];
    let empty = session
        .generate_image_with_refmods("A cup", &params, &[], &disabled, None)
        .unwrap();
    assert_eq!(baseline.pixels, empty.pixels);
    let pixels = vec![0.5; 32 * 32 * 3];
    let mixed = session
        .generate_image_with_refmods(
            "A cup from <Picture 1>",
            &params,
            &[ImageReference {
                pixels: &pixels,
                width: 32,
                height: 32,
            }],
            &mods,
            None,
        )
        .unwrap();
    assert_eq!(mixed.pixels.len(), 256 * 256 * 3);
    drop(session);
    assert_eq!(manager.statistics().reserved_bytes, 0);
}
