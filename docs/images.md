# MiniMax H3 Image

`h3 image` generates still images from text or edits guided by ordered reference
pictures. It uses the H3 Image INT8 ConvRot DiT, FP16 image VAE, and the shared
Qwen3-VL text/vision encoder. Missing checkpoints download into the Hugging Face
cache. Image weights come from `Comfy-Org/MiniMax-H3-Image`.

```sh
h3 image -p 'A red ceramic cup on a wooden table, daylight, photograph.' \
  --out cup.png

# Approximately 20 megapixels (19,660,800 pixels).
h3 image -p 'A detailed botanical illustration of an oak tree.' \
  --width 5120 --height 3840 --memory-budget-mib 65536 --out oak.png

h3 image portrait.png jacket.png \
  -p 'Dress the person in <Picture 1> in the jacket from <Picture 2>.' \
  --width 2048 --height 2048 --out edited.png
```

Prompts can also come from stdin. Output is RGB PNG. The default is six model
evaluations, seed 0, simple scheduling on the checkpoint's distilled sigma grid,
and LCM with noise strength decreasing from 1.1 to 0.9. Guidance is 1; there is no
negative prompt or automatic prompt expansion. Other step counts from 1 to 1000
are accepted; six matches the supplied workflow.

Without references, omitted dimensions default to 2048×2048. With references,
each omitted dimension follows the first picture after VAE reference resizing.
Explicit dimensions must be positive multiples of 32. The reference VAE uses a
short edge between 1024 and 2048; the vision encoder uses a 1024 short edge before
Qwen's area limit. Resizing preserves aspect ratio and rounds to the 32-pixel grid.
References are both shown to the vision encoder and encoded as latent anchors.

Image requests are limited to 65,536 packed rows, including prompt, references,
and output. Oversized requests fail before model loading. Runtime memory budgets
also apply; a valid canvas is not a guarantee that every budget can hold it.
`--image-dit`, `--image-vae`, and `--te` override checkpoint paths. Shared runtime
controls such as `--weight-io` and `--compute-engine` are available after `image`.
Video LoRAs, Turbo, sparse attention and step caching are not supported for images.

## Saved RefMods

Reuse v4/v5 RefMods as visual conditioning, including stacked visual members:

```sh
h3 refmod create portrait.png profile.png --out character.safetensors
h3 image --refmod character.safetensors \
  -p 'A photograph of the referenced person wearing a blue jacket.' \
  --out character.png

h3 image background.png --refmod character.safetensors \
  --refmod-visual-strength 1=0.8 --refmod-copies 1=2 \
  --refmod-max-total-tokens 8192 \
  -p 'Place the referenced person in the scene from <Picture 1>.' \
  --out composite.png
```

Repeat `--refmod FILE` for multiple subjects. Slot indices are one-based in file
order. Strengths and copies use the same semantics as [video RefMods](refmods.md).
Only visual members are used; audio members in mixed bundles are ignored, and
an audio-only file fails unless its visual strength is explicitly zero.

RefMods follow raw pictures in file/member/copy order and retain their saved
latent grids and values after strength adjustment. They are used directly as
latent anchors, without VAE decoding or re-encoding and without vision/text
presentation. Describe their subjects in the prompt; `<Picture N>` continues to
number only raw picture arguments. RefMods do not supply default canvas dimensions
or alter raw-picture preprocessing. There is a limit of 100 raw pictures plus
active RefMod members/copies, and all their latent rows count toward the shared
65,536-row request ceiling. `--refmod-max-total-tokens` limits only RefMod rows,
after audio filtering and copies.

## Rust API

```rust,no_run
use h3_hrx::{Config, ImageGenerationParams, Session};

# fn main() -> h3_hrx::Result<()> {
// Safety: keep checkpoint files immutable while the session lives.
let mut session = unsafe { Session::new(Config::default()) }?;
let params = ImageGenerationParams {
    width: Some(2048),
    height: Some(2048),
    ..Default::default()
};
let image = session.generate_image("A red ceramic cup", &params, &[], None)?;
// image.pixels is interleaved RGB8; image.width and image.height describe it.
# Ok(()) }
```

Pass `ImageReference` values containing borrowed, interleaved RGB floats in
`[0,1]` for references. The optional progress callback receives completed steps,
total steps and elapsed sampling seconds; it can continue, finish early, or
cancel. Sessions support image and video requests with separate model residency
units. Stage-scoped and budgeted residency release or cache completed stages;
retain residency keeps both models until the session is dropped.

Seeds are reproducible within this implementation. Generation and reference
augmentation use the existing Rust noise generator, so an identical seed does
not imply pixel equality with ComfyUI. Image VAE posterior sampling follows
Torch's fixed seed 42, independently of the generation seed.

For saved references, call `Session::generate_image_with_refmods`:

```rust,no_run
use h3_hrx::{Config, ImageGenerationParams, Session};
use h3_hrx::refmod::{ApplyOptions, RefMod};

# fn main() -> h3_hrx::Result<()> {
let saved = RefMod::load("character.safetensors")?;
let prepared = saved.prepare(ApplyOptions {
    audio_strength: 0.0,
    ..Default::default()
})?;
// Safety: keep checkpoint files immutable while the session lives.
let mut session = unsafe { Session::new(Config::default()) }?;
let image = session.generate_image_with_refmods(
    "A photograph of the referenced person wearing a blue jacket.",
    &ImageGenerationParams::default(), &[], &[prepared], None,
)?;
# Ok(()) }
```

The library rejects active audio members; prepare mixed bundles with
`audio_strength: 0.0` as above. The existing `generate_image` method is unchanged.
