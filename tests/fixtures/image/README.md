# H3 Image independent references

`host.json` records discrete simple schedules, seed-42 Torch posterior noise,
Pillow Lanczos RGB8 resizing, normalization constants, and packed image/reference
positions. Source: ComfyUI commit
`89f6f3d5e3c60deb13d82573bd1aeb85908f12e7`, especially
`comfy/ldm/minimax/{model,vae,sampling}.py` and
`comfy_extras/nodes_minimax_h3.py`.

Regenerate with `python scripts/image_fixture.py /path/to/pinned/ComfyUI`.
The script does not download weights or modify that checkout.

For checkpoint-based checks, cache the INT8 image DiT and FP16 image VAE first:

```sh
mkdir -p target/image-reference
H3_IMAGE_DUMP=target/image-reference cargo test --release --test image dump_image \
  -- --ignored --nocapture
python scripts/image_reference.py target/image-reference
```

Use the local HRX Cargo override from `docs/shared-hrx.md` when required.
The native dump exercises the image encoder and decoder; the Python reference
uses independent Torch equations and the cached checkpoint. It also checks PDD
head interval composition against the checkpoint's original head bank.
Generated dumps and renders belong under `target/`, not in this fixture directory.

Full-model qualification is explicit because it takes several minutes and needs
the shared text encoder plus a 64 GiB native memory budget:

```sh
H3_IMAGE_DUMP=target/image-reference cargo test --release --test image \
  qualify_image_20mp -- --ignored --nocapture
```

This writes a 5120×3840 RGB8 render and JSON timing/reserved-memory measurements.
To check repeated requests, cancellation, early finish, image/video stage switching
and ordered reference edits, place a 1024×768 RGB8 photograph of a red cup in
`target/image-reference/reference.rgb`, then run the same command with the filter
`qualify_image_session_lifecycle_and_references`. Inspect the two resulting
1024×1024 reference renders for edit fidelity; the test checks lifecycle behavior,
not semantic image quality.
