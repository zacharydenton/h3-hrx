//! The generic transformer stack: one block loop that the DiT, the token refiner, the text encoder and
//! the video decoder all run through, differing only in their dimensions and their operand types.
//!
//! What a stack decides at construction is which kernels it will use, and those choices depend on each
//! other: the operand element type follows the checkpoint's rows, the attention kernel follows the head
//! count and the QK^T width, and whether a projection needs a `prepare` at all follows from whether the
//! kernel before it already wrote its operand at the right pitch.
use crate::compile::{num, Cfg, Compiler};
use crate::dispatch::{emit, ActivationType, ClassRows, Gemm, Prepare, Profile, Sink, Tile};
use crate::model::*;
use crate::weights::Weights;
use hrx::View;
use std::sync::{Arc, OnceLock};

#[path = "stack_adapter.rs"]
mod adapter;
mod mixed;
pub(crate) use mixed::MixedStack;

pub type Result<T> = std::result::Result<T, crate::compile::Error>;

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(crate::compile::Error::Io(message.into()))
}

/// One stack's shape and operand types.
#[derive(Clone)]
pub struct StackDims {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rope_dim: usize,
    pub classes: usize,
    /// 8: the checkpoint's int8 rows; 16: its f16 rows, or bf16 rows with `bf16` set.
    pub wbits: usize,
    pub eps: f32,
    pub bias: bool,
    pub gate_first: bool,
    pub causal: bool,
    /// QK^T in int4 (`prepare_qk_i4` operands).
    pub attn_i4: bool,
    /// 8: int8 operands (`prepare_qk_i8`, `attention_i8qk_*`); 4 is `attn_i4`.
    pub attn_qk_bits: usize,
    pub bf16: bool,
}

impl StackDims {
    pub fn elem(&self) -> &'static str {
        if self.wbits == 8 {
            "i8"
        } else if self.bf16 {
            "bf16"
        } else {
            "f16"
        }
    }
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_inner(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    pub fn qkv(&self) -> usize {
        self.inner() + 2 * self.kv_inner()
    }
}

/// The AdaLN rows a layer modulates with: a table and a gate for each of the two residual writes.
///
/// The sizes are not optional and are not checked by the runtime: a table is `(scale, shift)` per
/// class, so each `table_*` must hold **two** rows of the hidden width per class, and each `gate_*` one
/// row per class. A buffer half that size reads past its allocation and produces a plausible-looking
/// wrong answer rather than a fault — a stack whose blocks modulate with a scale alone still needs a
/// `2 * hidden` zero table, not a `hidden` one.
#[derive(Clone, Copy)]
pub struct LayerCond<'a> {
    pub table_msa: View<'a>,
    pub gate_msa: View<'a>,
    pub table_mlp: View<'a>,
    pub gate_mlp: View<'a>,
}

/// The constant rows a stack modulates with when it does not really modulate.
///
/// A stack with no AdaLN still hands the kernels a table and a gate; these are the identity ones. Both
/// are sized for the widest consumer in the pipeline rather than the caller at hand, because the cost
/// is a fraction of a megabyte and the failure mode of guessing too small is an out-of-bounds read that
/// produces a plausible wrong answer instead of a fault.
pub struct Constants {
    /// `HID` ones: a residual gate of one, and the per-head norm weights of a stack with none
    pub ones: Arc<hrx::Buffer>,
    /// `2 * TE_FFN` zeros: a (scale, shift) table of zero at any width the pipeline uses
    pub zeros: Arc<hrx::Buffer>,
}

impl Constants {
    pub fn new(stream: &mut hrx::Stream) -> Result<Self> {
        let ones = stream.allocate(HID * 4)?;
        let row: Vec<u8> = (0..HID).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        stream.upload(ones.binding(), &row)?;
        let zeros = stream.allocate_zeroed(2 * TE_FFN * 4)?;
        Ok(Self {
            ones: Arc::new(ones),
            zeros: Arc::new(zeros),
        })
    }

    /// The layer conditioning of a stack that neither shifts nor gates: a zero table and a gate of one.
    pub fn identity(&self) -> LayerCond<'_> {
        LayerCond {
            table_msa: self.zeros.binding(),
            gate_msa: self.ones.binding(),
            table_mlp: self.zeros.binding(),
            gate_mlp: self.ones.binding(),
        }
    }
}

/// One layer's weights, already on the device.
pub struct Block {
    vsa_gate: Option<Arc<hrx::Buffer>>,
    pub qkv_q: Arc<hrx::Buffer>,
    pub qkv_s: Option<Arc<hrx::Buffer>>,
    pub out_q: Arc<hrx::Buffer>,
    pub out_s: Option<Arc<hrx::Buffer>>,
    pub gu_q: Arc<hrx::Buffer>,
    pub gu_s: Option<Arc<hrx::Buffer>>,
    pub down_q: Arc<hrx::Buffer>,
    pub down_s: Option<Arc<hrx::Buffer>>,
    pub qkv_b: Option<Arc<hrx::Buffer>>,
    pub out_b: Option<Arc<hrx::Buffer>>,
    pub gu_b: Option<Arc<hrx::Buffer>>,
    pub down_b: Option<Arc<hrx::Buffer>>,
    pub norm1: Arc<hrx::Buffer>,
    pub norm2: Arc<hrx::Buffer>,
    pub qnorm: Arc<hrx::Buffer>,
    pub knorm: Arc<hrx::Buffer>,
    pub scale1: Option<Arc<hrx::Buffer>>,
    pub scale2: Option<Arc<hrx::Buffer>>,
}

/// Environment knobs, read once: changing one mid-run would change kernels already built.
pub fn env_once(name: &'static str) -> Option<&'static str> {
    static CACHE: OnceLock<
        std::sync::Mutex<std::collections::HashMap<&'static str, Option<&'static str>>>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut map = cache.lock().expect("not poisoned");
    *map.entry(name).or_insert_with(|| {
        std::env::var(name)
            .ok()
            .map(|v| &*Box::leak(v.into_boxed_str()))
    })
}

type SplitQkv = (Arc<hrx::Buffer>, Arc<hrx::Buffer>, Option<Arc<hrx::Buffer>>);

pub struct Stack {
    adapter: Option<adapter::AdapterRuntime>,
    d: StackDims,
    tokens: usize,
    capacity: usize,
    layers: usize,
    /// Global block index when this stack is one precision run of a mixed model.
    layer_offset: usize,
    tag: String,
    waves: usize,
    calls: usize,
    direct_attn: bool,
    fused_operands: bool,
    direct_v: bool,
    /// the row stride of `attn`, which is the inner width padded to the GEMM's pitch when the out
    /// projection reads it directly
    attn_width: usize,
    /// the row stride of `a_q` in bytes, sized for the widest consumer in the stack
    a_stride: usize,
    direct_down: bool,
    blocks: Vec<Block>,

    prep_norm: Prepare,
    prep_attn: Option<Prepare>,
    prep_down: Option<Prepare>,
    gemm_qkv: Option<Gemm>,
    compact_qkv: Option<CompactQkv>,
    gemm_gu: Gemm,
    gemm_out: Gemm,
    gemm_down: Gemm,

    qkv_rope: Option<crate::compile::Kernel>,
    rope: Option<crate::compile::Kernel>,
    attention: crate::compile::Kernel,
    world_attention: Option<(crate::compile::Kernel, hrx::Buffer)>,
    vsa: Option<Arc<crate::vsa::device::Runtime>>,
    vsa_active: bool,
    vsa_dense_blocks: Vec<usize>,
    vsa_gate: Option<VsaGate>,
    colmean: Option<crate::compile::Kernel>,
    prep_q: Option<crate::compile::Kernel>,
    prep_k: Option<crate::compile::Kernel>,
    transpose: Option<crate::compile::Kernel>,

    a_q: Arc<hrx::Buffer>,
    a_s: Arc<hrx::Buffer>,
    fused: Arc<hrx::Buffer>,
    /// Q/K own storage unless preparation is fused. V needs separate storage
    /// only when rotary preparation copies it out of the projection.
    qkv_split: Option<SplitQkv>,
    attn: Arc<hrx::Buffer>,
    gu: Option<Arc<hrx::Buffer>>,
    /// The integer QK^T operands, when the attention runs on them.
    int_qk: Option<IntQk>,
}

struct VsaGate {
    prepare: Prepare,
    projection: Gemm,
    input: hrx::Buffer,
    output: hrx::Buffer,
}

struct CompactQkv {
    projection: Gemm,
    q: crate::compile::Kernel,
    k: crate::compile::Kernel,
}

struct IntQk {
    qi: Arc<hrx::Buffer>,
    ki: Arc<hrx::Buffer>,
    qs: Arc<hrx::Buffer>,
    ks: Arc<hrx::Buffer>,
    kmean: Arc<hrx::Buffer>,
    zmean: Arc<hrx::Buffer>,
    // None reuses the dead projection operand until attention completes.
    vt: Option<Arc<hrx::Buffer>>,
}

impl Stack {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        c: &Compiler,
        stream: &mut hrx::Stream,
        d: StackDims,
        tokens: usize,
        layers: usize,
        w: &Weights,
        prefix: impl Fn(usize) -> String,
        qk_weights: bool,
        ones_head: Arc<hrx::Buffer>,
        tag: &str,
    ) -> Result<Self> {
        Self::build(
            c, stream, d, tokens, layers, w, prefix, qk_weights, ones_head, tag, false, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        d: StackDims,
        tokens: usize,
        layers: usize,
        w: &Weights,
        prefix: impl Fn(usize) -> String,
        qk_weights: bool,
        ones_head: Arc<hrx::Buffer>,
        tag: &str,
        sparse: bool,
        scratch: Option<&Stack>,
    ) -> Result<Self> {
        let elem = d.elem();
        // Text/DiT/refiner products exceed f16 range. Decoder tiles retain their f16 ABI.
        let ffn_storage = if elem == "f16" {
            ActivationType::F16
        } else {
            ActivationType::F32
        };
        let bits = d.wbits;
        let quant = quantised(elem);

        // The decoder's measured tiles, both restricted to its own shape.
        let decoder_shape = elem == "f16" && d.head_dim == 64 && d.bias && !d.gate_first;
        let wide = decoder_shape && env_once("H3_VAE_WIDE") == Some("1");
        let fast = !wide && decoder_shape && env_once("H3_VAE_FAST") != Some("0");
        let tile = if wide {
            Tile::Wide
        } else if fast {
            Tile::Fast
        } else {
            Tile::Plain
        };

        let wbytes = |n: usize, k: usize| if quant { n * k } else { n * k * 2 };
        let pitch = |k: usize| gemm_pitch(k, bits);

        let waves = if d.causal || tokens >= 4096 { 8 } else { 4 };
        let mut capacity = (tokens + 16).div_ceil(32) * 32;
        capacity = capacity.max(tokens.div_ceil(16 * waves) * (16 * waves));
        capacity = capacity.max(tokens.div_ceil(256) * 256);

        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = prefix(i);
            let wpad = |stream: &mut hrx::Stream,
                        name: &str,
                        n: usize,
                        k: usize|
             -> Result<Arc<hrx::Buffer>> {
                w.rows(stream, name, n, wbytes(1, k), wbytes(1, pitch(k)))
                    .map_err(|e| crate::compile::Error::Io(e.to_string()))
            };
            let scale = |stream: &mut hrx::Stream,
                         name: &str,
                         n: usize|
             -> Result<Option<Arc<hrx::Buffer>>> {
                if !quant {
                    return Ok(None);
                }
                w.at(stream, name, n * 4)
                    .map(Some)
                    .map_err(|e| crate::compile::Error::Io(e.to_string()))
            };
            let vec_at =
                |stream: &mut hrx::Stream, name: &str, n: usize| -> Result<Arc<hrx::Buffer>> {
                    w.at(stream, name, n * 4)
                        .map_err(|e| crate::compile::Error::Io(e.to_string()))
                };

            let (qnorm, knorm) = if qk_weights {
                (
                    vec_at(stream, &format!("{p}qnorm"), d.head_dim)?,
                    vec_at(stream, &format!("{p}knorm"), d.head_dim)?,
                )
            } else {
                (ones_head.clone(), ones_head.clone())
            };
            let (scale1, scale2) = if w.has(&format!("{p}scale1")) {
                (
                    Some(vec_at(stream, &format!("{p}scale1"), d.hidden)?),
                    Some(vec_at(stream, &format!("{p}scale2"), d.hidden)?),
                )
            } else {
                (None, None)
            };
            blocks.push(Block {
                vsa_gate: if sparse && w.has(&format!("{p}vsa_gate")) {
                    Some(
                        w.at(stream, &format!("{p}vsa_gate"), d.inner() * d.hidden * 2)
                            .map_err(|e| crate::compile::Error::Io(e.to_string()))?,
                    )
                } else {
                    None
                },
                qkv_q: wpad(stream, &format!("{p}qkv.q"), d.qkv(), d.hidden)?,
                qkv_s: scale(stream, &format!("{p}qkv.s"), d.qkv())?,
                out_q: wpad(stream, &format!("{p}out.q"), d.hidden, d.inner())?,
                out_s: scale(stream, &format!("{p}out.s"), d.hidden)?,
                gu_q: wpad(stream, &format!("{p}gu.q"), 2 * d.ffn, d.hidden)?,
                gu_s: scale(stream, &format!("{p}gu.s"), 2 * d.ffn)?,
                down_q: wpad(stream, &format!("{p}down.q"), d.hidden, d.ffn)?,
                down_s: scale(stream, &format!("{p}down.s"), d.hidden)?,
                qkv_b: if d.bias {
                    Some(vec_at(stream, &format!("{p}qkv.b"), d.qkv())?)
                } else {
                    None
                },
                out_b: if d.bias {
                    Some(vec_at(stream, &format!("{p}out.b"), d.hidden)?)
                } else {
                    None
                },
                gu_b: if d.bias {
                    Some(vec_at(stream, &format!("{p}gu.b"), 2 * d.ffn)?)
                } else {
                    None
                },
                down_b: if d.bias {
                    Some(vec_at(stream, &format!("{p}down.b"), d.hidden)?)
                } else {
                    None
                },
                norm1: vec_at(stream, &format!("{p}norm1"), d.hidden)?,
                norm2: vec_at(stream, &format!("{p}norm2"), d.hidden)?,
                qnorm,
                knorm,
                scale1,
                scale2,
            });
        }

        let prep_norm = Prepare::build(
            c,
            stream,
            "norm",
            elem,
            d.hidden,
            d.eps,
            d.classes,
            pitch(d.hidden),
        )?;
        // f16 rows: the attention output is the out projection's operand as it stands, because the
        // kernel writes it at the padded pitch. The gate|up product is written at `ffn`, so the down
        // projection needs a prepare back whenever that pitch is padded — unless a decoder tile, which
        // writes the padded pitch itself.
        let direct_attn = elem == "f16";
        let direct_down = ffn_storage == ActivationType::F16
            && elem == "f16"
            && (wide || fast || pitch(d.ffn) == d.ffn);
        let prep_attn = if direct_attn {
            None
        } else {
            Some(Prepare::build(
                c,
                stream,
                "plain",
                elem,
                d.inner(),
                1e-5,
                1,
                pitch(d.inner()),
            )?)
        };
        let prep_down = if direct_down {
            None
        } else {
            Some(Prepare::build_with_input(
                c,
                stream,
                "plain",
                elem,
                d.ffn,
                1e-5,
                1,
                pitch(d.ffn),
                ffn_storage,
            )?)
        };

        let fused_qkv = fast
            && !d.causal
            && waves == 4
            && d.hidden == 2048
            && d.heads == 32
            && d.kv_heads == 32
            && d.head_dim == 64
            && d.rope_dim == 48;
        let (mut qkv_rope, mut gemm_qkv) = (None, None);
        if fused_qkv {
            let qkv_group = vae_fast_m_group_for(tokens, d.hidden, 3 * d.hidden);
            let stem = "gemm_f16_qkvropehm_256b";
            let ns = format!("h3.{stem}.");
            qkv_rope = Some(c.get(
                stream,
                stem,
                &format!("h3_{stem}"),
                &vec![
                    (format!("{ns}k_size"), "2048".into()),
                    (format!("{ns}n_size"), "6144".into()),
                    (format!("{ns}k_stride"), pitch(d.hidden).to_string()),
                    (format!("{ns}m_group"), qkv_group.to_string()),
                    (format!("{ns}token_capacity"), capacity.to_string()),
                    (format!("{ns}eps"), num(f64::from(d.eps))),
                ],
            )?);
        } else {
            gemm_qkv = Some(Gemm::build(
                c,
                stream,
                "plain",
                elem,
                d.bias,
                true,
                d.hidden,
                d.qkv(),
                tokens,
                1,
                pitch(d.hidden),
                tile,
                0,
            )?);
        }
        let gemm_gu = Gemm::build_with_output(
            c,
            stream,
            "swiglu",
            elem,
            d.bias,
            d.gate_first,
            d.hidden,
            2 * d.ffn,
            tokens,
            1,
            pitch(d.hidden),
            tile,
            pitch(d.ffn),
            ffn_storage,
        )?;
        let gemm_out = Gemm::build(
            c,
            stream,
            "resid",
            elem,
            d.bias,
            true,
            d.inner(),
            d.hidden,
            tokens,
            d.classes,
            pitch(d.inner()),
            tile,
            0,
        )?;
        let gemm_down = Gemm::build(
            c,
            stream,
            "resid",
            elem,
            d.bias,
            true,
            d.ffn,
            d.hidden,
            tokens,
            d.classes,
            pitch(d.ffn),
            tile,
            0,
        )?;

        // Fuse head-major INT8 operands while retaining the separate K reduction
        // when smoothing is requested. The override keeps comparisons reproducible.
        let fused_operands = !sparse
            && env_once("H3_FUSED_OPERANDS") != Some("0")
            && !d.attn_i4
            && d.attn_qk_bits == 8
            && waves == 8
            && !d.causal
            && d.head_dim == 128
            && d.rope_dim == 96
            && d.heads == d.kv_heads
            && env_once("H3_KSMOOTH") != Some("1");
        let qk_int = d.attn_i4 || d.attn_qk_bits == 8;
        let direct_v = !sparse
            && qk_int
            && !fused_qkv
            && !fused_operands
            && d.head_dim == 128
            && d.rope_dim == 96
            && d.heads == d.kv_heads;
        let rope = if fused_qkv || fused_operands {
            None
        } else {
            let stem = if d.head_dim == 64 && d.rope_dim == 32 {
                "rope64_image_qknorm_f16"
            } else if d.head_dim == 64 {
                "rope64_qknorm_f16"
            } else if d.rope_dim == 128 {
                "rope128_qknorm_f16"
            } else {
                "rope_qknorm_f16"
            };
            let ns = format!("h3.{stem}.");
            let mut cfg = vec![
                (format!("{ns}row_stride"), d.qkv().to_string()),
                (format!("{ns}heads"), d.heads.to_string()),
                (format!("{ns}kv_heads"), d.kv_heads.to_string()),
                (format!("{ns}k_offset"), d.inner().to_string()),
                (format!("{ns}eps"), num(f64::from(d.eps))),
            ];
            if stem == "rope_qknorm_f16" {
                cfg.push((format!("{ns}copy_v"), usize::from(!direct_v).to_string()));
            }
            Some(c.get(
                stream,
                if d.head_dim == 64 || d.rope_dim == 128 {
                    "rope_head_family"
                } else {
                    stem
                },
                &format!("h3_{stem}"),
                &cfg,
            )?)
        };

        let qk_head_major = !d.attn_i4 && d.attn_qk_bits == 8 && waves == 8;
        let pqk = if d.attn_i4 {
            "prepare_qk_i4"
        } else if fused_operands {
            "prepare_qk_rope_i8hm"
        } else if qk_head_major {
            "prepare_qk_i8hm"
        } else {
            "prepare_qk_i8"
        };
        let (mut colmean, mut prep_q, mut prep_k, mut transpose) = (None, None, None, None);
        let mut compact_qkv = None;
        if qk_int {
            if d.causal || d.head_dim != 128 {
                return err("integer QK^T attention: MHA with head 128 only");
            }
            let pq = format!("h3.{pqk}.");
            colmean = Some(c.get(
                stream,
                "colmean_f32",
                "h3_colmean_f32",
                &vec![("h3.colmean_f32.width".into(), d.inner().to_string())],
            )?);
            let mut cfg: Cfg = vec![
                (
                    format!("{pq}row_stride"),
                    if fused_operands { d.qkv() } else { d.inner() }.to_string(),
                ),
                (format!("{pq}head_offset"), "0".into()),
                (format!("{pq}heads"), d.heads.to_string()),
            ];
            if qk_head_major {
                cfg.push((format!("{pq}token_capacity"), capacity.to_string()));
            }
            if fused_operands {
                cfg.push((format!("{pq}eps"), num(f64::from(d.eps))));
            }
            cfg.push((
                format!("{pq}extra_scale"),
                num(1.0 / (d.head_dim as f64).sqrt() / 128.0),
            ));
            prep_q = Some(c.get(stream, pqk, &format!("h3_{pqk}"), &cfg)?);
            // the K operand differs only in its head offset
            let last = cfg.len() - 1;
            cfg[last].1 = "1".into();
            if fused_operands {
                cfg[1].1 = d.inner().to_string();
            }
            prep_k = Some(c.get(stream, pqk, &format!("h3_{pqk}"), &cfg)?);
            // This layout uses the existing fused allocation. Its V tail must
            // have exactly the capacity written by the 256-row projection.
            // Adapter projections retain the original layout at execution.
            if fused_operands
                && elem == "i8"
                && !d.bias
                && capacity == tokens.div_ceil(256) * 256
                && env_once("H3_COMPACT_QKV") != Some("0")
            {
                let mut compact_cfg = cfg.clone();
                compact_cfg[0].1 = (2 * d.inner()).to_string();
                let k = c.get(stream, pqk, &format!("h3_{pqk}"), &compact_cfg)?;
                compact_cfg[1].1 = "0".into();
                compact_cfg[last].1 = num(1.0 / (d.head_dim as f64).sqrt() / 128.0);
                let q = c.get(stream, pqk, &format!("h3_{pqk}"), &compact_cfg)?;
                compact_qkv = Some(CompactQkv {
                    projection: Gemm::build_compact_qkv(
                        c,
                        stream,
                        d.hidden,
                        d.qkv(),
                        tokens,
                        pitch(d.hidden),
                    )?,
                    q,
                    k,
                });
            }
            let transpose_stem = if fused_operands || direct_v {
                "transpose_qkv_v_f16"
            } else {
                "transpose_f16"
            };
            transpose = Some(c.get(
                stream,
                transpose_stem,
                &format!("h3_{transpose_stem}"),
                &vec![
                    (format!("h3.{transpose_stem}.width"), d.inner().to_string()),
                    (
                        format!("h3.{transpose_stem}.row_capacity"),
                        capacity.to_string(),
                    ),
                ],
            )?);
        }

        let attention = {
            let (mut module, mut stem) = if d.causal {
                (
                    "attention_gqa8c_lds_f16_wmma",
                    "attention_gqa8c_lds_f16_wmma",
                )
            } else if d.head_dim == 64 {
                if waves == 8 {
                    ("attention_mha64_family", "attention_mha648_lds_f16_wmma")
                } else {
                    ("attention_mha64_family", "attention_mha64_lds_f16_wmma")
                }
            } else if waves == 8 {
                ("attention_mha_family", "attention_mha8_lds_f16_wmma")
            } else {
                ("attention_mha_family", "attention_mha_lds_f16_wmma")
            };
            if fused_qkv {
                module = "attention_mha64hm32_lds_f16_wmma";
                stem = module;
            } else if fast && waves == 4 {
                module = "attention_mha64t32_lds_f16_wmma";
                stem = module;
            }
            if qk_int {
                (module, stem) = if qk_head_major {
                    // Head-major operands; 64 shared keys amortise softmax and loop overhead.
                    (
                        "attention_i8qkhm_mha8_k64_lds_f16_wmma",
                        "attention_i8qkhm_mha8_k64_lds_f16_wmma",
                    )
                } else if d.attn_i4 {
                    if tokens >= 20000 {
                        (
                            "attention_i4qkl_mha8_lds_f16_wmma",
                            "attention_i4qkl_mha8_lds_f16_wmma",
                        )
                    } else if waves == 8 {
                        ("attention_i4qk_family", "attention_i4qk_mha8_lds_f16_wmma")
                    } else {
                        ("attention_i4qk_family", "attention_i4qk_mha_lds_f16_wmma")
                    }
                } else {
                    ("attention_i8qk_family", "attention_i8qk_mha_lds_f16_wmma")
                };
            }
            // H3_ATTN_SKIP_TAU selects the skip twin at that tau; the twins exist for int4 only.
            let tau = env_once("H3_ATTN_SKIP_TAU")
                .map(|v| v.to_ascii_lowercase())
                .filter(|v| !matches!(v.as_str(), "off" | "none" | "0" | "1e30" | ""))
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            let skip = d.attn_i4 && tau > 0.0;
            let stem = if skip {
                stem.replace("i4qk", "i4qks")
            } else {
                stem.into()
            };
            let module = if skip {
                module.replace("i4qk", "i4qks")
            } else {
                module.into()
            };
            let ns = format!("h3.{stem}.");
            let mut acfg: Cfg = vec![
                (format!("{ns}q_stride"), d.inner().to_string()),
                (format!("{ns}kv_stride"), d.kv_inner().to_string()),
                (format!("{ns}tokens"), tokens.to_string()),
                (format!("{ns}token_capacity"), capacity.to_string()),
                (format!("{ns}scale"), num(1.0 / (d.head_dim as f64).sqrt())),
                // the out projection reads this as its A operand
                (
                    format!("{ns}out_stride"),
                    if direct_attn {
                        pitch(d.inner())
                    } else {
                        d.inner()
                    }
                    .to_string(),
                ),
            ];
            if skip {
                acfg.push((format!("{ns}skip_tau"), num(tau)));
            }
            c.get(stream, &module, &format!("h3_{stem}"), &acfg)?
        };

        // MixedStack runs execute serially, including all branches of a recorded
        // graph. Reuse the first run's scratch when large enough; weight precision
        // changes the projection operand size but not the common attention layout.
        fn allocation(
            stream: &mut hrx::Stream,
            old: Option<&Arc<hrx::Buffer>>,
            bytes: usize,
        ) -> Result<Arc<hrx::Buffer>> {
            if let Some(old) = old.filter(|b| b.bytes() >= bytes) {
                return Ok(old.clone());
            }
            Ok(Arc::new(stream.allocate(bytes)?))
        }
        let t = capacity;
        let widest = pitch(d.ffn).max(pitch(d.hidden)).max(pitch(d.inner()));
        let a_q = allocation(
            stream,
            scratch.map(|s| &s.a_q),
            t * widest * if quant { 1 } else { 2 },
        )?;
        let a_s = allocation(stream, scratch.map(|s| &s.a_s), t * 4)?;
        let fused = allocation(stream, scratch.map(|s| &s.fused), t * d.qkv() * 2)?;
        let qkv_split = if fused_qkv || fused_operands {
            None // q, k and v are views into `fused`
        } else {
            Some((
                allocation(
                    stream,
                    scratch.and_then(|s| s.qkv_split.as_ref()).map(|s| &s.0),
                    t * d.inner() * 2,
                )?,
                allocation(
                    stream,
                    scratch.and_then(|s| s.qkv_split.as_ref()).map(|s| &s.1),
                    t * d.kv_inner() * 2,
                )?,
                if direct_v {
                    None
                } else {
                    Some(allocation(
                        stream,
                        scratch
                            .and_then(|s| s.qkv_split.as_ref())
                            .and_then(|s| s.2.as_ref()),
                        t * d.kv_inner() * 2,
                    )?)
                },
            ))
        };
        let attn_width = if direct_attn {
            pitch(d.inner())
        } else {
            d.inner()
        };
        let attn = allocation(stream, scratch.map(|s| &s.attn), t * attn_width * 2)?;
        let gu_bytes = t * if direct_down { pitch(d.ffn) } else { d.ffn } * ffn_storage.bytes();
        // QKV is dead after the attention join. Gate/up starts only after the
        // output projection and second normalization, so it can reuse that storage.
        let gu = if env_once("H3_REUSE_SCRATCH") == Some("1") && gu_bytes <= t * d.qkv() * 2 {
            None
        } else {
            Some(allocation(
                stream,
                scratch.and_then(|s| s.gu.as_ref()),
                gu_bytes,
            )?)
        };
        stream.fill(fused.slice(0, t * d.qkv() * 2), 0)?;
        stream.fill(attn.slice(0, t * attn_width * 2), 0)?;
        if let Some((q, k, v)) = &qkv_split {
            stream.fill(q.slice(0, t * d.inner() * 2), 0)?;
            stream.fill(k.slice(0, t * d.kv_inner() * 2), 0)?;
            if let Some(v) = v {
                stream.fill(v.slice(0, t * d.kv_inner() * 2), 0)?;
            }
        }

        let int_qk = if qk_int {
            let code_bytes = if d.attn_i4 { 64 } else { 128 };
            let qi = allocation(
                stream,
                scratch.and_then(|s| s.int_qk.as_ref()).map(|s| &s.qi),
                t * d.heads * code_bytes,
            )?;
            let ki = allocation(
                stream,
                scratch.and_then(|s| s.int_qk.as_ref()).map(|s| &s.ki),
                t * d.heads * code_bytes,
            )?;
            let qs = allocation(
                stream,
                scratch.and_then(|s| s.int_qk.as_ref()).map(|s| &s.qs),
                t * d.heads * 4,
            )?;
            let ks = allocation(
                stream,
                scratch.and_then(|s| s.int_qk.as_ref()).map(|s| &s.ks),
                t * d.heads * 4,
            )?;
            let kmean = allocation(
                stream,
                scratch.and_then(|s| s.int_qk.as_ref()).map(|s| &s.kmean),
                d.inner() * 4,
            )?;
            let zmean = allocation(
                stream,
                scratch.and_then(|s| s.int_qk.as_ref()).map(|s| &s.zmean),
                d.inner() * 4,
            )?;
            let vt_bytes = d.inner() * t * 2;
            let vt = if qk_head_major && vt_bytes <= a_q.bytes() {
                None
            } else {
                Some(allocation(
                    stream,
                    scratch
                        .and_then(|s| s.int_qk.as_ref())
                        .and_then(|s| s.vt.as_ref()),
                    vt_bytes,
                )?)
            };
            stream.fill(zmean.binding(), 0)?;
            if let Some(vt) = &vt {
                stream.fill(vt.binding(), 0)?;
            }
            stream.fill(qi.slice(0, t * d.heads * code_bytes), 0)?;
            stream.fill(ki.slice(0, t * d.heads * code_bytes), 0)?;
            stream.fill(qs.slice(0, t * d.heads * 4), 0)?;
            stream.fill(ks.slice(0, t * d.heads * 4), 0)?;
            Some(IntQk {
                qi,
                ki,
                qs,
                ks,
                kmean,
                zmean,
                vt,
            })
        } else {
            None
        };

        let vsa_gate = if blocks.iter().any(|b| b.vsa_gate.is_some()) {
            Some(VsaGate {
                prepare: Prepare::build(
                    c, stream, "norm", "bf16", d.hidden, d.eps, d.classes, d.hidden,
                )?,
                projection: Gemm::build(
                    c,
                    stream,
                    "plain",
                    "bf16",
                    false,
                    true,
                    d.hidden,
                    d.inner(),
                    tokens,
                    1,
                    d.hidden,
                    Tile::Plain,
                    0,
                )?,
                input: stream.allocate(capacity * d.hidden * 2)?,
                output: stream.allocate(capacity * d.inner() * 2)?,
            })
        } else {
            None
        };

        // Every kernel this stack will launch has now been asked for, and none of them has been
        // built. Building them here rather than at the launches that need them compiles the whole
        // set at once, and reports a kernel that will not build against the shape that configured it.
        c.flush(stream)?;

        Ok(Self {
            adapter: None,
            d,
            tokens,
            capacity,
            layers,
            layer_offset: 0,
            tag: tag.into(),
            waves,
            calls: 0,
            direct_attn,
            fused_operands,
            direct_v,
            attn_width,
            a_stride: widest * if quant { 1 } else { 2 },
            direct_down,
            blocks,
            prep_norm,
            prep_attn,
            prep_down,
            gemm_qkv,
            compact_qkv,
            gemm_gu,
            gemm_out,
            gemm_down,
            qkv_rope,
            rope,
            attention,
            world_attention: None,
            vsa: None,
            vsa_active: false,
            vsa_dense_blocks: Vec::new(),
            vsa_gate,
            colmean,
            prep_q,
            prep_k,
            transpose,
            a_q,
            a_s,
            fused,
            qkv_split,
            attn,
            gu,
            int_qk,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Attach validated low-rank weights before recording or running this stack.
    pub(crate) fn attach_adapter(
        &mut self,
        c: &Compiler,
        stream: &mut hrx::Stream,
        adapter: &crate::adapter::Adapter,
        refiner: bool,
    ) -> Result<()> {
        let group = if refiner {
            "diffusion_model.token_refiner.blocks."
        } else {
            "diffusion_model.blocks."
        };
        if !adapter
            .projections
            .iter()
            .any(|p| p.prefix.starts_with(group))
        {
            return Ok(());
        }
        self.adapter = Some(adapter::AdapterRuntime::build(
            c, stream, self, adapter, refiner,
        )?);
        Ok(())
    }
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn layers(&self) -> usize {
        self.layers
    }
    pub fn block(&self, i: usize) -> &Block {
        &self.blocks[i]
    }

    fn gu_view(&self) -> View<'_> {
        self.gu
            .as_ref()
            .map_or_else(|| self.fused.binding(), |b| b.binding())
    }

    fn vt_view<'a>(&'a self, iq: &'a IntQk) -> View<'a> {
        if self.compact_projection().is_some() {
            return self.fused.slice(
                self.tokens * 2 * self.d.inner() * 2,
                self.d.inner() * self.capacity * 2,
            );
        }
        iq.vt.as_ref().map_or_else(
            || self.a_q.slice(0, self.d.inner() * self.capacity * 2),
            |b| b.binding(),
        )
    }

    fn compact_projection(&self) -> Option<&CompactQkv> {
        self.compact_qkv.as_ref().filter(|_| self.adapter.is_none())
    }

    /// Q, K and V, whether they are their own allocations or views into the fused one.
    /// With direct V transposition, V is the full projection and rotary leaves it untouched.
    fn qkv_views(&self) -> (View<'_>, View<'_>, View<'_>) {
        if self.fused_operands {
            return (
                self.fused.binding(),
                self.fused.binding(),
                self.fused.binding(),
            );
        }
        match &self.qkv_split {
            Some((q, k, v)) => (
                q.binding(),
                k.binding(),
                v.as_ref()
                    .map_or_else(|| self.fused.binding(), |b| b.binding()),
            ),
            None => {
                // [Q/K/V][head][capacity][64] in one allocation
                let (t, inner, kv) = (self.capacity, self.d.inner(), self.d.kv_inner());
                (
                    self.fused.slice(0, t * inner * 2),
                    self.fused.slice(t * inner * 2, t * kv * 2),
                    self.fused.slice(t * inner * 2 + t * kv * 2, t * kv * 2),
                )
            }
        }
    }

    /// `x`: f32 `[capacity][hidden]`, rows past `tokens` untouched. `cls`: a checked class per row.
    /// `cos`/`sin`: f32 `[tokens][rope_dim/2]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<'a>(
        &mut self,
        stream: &mut hrx::Stream,
        prof: &mut Profile,
        x: View<'_>,
        cls: ClassRows<'_>,
        cos: View<'_>,
        sin: View<'_>,
        cond: &dyn Fn(usize) -> LayerCond<'a>,
        first: usize,
        last: Option<usize>,
    ) -> Result<()> {
        // H3_DUMP_BLOCKS=<dir>: this stack's x before the first block and after every one, as
        // [tokens][hidden] f32, on its H3_DUMP_CALL-th forward. The counter is bumped here, before
        // anything borrows the stack, and only a run on a stream can dump: a recording has no host
        // to read back to.
        let dumping = env_once("H3_DUMP_BLOCKS").is_some() && {
            let call: usize = env_once("H3_DUMP_CALL")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let this = self.calls;
            self.calls += 1;
            this == call && first == 0
        };
        self.emit(
            &mut Sink::Stream(stream),
            prof,
            x,
            cls,
            cos,
            sin,
            cond,
            first,
            last,
            dumping,
        )
    }

    /// Replay a fixed block range, falling back to eager execution for stage
    /// profiling or block dumps. The owner clears `recorded` when bindings,
    /// shape or range change.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cached<'a>(
        &mut self,
        stream: &mut hrx::Stream,
        prof: &mut Profile,
        recorded: &mut Option<Vec<hrx::GraphExec>>,
        x: View<'a>,
        cls: ClassRows<'a>,
        cos: View<'a>,
        sin: View<'a>,
        cond: &dyn Fn(usize) -> LayerCond<'a>,
        first: usize,
        last: Option<usize>,
    ) -> Result<()> {
        if !crate::dispatch::graph_enabled(prof) {
            return self.forward(stream, prof, x, cls, cos, sin, cond, first, last);
        }
        if recorded.is_none() {
            let last = last.unwrap_or(self.layers);
            if first > last || last > self.layers {
                return err("block range exceeds stack");
            }
            let mut blocks = Vec::with_capacity(last - first);
            for block in first..last {
                let mut graph = stream.graph()?;
                self.emit(
                    &mut Sink::Graph {
                        graph: &mut graph,
                        after: Default::default(),
                    },
                    prof,
                    x,
                    cls,
                    cos,
                    sin,
                    cond,
                    block,
                    Some(block + 1),
                    false,
                )?;
                blocks.push(graph.finish()?);
            }
            *recorded = Some(blocks);
        }
        for block in recorded.as_mut().expect("recorded above") {
            crate::scheduling::yield_if_waiting(stream)?;
            stream.launch(block)?;
            crate::scheduling::boundary(stream)?;
        }
        Ok(())
    }

    /// The stack's blocks, sent wherever `sink` says.
    ///
    /// A recording is a faithful chain: every launch waits for the one before it, except the three
    /// that prepare the attention operands, which write six disjoint allocations and say so. The
    /// stack's scratch is shared between stages, so nothing else here may overlap.
    #[allow(clippy::too_many_arguments)]
    pub fn emit<'a, 'g>(
        &'g self,
        sink: &mut Sink<'_, 'g>,
        prof: &mut Profile,
        x: View<'g>,
        cls: ClassRows<'g>,
        cos: View<'g>,
        sin: View<'g>,
        cond: &dyn Fn(usize) -> LayerCond<'a>,
        first: usize,
        last: Option<usize>,
        dumping: bool,
    ) -> Result<()>
    where
        'a: 'g,
    {
        let t = self.tokens as u32;
        let last = last.unwrap_or(self.layers);
        let dump_dir = env_once("H3_DUMP_BLOCKS");
        let (cap, rows) = (self.capacity, self.tokens);
        let (q, k, v) = self.qkv_views();
        if dumping && self.layer_offset == 0 {
            if let Sink::Stream(stream) = &mut *sink {
                self.dump(stream, dump_dir.unwrap(), "h_in", x)?;
            }
        }

        for i in first..last {
            let lc = cond(i);
            let (norm1, norm2, qnorm, knorm) = {
                let b = &self.blocks[i];
                (
                    b.norm1.binding(),
                    b.norm2.binding(),
                    b.qnorm.binding(),
                    b.knorm.binding(),
                )
            };
            self.prep_norm.emit(
                sink,
                Some(prof),
                "prepare norm",
                t,
                x,
                Some((norm1, lc.table_msa, cls)),
                self.a_q.binding(),
                Some(self.a_s.binding()),
            )?;

            if let Some(kernel) = &self.qkv_rope {
                let b = &self.blocks[i];
                let bias = b
                    .qkv_b
                    .as_ref()
                    .expect("the fused projection is biased")
                    .binding();
                // the fused path is the 2048-wide, 32-head, 64-deep VAE stack alone, so its
                // operands are that shape exactly
                emit(
                    sink,
                    kernel,
                    Some(prof),
                    "gemm qkv + rope",
                    &[t],
                    &[t],
                    &[
                        self.a_q.binding(),
                        b.qkv_q.binding(),
                        self.fused.binding(),
                        bias,
                        qnorm,
                        knorm,
                        cos,
                        sin,
                    ],
                    &[
                        cap * self.a_stride,
                        2048 * 6144,
                        // the fused kernel addresses its output both as [t][6144] and as the
                        // head-major [3][heads][capacity][64] the attention then reads
                        cap * self.d.qkv() * 2,
                        self.d.qkv() * 4,
                        self.d.head_dim * 4,
                        self.d.head_dim * 4,
                        rows * (self.d.rope_dim / 2) * 4,
                        rows * (self.d.rope_dim / 2) * 4,
                    ],
                )?;
            } else {
                let b = &self.blocks[i];
                let scales = b.qkv_s.as_ref().map(|s| (s.binding(), self.a_s.binding()));
                if let Some(adapter) = self.adapter.as_ref().filter(|a| a.has(0, i)) {
                    adapter.emit(
                        sink,
                        prof,
                        0,
                        i,
                        t,
                        x,
                        Some((norm1, lc.table_msa, cls)),
                        self.a_q.binding(),
                        b.qkv_q.binding(),
                        scales,
                        self.fused.binding(),
                        None,
                    )?;
                } else {
                    let projection = self.compact_projection().map_or_else(
                        || self.gemm_qkv.as_ref().expect("built when not fused"),
                        |qkv| &qkv.projection,
                    );
                    projection.emit(
                        sink,
                        Some(prof),
                        "gemm qkv",
                        t,
                        self.a_q.binding(),
                        b.qkv_q.binding(),
                        scales,
                        self.fused.binding(),
                        None,
                        b.qkv_b.as_ref().map(|x| x.binding()),
                    )?;
                }
                if !self.fused_operands {
                    emit(
                        sink,
                        self.rope.as_ref().expect("built when not fused"),
                        Some(prof),
                        "qk norm + rope",
                        &[t],
                        &[t],
                        &[self.fused.binding(), qnorm, knorm, cos, sin, q, k, v],
                        &[
                            rows * self.d.qkv() * 2,
                            self.d.head_dim * 4,
                            self.d.head_dim * 4,
                            rows * (self.d.rope_dim / 2) * 4,
                            rows * (self.d.rope_dim / 2) * 4,
                            rows * self.d.inner() * 2,
                            rows * self.d.kv_inner() * 2,
                            rows * self.d.kv_inner() * 2,
                        ],
                    )?;
                }
            }

            if self.fused_operands {
                self.prepare_fused_operands(sink, prof, t, qnorm, knorm, cos, sin)?;
            }
            if let Some(vsa) = self.vsa.as_ref().filter(|_| {
                self.vsa_active && !self.vsa_dense_blocks.contains(&(self.layer_offset + i))
            }) {
                let gate = if let (Some(runtime), Some(weight)) =
                    (&self.vsa_gate, &self.blocks[i].vsa_gate)
                {
                    runtime.prepare.emit(
                        sink,
                        Some(prof),
                        "VSA gate norm",
                        t,
                        x,
                        Some((norm1, lc.table_msa, cls)),
                        runtime.input.binding(),
                        None,
                    )?;
                    runtime.projection.emit(
                        sink,
                        Some(prof),
                        "VSA gate projection",
                        t,
                        runtime.input.binding(),
                        weight.binding(),
                        None,
                        runtime.output.binding(),
                        None,
                        None,
                    )?;
                    Some(runtime.output.binding())
                } else {
                    None
                };
                vsa.emit(
                    sink,
                    prof,
                    self.layer_offset + i,
                    q,
                    k,
                    v,
                    self.attn.binding(),
                    gate,
                )?;
            } else {
                self.attend(sink, prof, t, q, k, v)?;
            }

            let attn_operand = if self.direct_attn {
                self.attn.binding()
            } else {
                self.prep_attn
                    .as_ref()
                    .expect("built when not direct")
                    .emit(
                        sink,
                        Some(prof),
                        "prepare out input",
                        t,
                        self.attn.binding(),
                        None,
                        self.a_q.binding(),
                        Some(self.a_s.binding()),
                    )?;
                self.a_q.binding()
            };
            {
                let b = &self.blocks[i];
                let scales = b.out_s.as_ref().map(|s| (s.binding(), self.a_s.binding()));
                if let Some(adapter) = self.adapter.as_ref().filter(|a| a.has(1, i)) {
                    adapter.emit(
                        sink,
                        prof,
                        1,
                        i,
                        t,
                        self.attn.binding(),
                        None,
                        attn_operand,
                        b.out_q.binding(),
                        scales,
                        x,
                        Some((lc.gate_msa, cls)),
                    )?;
                } else {
                    self.gemm_out.emit(
                        sink,
                        Some(prof),
                        "gemm out + residual",
                        t,
                        attn_operand,
                        b.out_q.binding(),
                        scales,
                        x,
                        Some((lc.gate_msa, cls)),
                        b.out_b.as_ref().map(|x| x.binding()),
                    )?;
                }
            }

            self.prep_norm.emit(
                sink,
                Some(prof),
                "prepare norm",
                t,
                x,
                Some((norm2, lc.table_mlp, cls)),
                self.a_q.binding(),
                Some(self.a_s.binding()),
            )?;
            {
                let b = &self.blocks[i];
                let scales = b.gu_s.as_ref().map(|s| (s.binding(), self.a_s.binding()));
                if let Some(adapter) = self.adapter.as_ref().filter(|a| a.has(2, i)) {
                    adapter.emit(
                        sink,
                        prof,
                        2,
                        i,
                        t,
                        x,
                        Some((norm2, lc.table_mlp, cls)),
                        self.a_q.binding(),
                        b.gu_q.binding(),
                        scales,
                        self.gu_view(),
                        None,
                    )?;
                } else {
                    self.gemm_gu.emit(
                        sink,
                        Some(prof),
                        "gemm ff + swiglu",
                        t,
                        self.a_q.binding(),
                        b.gu_q.binding(),
                        scales,
                        self.gu_view(),
                        None,
                        b.gu_b.as_ref().map(|x| x.binding()),
                    )?;
                }
            }
            let down_operand = if self.direct_down {
                self.gu_view()
            } else {
                self.prep_down
                    .as_ref()
                    .expect("built when not direct")
                    .emit(
                        sink,
                        Some(prof),
                        "prepare down input",
                        t,
                        self.gu_view(),
                        None,
                        self.a_q.binding(),
                        Some(self.a_s.binding()),
                    )?;
                self.a_q.binding()
            };
            {
                let b = &self.blocks[i];
                let scales = b.down_s.as_ref().map(|s| (s.binding(), self.a_s.binding()));
                if let Some(adapter) = self.adapter.as_ref().filter(|a| a.has(3, i)) {
                    adapter.emit(
                        sink,
                        prof,
                        3,
                        i,
                        t,
                        self.gu_view(),
                        None,
                        down_operand,
                        b.down_q.binding(),
                        scales,
                        x,
                        Some((lc.gate_mlp, cls)),
                    )?;
                } else {
                    self.gemm_down.emit(
                        sink,
                        Some(prof),
                        "gemm down + residual",
                        t,
                        down_operand,
                        b.down_q.binding(),
                        scales,
                        x,
                        Some((lc.gate_mlp, cls)),
                        b.down_b.as_ref().map(|x| x.binding()),
                    )?;
                }
            }
            if let Sink::Stream(stream) = &mut *sink {
                crate::scheduling::boundary(stream)?;
            }
            if dumping {
                if let Sink::Stream(stream) = &mut *sink {
                    self.dump(
                        stream,
                        dump_dir.unwrap(),
                        &format!("blk_{:02}", self.layer_offset + i),
                        x,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Each branch reads the fused projection and writes a disjoint attention
    /// operand. The join precedes attention and all later scratch reuse.
    #[allow(clippy::too_many_arguments)]
    fn prepare_fused_operands<'g>(
        &'g self,
        sink: &mut Sink<'_, 'g>,
        prof: &mut Profile,
        t: u32,
        qnorm: View<'g>,
        knorm: View<'g>,
        cos: View<'g>,
        sin: View<'g>,
    ) -> Result<()> {
        let iq = self
            .int_qk
            .as_ref()
            .expect("fused operands require INT8 attention");
        let rows = t as usize;
        let before = sink.head();
        let mut ends = [Default::default(); 3];
        let compact = self.compact_projection();
        for (i, kernel, weight, codes, scales) in [
            (
                0,
                compact.map_or_else(|| self.prep_q.as_ref().unwrap(), |qkv| &qkv.q),
                qnorm,
                iq.qi.binding(),
                iq.qs.binding(),
            ),
            (
                1,
                compact.map_or_else(|| self.prep_k.as_ref().unwrap(), |qkv| &qkv.k),
                knorm,
                iq.ki.binding(),
                iq.ks.binding(),
            ),
        ] {
            sink.resume(before);
            emit(
                sink,
                kernel,
                Some(prof),
                "fused attention operands",
                &[t],
                &[t],
                &[self.fused.binding(), weight, cos, sin, codes, scales],
                &[
                    rows * self.d.qkv() * 2,
                    128 * 4,
                    rows * 48 * 4,
                    rows * 48 * 4,
                    self.capacity * self.d.inner(),
                    self.capacity * self.d.heads * 4,
                ],
            )?;
            ends[i] = sink.head();
        }
        sink.resume(before);
        if compact.is_some() {
            ends[2] = before;
        } else {
            emit(
                sink,
                self.transpose.as_ref().unwrap(),
                Some(prof),
                "fused V transpose",
                &[t],
                &[t],
                &[self.fused.binding(), self.vt_view(iq)],
                &[rows * self.d.qkv() * 2, self.d.inner() * self.capacity * 2],
            )?;
            ends[2] = sink.head();
        }
        sink.after_branches(ends)?;
        Ok(())
    }

    pub(crate) fn has_world_routing(&self) -> bool {
        self.world_attention.is_some()
    }

    pub(crate) fn world_routing(
        &mut self,
        c: &Compiler,
        stream: &mut hrx::Stream,
        codes: Option<&[i32]>,
    ) -> Result<()> {
        self.world_attention = None;
        let Some(codes) = codes else {
            return Ok(());
        };
        if self.d.attn_qk_bits != 16 || self.d.head_dim != 128 || codes.len() != self.tokens {
            return err("world routing requires f16 H3 attention and one code per row");
        }
        let stem = if self.waves == 8 {
            "attention_world8_lds_f16_wmma"
        } else {
            "attention_world_lds_f16_wmma"
        };
        let ns = format!("h3.{stem}.");
        let cfg = vec![
            (format!("{ns}q_stride"), self.d.inner().to_string()),
            (format!("{ns}kv_stride"), self.d.kv_inner().to_string()),
            (format!("{ns}out_stride"), self.attn_width.to_string()),
            (format!("{ns}tokens"), self.tokens.to_string()),
            (format!("{ns}token_capacity"), self.capacity.to_string()),
            (
                format!("{ns}scale"),
                num(1.0 / (self.d.head_dim as f64).sqrt()),
            ),
        ];
        let kernel = c.get(
            stream,
            "attention_world_family",
            &format!("h3_{stem}"),
            &cfg,
        )?;
        let mut rows = vec![0i32; self.capacity * 2];
        for (i, code) in codes.iter().enumerate() {
            rows[i * 2] = (*code).max(0);
            rows[i * 2 + 1] = (-*code).max(0);
        }
        let buffer = stream.allocate(rows.len() * 4)?;
        stream.upload(buffer.binding(), bytemuck::cast_slice(&rows))?;
        self.world_attention = Some((kernel, buffer));
        Ok(())
    }

    /// Attention, on f16 Q/K/V or on the narrowed integer operands.
    fn attend<'g>(
        &'g self,
        sink: &mut Sink<'_, 'g>,
        prof: &mut Profile,
        t: u32,
        q: View<'g>,
        k: View<'g>,
        v: View<'g>,
    ) -> Result<()> {
        // every operand here is one of the capacity-sized allocations made in `build`, at the same
        // stride the kernel was compiled with
        let cap = self.capacity;
        let rows = t as usize;
        let out = rows * self.attn_width * 2;
        let Some(int_qk) = &self.int_qk else {
            let heads = if self.d.causal {
                self.d.kv_heads
            } else {
                self.d.heads
            } as u32;
            if let Some((kernel, routing)) = &self.world_attention {
                return emit(
                    sink,
                    kernel,
                    Some(prof),
                    "world attention",
                    &[t, heads],
                    &[t],
                    &[q, k, v, self.attn.binding(), routing.binding()],
                    &[
                        cap * self.d.inner() * 2,
                        cap * self.d.kv_inner() * 2,
                        cap * self.d.kv_inner() * 2,
                        out,
                        cap * 8,
                    ],
                );
            }
            return emit(
                sink,
                &self.attention,
                Some(prof),
                "attention",
                &[t, heads],
                &[t],
                &[q, k, v, self.attn.binding()],
                &[
                    cap * self.d.inner() * 2,
                    cap * self.d.kv_inner() * 2,
                    cap * self.d.kv_inner() * 2,
                    out,
                ],
            );
        };

        let codes = if self.d.attn_i4 { 64 } else { 128 };
        if !self.fused_operands {
            // K mean smoothing: off by default, having measured worse.
            let smooth = env_once("H3_KSMOOTH") == Some("1");
            if smooth {
                emit(
                    sink,
                    self.colmean.as_ref().expect("built with integer QK"),
                    Some(prof),
                    "attention operands",
                    &[t],
                    &[t],
                    &[k, int_qk.kmean.binding()],
                    &[rows * self.d.inner() * 2, self.d.inner() * 4],
                )?;
            }
            // integer QK^T is MHA with head 128 only, so q and k share the inner width; a code is 64
            // bytes per head in int4 and 128 in int8
            // `prepare` writes the `t` rows of the call; the attention that follows indexes its whole
            // capacity, so the two differ and both appear below
            let operand = [
                rows * self.d.inner() * 2,
                self.d.inner() * 4,
                rows * self.d.heads * codes,
                rows * self.d.heads * 4,
            ];
            // These three launches may overlap. They read Q, K and V (possibly from fused QKV), share
            // `zmean` read-only, and write six allocations no other two of them touch, so each waits for
            // what came before rather than for its neighbours.
            let before = sink.head();
            let mut ends = [Default::default(); 3];
            emit(
                sink,
                self.prep_q.as_ref().expect("built with integer QK"),
                Some(prof),
                "attention operands",
                &[t],
                &[t],
                &[
                    q,
                    int_qk.zmean.binding(),
                    int_qk.qi.binding(),
                    int_qk.qs.binding(),
                ],
                &operand,
            )?;
            ends[0] = sink.head();
            sink.resume(before);
            emit(
                sink,
                self.prep_k.as_ref().expect("built with integer QK"),
                Some(prof),
                "attention operands",
                &[t],
                &[t],
                &[
                    k,
                    if smooth {
                        int_qk.kmean.binding()
                    } else {
                        int_qk.zmean.binding()
                    },
                    int_qk.ki.binding(),
                    int_qk.ks.binding(),
                ],
                &operand,
            )?;
            ends[1] = sink.head();
            sink.resume(before);
            let (v_source, v_stride) = if self.direct_v {
                (self.fused.binding(), self.d.qkv())
            } else {
                (v, self.d.inner())
            };
            emit(
                sink,
                self.transpose.as_ref().expect("built with integer QK"),
                Some(prof),
                "attention operands",
                // The plain transpose uses 32-row tiles while head-major attention
                // reads 64 keys. Clear the full tail when V reuses activation storage:
                // masking a padded key cannot prevent 0 * NaN from poisoning WMMA.
                &[if self.direct_v { t } else { cap as u32 }],
                &[t],
                &[v_source, self.vt_view(int_qk)],
                &[rows * v_stride * 2, self.d.inner() * cap * 2],
            )?;
            ends[2] = sink.head();
            sink.after_branches(ends)?;
        }
        emit(
            sink,
            &self.attention,
            Some(prof),
            "attention",
            &[t, self.d.heads as u32],
            &[t],
            &[
                int_qk.qi.binding(),
                int_qk.qs.binding(),
                int_qk.ki.binding(),
                int_qk.ks.binding(),
                self.vt_view(int_qk),
                self.attn.binding(),
            ],
            &[
                cap * self.d.heads * codes,
                cap * self.d.heads * 4,
                cap * self.d.heads * codes,
                cap * self.d.heads * 4,
                self.d.inner() * cap * 2,
                out,
            ],
        )
    }

    fn dump(&self, stream: &mut hrx::Stream, dir: &str, name: &str, x: View<'_>) -> Result<()> {
        let bytes = self.tokens * self.d.hidden * 4;
        let mut host = vec![0u8; bytes];
        stream.read_blocking(x, &mut host)?;
        let path = std::path::Path::new(dir).join(format!("{}_{name}.f32", self.tag));
        let _ = std::fs::write(path, &host);
        Ok(())
    }
}
