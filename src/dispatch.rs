//! The kernel builders the stacks dispatch through: the prepare family that produces a GEMM's A
//! operand, and the GEMM family itself.
//!
//! Each one decides its stem, configuration and workload indices from the model shape.
//! The compiler supplies launch geometry. Those decisions are the ones `model.rs` holds, so the operand a plan laid out and the operand a
//! kernel reads agree on their pitch.
use crate::compile::{num, Cfg, Compiler};
use crate::model::*;
use hrx::View;
use std::collections::BTreeMap;
use std::time::Instant;

pub type Result<T> = std::result::Result<T, crate::compile::Error>;

/// Opt-in stage diagnostics. `H3_PROFILE=1` times synchronized host dispatch;
/// `H3_PROFILE=device` records HRX device-clock intervals and emits JSON evidence.
#[derive(Default)]
pub struct Profile {
    pub on: bool,
    device: bool,
    timings: hrx::benchmark::StageTimings,
}

impl Profile {
    /// Whether diagnostics use HRX device timestamps instead of host timing.
    pub fn device_enabled(&self) -> bool {
        self.on && self.device
    }

    pub fn from_env() -> Self {
        Self {
            on: std::env::var_os("H3_PROFILE").is_some_and(|v| !v.is_empty() && v != "0"),
            device: std::env::var("H3_PROFILE").as_deref() == Ok("device"),
            timings: hrx::benchmark::StageTimings::new(),
        }
    }

    pub fn total_seconds(&self) -> f64 {
        self.timings.totals_ms().values().sum::<f64>() * 1e-3
    }

    /// The stages worth naming, largest first: any taking more than `floor` of the total.
    ///
    /// Both modes serialize launches. Device intervals include timestamp/barrier overhead;
    /// neither mode represents ordinary inference latency.
    pub fn report(&self, floor: f64) -> String {
        let total = self.total_seconds();
        if total <= 0.0 {
            return String::new();
        }
        let totals = self.timings.totals_ms();
        let mut stages: Vec<(&String, &f64)> = totals.iter().collect();
        stages.sort_by(|a, b| b.1.total_cmp(a.1));
        let clock = if self.device {
            "device intervals"
        } else {
            "host dispatch"
        };
        let mut out = format!("{clock} {total:.1} s:");
        for (name, micros) in stages {
            if *micros > floor * total * 1e3 {
                out.push_str(&format!("  {name} {:.2}s", micros * 1e-3));
            }
        }
        out
    }

    /// Empties the counters, so the next phase is reported on its own.
    pub fn take(&mut self) -> BTreeMap<String, f64> {
        self.timings
            .take_totals_ms()
            .into_iter()
            .map(|(name, milliseconds)| (name, milliseconds * 1e3))
            .collect()
    }
}

/// One launch, timed into `profile` when it is on.
///
/// # Safety
///
/// Inherits [`hrx::Stream::dispatch`]'s contract: `grid`, `block`, `scalars` and `bindings` must be what
/// `kernel` was compiled for. Private to the crate, and every caller goes through [`checked`], which
/// discharges the binding half of that contract against the extents the kernel was configured with.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch(
    stream: &mut hrx::Stream,
    kernel: &hrx::Kernel,
    profile: Option<&mut Profile>,
    stage: &str,
    grid: [u32; 3],
    block: [u32; 3],
    scalars: &[u32],
    bindings: &[View<'_>],
) -> Result<()> {
    // Every H3 scalar is an unsigned Loom index. HRX handles the compiler's
    // checked 32/64-bit index lowering; arbitrary mixed scalars are never inferred.
    crate::scheduling::yield_if_waiting(stream)?;
    let constants = hrx::Constants::indices(kernel, scalars)?;
    match profile {
        Some(p) if p.on && p.device => {
            stream.synchronize()?;
            let mut graph = stream.owned_graph()?;
            // Safety: identical dispatch contract to the ordinary path below.
            unsafe { graph.dispatch(&[], kernel, grid, block, &constants, bindings)? };
            let retained_binding_bytes = graph.binding_bytes();
            let mut graph = graph.finish_profiled(&[stage.to_string()])?;
            let started = Instant::now();
            let device = stream.launch_profiled(&mut graph)?;
            let host_ms = started.elapsed().as_secs_f64() * 1e3;
            p.timings.push(stage, device.interval_union_ms)?;
            eprintln!(
                "H3_GPU_PROFILE {}",
                serde_json::json!({
                    "stage": stage, "symbol": kernel.symbol(), "grid": grid, "block": block,
                    "scalars": scalars, "binding_bytes": bindings.iter().map(|v| v.len()).collect::<Vec<_>>(),
                    "retained_binding_bytes": retained_binding_bytes,
                    "replay_host_ms": host_ms, "device": device,
                })
            );
        }
        Some(p) if p.on => {
            stream.synchronize()?;
            let started = Instant::now();
            unsafe { stream.dispatch(kernel, grid, block, &constants, bindings)? };
            stream.synchronize()?;
            p.timings
                .push(stage, started.elapsed().as_secs_f64() * 1e3)?;
        }
        _ => unsafe { stream.dispatch(kernel, grid, block, &constants, bindings)? },
    }
    Ok(())
}

/// A launch whose bindings have been checked against the extents its kernel addresses.
///
/// This is what lets everything above it be safe. A kernel is compiled from a set of extents — widths,
/// strides, token capacities — and `required` restates that same arithmetic in bytes per binding, so
/// the check is not a guess about what the kernel does: it is the numbers the kernel was built from. A
/// binding shorter than its entry is a caller's mistake, and it becomes an error here rather than an
/// out-of-bounds access on the device.
///
/// The bound is the extent the kernel *addresses*, which is not always the extent it fills: a GEMM
/// tiled 64 rows at a time reads its A operand at the compiled pitch, and an attention kernel indexes
/// to its token capacity rather than to the tokens of the call. Where the two differ the padded number
/// is the one that belongs here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn checked(
    stream: &mut hrx::Stream,
    kernel: &crate::compile::Kernel,
    profile: Option<&mut Profile>,
    stage: &str,
    workload: &[u32],
    scalars: &[u32],
    bindings: &[View<'_>],
    required: &[usize],
) -> Result<()> {
    emit(
        &mut Sink::Stream(stream),
        kernel,
        profile,
        stage,
        workload,
        scalars,
        bindings,
        required,
    )
}

/// Dependencies passed directly to the next graph dispatch.
#[derive(Clone, Copy, Default)]
pub enum Dependencies {
    #[default]
    None,
    One(hrx::Node),
    Three([hrx::Node; 3]),
}

impl Dependencies {
    fn as_slice(&self) -> &[hrx::Node] {
        match self {
            Self::None => &[],
            Self::One(node) => std::slice::from_ref(node),
            Self::Three(nodes) => nodes,
        }
    }
}

/// Where a launch goes: onto an ordered stream or into a dependency graph.
/// Consecutive launches depend on their predecessors unless a builder resumes
/// from a common producer and passes the branch endings to their consumer.
pub enum Sink<'s, 'g> {
    Stream(&'s mut hrx::Stream),
    Graph {
        graph: &'s mut hrx::Graph<'g>,
        after: Dependencies,
    },
    /// Record the same dependency graph and collect one label per dispatch for
    /// `Graph::finish_profiled`. Use a fresh graph and empty labels together.
    /// HRX's diagnostic markers still serialize execution; this removes the
    /// per-dispatch host round trips, not the instrumentation barriers.
    ProfiledGraph {
        graph: &'s mut hrx::Graph<'g>,
        after: Dependencies,
        labels: &'s mut Vec<String>,
    },
}

impl Sink<'_, '_> {
    /// The next launch's dependencies, for starting independent branches from
    /// the same producer. An eager stream already orders every operation.
    pub fn head(&self) -> Dependencies {
        match self {
            Sink::Stream(_) => Dependencies::None,
            Sink::Graph { after, .. } | Sink::ProfiledGraph { after, .. } => *after,
        }
    }

    /// Start a branch from these dependencies.
    pub fn resume(&mut self, dependencies: Dependencies) {
        if let Sink::Graph { after, .. } | Sink::ProfiledGraph { after, .. } = self {
            *after = dependencies;
        }
    }

    /// Have the next launch wait directly for three branch endings. This does
    /// not insert an empty native node or split the command-buffer partition.
    pub fn after_branches(&mut self, ends: [Dependencies; 3]) -> Result<()> {
        if let Sink::Graph { after, .. } | Sink::ProfiledGraph { after, .. } = self {
            let [Dependencies::One(a), Dependencies::One(b), Dependencies::One(c)] = ends else {
                return Err(crate::compile::Error::Io(
                    "each branch must end in a dispatch".into(),
                ));
            };
            *after = Dependencies::Three([a, b, c]);
        }
        Ok(())
    }
}

/// Graph execution cannot report individual stages or read intermediate blocks.
/// Check this on every call, including when a graph is already cached.
pub(crate) fn graph_enabled(profile: &Profile) -> bool {
    crate::stack::env_once("H3_GRAPH").is_some_and(|v| !v.is_empty() && v != "0")
        && !profile.on
        && crate::stack::env_once("H3_DUMP_BLOCKS").is_none()
}

/// A launch whose bindings have been checked, sent wherever `sink` says.
/// `workload` supplies the launch function's indices; `scalars` supplies the device
/// entry's indices. Attention, for example, uses `[tokens, heads]` for its workload
/// and `[tokens]` for its device arguments. Geometry comes only from the artifact.
#[allow(clippy::too_many_arguments)]
pub fn emit<'g>(
    sink: &mut Sink<'_, 'g>,
    kernel: &'g crate::compile::Kernel,
    profile: Option<&mut Profile>,
    stage: &str,
    workload: &[u32],
    scalars: &[u32],
    bindings: &[View<'g>],
    required: &[usize],
) -> Result<()> {
    if bindings.len() != required.len() {
        return Err(crate::compile::Error::Io(format!(
            "{stage}: expected a bound for every binding"
        )));
    }
    for (i, (view, need)) in bindings.iter().zip(required).enumerate() {
        if view.len() < *need {
            return Err(crate::compile::Error::Io(format!(
                "{stage}: binding {i} is {} bytes, the kernel addresses {need}",
                view.len()
            )));
        }
    }
    match sink {
        Sink::Stream(stream) => {
            // The kernel is built here if its batch has not been built already, which is what makes
            // the handle safe to hold: nothing can dispatch one that was never compiled.
            let loaded = kernel.resolve(stream)?;
            let config = kernel.launch_config(loaded, workload)?;
            let (grid, block) = (config.workgroup_count, config.workgroup_size);
            let kernel = loaded;
            // Safety: every binding is at least as long as the extent this kernel was compiled to
            // address, checked immediately above. The compiler evaluates geometry from the
            // model workload; the builder supplies declaration-order scalar arguments.
            unsafe {
                launch(
                    stream, kernel, profile, stage, grid, block, scalars, bindings,
                )
            }
        }
        Sink::Graph { graph, after } | Sink::ProfiledGraph { graph, after, .. } => {
            // Recording cannot build a kernel: there is no stream to load it onto. A recording is
            // therefore made after the same work has run once, which is what leaves them all built.
            let loaded = kernel.built().ok_or_else(|| {
                crate::compile::Error::Io(format!("{stage}: recorded before its kernel was built"))
            })?;
            let config = kernel.launch_config(loaded, workload)?;
            let (grid, block) = (config.workgroup_count, config.workgroup_size);
            let kernel = loaded;
            let constants = hrx::Constants::indices(kernel, scalars)?;
            // Safety: as the eager arm, with compiler-authored geometry and checked bindings.
            // Workload, scalar arguments and addresses stay fixed for every replay.
            let node = unsafe {
                graph.dispatch(after.as_slice(), kernel, grid, block, &constants, bindings)?
            };
            *after = Dependencies::One(node);
            if let Sink::ProfiledGraph { labels, .. } = sink {
                labels.push(stage.to_string());
            }
            Ok(())
        }
    }
}

/// The most buffers any of these kernels binds.
const MAX_BINDINGS: usize = 8;

/// One launch's bindings and the extents they must cover, built on the stack.
///
/// The pair travels together because [`checked`] reads them in step, and building them as two
/// `Vec`s meant two allocations per launch — of which a denoising step makes thousands. Every
/// kernel binds at least one buffer, so the first one also fills the slots that stay unused.
struct Args<'v> {
    views: [View<'v>; MAX_BINDINGS],
    need: [usize; MAX_BINDINGS],
    n: usize,
}

impl<'v> Args<'v> {
    fn new(view: View<'v>, need: usize) -> Self {
        let mut args = Self {
            views: [view; MAX_BINDINGS],
            need: [0; MAX_BINDINGS],
            n: 1,
        };
        args.need[0] = need;
        args
    }

    fn push(&mut self, view: View<'v>, need: usize) {
        assert!(self.n < MAX_BINDINGS, "more than {MAX_BINDINGS} bindings");
        self.views[self.n] = view;
        self.need[self.n] = need;
        self.n += 1;
    }

    fn views(&self) -> &[View<'v>] {
        &self.views[..self.n]
    }

    fn need(&self) -> &[usize] {
        &self.need[..self.n]
    }
}

/// One `i32` per row, each of them a row of a modulation table.
///
/// The prepare, residual GEMM and `norm_mod_f32` kernels take that value as a table index under an
/// `index.assume` — `lt(%cls_idx0, %classes)` — so the device does not range-check it, and a class
/// past the table's rows reads memory the table does not own. Checking the values at the launch
/// would mean reading the buffer back from the device, which is a synchronise on every dispatch.
///
/// So the check happens where the values are written, and the bound they were checked against
/// travels with them in this type. A kernel takes these rows only when its own table is at least
/// that wide, which is what `ClassRows::against` decides. The buffer is only ever written here,
/// so a `Classes` that exists has been checked.
pub struct Classes {
    buf: hrx::Buffer,
    capacity: usize,
    /// how many leading rows hold checked values; the rest of the allocation is not offered
    written: usize,
    /// every written value is less than this
    bound: usize,
}

impl Classes {
    /// `rows` of class zero, which is a row of every table.
    pub fn zeroed(stream: &mut hrx::Stream, rows: usize) -> Result<Self> {
        let bytes = rows.max(1) * 4;
        let buf = stream.allocate_zeroed(bytes)?;
        Ok(Self {
            buf,
            capacity: rows,
            written: rows,
            bound: 1,
        })
    }

    /// Uploads `values` as the leading rows, refusing any that is not a row of a `classes`-row table.
    ///
    /// A refusal leaves nothing offered: the rows are marked unwritten first, so a caller that
    /// ignores the error cannot bind the stale ones.
    pub fn write(
        &mut self,
        stream: &mut hrx::Stream,
        values: &[i32],
        classes: usize,
    ) -> Result<()> {
        self.written = 0;
        checkable(values, classes, self.capacity)?;
        stream.upload_at(&self.buf, 0, bytemuck::cast_slice(values))?;
        self.written = values.len();
        self.bound = classes;
        Ok(())
    }

    /// Every row that has been checked.
    pub fn all(&self) -> ClassRows<'_> {
        self.slice(0, self.written)
    }

    /// `rows` of them from `from`, which is how a stage takes the classes of its own span.
    pub fn slice(&self, from: usize, rows: usize) -> ClassRows<'_> {
        assert!(
            from + rows <= self.written,
            "class rows past what was written"
        );
        ClassRows {
            view: self.buf.slice(from * 4, rows * 4),
            rows,
            bound: self.bound,
        }
    }
}

/// Whether every value is a row of a `classes`-row table, which is the half of [`Classes::write`]
/// that needs no device.
pub(crate) fn classes_fit(values: &[i32], classes: usize) -> Result<()> {
    if let Some(bad) = values.iter().find(|v| **v < 0 || **v as usize >= classes) {
        return Err(crate::compile::Error::Io(format!(
            "class {bad} is not one of the {classes} a table has"
        )));
    }
    Ok(())
}

/// What [`Classes::write`] accepts, without a device: rows that fit, each one a row of the table.
fn checkable(values: &[i32], classes: usize, capacity: usize) -> Result<()> {
    if values.len() > capacity {
        return Err(crate::compile::Error::Io(format!(
            "{} classes do not fit {capacity} rows",
            values.len()
        )));
    }
    classes_fit(values, classes)
}

/// A run of checked class rows, and the table width they were checked against.
#[derive(Clone, Copy)]
pub struct ClassRows<'a> {
    view: View<'a>,
    rows: usize,
    bound: usize,
}

impl<'a> ClassRows<'a> {
    /// The binding, once the kernel's own table has been found wide enough for these values and long
    /// enough for its launch.
    pub(crate) fn against(&self, stage: &str, tokens: usize, classes: usize) -> Result<View<'a>> {
        if self.rows < tokens {
            return Err(crate::compile::Error::Io(format!(
                "{stage}: {tokens} rows want a class each, {} given",
                self.rows
            )));
        }
        if self.bound > classes {
            return Err(crate::compile::Error::Io(format!(
                "{stage}: classes checked against {} rows, the table has {classes}",
                self.bound
            )));
        }
        Ok(self.view)
    }
}

/// Storage at projection/preparation boundaries, independent of matrix operand precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationType {
    F16,
    F32,
}
impl ActivationType {
    pub fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Produces a GEMM's A operand: `norm` and `lnorm` normalise and modulate the f32 residual stream,
/// `plain` prepares an existing f16 or f32 row. The int8 forms also write a per-token scale; the float ones
/// write rows and nothing else.
pub struct Prepare {
    kernel: crate::compile::Kernel,
    form: String,
    input_type: ActivationType,
    elem: String,
    /// the extents the kernel was compiled from, kept so `run` can bound its bindings
    width: usize,
    out_stride: usize,
    classes: usize,
}

impl Prepare {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        form: &str,
        elem: &str,
        width: usize,
        eps: f32,
        classes: usize,
        out_stride: usize,
    ) -> Result<Self> {
        Self::build_with_input(
            c,
            stream,
            form,
            elem,
            width,
            eps,
            classes,
            out_stride,
            if form == "plain" {
                ActivationType::F16
            } else {
                ActivationType::F32
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_input(
        c: &Compiler,
        stream: &mut hrx::Stream,
        form: &str,
        elem: &str,
        width: usize,
        eps: f32,
        classes: usize,
        out_stride: usize,
        input_type: ActivationType,
    ) -> Result<Self> {
        if form != "plain" && input_type != ActivationType::F32 {
            return Err(crate::compile::Error::Io(
                "normalization requires f32 input".into(),
            ));
        }
        if form == "plain" && input_type == ActivationType::F32 && elem == "f16" {
            return Err(crate::compile::Error::Io(
                "f32 plain preparation requires quantized or bf16 operands".into(),
            ));
        }
        let tiled = form == "plain" && quantised(elem) && width * 4 > 65536;
        let stem = if tiled {
            format!(
                "prepare_plain_tiled{}_{}",
                if input_type == ActivationType::F32 {
                    "_f32"
                } else {
                    ""
                },
                elem
            )
        } else if form == "plain" && input_type == ActivationType::F32 {
            format!("prepare_plain_f32_{elem}")
        } else {
            format!("prepare_{form}_{elem}")
        };
        let lanes = (if tiled {
            Some(256)
        } else if form == "plain"
            && elem == "i8"
            && width == FFN
            && input_type == ActivationType::F32
        {
            // Two chunks per lane fill more waves while retaining a single
            // Hadamard pass over the FFN row.
            Some(896)
        } else if form == "norm" && elem == "i8" && width == HID {
            // Three eight-value chunks per lane reduce the normalization and
            // Hadamard work per thread while keeping short rows efficient.
            Some(224)
        } else if form == "plain"
            && elem == "i8"
            && width == INNER
            && input_type == ActivationType::F16
        {
            // Two eight-value chunks per lane improve occupancy for the attention output row.
            Some(448)
        } else {
            lanes_for(width)
        })
        .ok_or_else(|| {
            crate::compile::Error::Io(format!("no prepare lane count for width {width}"))
        })?;
        let ns = format!("h3.{stem}.");
        let mut cfg: Cfg = vec![
            (format!("{ns}width"), width.to_string()),
            (format!("{ns}lanes"), lanes.to_string()),
        ];
        if form != "plain" {
            cfg.push((format!("{ns}eps"), num(f64::from(eps))));
            cfg.push((format!("{ns}classes"), classes.to_string()));
        }
        // the operand rows' pitch, which is the GEMM's k_stride
        cfg.push((
            format!("{ns}out_stride"),
            if out_stride != 0 { out_stride } else { width }.to_string(),
        ));
        let module = if tiled {
            "prepare_plain_tiled".into()
        } else {
            format!("prepare_{elem}_family")
        };
        let kernel = c.get(stream, &module, &format!("h3_{stem}"), &cfg)?;
        Ok(Self {
            kernel,
            form: form.into(),
            input_type,
            elem: elem.into(),
            width,
            out_stride: if out_stride != 0 { out_stride } else { width },
            classes,
        })
    }

    /// norm forms take `(x, weight, table, cls)`; plain takes `(h)` alone. `a_s` is written only by
    /// the int8 forms.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        stage: &str,
        tokens: u32,
        x: View<'_>,
        norm: Option<(View<'_>, View<'_>, ClassRows<'_>)>,
        a_q: View<'_>,
        a_s: Option<View<'_>>,
    ) -> Result<()> {
        self.emit(
            &mut Sink::Stream(stream),
            profile,
            stage,
            tokens,
            x,
            norm,
            a_q,
            a_s,
        )
    }

    /// As [`Prepare::run`], sent wherever `sink` says.
    #[allow(clippy::too_many_arguments)]
    pub fn emit<'g>(
        &'g self,
        sink: &mut Sink<'_, 'g>,
        profile: Option<&mut Profile>,
        stage: &str,
        tokens: u32,
        x: View<'g>,
        norm: Option<(View<'g>, View<'g>, ClassRows<'g>)>,
        a_q: View<'g>,
        a_s: Option<View<'g>>,
    ) -> Result<()> {
        let t = tokens as usize;
        // Input storage is independent of the quantized/BF16 matrix operand format.
        let in_bytes = self.input_type.bytes();
        let mut args = Args::new(x, t * self.width * in_bytes);
        if self.form != "plain" {
            let (weight, table, cls) =
                norm.expect("a norm prepare needs its weight, table and class");
            // the norm's weight, its (scale, shift) table per class, and a class per row
            args.push(weight, self.width * 4);
            args.push(table, 2 * self.classes * self.width * 4);
            args.push(cls.against(stage, t, self.classes)?, t * 4);
        }
        args.push(a_q, t * self.out_stride * elem_bits(&self.elem) / 8);
        if quantised(&self.elem) {
            args.push(a_s.expect("an int8 prepare writes a token scale"), t * 4);
        }
        emit(
            sink,
            &self.kernel,
            profile,
            stage,
            &[tokens],
            &[tokens],
            args.views(),
            args.need(),
        )
    }
}

/// A GEMM of the int8, f16 or bf16 family for one (K, N, row group).
pub struct Gemm {
    kernel: crate::compile::Kernel,
    bounded_kernel: Option<crate::compile::Kernel>,
    n: usize,
    resid: bool,
    bias: bool,
    elem: String,
    m_group: u32,
    /// the extents the kernel was compiled from, kept so `run` can bound its bindings. The output
    /// is narrower than N in the SwiGLU forms, where the gate consumes half the columns, and it is
    /// its storage width follows the explicitly selected output type.
    k_stride: usize,
    classes: usize,
    out_width: usize,
    out_bytes: usize,
    compact_qkv: bool,
}

/// Which workgroup tile the decoder uses. `Plain` is the general 256x128; the other two are the
/// measured decoder shapes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tile {
    Plain,
    Wide,
    Fast,
}

impl Gemm {
    const ROW_BOUND: usize = 65536;

    // Keep the general kernel: callers may run more rows than they built for.
    // Smaller row bounds let the compiler narrow intermediate address arithmetic.
    fn build_bounded(
        c: &Compiler,
        stream: &mut hrx::Stream,
        module: &str,
        stem: &str,
        mut cfg: Cfg,
        tokens: usize,
    ) -> Result<(crate::compile::Kernel, Option<crate::compile::Kernel>)> {
        let bound_key = format!("h3.{stem}.rows_bound");
        cfg.push((bound_key.clone(), "16777216".into()));
        let symbol = format!("h3_{stem}");
        let general = c.get(stream, module, &symbol, &cfg)?;
        let bounded = if tokens <= Self::ROW_BOUND {
            cfg.pop();
            cfg.push((bound_key, Self::ROW_BOUND.to_string()));
            Some(c.get(stream, module, &symbol, &cfg)?)
        } else {
            None
        };
        Ok((general, bounded))
    }

    /// INT8 MHA projection with Q/K rows followed by transposed V. The output
    /// needs `(tokens * 2 + tokens.div_ceil(256) * 256) * n / 3` FP16 elements.
    pub fn build_compact_qkv(
        c: &Compiler,
        stream: &mut hrx::Stream,
        k: usize,
        n: usize,
        tokens: usize,
        k_stride: usize,
    ) -> Result<Self> {
        let m_group = gemm_m_group_for(tokens, k, n, 8);
        let ns = "h3.gemm_i8_qkv_256.";
        let cfg = vec![
            (format!("{ns}k_size"), k.to_string()),
            (format!("{ns}n_size"), n.to_string()),
            (format!("{ns}k_stride"), k_stride.to_string()),
            (format!("{ns}m_group"), m_group.to_string()),
        ];
        let (kernel, bounded_kernel) =
            Self::build_bounded(c, stream, "gemm_packed_256", "gemm_i8_qkv_256", cfg, tokens)?;
        Ok(Self {
            kernel,
            bounded_kernel,
            n,
            resid: false,
            bias: false,
            elem: "i8".into(),
            m_group,
            k_stride,
            classes: 1,
            out_width: n,
            out_bytes: 2,
            compact_qkv: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        mode: &str,
        elem: &str,
        bias: bool,
        gate_first: bool,
        k_size: usize,
        n_size: usize,
        tokens: usize,
        classes: usize,
        k_stride: usize,
        tile: Tile,
        out_stride: usize,
    ) -> Result<Self> {
        Self::build_with_output(
            c,
            stream,
            mode,
            elem,
            bias,
            gate_first,
            k_size,
            n_size,
            tokens,
            classes,
            k_stride,
            tile,
            out_stride,
            if mode == "resid" || mode == "f32" {
                ActivationType::F32
            } else {
                ActivationType::F16
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_output(
        c: &Compiler,
        stream: &mut hrx::Stream,
        mode: &str,
        elem: &str,
        bias: bool,
        gate_first: bool,
        k_size: usize,
        n_size: usize,
        tokens: usize,
        classes: usize,
        k_stride: usize,
        tile: Tile,
        out_stride: usize,
        output_type: ActivationType,
    ) -> Result<Self> {
        if !matches!(mode, "plain" | "f32" | "resid" | "swiglu") {
            return Err(crate::compile::Error::Io(format!(
                "unsupported GEMM mode {mode}"
            )));
        }
        let mode = match (mode, output_type) {
            ("plain", ActivationType::F32) => "f32",
            ("swiglu", ActivationType::F32) => "swiglu_f32",
            ("resid" | "f32", ActivationType::F16) => {
                return Err(crate::compile::Error::Io(
                    "f32 GEMM requires f32 output".into(),
                ))
            }
            (mode, _) => mode,
        };
        if output_type == ActivationType::F32
            && mode != "resid"
            && (tile != Tile::Plain || elem == "f16" || (mode == "f32" && bias))
        {
            return Err(crate::compile::Error::Io(
                "unsupported f32 GEMM output variant".into(),
            ));
        }
        if mode == "swiglu_f32"
            && ((elem == "bf16" && (bias || !gate_first))
                || (quantised(elem) && bias == gate_first))
        {
            return Err(crate::compile::Error::Io(
                "unsupported f32 SwiGLU gate/bias layout".into(),
            ));
        }
        let swiglu = mode.starts_with("swiglu");
        let (wide, fast) = (tile == Tile::Wide, tile == Tile::Fast);
        let resid = mode == "resid";
        if (wide || fast)
            && (elem != "f16" || !bias || !n_size.is_multiple_of(256) || (swiglu && gate_first))
        {
            return Err(crate::compile::Error::Io(
                "decoder GEMM requires the biased f16 family and N divisible by 256".into(),
            ));
        }
        let m_group = if fast {
            vae_fast_m_group_for(tokens, k_size, n_size)
        } else {
            gemm_m_group_for(tokens, k_size, n_size, elem_bits(elem))
        };
        // Measured with image (8K..20K rows) and video sequences. Keep the
        // general tile for shorter prompts/canvases; both paths retain FP32 SwiGLU.
        let long_dit_swiglu = elem == "i8"
            && mode == "swiglu_f32"
            && !bias
            && gate_first
            && tile == Tile::Plain
            && k_size == HID
            && n_size == 2 * FFN
            && tokens >= 8192;
        let stem = if long_dit_swiglu {
            "gemm_i8_swiglu_f32_192x256".into()
        } else {
            format!(
                "gemm_{elem}{}{}_256{}{}",
                if wide {
                    "_wide"
                } else if fast {
                    "_fast"
                } else {
                    ""
                },
                if mode == "plain" {
                    String::new()
                } else {
                    format!("_{mode}")
                },
                if bias { "b" } else { "" },
                if swiglu && !gate_first { "_gs" } else { "" },
            )
        };
        let ns = format!("h3.{stem}.");
        let mut cfg: Cfg = vec![
            (format!("{ns}k_size"), k_size.to_string()),
            (format!("{ns}n_size"), n_size.to_string()),
            (format!("{ns}m_group"), m_group.to_string()),
        ];
        if resid {
            cfg.push((format!("{ns}classes"), classes.to_string()));
        }
        // the operand row pitch: see gemm_pitch
        cfg.push((
            format!("{ns}k_stride"),
            if k_stride != 0 { k_stride } else { k_size }.to_string(),
        ));
        let mut out_width = if swiglu { n_size / 2 } else { n_size };
        if (wide || fast) && swiglu {
            let stride = if out_stride != 0 {
                out_stride
            } else {
                n_size / 2
            };
            if stride < n_size / 2 || stride > 65536 || !stride.is_multiple_of(128) {
                return Err(crate::compile::Error::Io(
                    "invalid wide SwiGLU output stride".into(),
                ));
            }
            cfg.push((format!("{ns}out_stride"), stride.to_string()));
            out_width = stride;
        }
        let module = if long_dit_swiglu {
            "gemm_swiglu_dit".into()
        } else if tile == Tile::Plain && quantised(elem) {
            "gemm_packed_256".into()
        } else if tile == Tile::Plain {
            format!("gemm_{elem}_family")
        } else {
            stem.clone()
        };
        let bounded_residual = elem == "i8" && resid && !bias && tile == Tile::Plain;
        let (kernel, bounded_kernel) = if long_dit_swiglu || bounded_residual {
            Self::build_bounded(c, stream, &module, &stem, cfg, tokens)?
        } else {
            (c.get(stream, &module, &format!("h3_{stem}"), &cfg)?, None)
        };
        Ok(Self {
            kernel,
            bounded_kernel,
            n: n_size,
            resid,
            bias,
            elem: elem.into(),
            m_group,
            k_stride: if k_stride != 0 { k_stride } else { k_size },
            classes,
            out_width,
            out_bytes: output_type.bytes(),
            compact_qkv: false,
        })
    }

    /// `(tokens, a_q, w_q[, w_s, a_s], out[, gate, cls][, bias])` — the float operands carry no scales.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        stage: &str,
        tokens: u32,
        a_q: View<'_>,
        w_q: View<'_>,
        scales: Option<(View<'_>, View<'_>)>,
        out: View<'_>,
        residual: Option<(View<'_>, ClassRows<'_>)>,
        bias: Option<View<'_>>,
    ) -> Result<()> {
        self.emit(
            &mut Sink::Stream(stream),
            profile,
            stage,
            tokens,
            a_q,
            w_q,
            scales,
            out,
            residual,
            bias,
        )
    }

    /// As [`Gemm::run`], sent wherever `sink` says.
    #[allow(clippy::too_many_arguments)]
    pub fn emit<'g>(
        &'g self,
        sink: &mut Sink<'_, 'g>,
        profile: Option<&mut Profile>,
        stage: &str,
        tokens: u32,
        a_q: View<'g>,
        w_q: View<'g>,
        scales: Option<(View<'g>, View<'g>)>,
        out: View<'g>,
        residual: Option<(View<'g>, ClassRows<'g>)>,
        bias: Option<View<'g>>,
    ) -> Result<()> {
        let t = tokens as usize;
        let bytes = elem_bits(&self.elem) / 8;
        // Both operands are pitched to `k_stride` in the operand's element type, and every access is
        // guarded to the token count, so the row extent is `t` rather than the grid's rounded-up
        // cover. The int8 forms read the same rows as packed quads, which is the same byte count.
        let mut args = Args::new(a_q, t * self.k_stride * bytes);
        args.push(w_q, self.n * self.k_stride * bytes);
        if quantised(&self.elem) {
            let (w_s, a_s) = scales.expect("an int8 GEMM needs its weight and token scales");
            args.push(w_s, self.n * 4);
            args.push(a_s, t * 4);
        }
        let padding = if self.compact_qkv {
            (t.div_ceil(256) * 256 - t) * (self.n / 3)
        } else {
            0
        };
        args.push(out, (t * self.out_width + padding) * self.out_bytes);
        if self.resid {
            let (gate, cls) = residual.expect("a residual GEMM needs its gate and class rows");
            args.push(gate, self.classes * self.n * 4);
            args.push(cls.against(stage, t, self.classes)?, t * 4);
        }
        if self.bias {
            args.push(bias.expect("a biased GEMM needs its bias"), self.n * 4);
        }
        let kernel = if (1..=Self::ROW_BOUND).contains(&t) {
            self.bounded_kernel.as_ref().unwrap_or(&self.kernel)
        } else {
            &self.kernel
        };
        emit(
            sink,
            kernel,
            profile,
            stage,
            &[tokens],
            &[tokens],
            args.views(),
            args.need(),
        )
    }

    pub fn m_group(&self) -> u32 {
        self.m_group
    }
}

/// A causal 3-D convolution as an implicit GEMM over channels-last f16.
///
/// The VAE encoder's whole stack is these: the taps are folded into the K dimension, so a 3x3x3
/// convolution over 128 channels is a GEMM with K = 27*128 rounded up to a multiple of 32. The `add`
/// form takes a residual as a fifth binding, which is how a ResNet block's second convolution and its
/// skip are one dispatch.
pub struct Conv3d {
    kernel: crate::compile::Kernel,
    cout_pad: usize,
    /// the extents the kernel was compiled from
    in_rows: usize,
    cin_stride: usize,
    k_size: usize,
    /// the output extents, which the caller needs to drive the next layer
    pub tout: usize,
    pub ho: usize,
    pub wo: usize,
}

impl Conv3d {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        add: bool,
        frames: usize,
        h: usize,
        w: usize,
        stride: usize,
        tstride: usize,
        taps_t: usize,
        cin_pad: usize,
        cin_stride: usize,
        k_size: usize,
        cout_pad: usize,
    ) -> Result<Self> {
        Self::build_padding(
            c, stream, add, frames, h, w, stride, tstride, taps_t, cin_pad, cin_stride, k_size,
            cout_pad, false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn build_padding(
        c: &Compiler,
        stream: &mut hrx::Stream,
        add: bool,
        frames: usize,
        h: usize,
        w: usize,
        stride: usize,
        tstride: usize,
        taps_t: usize,
        cin_pad: usize,
        cin_stride: usize,
        k_size: usize,
        cout_pad: usize,
        symmetric: bool,
    ) -> Result<Self> {
        if symmetric && (stride != 1 || tstride != 1 || taps_t != 3) {
            return Err(crate::compile::Error::Io(
                "symmetric conv3d requires stride one and three temporal taps".into(),
            ));
        }
        let stem = if symmetric && add {
            "upscale_conv3d_add"
        } else if symmetric {
            "upscale_conv3d"
        } else if add {
            "conv3d_f16_wmma_add"
        } else {
            "conv3d_f16_wmma"
        };
        let ns = if symmetric {
            "h3.upscale_conv3d.".into()
        } else {
            format!("h3.{stem}.")
        };
        let rows_bound = (frames * h * w).div_ceil(64) * 64;
        let cfg: Cfg = vec![
            (format!("{ns}frames"), frames.to_string()),
            (format!("{ns}height"), h.to_string()),
            (format!("{ns}width"), w.to_string()),
            (format!("{ns}stride"), stride.to_string()),
            (format!("{ns}tstride"), tstride.to_string()),
            (format!("{ns}taps_t"), taps_t.to_string()),
            (format!("{ns}cin_pad"), cin_pad.to_string()),
            (format!("{ns}cin_stride"), cin_stride.to_string()),
            (format!("{ns}rows_bound"), rows_bound.to_string()),
            (format!("{ns}k_size"), k_size.to_string()),
            (format!("{ns}n_size"), cout_pad.to_string()),
        ];
        Ok(Self {
            kernel: c.get(stream, "conv3d_f16_family", &format!("h3_{stem}"), &cfg)?,
            cout_pad,
            in_rows: frames * h * w,
            cin_stride,
            k_size,
            tout: (frames - 1) / tstride + 1,
            ho: h / stride,
            wo: w / stride,
        })
    }

    /// Output rows, which is the next layer's `frames * h * w`.
    pub fn rows(&self) -> usize {
        self.tout * self.ho * self.wo
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        stage: &str,
        a: View<'_>,
        w: View<'_>,
        b: View<'_>,
        out: View<'_>,
        residual: Option<View<'_>>,
    ) -> Result<()> {
        let m = self.rows();
        // input rows at their channel pitch, the folded taps as [cout_pad][k_size], an f32 bias per
        // output channel, and the output rows — all f16 but the bias
        let plane = m * self.cout_pad * 2;
        let mut args = Args::new(a, self.in_rows * self.cin_stride * 2);
        args.push(w, self.cout_pad * self.k_size * 2);
        args.push(b, self.cout_pad * 4);
        args.push(out, plane);
        if let Some(r) = residual {
            args.push(r, plane);
        }
        checked(
            stream,
            &self.kernel,
            profile,
            stage,
            &[m as u32],
            &[m as u32],
            args.views(),
            args.need(),
        )
    }
}

/// GroupNorm over 32 groups followed by SiLU, in two dispatches: the statistics, then the scaling.
///
/// The split is not an optimisation detail — the statistics are over a whole (frame, group) plane, so
/// they have to land before any element is scaled.
pub struct GroupNormSilu {
    stats: crate::compile::Kernel,
    silu: crate::compile::Kernel,
    frames: usize,
    rows: usize,
    channels: usize,
}

impl GroupNormSilu {
    pub fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        frames: usize,
        h: usize,
        w: usize,
        channels: usize,
    ) -> Result<Self> {
        let plane = h * w;
        let rows = frames * plane;
        let rows_bound = rows.div_ceil(64) * 64;
        let (ns, na) = ("h3.gn_stats_f16.", "h3.gn_silu_f16.");
        let stats_cfg: Cfg = vec![
            (format!("{ns}channels"), channels.to_string()),
            (format!("{ns}groups"), "32".into()),
            (format!("{ns}plane"), plane.to_string()),
            (format!("{ns}rows_bound"), rows_bound.to_string()),
        ];
        let silu_cfg: Cfg = vec![
            (format!("{na}channels"), channels.to_string()),
            (format!("{na}groups"), "32".into()),
            (format!("{na}plane"), plane.to_string()),
            (format!("{na}rows_bound"), rows_bound.to_string()),
            (format!("{na}eps"), num(1e-6)),
        ];
        Ok(Self {
            stats: c.get(stream, "gn_stats_f16", "h3_gn_stats_f16", &stats_cfg)?,
            silu: c.get(stream, "gn_silu_f16", "h3_gn_silu_f16", &silu_cfg)?,
            frames,
            rows,
            channels,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        mut profile: Option<&mut Profile>,
        stage: &str,
        x: View<'_>,
        gamma: View<'_>,
        beta: View<'_>,
        stats: View<'_>,
        out: View<'_>,
    ) -> Result<()> {
        // f16 planes, an f32 gamma and beta per channel, and two f32 statistics per (frame, group)
        let plane = self.rows * self.channels * 2;
        let stats_bytes = self.frames * 32 * 2 * 4;
        checked(
            stream,
            &self.stats,
            profile.as_deref_mut(),
            stage,
            &[self.frames as u32],
            &[self.frames as u32],
            &[x, stats],
            &[plane, stats_bytes],
        )?;
        checked(
            stream,
            &self.silu,
            profile,
            stage,
            &[self.frames as u32],
            &[self.frames as u32],
            &[x, stats, gamma, beta, out],
            &[
                plane,
                stats_bytes,
                self.channels * 4,
                self.channels * 4,
                plane,
            ],
        )
    }
}

/// A biased f16 matmul with f16 in and out: the encoder's 1x1 shortcuts and its posterior head.
pub struct Matmul {
    kernel: crate::compile::Kernel,
    k_size: usize,
    n_size: usize,
}

impl Matmul {
    pub fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        k_size: usize,
        n_size: usize,
    ) -> Result<Self> {
        let stem = "matmul_bias_f16_wmma_af16_cf16";
        let ns = format!("h3.{stem}.");
        let cfg: Cfg = vec![
            (format!("{ns}k_size"), k_size.to_string()),
            (format!("{ns}n_size"), n_size.to_string()),
        ];
        Ok(Self {
            kernel: c.get(stream, stem, &format!("h3_{stem}"), &cfg)?,
            k_size,
            n_size,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        stage: &str,
        rows: usize,
        a: View<'_>,
        w: View<'_>,
        b: View<'_>,
        out: View<'_>,
    ) -> Result<()> {
        checked(
            stream,
            &self.kernel,
            profile,
            stage,
            &[rows as u32],
            &[rows as u32],
            &[a, w, b, out],
            &[
                rows * self.k_size * 2,
                self.n_size * self.k_size * 2,
                self.n_size * 4,
                rows * self.n_size * 2,
            ],
        )
    }
}

/// `out[m][n] = x[m][k] . w[n][k] + b`, one lane per output element.
///
/// FP32 projection with the bias followed by ascending-K fused multiply-adds.
pub struct MatmulF32 {
    kernel: crate::compile::Kernel,
    k: usize,
    n: usize,
}

impl MatmulF32 {
    pub fn build(c: &Compiler, stream: &mut hrx::Stream, k: usize, n: usize) -> Result<Self> {
        Self::build_kernel(c, stream, k, n, "matmul_f32")
    }

    /// Weights are `[N / 32][K][32]`, preserving the original ordered FP32 dot.
    pub fn build_packed(
        c: &Compiler,
        stream: &mut hrx::Stream,
        k: usize,
        n: usize,
    ) -> Result<Self> {
        Self::build_packed_layout(c, stream, k, n, "matmul_packed_f32")
    }

    /// Packed weights with eight rows sharing each load; arithmetic order is unchanged.
    pub fn build_packed_tiled(
        c: &Compiler,
        stream: &mut hrx::Stream,
        k: usize,
        n: usize,
    ) -> Result<Self> {
        Self::build_packed_layout(c, stream, k, n, "matmul_packed_tiled_f32")
    }

    fn build_packed_layout(
        c: &Compiler,
        stream: &mut hrx::Stream,
        k: usize,
        n: usize,
        stem: &str,
    ) -> Result<Self> {
        if !n.is_multiple_of(32) {
            return Err(crate::compile::Error::Io(
                "packed matmul needs 32-column groups".into(),
            ));
        }
        Self::build_kernel(c, stream, k, n, stem)
    }

    fn build_kernel(
        c: &Compiler,
        stream: &mut hrx::Stream,
        k: usize,
        n: usize,
        stem: &str,
    ) -> Result<Self> {
        let ns = format!("h3.{stem}.");
        let cfg: Cfg = vec![
            (format!("{ns}k"), k.to_string()),
            (format!("{ns}n"), n.to_string()),
        ];
        Ok(Self {
            kernel: c.get(stream, stem, &format!("h3_{stem}"), &cfg)?,
            k,
            n,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        stage: &str,
        m: usize,
        x: View<'_>,
        w: View<'_>,
        b: View<'_>,
        out: View<'_>,
    ) -> Result<()> {
        checked(
            stream,
            &self.kernel,
            profile,
            stage,
            &[m as u32],
            &[m as u32],
            &[x, w, b, out],
            &[
                m * self.k * 4,
                self.n * self.k * 4,
                self.n * 4,
                m * self.n * 4,
            ],
        )
    }
}

/// `y = a x + b y`, elementwise. The coefficients are compiled in, so each pair is its own kernel —
/// which is why they are spelled with the same `%.17g` every other float config uses.
#[allow(clippy::too_many_arguments)]
pub fn axpy(
    c: &Compiler,
    stream: &mut hrx::Stream,
    profile: Option<&mut Profile>,
    stage: &str,
    a: f32,
    b: f32,
    count: usize,
    x: View<'_>,
    y: View<'_>,
) -> Result<()> {
    let ns = "h3.axpy_f32.";
    let cfg: Cfg = vec![
        (format!("{ns}a"), num(f64::from(a))),
        (format!("{ns}b"), num(f64::from(b))),
    ];
    let kernel = c.get(stream, "axpy_f32", "h3_axpy_f32", &cfg)?;
    checked(
        stream,
        &kernel,
        profile,
        stage,
        &[count as u32],
        &[count as u32],
        &[x, y],
        &[count * 4, count * 4],
    )
}

/// The vision tower's GEMM family: `matmul_<kind>_bf16_wmma`, whose weight rows are bf16 as stored.
///
/// The kind decides what happens after the multiply — `bias` stops there, `gelu` and `gelu_erf` apply
/// their activation, and `resid` adds into an existing f16 stream. The two GELUs are not the same
/// function and are not interchangeable: the tower's MLP uses the tanh approximation and its mergers
/// the error function. `gelu_f16` narrows the GELU result to f16 at the final store.
/// `resid80` skips zero channels [80, 128) in every padded input head; callers
/// must supply those zeros and a K dimension divisible by 512.
pub struct Matmul16 {
    kernel: crate::compile::Kernel,
    k: usize,
    n: usize,
    resid: bool,
    output_half: bool,
}

impl Matmul16 {
    pub fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        kind: &str,
        k: usize,
        n: usize,
    ) -> Result<Self> {
        let stem = format!("matmul_{kind}_bf16_wmma");
        let resid = matches!(kind, "resid" | "resid80");
        let ns = format!("h3.{stem}.");
        let cfg: Cfg = vec![
            (format!("{ns}k_size"), k.to_string()),
            (format!("{ns}n_size"), n.to_string()),
        ];
        Ok(Self {
            kernel: c.get(
                stream,
                if resid {
                    "matmul_resid_bf16_wmma"
                } else {
                    "matmul_bf16_family"
                },
                &format!("h3_{stem}"),
                &cfg,
            )?,
            k,
            n,
            resid,
            output_half: resid || kind == "gelu_f16",
        })
    }

    /// `lambda` is the residual form's per-column scale, and is required by exactly that form.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        stage: &str,
        m: usize,
        a: View<'_>,
        w: View<'_>,
        bias: View<'_>,
        out: View<'_>,
        lambda: Option<View<'_>>,
    ) -> Result<()> {
        debug_assert_eq!(
            self.resid,
            lambda.is_some(),
            "only the resid form takes a lambda"
        );
        // the weight rows are bf16 as stored, and the bias and the residual form's lambda are one
        // f32 per output column. Residual forms read f16; they and `gelu_f16`
        // write f16. Accumulation and activation remain f32 in every form.
        let input_elem = if self.resid { 2 } else { 4 };
        let output_elem = if self.output_half { 2 } else { 4 };
        let mut args = Args::new(a, m * self.k * input_elem);
        args.push(w, self.n * self.k * 2);
        args.push(bias, self.n * 4);
        args.push(out, m * self.n * output_elem);
        if let Some(l) = lambda {
            args.push(l, self.n * 4);
        }
        checked(
            stream,
            &self.kernel,
            profile,
            stage,
            &[m as u32],
            &[m as u32],
            args.views(),
            args.need(),
        )
    }
}

/// The modulated RMS norm: `x[row] = rmsnorm(x[row]) * weight * (1 + scale[cls[row]]) + shift[cls[row]]`.
///
/// The DiT's final norm and the refiner's, which are the two places a stack's own blocks do not do
/// the modulating. Its table is `[2 * classes][width]` f32 — a scale row and a shift row per class.
pub struct NormMod {
    kernel: crate::compile::Kernel,
    width: usize,
    classes: usize,
}

impl NormMod {
    pub fn build(
        c: &Compiler,
        stream: &mut hrx::Stream,
        width: usize,
        eps: f64,
        classes: usize,
    ) -> Result<Self> {
        let lanes = lanes_for(width).ok_or_else(|| {
            crate::compile::Error::Io(format!("no norm_mod lane count for width {width}"))
        })?;
        let ns = "h3.norm_mod_f32.";
        let cfg: Cfg = vec![
            (format!("{ns}width"), width.to_string()),
            (format!("{ns}lanes"), lanes.to_string()),
            (format!("{ns}eps"), num(eps)),
            (format!("{ns}classes"), classes.to_string()),
        ];
        Ok(Self {
            kernel: c.get(stream, "norm_mod_f32", "h3_norm_mod_f32", &cfg)?,
            width,
            classes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        stage: &str,
        rows: usize,
        x: View<'_>,
        weight: View<'_>,
        table: View<'_>,
        cls: ClassRows<'_>,
    ) -> Result<()> {
        checked(
            stream,
            &self.kernel,
            profile,
            stage,
            &[rows as u32],
            &[rows as u32],
            &[x, weight, table, cls.against(stage, rows, self.classes)?],
            &[
                rows * self.width * 4,
                self.width * 4,
                2 * self.classes * self.width * 4,
                rows * 4,
            ],
        )
    }
}

/// LayerNorm reading an f16 stream and writing f32, which is what the vision tower's blocks take.
pub struct LayerNorm16 {
    kernel: crate::compile::Kernel,
    width: usize,
}

impl LayerNorm16 {
    pub fn build(c: &Compiler, stream: &mut hrx::Stream, width: usize, eps: f64) -> Result<Self> {
        let ns = "h3.layernorm_f16_f32.";
        let cfg: Cfg = vec![
            (format!("{ns}width"), width.to_string()),
            (format!("{ns}eps"), num(eps)),
        ];
        Ok(Self {
            kernel: c.get(stream, "layernorm_f16_f32", "h3_layernorm_f16_f32", &cfg)?,
            width,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &mut hrx::Stream,
        profile: Option<&mut Profile>,
        rows: usize,
        x16: View<'_>,
        w: View<'_>,
        b: View<'_>,
        out32: View<'_>,
    ) -> Result<()> {
        checked(
            stream,
            &self.kernel,
            profile,
            "vision layernorm",
            &[rows as u32],
            &[rows as u32],
            &[x16, w, b, out32],
            &[
                rows * self.width * 2,
                self.width * 4,
                self.width * 4,
                rows * self.width * 4,
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires gfx1151 and HRX device timestamps"
    )]
    fn device_profiling_preserves_output_and_releases_allocations() {
        let manager = hrx::residency::ResidencyManager::new(1 << 30).unwrap();
        {
            let mut stream = hrx::Stream::open()
                .unwrap()
                .with_memory_budget(manager.budget());
            let compiler = Compiler::new(None, std::path::PathBuf::new());
            let values = [1f32, -2., 3.5, 4.];
            let x = stream.allocate(16).unwrap();
            let y = stream.allocate(16).unwrap();
            stream
                .upload_blocking(x.binding(), bytemuck::cast_slice(&values))
                .unwrap();
            for device in [false, true] {
                stream
                    .upload_blocking(y.binding(), bytemuck::cast_slice(&values))
                    .unwrap();
                let mut profile = Profile {
                    on: true,
                    device,
                    ..Default::default()
                };
                axpy(
                    &compiler,
                    &mut stream,
                    Some(&mut profile),
                    "profile regression",
                    1.,
                    1.,
                    values.len(),
                    x.binding(),
                    y.binding(),
                )
                .unwrap();
                let result = stream.read(y.binding()).unwrap().wait(&mut stream).unwrap();
                assert_eq!(result, bytemuck::cast_slice::<f32, u8>(&[2., -4., 7., 8.]));
                assert!(profile.total_seconds() > 0.);
                assert!(!profile.take().is_empty());
                assert_eq!(profile.total_seconds(), 0.);
            }
        }
        assert_eq!(manager.statistics().reserved_bytes, 0);
    }

    #[test]
    fn a_class_is_a_row_of_the_table_it_indexes() {
        assert!(checkable(&[0, 1, 2], 3, 8).is_ok());
        // the kernel assumes the index is in range, so these are what stands between a caller's
        // mistake and a read outside the modulation table
        assert!(checkable(&[0, 3], 3, 8).is_err(), "a class past the table");
        assert!(checkable(&[-1], 3, 8).is_err(), "a negative class");
        assert!(checkable(&[0; 9], 3, 8).is_err(), "more rows than fit");
        assert!(checkable(&[0], 1, 8).is_ok(), "the single-class table");
    }

    /// The stem names, which decide which kernel source is compiled. Built without a GPU by
    /// reproducing the same string the builder does.
    fn gemm_stem(elem: &str, mode: &str, bias: bool, gate_first: bool, tile: Tile) -> String {
        format!(
            "gemm_{elem}{}{}_256{}{}",
            match tile {
                Tile::Wide => "_wide",
                Tile::Fast => "_fast",
                Tile::Plain => "",
            },
            if mode == "plain" {
                String::new()
            } else {
                format!("_{mode}")
            },
            if bias { "b" } else { "" },
            if mode == "swiglu" && !gate_first {
                "_gs"
            } else {
                ""
            },
        )
    }

    #[test]
    fn gemm_modules_export_the_selected_kernels() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        for (elem, mode, bias, gate_first, tile) in [
            ("i8", "plain", false, true, Tile::Plain),
            ("i8", "resid", false, true, Tile::Plain),
            ("i8", "swiglu", false, true, Tile::Plain),
            ("i8", "plain", true, true, Tile::Plain),
            ("i8", "resid", true, true, Tile::Plain),
            ("i8", "swiglu", true, false, Tile::Plain),
            ("f16", "plain", true, true, Tile::Plain),
            ("f16", "resid", true, true, Tile::Plain),
            ("f16", "swiglu", true, false, Tile::Plain),
            ("bf16", "plain", false, true, Tile::Plain),
            ("bf16", "resid", false, true, Tile::Plain),
            ("bf16", "swiglu", false, true, Tile::Plain),
            ("f16", "plain", true, true, Tile::Fast),
            ("f16", "resid", true, true, Tile::Fast),
            ("f16", "swiglu", true, false, Tile::Fast),
            ("f16", "plain", true, true, Tile::Wide),
        ] {
            let stem = gemm_stem(elem, mode, bias, gate_first, tile);
            let module = if tile == Tile::Plain && quantised(elem) {
                "gemm_packed_256".into()
            } else if tile == Tile::Plain {
                format!("gemm_{elem}_family")
            } else {
                stem.clone()
            };
            let source = std::fs::read_to_string(root.join(format!("{module}.loom"))).unwrap();
            assert!(
                source.contains(&format!("export(\"h3_{stem}\")")),
                "{module} does not export {stem}"
            );
        }
    }

    #[test]
    fn prepare_modules_export_the_selected_kernels() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        for elem in ["i4", "i8", "f16", "bf16"] {
            let source =
                std::fs::read_to_string(root.join(format!("prepare_{elem}_family.loom"))).unwrap();
            for form in ["norm", "lnorm", "plain"] {
                if elem == "i4" && form == "lnorm" {
                    continue;
                }
                let stem = format!("prepare_{form}_{elem}");
                assert!(
                    source.contains(&format!("export(\"h3_{stem}\")")),
                    "prepare_{elem}_family does not export {stem}"
                );
            }
        }
        // The wide-row quantized form uses bounded f32 scratch.
        assert!(root.join("prepare_plain_tiled.loom").exists());
    }

    #[test]
    fn the_decoder_tiles_refuse_what_they_cannot_do() {
        // These are compile-time refusals in build(); reproduced here as the same predicate, since
        // exercising build() needs a GPU.
        let bad = |elem: &str, bias: bool, n: usize, mode: &str, gate_first: bool| {
            elem != "f16" || !bias || !n.is_multiple_of(256) || (mode == "swiglu" && gate_first)
        };
        assert!(bad("i8", true, 2048, "plain", false)); // not f16
        assert!(bad("f16", false, 2048, "plain", false)); // no bias
        assert!(bad("f16", true, 2050, "plain", false)); // N not a multiple of 256
        assert!(bad("f16", true, 2048, "swiglu", true)); // gate-first SwiGLU
        assert!(!bad("f16", true, 2048, "swiglu", false)); // the shape the decoder uses
    }
}
