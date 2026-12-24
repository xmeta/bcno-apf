//! Arithmetic of the networks, in vectors as wide as the processor has.
//!
//! Each function is compiled for several instruction sets, and the best one the
//! processor has is chosen when it runs. Most are plain loops that the compiler
//! turns into vector instructions; products of matrices name the vectors, since
//! the compiler does not reliably find the fast order by itself.
//! No function of the system's mathematics library is called, and products are
//! rounded only after they are added, on every processor that can do so (x86-64
//! since 2013, and 64-bit ARM). So all of these are meant to give the same bits.
//! On older processors the last bits differ.
//!
//! The results are close to those of the system's library and of sums in order,
//! not equal: `exp` is a polynomial and stops at `e^-87` and `e^88`, the error
//! function behind GELU is an approximation, and sums over a row are taken in 16
//! parts. A finger can therefore change where two choices cost almost the same.

/// Outputs of a dense layer that are summed together. The sums of a few rows of
/// this length fit in the registers.
pub(super) const LANES: usize = 32;
/// As `LANES`, where only one row can be computed at a time: more sums run
/// side by side, so that none waits for the one before.
pub(super) const LONG: usize = 64;

/// Some numbers that are computed together.
trait Vector: Copy {
    const LEN: usize;
    /// `self + x * row[at..at + LEN]`.
    fn plus_product(self, x: f32, row: &[f32], at: usize) -> Self;
    fn load(from: &[f32], at: usize) -> Self;
    fn store(self, to: &mut [f32], at: usize);
}

/// Vectors of processors, by their load, store and `sum + x * row`. The last is
/// only used by functions that `widest!` calls after it has found the
/// instructions, or by those of vectors that every such processor has, which
/// makes the calls below safe.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! vector {
    ($type:ty, $len:literal, $load:ident, $store:ident, |$sum:ident, $x:ident, $row:ident| $add:expr) => {
        impl Vector for $type {
            const LEN: usize = $len;
            #[allow(unused_braces)] // written by rustfmt
            #[inline(always)]
            fn plus_product(self, $x: f32, row: &[f32], at: usize) -> Self {
                let ($sum, $row) = (self, Self::load(row, at));
                // SAFETY: the processor has the instructions.
                unsafe { $add }
            }
            #[inline(always)]
            fn load(from: &[f32], at: usize) -> Self {
                let from = &from[at..at + $len];
                // SAFETY: as above, and `from` has the length of a vector.
                unsafe { $load(from.as_ptr()) }
            }
            #[inline(always)]
            fn store(self, to: &mut [f32], at: usize) {
                let to = &mut to[at..at + $len];
                // SAFETY: as above, and `to` has the length of a vector.
                unsafe { $store(to.as_mut_ptr(), self) }
            }
        }
    };
}

/// `Wide` and `Middle` need AVX-512 and AVX2 with fused products; `Plain` is
/// there on every processor.
#[cfg(target_arch = "x86_64")]
mod vectors {
    use super::Vector;
    use std::arch::x86_64::*;
    pub(super) use std::arch::x86_64::{__m128 as Plain, __m256 as Middle, __m512 as Wide};

    vector!(
        __m512,
        16,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        |sum, x, row| { _mm512_fmadd_ps(_mm512_set1_ps(x), row, sum) }
    );
    vector!(
        __m256,
        8,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        |sum, x, row| { _mm256_fmadd_ps(_mm256_set1_ps(x), row, sum) }
    );
    vector!(__m128, 4, _mm_loadu_ps, _mm_storeu_ps, |sum, x, row| {
        _mm_add_ps(sum, _mm_mul_ps(_mm_set1_ps(x), row))
    });
}

#[cfg(target_arch = "aarch64")]
mod vectors {
    use super::Vector;
    pub(super) use std::arch::aarch64::float32x4_t as Plain;
    use std::arch::aarch64::*;

    vector!(float32x4_t, 4, vld1q_f32, vst1q_f32, |sum, x, row| {
        vfmaq_n_f32(sum, row, x)
    });
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod vectors {
    pub(super) use f32 as Plain;

    impl super::Vector for f32 {
        const LEN: usize = 1;
        #[inline(always)]
        fn plus_product(self, x: f32, row: &[f32], at: usize) -> Self {
            self + x * row[at]
        }
        #[inline(always)]
        fn load(from: &[f32], at: usize) -> Self {
            from[at]
        }
        #[inline(always)]
        fn store(self, to: &mut [f32], at: usize) {
            to[at] = self;
        }
    }
}
use vectors::*;

/// Rows of a product that are computed together, where registers are few and
/// where there are 32.
const FEW: usize = if cfg!(target_arch = "aarch64") { 3 } else { 1 };
/// Whether single products are fused by the plain functions.
const FUSED: bool = cfg!(target_arch = "aarch64");

/// Instructions beyond those that every processor has, from none to most.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

/// The most that this processor has.
fn detected() -> Level {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("fma") {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
        {
            return Level::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Level::Avx2;
        }
    }
    Level::Plain
}

/// The instructions to use: in tests, `levels::each` can ask for fewer.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn level() -> Level {
    #[cfg(test)]
    return levels::capped(detected());
    #[cfg(not(test))]
    detected()
}

/// Runs tests with each set of instructions that this processor has.
#[cfg(test)]
pub(super) mod levels {
    use super::{detected, Level, FUSED};
    use std::cell::Cell;

    thread_local! {
        /// Holds for this thread alone, not for those that it starts.
        static MOST: Cell<Option<Level>> = const { Cell::new(None) };
    }

    pub(super) fn capped(found: Level) -> Level {
        MOST.get().map_or(found, |most| most.min(found))
    }

    /// Call `run` with the name of each set, and whether it fuses products with
    /// sums. The first is the plain one.
    pub(in super::super) fn each(mut run: impl FnMut(&str, bool)) {
        let all = [
            (Level::Plain, FUSED),
            #[cfg(target_arch = "x86_64")]
            (Level::Avx2, true),
            #[cfg(target_arch = "x86_64")]
            (Level::Avx512, true),
        ];
        for (level, fused) in all.into_iter().filter(|(l, _)| *l <= detected()) {
            MOST.set(Some(level));
            run(&format!("{level:?}"), fused);
        }
        MOST.set(None);
    }
}

/// Call the first function with AVX-512, the second with AVX2, else the third.
macro_rules! widest {
    ($(<$n:ident>)? $avx512:path, $avx2:path, $plain:path; $($arg:ident: $ty:ty),*) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
            fn avx512$(<const $n: usize>)?($($arg: $ty),*) {
                $avx512($($arg),*)
            }
            #[target_feature(enable = "avx2,fma")]
            fn avx2$(<const $n: usize>)?($($arg: $ty),*) {
                $avx2($($arg),*)
            }
            match level() {
                // SAFETY: `level` only names instructions the processor has.
                Level::Avx512 => return unsafe { avx512$(::<$n>)?($($arg),*) },
                // SAFETY: as above.
                Level::Avx2 => return unsafe { avx2$(::<$n>)?($($arg),*) },
                Level::Plain => {}
            }
        }
        $plain($($arg),*)
    }};
}

/// Numbers that start where a line of the cache does, so that no vector needs
/// two lines.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(align(64))]
struct Aligned<const N: usize>([f32; N]);

/// A matrix stored in blocks of `N` columns: all rows of the first block, then
/// those of the next. Missing columns of the last block are zero.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Blocks<const N: usize> {
    rows: usize,
    columns: usize,
    blocks: Vec<Aligned<N>>,
}

impl<const N: usize> Blocks<N> {
    pub(super) fn zero(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            blocks: vec![Aligned([0.; N]); rows * columns.div_ceil(N)],
        }
    }

    /// `weights` holds one row after another.
    pub(super) fn new(weights: &[f32], columns: usize) -> Self {
        let mut all = Self::zero(weights.len() / columns, columns);
        for (i, row) in weights.chunks_exact(columns).enumerate() {
            all.set(i, row);
        }
        all
    }

    pub(super) fn set(&mut self, row: usize, values: &[f32]) {
        for (b, part) in values[..self.columns].chunks(N).enumerate() {
            self.blocks[b * self.rows + row].0[..part.len()].copy_from_slice(part);
        }
    }

    /// As `set`, of a column.
    pub(super) fn set_column(&mut self, column: usize, values: &[f32]) {
        let block = &mut self.blocks[column / N * self.rows..][..self.rows];
        for (row, v) in block.iter_mut().zip(values) {
            row.0[column % N] = *v;
        }
    }
}

/// Rows that start `stride` numbers apart.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    pub(super) all: &'a [f32],
    pub(super) stride: usize,
}

pub(super) fn rows(all: &[f32], stride: usize) -> Rows<'_> {
    Rows { all, stride }
}

/// `out += x * weights`, for `count` rows of `x` and of `out`. Every sum adds
/// the rows of `weights` in their order.
pub(super) fn multiply<const N: usize>(
    weights: &Blocks<N>,
    x: Rows,
    out: &mut [f32],
    stride: usize,
    count: usize,
) {
    widest!(
        <N> multiply_by::<Wide, N, 8>, multiply_by::<Middle, N, 3>, multiply_by::<Plain, N, FEW>;
        weights: &Blocks<N>, x: Rows, out: &mut [f32], stride: usize, count: usize
    )
}

/// `multiply`, `TOGETHER` rows at a time.
#[inline(always)]
fn multiply_by<V: Vector, const N: usize, const TOGETHER: usize>(
    weights: &Blocks<N>,
    x: Rows,
    out: &mut [f32],
    stride: usize,
    count: usize,
) {
    let whole = count - count % TOGETHER;
    for t in (0..whole).step_by(TOGETHER) {
        let x = std::array::from_fn(|r| &x.all[(t + r) * x.stride..]);
        multiply_rows::<V, N, TOGETHER>(weights, x, &mut out[t * stride..], stride);
    }
    for t in whole..count {
        let x = [&x.all[t * x.stride..]];
        multiply_rows::<V, N, 1>(weights, x, &mut out[t * stride..], stride);
    }
}

/// `out += x * weights` for `R` rows, which are `stride` apart in `out`.
#[inline(always)]
fn multiply_rows<V: Vector, const N: usize, const R: usize>(
    weights: &Blocks<N>,
    x: [&[f32]; R],
    out: &mut [f32],
    stride: usize,
) {
    let x = x.map(|x| &x[..weights.rows]);
    for (b, block) in weights.blocks.chunks_exact(weights.rows).enumerate() {
        let from = b * N;
        let len = N.min(weights.columns - from);
        let mut sums = [[0.; N]; R];
        for (r, sum) in sums.iter_mut().enumerate() {
            let out = &out[r * stride + from..][..len];
            // Copies of a fixed length need no call.
            match out.first_chunk() {
                Some(all) => *sum = *all,
                None => sum[..len].copy_from_slice(out),
            }
        }
        add_products::<V, N, R>(block, x, &mut sums);
        for (r, sum) in sums.iter().enumerate() {
            let out = &mut out[r * stride + from..][..len];
            match out.first_chunk_mut() {
                Some(all) => *all = *sum,
                None => out.copy_from_slice(&sum[..len]),
            }
        }
    }
}

#[inline(always)]
fn add_products<V: Vector, const N: usize, const R: usize>(
    block: &[Aligned<N>],
    x: [&[f32]; R],
    sums: &mut [[f32; N]; R],
) {
    // So many vectors of a row stay in registers. Longer rows take several
    // passes over the block.
    const VECTORS: usize = 8;
    assert!(x.iter().all(|x| x.len() == block.len()));
    let whole = N / V::LEN;
    for first in (0..whole).step_by(VECTORS) {
        let used = VECTORS.min(whole - first);
        let at = |k: usize| (first + k) * V::LEN;
        let mut kept: [[V; VECTORS]; R] = std::array::from_fn(|r| {
            std::array::from_fn(|k| V::load(&sums[r], at(if k < used { k } else { 0 })))
        });
        for (i, Aligned(row)) in block.iter().enumerate() {
            for r in 0..R {
                // SAFETY: `i` is below the length of `block`, which is that of
                // `x[r]`. With a check here the loop takes much longer.
                let x = unsafe { *x[r].get_unchecked(i) };
                for (k, kept) in kept[r][..used].iter_mut().enumerate() {
                    *kept = kept.plus_product(x, row, at(k));
                }
            }
        }
        for (kept, sums) in kept.iter().zip(sums.iter_mut()) {
            for (k, kept) in kept[..used].iter().enumerate() {
                kept.store(sums, at(k));
            }
        }
    }
}

/// `e^x`, within 2e-7 of its value; below -87 it stays at `e^-87`.
#[inline(always)]
pub(super) fn exp(x: f32) -> f32 {
    // Adding this number rounds to an integer, left in the lowest bits.
    const ROUND: f32 = 12_582_912.;
    let x = x.clamp(-87., 88.);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    // ln 2 in two parts, the first with few digits.
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_6e-1;
    let p = p * r + 0.5;
    let p = p * r * r + r + 1.;
    p * f32::from_bits((shifted.to_bits() << 23).wrapping_add(127 << 23))
}

#[inline(always)]
pub(super) fn sigmoid(x: f32) -> f32 {
    1. / (1. + exp(-x))
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    let z = x * x;
    let p = -5.704_988_7e-3;
    let p = p * z + 2.063_908_8e-2;
    let p = p * z - 5.373_971_6e-2;
    let p = p * z + 1.333_144_2e-1;
    let p = p * z - 3.333_328e-1;
    let near = p * z * x + x;
    let far = (1. - 2. / (1. + exp(2. * x.abs()))).copysign(x);
    if x.abs() < 0.625 {
        near
    } else {
        far
    }
}

/// Exact GELU. The error function is Abramowitz and Stegun 7.1.26, within 2e-7.
#[inline(always)]
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.327_591_1 * z);
    let sum =
        0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4)));
    let erf = 1. - t * sum * exp(-z * z);
    0.5 * x * (1. + erf.copysign(x))
}

/// Combine all numbers in an order that vectors can follow.
#[inline(always)]
fn fold(x: &[f32], start: f32, with: impl Fn(f32, f32) -> f32) -> f32 {
    let mut lanes = [start; 16];
    let (whole, rest) = x.as_chunks::<16>();
    for part in whole {
        for k in 0..16 {
            lanes[k] = with(lanes[k], part[k]);
        }
    }
    let rest = rest.iter().fold(start, |a, &v| with(a, v));
    lanes.iter().fold(rest, |a, &v| with(a, v))
}

pub(super) fn gelu_all(x: &mut [f32]) {
    #[inline(always)]
    fn body(x: &mut [f32]) {
        x.iter_mut().for_each(|v| *v = gelu(*v));
    }
    widest!(body, body, body; x: &mut [f32])
}

/// `x * sigmoid(x)` of every number.
pub(super) fn swish_all(x: &mut [f32]) {
    #[inline(always)]
    fn body(x: &mut [f32]) {
        x.iter_mut().for_each(|v| *v *= sigmoid(*v));
    }
    widest!(body, body, body; x: &mut [f32])
}

/// Each row of `x` holds values, then as many gates; `out` gets the products.
pub(super) fn gated(x: &[f32], out: &mut [f32], width: usize) {
    #[inline(always)]
    fn body(x: &[f32], out: &mut [f32], width: usize) {
        for (x, out) in x.chunks_exact(2 * width).zip(out.chunks_exact_mut(width)) {
            let (values, gates) = x.split_at(width);
            for ((o, v), g) in out.iter_mut().zip(values).zip(gates) {
                *o = v * sigmoid(*g);
            }
        }
    }
    widest!(body, body, body; x: &[f32], out: &mut [f32], width: usize)
}

/// Normalize every row to mean 0 and variance 1, then scale and shift it.
pub(super) fn normalize(x: &[f32], out: &mut [f32], scale: &[f32], shift: &[f32]) {
    #[inline(always)]
    fn body(x: &[f32], out: &mut [f32], scale: &[f32], shift: &[f32]) {
        let width = scale.len();
        for (x, out) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            let size = width as f32;
            let mean = fold(x, 0., |a, v| a + v) / size;
            for (o, v) in out.iter_mut().zip(x) {
                *o = (v - mean) * (v - mean);
            }
            let spread = fold(out, 0., |a, v| a + v) / size;
            let factor = 1. / (spread + 1e-5).sqrt();
            for (((o, v), a), b) in out.iter_mut().zip(x).zip(scale).zip(shift) {
                *o = (v - mean) * factor * a + b;
            }
        }
    }
    widest!(body, body, body; x: &[f32], out: &mut [f32], scale: &[f32], shift: &[f32])
}

/// Turn the scores in every row of `x` into weights, and give their totals.
pub(super) fn weigh(x: &mut [f32], totals: &mut [f32]) {
    #[inline(always)]
    fn body(x: &mut [f32], totals: &mut [f32]) {
        let width = x.len() / totals.len();
        for (row, total) in x.chunks_exact_mut(width).zip(totals) {
            let top = fold(row, f32::NEG_INFINITY, |a, v| if a > v { a } else { v });
            row.iter_mut().for_each(|v| *v = exp(*v - top));
            *total = fold(row, 0., |a, v| a + v);
        }
    }
    widest!(body, body, body; x: &mut [f32], totals: &mut [f32])
}

/// Add to each number of `sum` those at the same place in the rows of `x`,
/// weighted by the rows of `kernel`.
pub(super) fn add_weighted(sum: &mut [f32], kernel: &[f32], x: &[f32]) {
    #[inline(always)]
    fn body<const FUSE: bool>(sum: &mut [f32], kernel: &[f32], x: &[f32]) {
        let width = sum.len();
        for (kernel, x) in kernel.chunks_exact(width).zip(x.chunks_exact(width)) {
            for ((s, k), v) in sum.iter_mut().zip(kernel).zip(x) {
                *s = if FUSE { k.mul_add(*v, *s) } else { *s + k * v };
            }
        }
    }
    widest!(body::<true>, body::<true>, body::<FUSED>; sum: &mut [f32], kernel: &[f32], x: &[f32])
}

/// Add to each number of `sum` those at the same place in `others`, and the
/// second number of `held` where `offs` is above `on`, else the first.
pub(super) fn add_relations(
    sum: &mut [f32],
    others: [&[f32]; 2],
    offs: &[i32],
    on: i32,
    held: [f32; 2],
) {
    #[inline(always)]
    fn body(sum: &mut [f32], others: [&[f32]; 2], offs: &[i32], on: i32, held: [f32; 2]) {
        let [one, two] = others;
        for (((s, a), b), off) in sum.iter_mut().zip(one).zip(two).zip(offs) {
            *s += a + b + if *off > on { held[1] } else { held[0] };
        }
    }
    widest!(
        body, body, body;
        sum: &mut [f32], others: [&[f32]; 2], offs: &[i32], on: i32, held: [f32; 2]
    )
}

/// Run an LSTM over a few notes. `gates` holds for each note what the input adds
/// to the gates input, forget, cell and output, and is used up. `out` gets the
/// state after each note. With `backward` the last note comes first.
pub(super) fn recur(
    from_state: &Blocks<LONG>,
    gates: &mut [f32],
    state: &mut [f32],
    cell: &mut [f32],
    out: &mut [f32],
    backward: bool,
) {
    #[inline(always)]
    fn body<V: Vector>(
        from_state: &Blocks<LONG>,
        gates: &mut [f32],
        state: &mut [f32],
        cell: &mut [f32],
        out: &mut [f32],
        backward: bool,
    ) {
        let hidden = state.len();
        let notes = out.len() / hidden;
        for i in 0..notes {
            let t = if backward { notes - 1 - i } else { i };
            let gates = &mut gates[t * 4 * hidden..][..4 * hidden];
            multiply_rows::<V, LONG, 1>(from_state, [&*state], gates, 4 * hidden);
            let (i, rest) = gates.split_at(hidden);
            let (f, rest) = rest.split_at(hidden);
            let (g, o) = rest.split_at(hidden);
            let (state, cell) = (&mut state[..hidden], &mut cell[..hidden]);
            for h in 0..hidden {
                cell[h] = sigmoid(f[h]) * cell[h] + sigmoid(i[h]) * tanh(g[h]);
            }
            for h in 0..hidden {
                state[h] = sigmoid(o[h]) * tanh(cell[h]);
            }
            out[t * hidden..][..hidden].copy_from_slice(state);
        }
    }
    widest!(
        body::<Wide>, body::<Middle>, body::<Plain>;
        from_state: &Blocks<LONG>, gates: &mut [f32], state: &mut [f32],
        cell: &mut [f32], out: &mut [f32], backward: bool
    )
}

/// The numbers of a line, separated by single spaces. None beyond `most` of them.
pub(super) fn numbers(line: &str, most: usize) -> Option<Vec<f32>> {
    let mut values = Vec::with_capacity(most.min(line.len() / 2 + 1));
    let bytes = line.as_bytes();
    let mut start = 0;
    while start <= bytes.len() {
        let (end, value) = match short_number(&bytes[start..]) {
            Some((len, value)) => (start + len, value),
            None => {
                let len = bytes[start..].iter().position(|&b| b == b' ');
                let end = len.map_or(bytes.len(), |len| start + len);
                (end, line.get(start..end)?.parse().ok()?)
            }
        };
        if values.len() == most {
            return None;
        }
        values.push(value);
        start = end + 1;
    }
    Some(values)
}

/// The number at the start of `bytes`, up to a space or the end, and its length.
/// None if it is not of the usual form: few digits and no exponent. A whole
/// number and a power of ten that `f32` holds exactly give the nearest `f32`.
#[inline(always)]
fn short_number(bytes: &[u8]) -> Option<(usize, f32)> {
    const TENS: [f32; 11] = [1., 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];
    let negative = bytes.first() == Some(&b'-');
    let first = usize::from(negative);
    if let Some((digits, value)) = bytes[first..].first_chunk().and_then(small_number) {
        let value = value as f32 / TENS[digits];
        return Some((first + 2 + digits, if negative { -value } else { value }));
    }
    let (mut whole, mut point, mut at) = (0u64, None, first);
    while let Some(&b) = bytes.get(at) {
        match b {
            b'0'..=b'9' => whole = whole * 10 + u64::from(b - b'0'),
            b'.' if point.is_none() => point = Some(at),
            b' ' => break,
            _ => return None,
        }
        at += 1;
        if at > 18 {
            return None;
        }
    }
    let digits = at - first - usize::from(point.is_some());
    if digits == 0 || whole > 1 << 24 {
        return None;
    }
    let value = whole as f32 / TENS.get(point.map_or(0, |p| at - p - 1))?;
    Some((at, if negative { -value } else { value }))
}

/// The number of digits, and their value, of `0.` with one to eight digits and a
/// space. Most weights look so. All digits are read at once, without a branch
/// that depends on how many there are.
#[inline(always)]
fn small_number(bytes: &[u8; 11]) -> Option<(usize, u32)> {
    const EACH: u64 = 0x0101_0101_0101_0101;
    let [b'0', b'.', digits @ .., last] = bytes else {
        return None;
    };
    // Digits become 0 to 9, a space 0xf0.
    let digits = u64::from_le_bytes(*digits) ^ (EACH * u64::from(b'0'));
    // The high bit of every byte that is no digit; the first one is exact.
    let others = (digits | (digits & (EACH * 0x7f)).wrapping_add(EACH * 0x76)) & (EACH * 0x80);
    let len = (others.trailing_zeros() / 8) as usize;
    let end = if len == 8 {
        *last
    } else {
        (digits >> (8 * len)) as u8 ^ b'0'
    };
    if len == 0 || end != b' ' {
        return None;
    }
    // Move the digits to the end, so that zeros come first, and join them:
    // pairs, then fours, then all eight.
    let v = digits << (8 * (8 - len));
    let v = v.wrapping_mul(10).wrapping_add(v >> 8) & 0x00ff_00ff_00ff_00ff;
    let v = v.wrapping_mul(100).wrapping_add(v >> 16) & 0x0000_ffff_0000_ffff;
    let v = v.wrapping_mul(10_000).wrapping_add(v >> 32) as u32;
    (v <= 1 << 24).then_some((len, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        match *seed % 16 {
            0 => 0.,
            1 => -0.,
            // Weights may be as large as the model format allows.
            2 => 1000.,
            3 => -1000.,
            4 => f32::MIN_POSITIVE / 3.,
            _ => ((*seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5) * 7.,
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Products by the plain loops, one input at a time, with the rounding of the
    /// instructions under test.
    fn slow(weights: &[f32], x: &[f32], out: &mut [f32], fused: bool) {
        for (x, row) in x.iter().zip(weights.chunks_exact(out.len())) {
            for (o, w) in out.iter_mut().zip(row) {
                *o = if fused { x.mul_add(*w, *o) } else { *o + x * w };
            }
        }
    }

    fn check_products<const N: usize>() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for columns in [1, 5, 30, 32, 35, 96, 512] {
            for rows in [1, 7, 102] {
                let count = 11;
                let mut some =
                    |len: usize| -> Vec<f32> { (0..len).map(|_| draw(&mut seed)).collect() };
                let (weights, x) = (some(rows * columns), some(count * (rows + 2)));
                let start = some(count * (columns + 3));
                let blocks = Blocks::<N>::new(&weights, columns);
                levels::each(|name, fused| {
                    let mut expected = start.clone();
                    for (x, out) in x.chunks(rows + 2).zip(expected.chunks_mut(columns + 3)) {
                        slow(&weights, &x[..rows], &mut out[..columns], fused);
                    }
                    let mut found = start.clone();
                    let x = super::rows(&x, rows + 2);
                    multiply(&blocks, x, &mut found, columns + 3, count);
                    assert_eq!(bits(&found), bits(&expected), "{name}, {rows} x {columns}");
                });
            }
        }
    }

    #[test]
    fn products_keep_every_bit() {
        check_products::<16>();
        check_products::<LANES>();
        check_products::<LONG>();
    }

    #[test]
    fn columns_and_rows_fill_the_same_blocks() {
        let weights: Vec<f32> = (0..3 * 40).map(|v| v as f32).collect();
        let by_row = Blocks::<LANES>::new(&weights, 40);
        let mut by_column = Blocks::zero(3, 40);
        for c in 0..40 {
            by_column.set_column(c, &[0, 1, 2].map(|r| weights[r * 40 + c]));
        }
        assert_eq!(by_row, by_column);
    }

    #[test]
    fn functions_match_the_library() {
        for i in -200_000..=200_000 {
            let x = i as f32 / 2500.;
            let e = f64::from(x).exp();
            assert!((f64::from(exp(x)) / e - 1.).abs() < 2e-7, "exp {x}");
            let s = 1. / (1. + (-f64::from(x)).exp());
            assert!((f64::from(sigmoid(x)) - s).abs() < 2e-7, "sigmoid {x}");
            let t = f64::from(x).tanh();
            assert!((f64::from(tanh(x)) - t).abs() < 2e-7, "tanh {x}");
        }
        assert!(exp(-1e30) < 1e-37 && exp(1e30).is_finite());
        assert_eq!((tanh(1e30), tanh(-1e30), tanh(0.)), (1., -1., 0.));
    }

    #[test]
    fn gelu_matches_known_values() {
        for (x, y) in [
            (0., 0.),
            (1., 0.841_344_7),
            (-1., -0.158_655_3),
            (3., 2.995_950_3),
        ] {
            assert!((gelu(x) - y).abs() < 1e-6, "{x}: {}", gelu(x));
        }
    }

    /// Every function that is compiled several times, on the same numbers.
    fn all_functions(x: &[f32]) -> Vec<f32> {
        let width = 35;
        let mut all = Vec::new();
        let mut gelu = x.to_vec();
        gelu_all(&mut gelu);
        all.extend(gelu);
        let mut swish = x.to_vec();
        swish_all(&mut swish);
        all.extend(swish);
        let mut open = vec![0.; 4 * width];
        gated(&x[..8 * width], &mut open, width);
        all.extend(open);
        let mut normal = vec![0.; 4 * width];
        normalize(
            &x[..4 * width],
            &mut normal,
            &x[..width],
            &x[width..2 * width],
        );
        all.extend(normal);
        let (mut weights, mut totals) = (x[..4 * width].to_vec(), [0.; 4]);
        weigh(&mut weights, &mut totals);
        all.extend(weights);
        all.extend(totals);
        let mut related = x[..width].to_vec();
        let offs: Vec<i32> = (0..width as i32).collect();
        let others = [&x[width..2 * width], &x[2 * width..3 * width]];
        add_relations(&mut related, others, &offs, 17, [0.3, -0.2]);
        all.extend(related);
        all
    }

    /// As `all_functions`, those that add products.
    fn all_products(x: &[f32]) -> Vec<f32> {
        let mut sum = x[..35].to_vec();
        add_weighted(&mut sum, &x[35..140], &x[140..245]);
        for backward in [false, true] {
            let hidden = 5;
            let from_state = Blocks::new(&x[..4 * hidden * hidden], 4 * hidden);
            let mut gates = x[100..100 + 7 * 4 * hidden].to_vec();
            let (mut state, mut cell) = (vec![0.; hidden], vec![0.; hidden]);
            let mut out = vec![0.; 7 * hidden];
            recur(
                &from_state,
                &mut gates,
                &mut state,
                &mut cell,
                &mut out,
                backward,
            );
            sum.extend(out);
        }
        sum
    }

    #[test]
    fn functions_give_the_same_bits_with_all_instructions() {
        let mut seed = 7;
        let x: Vec<f32> = (0..300).map(|_| draw(&mut seed).clamp(-9., 9.)).collect();
        let expected: Vec<f32> = x.iter().map(|&v| gelu(v)).collect();
        let (mut first, mut fusing): (Option<Vec<f32>>, Option<Vec<f32>>) = (None, None);
        levels::each(|name, fused| {
            let found = all_functions(&x);
            assert_eq!(bits(&found[..300]), bits(&expected), "{name}");
            let first = first.get_or_insert_with(|| found.clone());
            assert_eq!(bits(&found), bits(first), "{name}");
            let found = all_products(&x);
            if fused {
                let fusing = fusing.get_or_insert_with(|| found.clone());
                assert_eq!(bits(&found), bits(fusing), "{name}");
            }
        });
    }

    #[test]
    fn exp_stops_at_its_bounds() {
        for (x, bound) in [(-87.5, -87.), (-1e30, -87.), (88.5, 88.), (1e30, 88.)] {
            assert_eq!(exp(x), exp(bound), "{x}");
        }
        assert!(exp(-87.) > 0. && exp(88.).is_finite());
        // So the least likely of the notes keeps a weight, far below the rest.
        let (mut x, mut total) = ([0., -500.], [0.]);
        weigh(&mut x, &mut total);
        assert_eq!((x[0], total[0]), (1., 1.));
        assert!(x[1] > 0. && x[1] < 1e-37);
    }

    #[test]
    fn rows_are_normalized_and_weighed() {
        let x: Vec<f32> = (0..70).map(|v| (v * v % 13) as f32).collect();
        let mut out = vec![0.; 70];
        normalize(&x, &mut out, &[1.; 35], &[0.; 35]);
        for row in out.chunks(35) {
            assert!(row.iter().sum::<f32>().abs() < 1e-4);
            assert!((row.iter().map(|v| v * v).sum::<f32>() / 35. - 1.).abs() < 1e-4);
        }
        let mut totals = [0.; 2];
        weigh(&mut out, &mut totals);
        for (row, total) in out.chunks(35).zip(totals) {
            assert_eq!(row.iter().copied().fold(0., f32::max), 1.);
            assert!((row.iter().sum::<f32>() - total).abs() < 1e-5);
        }
    }

    #[test]
    fn numbers_are_read_as_the_library_reads_them() {
        let mut seed = 3;
        let mut texts: Vec<String> = (0..50_000)
            .map(|i| {
                let v = f64::from(draw(&mut seed));
                match i % 4 {
                    0 => format!("{v:.6}"),
                    1 => format!("{:.8}", v / 1000.),
                    2 => format!("{v:e}"),
                    _ => format!("{}", v as f32),
                }
            })
            .collect();
        for text in [
            "0",
            "-0",
            "-.5",
            "7.",
            "+1",
            "16777217",
            "0.00000000001",
            "1e-05",
            "inf",
        ] {
            texts.push(text.into());
        }
        let expected: Vec<f32> = texts.iter().map(|t| t.parse().unwrap()).collect();
        let found = numbers(&texts.join(" "), texts.len()).unwrap();
        assert_eq!(bits(&found), bits(&expected));
        for bad in [
            "",
            " 1",
            "1 ",
            "1  2",
            "1.2.3",
            ".",
            "-",
            "1,2",
            "1\t2",
            "é",
            "0.1234567é 1",
            "0.1234567x 0.1",
        ] {
            assert_eq!(numbers(bad, 2), None, "{bad:?}");
        }
        for len in 0..12 {
            // Every length, at the end of the line and before it.
            let text = format!("0.{}", &"16777217123"[..len.min(11)]);
            let value: f32 = text.parse().unwrap();
            assert_eq!(numbers(&text, 1), Some(vec![value]));
            let several = format!("-{text} {text} 0.123456789 1");
            assert_eq!(numbers(&several, 4).unwrap()[..2], [-value, value]);
        }
    }
}
