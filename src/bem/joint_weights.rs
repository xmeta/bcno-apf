//! Joint reference checkpoint tensor layout.
#![allow(dead_code)]
const TENSORS: &[(&str, &[usize])] = &[
    ("any", &[125]),
    ("blocks.0.along.along.bias", &[160]),
    ("blocks.0.along.along.weight", &[160, 1, 9]),
    ("blocks.0.along.enter.bias", &[320]),
    ("blocks.0.along.enter.weight", &[320, 160]),
    ("blocks.0.along.leave.bias", &[160]),
    ("blocks.0.along.leave.weight", &[160, 160]),
    ("blocks.0.along.norm.bias", &[160]),
    ("blocks.0.along.norm.weight", &[160]),
    ("blocks.0.attend.enter.bias", &[480]),
    ("blocks.0.attend.enter.weight", &[480, 160]),
    ("blocks.0.attend.leave.bias", &[160]),
    ("blocks.0.attend.leave.weight", &[160, 160]),
    ("blocks.0.mix.0.bias", &[320]),
    ("blocks.0.mix.0.weight", &[320, 160]),
    ("blocks.0.mix.3.bias", &[160]),
    ("blocks.0.mix.3.weight", &[160, 320]),
    ("blocks.0.norms.0.bias", &[160]),
    ("blocks.0.norms.0.weight", &[160]),
    ("blocks.0.norms.1.bias", &[160]),
    ("blocks.0.norms.1.weight", &[160]),
    ("blocks.0.norms.2.bias", &[160]),
    ("blocks.0.norms.2.weight", &[160]),
    ("blocks.1.along.along.bias", &[160]),
    ("blocks.1.along.along.weight", &[160, 1, 9]),
    ("blocks.1.along.enter.bias", &[320]),
    ("blocks.1.along.enter.weight", &[320, 160]),
    ("blocks.1.along.leave.bias", &[160]),
    ("blocks.1.along.leave.weight", &[160, 160]),
    ("blocks.1.along.norm.bias", &[160]),
    ("blocks.1.along.norm.weight", &[160]),
    ("blocks.1.attend.enter.bias", &[480]),
    ("blocks.1.attend.enter.weight", &[480, 160]),
    ("blocks.1.attend.leave.bias", &[160]),
    ("blocks.1.attend.leave.weight", &[160, 160]),
    ("blocks.1.mix.0.bias", &[320]),
    ("blocks.1.mix.0.weight", &[320, 160]),
    ("blocks.1.mix.3.bias", &[160]),
    ("blocks.1.mix.3.weight", &[160, 320]),
    ("blocks.1.norms.0.bias", &[160]),
    ("blocks.1.norms.0.weight", &[160]),
    ("blocks.1.norms.1.bias", &[160]),
    ("blocks.1.norms.1.weight", &[160]),
    ("blocks.1.norms.2.bias", &[160]),
    ("blocks.1.norms.2.weight", &[160]),
    ("blocks.2.along.along.bias", &[160]),
    ("blocks.2.along.along.weight", &[160, 1, 9]),
    ("blocks.2.along.enter.bias", &[320]),
    ("blocks.2.along.enter.weight", &[320, 160]),
    ("blocks.2.along.leave.bias", &[160]),
    ("blocks.2.along.leave.weight", &[160, 160]),
    ("blocks.2.along.norm.bias", &[160]),
    ("blocks.2.along.norm.weight", &[160]),
    ("blocks.2.attend.enter.bias", &[480]),
    ("blocks.2.attend.enter.weight", &[480, 160]),
    ("blocks.2.attend.leave.bias", &[160]),
    ("blocks.2.attend.leave.weight", &[160, 160]),
    ("blocks.2.mix.0.bias", &[320]),
    ("blocks.2.mix.0.weight", &[320, 160]),
    ("blocks.2.mix.3.bias", &[160]),
    ("blocks.2.mix.3.weight", &[160, 320]),
    ("blocks.2.norms.0.bias", &[160]),
    ("blocks.2.norms.0.weight", &[160]),
    ("blocks.2.norms.1.bias", &[160]),
    ("blocks.2.norms.1.weight", &[160]),
    ("blocks.2.norms.2.bias", &[160]),
    ("blocks.2.norms.2.weight", &[160]),
    ("digit.bias", &[10]),
    ("digit.weight", &[10, 160]),
    ("gate.bias", &[160]),
    ("gate.weight", &[160, 320]),
    ("hand.bias", &[1]),
    ("hand.weight", &[1, 160]),
    ("inner.bias", &[96]),
    ("inner.weight", &[96, 98]),
    ("lstm.bias_hh_l0", &[320]),
    ("lstm.bias_hh_l0_reverse", &[320]),
    ("lstm.bias_hh_l1", &[320]),
    ("lstm.bias_hh_l1_reverse", &[320]),
    ("lstm.bias_ih_l0", &[320]),
    ("lstm.bias_ih_l0_reverse", &[320]),
    ("lstm.bias_ih_l1", &[320]),
    ("lstm.bias_ih_l1_reverse", &[320]),
    ("lstm.weight_hh_l0", &[320, 80]),
    ("lstm.weight_hh_l0_reverse", &[320, 80]),
    ("lstm.weight_hh_l1", &[320, 80]),
    ("lstm.weight_hh_l1_reverse", &[320, 80]),
    ("lstm.weight_ih_l0", &[320, 96]),
    ("lstm.weight_ih_l0_reverse", &[320, 96]),
    ("lstm.weight_ih_l1", &[320, 160]),
    ("lstm.weight_ih_l1_reverse", &[320, 160]),
    ("near", &[2, 49, 25]),
    ("norm.bias", &[160]),
    ("norm.weight", &[160]),
    ("outer.bias", &[30]),
    ("outer.weight", &[30, 256]),
    ("own.bias", &[96]),
    ("own.weight", &[96, 98]),
    ("pair", &[2, 49, 4, 25]),
    ("pool.bias", &[160]),
    ("pool.weight", &[160]),
    ("relation.gap.weight", &[21, 8]),
    ("relation.held.weight", &[4, 8]),
    ("relation.interval.weight", &[49, 8]),
    ("relation.place.weight", &[65, 8]),
    ("side.0.bias", &[64]),
    ("side.0.weight", &[64, 160]),
    ("side.1.bias", &[64]),
    ("side.1.weight", &[64, 160]),
    ("tail.bias_hh_l0", &[512]),
    ("tail.bias_hh_l0_reverse", &[512]),
    ("tail.bias_hh_l1", &[512]),
    ("tail.bias_hh_l1_reverse", &[512]),
    ("tail.bias_ih_l0", &[512]),
    ("tail.bias_ih_l0_reverse", &[512]),
    ("tail.bias_ih_l1", &[512]),
    ("tail.bias_ih_l1_reverse", &[512]),
    ("tail.weight_hh_l0", &[512, 128]),
    ("tail.weight_hh_l0_reverse", &[512, 128]),
    ("tail.weight_hh_l1", &[512, 128]),
    ("tail.weight_hh_l1_reverse", &[512, 128]),
    ("tail.weight_ih_l0", &[512, 160]),
    ("tail.weight_ih_l0_reverse", &[512, 160]),
    ("tail.weight_ih_l1", &[512, 256]),
    ("tail.weight_ih_l1_reverse", &[512, 256]),
    ("triple", &[49, 125]),
];
pub(super) fn load(bytes: &[u8]) -> Option<Vec<Vec<f32>>> {
    let mut rest = bytes;
    let mut tensors = Vec::with_capacity(TENSORS.len());
    for (_, shape) in TENSORS {
        let count = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
        let (raw, next) = rest.split_at_checked(count.checked_mul(4)?)?;
        let values: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return None;
        }
        tensors.push(values);
        rest = next;
    }
    rest.is_empty().then_some(tensors)
}
/// Lookup by the canonical checkpoint tensor name.
pub(super) fn tensor<'a>(weights: &'a [Vec<f32>], name: &str) -> Option<&'a [f32]> {
    let index = TENSORS.binary_search_by_key(&name, |(key, _)| *key).ok()?;
    Some(weights.get(index)?.as_slice())
}

/// PyTorch Linear layout: output rows, input columns.
fn linear(input: &[f32], weight: &[f32], bias: &[f32]) -> Option<Vec<f32>> {
    if input.is_empty() || weight.len() != input.len().checked_mul(bias.len())? {
        return None;
    }
    Some(
        weight
            .chunks_exact(input.len())
            .zip(bias)
            .map(|(row, b)| row.iter().zip(input).fold(*b, |sum, (w, x)| sum + w * x))
            .collect(),
    )
}

pub(super) fn enter(weights: &[Vec<f32>], input: &[f32]) -> Option<Vec<f32>> {
    let mut result = linear(
        input,
        tensor(weights, "inner.weight")?,
        tensor(weights, "inner.bias")?,
    )?;
    for v in &mut result {
        *v = v.max(0.0);
    }
    Some(result)
}

/// Two bidirectional PyTorch LSTM layers, without inference-time dropout.
fn bilstm(
    weights: &[Vec<f32>],
    prefix: &str,
    input: &[f32],
    width: usize,
    hidden: usize,
) -> Option<Vec<f32>> {
    use super::kernel::{recur, Blocks, LONG};
    if width == 0 || hidden == 0 || !input.len().is_multiple_of(width) {
        return None;
    }
    let n = input.len() / width;
    let mut x = input.to_vec();
    let mut width = width;
    for layer in 0..2 {
        let mut joined = vec![0.; n * hidden * 2];
        for backward in [false, true] {
            let suffix = if backward { "_reverse" } else { "" };
            let get = |kind: &str| tensor(weights, &format!("{prefix}.{kind}_l{layer}{suffix}"));
            let wi = get("weight_ih")?;
            let wh = get("weight_hh")?;
            let bi = get("bias_ih")?;
            let bh = get("bias_hh")?;
            if bi.len() != 4 * hidden
                || bh.len() != bi.len()
                || wh.len() != 4 * hidden * hidden
                || wi.len() != 4 * hidden * width
            {
                return None;
            }
            let bias: Vec<_> = bi.iter().zip(bh).map(|(a, b)| a + b).collect();
            let mut gates = Vec::with_capacity(n * 4 * hidden);
            for row in x.chunks_exact(width) {
                gates.extend(linear(row, wi, &bias)?);
            }
            let transposed: Vec<_> = (0..hidden)
                .flat_map(|i| (0..4 * hidden).map(move |j| wh[j * hidden + i]))
                .collect();
            let state_weights = Blocks::<LONG>::new(&transposed, 4 * hidden);
            let mut out = vec![0.; n * hidden];
            recur(
                &state_weights,
                &mut gates,
                &mut vec![0.; hidden],
                &mut vec![0.; hidden],
                &mut out,
                backward,
            );
            for (dst, src) in joined
                .chunks_exact_mut(2 * hidden)
                .zip(out.chunks_exact(hidden))
            {
                let offset = if backward { hidden } else { 0 };
                dst[offset..offset + hidden].copy_from_slice(src);
            }
        }
        x = joined;
        width = 2 * hidden;
    }
    Some(x)
}

/// Joint attack mean, gated residual and LayerNorm (epsilon 1e-5).
fn pool(weights: &[Vec<f32>], x: &[f32], attacks: &[usize]) -> Option<Vec<f32>> {
    const W: usize = 160;
    let n = attacks.len();
    if x.len() != n.checked_mul(W)?
        || attacks.iter().any(|&a| a >= n)
        || x.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let mut means = vec![0.; x.len()];
    let mut counts = vec![0usize; n];
    for (&a, row) in attacks.iter().zip(x.as_chunks::<W>().0.iter()) {
        counts[a] += 1;
        for (v, r) in means[a * W..][..W].iter_mut().zip(row) {
            *v += r;
        }
    }
    for (row, count) in means.as_chunks_mut::<W>().0.iter_mut().zip(counts) {
        if count != 0 {
            for v in row {
                *v /= count as f32;
            }
        }
    }
    let mut result = Vec::with_capacity(x.len());
    let scale = tensor(weights, "pool.weight")?;
    let shift = tensor(weights, "pool.bias")?;
    for (&a, row) in attacks.iter().zip(x.as_chunks::<W>().0.iter()) {
        let mean = &means[a * W..][..W];
        let input: Vec<_> = row.iter().chain(mean).copied().collect();
        let gate = linear(
            &input,
            tensor(weights, "gate.weight")?,
            tensor(weights, "gate.bias")?,
        )?;
        let z: Vec<_> = row
            .iter()
            .zip(mean)
            .zip(gate)
            .map(|((r, m), g)| r + super::kernel::sigmoid(g) * m)
            .collect();
        let mut out = vec![0.; W];
        super::kernel::normalize(&z, &mut out, scale, shift);
        result.extend(out);
    }
    Some(result)
}

/// Final shared state normalization and hand logits.
fn hand_logits(weights: &[Vec<f32>], state: &[f32]) -> Option<Vec<f32>> {
    if !state.len().is_multiple_of(160) || state.iter().any(|v| !v.is_finite()) {
        return None;
    }
    state
        .as_chunks::<160>()
        .0
        .iter()
        .map(|row| {
            Some(
                linear(
                    row,
                    tensor(weights, "hand.weight")?,
                    tensor(weights, "hand.bias")?,
                )?[0],
            )
        })
        .collect()
}

/// Head-major graph bias, matching torch.bucketize(right=false).
fn relations(weights: &[Vec<f32>], on: &[f32], off: &[f32], pitch: &[i32]) -> Option<Vec<f32>> {
    let n = on.len();
    if n > 512
        || off.len() != n
        || pitch.len() != n
        || on.iter().chain(off).any(|v| !v.is_finite())
        || pitch.iter().any(|p| !(0..=127).contains(p))
    {
        return None;
    }
    let edges = [0.001f32, 0.03, 0.08, 0.15, 0.25, 0.4, 0.7, 1.2, 2., 4.];
    let place = tensor(weights, "relation.place.weight")?;
    let interval = tensor(weights, "relation.interval.weight")?;
    let gap = tensor(weights, "relation.gap.weight")?;
    let held = tensor(weights, "relation.held.weight")?;
    let mut out = vec![0.; 8 * n * n];
    for i in 0..n {
        for j in 0..n {
            let p = ((j as i32 - i as i32).clamp(-32, 32) + 32) as usize;
            let step = ((pitch[j] - pitch[i]).clamp(-24, 24) + 24) as usize;
            let delta = on[j] - on[i];
            let bucket = edges.partition_point(|&e| e < delta.abs()) as i32;
            let g = (10 + if delta < 0. { -bucket } else { bucket }) as usize;
            let hld = 2 * usize::from(off[j] > on[i]) + usize::from(off[i] > on[j]);
            for h in 0..8 {
                out[(h * n + i) * n + j] =
                    place[p * 8 + h] + interval[step * 8 + h] + gap[g * 8 + h] + held[hld * 8 + h];
            }
        }
    }
    Some(out)
}

/// Encode one unpadded window, returning normalized shared states.
fn encode(
    weights: &[Vec<f32>],
    features: &[f32],
    on: &[f32],
    off: &[f32],
    pitch: &[i32],
    attacks: &[usize],
) -> Option<Vec<f32>> {
    let n = on.len();
    if n == 0 || n > 512 || features.len() != n * 98 || attacks.len() != n {
        return None;
    }
    let mut entered = Vec::with_capacity(n * 96);
    for row in features.as_chunks::<98>().0 {
        entered.extend(enter(weights, row)?);
    }
    let state = bilstm(weights, "lstm", &entered, 96, 80)?;
    let mut state = pool(weights, &state, attacks)?;
    let bias = relations(weights, on, off, pitch)?;
    for layer in 0..3 {
        super::networks::joint_block(weights, layer, &mut state, &bias)?;
    }
    let mut normalized = vec![0.; state.len()];
    super::kernel::normalize(
        &state,
        &mut normalized,
        tensor(weights, "norm.weight")?,
        tensor(weights, "norm.bias")?,
    );
    Some(normalized)
}

/// Per-hand raw CRF scores from normalized shared states and mirrored features.
fn finger_scores(
    weights: &[Vec<f32>],
    state: &[f32],
    features: &[f32],
    left: bool,
) -> Option<Vec<f32>> {
    let n = state.len() / 160;
    if state.len() != n * 160 || features.len() != n * 98 || n == 0 {
        return None;
    }
    let side = if left { "side.1" } else { "side.0" };
    let mut x = Vec::with_capacity(n * 160);
    for (s, f) in state
        .as_chunks::<160>()
        .0
        .iter()
        .zip(features.as_chunks::<98>().0.iter())
    {
        x.extend(
            linear(
                f,
                tensor(weights, "own.weight")?,
                tensor(weights, "own.bias")?,
            )?
            .into_iter()
            .map(|v| v.max(0.)),
        );
        x.extend(
            linear(
                s,
                tensor(weights, &format!("{side}.weight"))?,
                tensor(weights, &format!("{side}.bias"))?,
            )?
            .into_iter()
            .map(|v| v.max(0.)),
        );
    }
    let tail = bilstm(weights, "tail", &x, 160, 128)?;
    let mut out = Vec::with_capacity(n * 30);
    for row in tail.as_chunks::<256>().0 {
        out.extend(linear(
            row,
            tensor(weights, "outer.weight")?,
            tensor(weights, "outer.bias")?,
        )?);
    }
    Some(out)
}

/// Fold the Joint learned offsets into the existing second-order chain tables.
fn chain_tables(weights: &[Vec<f32>]) -> Option<(Vec<f32>, Vec<f32>)> {
    let pair = tensor(weights, "pair")?;
    let near = tensor(weights, "near")?;
    let triple = tensor(weights, "triple")?;
    let any = tensor(weights, "any")?;
    let p: Vec<_> = pair
        .iter()
        .enumerate()
        .map(|(i, v)| v + near[(i / 100) * 25 + i % 25])
        .collect();
    let t: Vec<_> = triple
        .iter()
        .enumerate()
        .map(|(i, v)| v + any[i % 125])
        .collect();
    if p.iter().chain(&t).any(|v| !v.is_finite()) {
        return None;
    }
    Some((p, t))
}

/// The caller supplies notes sorted in the hand's mirrored frame, with equal
/// onset identifiers exactly when the reference onsets are equal.
fn probabilities(
    weights: &[Vec<f32>],
    raw: &[f32],
    notes: &[crate::Note],
) -> Result<Vec<[f64; 5]>, String> {
    if raw.len() != notes.len() * 30 || raw.iter().any(|v| !v.is_finite()) {
        return Err("invalid Joint scores".into());
    }
    if notes.len() < 2 {
        return Ok(vec![[0.2; 5]; notes.len()]);
    }
    let (pair, triple) = chain_tables(weights).ok_or("invalid Joint tables")?;
    let (scores, rest) = raw.as_chunks::<30>();
    if !rest.is_empty() {
        return Err("invalid Joint score shape".into());
    }
    super::recurrent::Chain::new(scores, 1, [&pair, &triple], notes, &vec![None; notes.len()])?
        .marginals()
}

/// Reference input features: onsets and offsets are in microseconds.
fn features_timed(notes: &[crate::Note], times: &[(i64, i64)]) -> Option<Vec<f32>> {
    if times.len() != notes.len() {
        return None;
    }
    let mut ms = Vec::with_capacity(notes.len());
    let mut now = 0i64;
    for (i, n) in notes.iter().enumerate() {
        if times[i].1 <= times[i].0 || n.off <= n.on || !(0..=127).contains(&n.p) {
            return None;
        }
        if i > 0 {
            let gap = times[i].0.checked_sub(times[i - 1].0)?;
            if gap < 0 || (gap == 0 && n.p < notes[i - 1].p) {
                return None;
            }
            if gap > 0 {
                now += (gap.saturating_add(500) / 1000).clamp(1, 60000);
            }
        }
        ms.push(now);
    }
    Some(
        (0..notes.len())
            .flat_map(|i| super::window::inputs(notes, &ms, i))
            .collect(),
    )
}

/// Full-sequence features, then overlapping encoder windows with local time origins.
fn windowed_timed(
    weights: &[Vec<f32>],
    notes: &[crate::Note],
    times: &[(i64, i64)],
    chord_us: i64,
) -> Option<Vec<f32>> {
    if chord_us <= 0 {
        return None;
    }
    let x = features_timed(notes, times)?;
    let mut attacks = Vec::with_capacity(notes.len());
    let mut first = i64::MIN / 2;
    let mut count = 0usize;
    for &(on, _) in times {
        if on.saturating_sub(first) >= chord_us {
            first = on;
            count += 1;
        }
        attacks.push(count - 1);
    }
    let mut result = Vec::with_capacity(notes.len() * 160);
    for a in (0..notes.len()).step_by(384) {
        let low = a.saturating_sub(64);
        let end = (a + 384).min(notes.len());
        let high = (end + 64).min(notes.len());
        let origin = times[low].0;
        let on: Vec<_> = times[low..high]
            .iter()
            .map(|n| ((n.0 - origin) as f64 / 1e6) as f32)
            .collect();
        let off: Vec<_> = times[low..high]
            .iter()
            .map(|n| ((n.1 - origin) as f64 / 1e6) as f32)
            .collect();
        let pitch: Vec<_> = notes[low..high].iter().map(|n| n.p).collect();
        let local: Vec<_> = attacks[low..high]
            .iter()
            .map(|v| v - attacks[low])
            .collect();
        let state = encode(weights, &x[low * 98..high * 98], &on, &off, &pitch, &local)?;
        result.extend_from_slice(&state[(a - low) * 160..(end - low) * 160]);
    }
    Some(result)
}

/// Reference inference for onset/pitch sorted notes, with optional fixed hands.
pub(super) fn predict_timed(
    weights: &[Vec<f32>],
    notes: &[crate::Note],
    times: &[(i64, i64)],
    fixed: Option<&[bool]>,
) -> Result<(Vec<f32>, Vec<[f64; 5]>), String> {
    if fixed.is_some_and(|v| v.len() != notes.len()) {
        return Err("invalid Joint hand count".into());
    }
    let (state, odds) = encode_timed(weights, notes, times)?;
    let result = decode_hands(weights, notes, times, &state, &odds, fixed)?;
    Ok((odds, result))
}

pub(super) fn encode_timed(
    weights: &[Vec<f32>],
    notes: &[crate::Note],
    times: &[(i64, i64)],
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let state =
        windowed_timed(weights, notes, times, 30000).ok_or("invalid Joint encoder input")?;
    let odds = hand_logits(weights, &state).ok_or("invalid Joint hand logits")?;
    Ok((state, odds))
}

pub(super) fn decode_hands(
    weights: &[Vec<f32>],
    notes: &[crate::Note],
    times: &[(i64, i64)],
    state: &[f32],
    odds: &[f32],
    fixed: Option<&[bool]>,
) -> Result<Vec<[f64; 5]>, String> {
    if state.len() != notes.len() * 160
        || odds.len() != notes.len()
        || times.len() != notes.len()
        || fixed.is_some_and(|v| v.len() != notes.len())
    {
        return Err("invalid Joint cached input".into());
    }
    let mut result = vec![[0.2; 5]; notes.len()];
    for left in [false, true] {
        let mut mine: Vec<_> = (0..notes.len())
            .filter(|&i| fixed.map_or(odds[i] > 0., |v| v[i]) == left)
            .collect();
        if mine.len() < 2 {
            continue;
        }
        let pitch = |i: usize| if left { 124 - notes[i].p } else { notes[i].p };
        mine.sort_by_key(|&i| (notes[i].on, pitch(i)));
        let mirrored: Vec<_> = mine
            .iter()
            .map(|&i| crate::Note {
                p: pitch(i),
                ..notes[i]
            })
            .collect();
        let mt: Vec<_> = mine.iter().map(|&i| times[i]).collect();
        let x = features_timed(&mirrored, &mt).ok_or("invalid Joint hand features")?;
        let shared: Vec<_> = mine
            .iter()
            .flat_map(|&i| state[i * 160..(i + 1) * 160].iter().copied())
            .collect();
        let raw = finger_scores(weights, &shared, &x, left).ok_or("invalid Joint finger scores")?;
        for (i, p) in mine
            .into_iter()
            .zip(probabilities(weights, &raw, &mirrored)?)
        {
            result[i] = p;
        }
    }
    Ok(result)
}

fn micro_times(notes: &[crate::Note]) -> Vec<(i64, i64)> {
    notes
        .iter()
        .map(|n| (i64::from(n.on), i64::from(n.off)))
        .collect()
}
fn features(notes: &[crate::Note]) -> Option<Vec<f32>> {
    features_timed(notes, &micro_times(notes))
}
fn windowed(weights: &[Vec<f32>], notes: &[crate::Note], chord_us: i64) -> Option<Vec<f32>> {
    windowed_timed(weights, notes, &micro_times(notes), chord_us)
}
fn predict(
    weights: &[Vec<f32>],
    notes: &[crate::Note],
    fixed: Option<&[bool]>,
) -> Result<(Vec<f32>, Vec<[f64; 5]>), String> {
    predict_timed(weights, notes, &micro_times(notes), fixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires locally exported checkpoint"]
    fn actual_checkpoint() {
        let path = std::env::var("BCNO_JOINT_WEIGHTS").expect("checkpoint path");
        let bytes = std::fs::read(path).unwrap();
        let tensors = load(&bytes).unwrap();
        assert_eq!(tensors.len(), 126);
        assert_eq!(tensors.iter().map(Vec::len).sum::<usize>(), 1_939_973);
        let encoded: Vec<u8> = tensors
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(encoded, bytes);
        let input_len = tensor(&tensors, "inner.weight").unwrap().len() / 96;
        let input: Vec<_> = (0..input_len)
            .map(|i| (i as i32 % 17 - 8) as f32 / 8.)
            .collect();
        let reference =
            std::fs::read(std::env::var("BCNO_JOINT_ENTER_REFERENCE").unwrap()).unwrap();
        let expected: Vec<_> = reference
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let actual = enter(&tensors, &input).unwrap();
        assert_eq!(actual.len(), expected.len());
        let error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        println!("Linear+ReLU max absolute error: {error}");
        assert!(error <= 1e-5);
    }
    #[test]
    #[ignore = "requires locally exported checkpoint and PyTorch reference"]
    fn actual_bilstm() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let weights = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        for (name, width, hidden) in [("lstm", 96, 80), ("tail", 160, 128)] {
            for n in [1, 7, 33] {
                let x: Vec<_> = (0..n * width)
                    .map(|i| (i as i32 % 17 - 8) as f32 / 8.)
                    .collect();
                let raw = std::fs::read(dir.join(format!("{name}-{n}.bin"))).unwrap();
                let expected: Vec<_> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let actual = bilstm(&weights, name, &x, width, hidden).unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(actual.iter().all(|v| v.is_finite()));
                let error = actual
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max);
                println!("{name} {n}: max absolute error {error}");
                assert!(error <= 1e-4);
            }
        }
    }
    #[test]
    #[ignore = "requires local checkpoint and reference"]
    fn actual_pool() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let w = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        let x: Vec<_> = (0..7 * 160).map(|i| (i % 17 - 8) as f32 / 8.).collect();
        let y = pool(&w, &x, &[0, 0, 1, 2, 2, 2, 3]).unwrap();
        let raw = std::fs::read(dir.join("pool.bin")).unwrap();
        let expected: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(y.len(), expected.len());
        assert!(y.iter().all(|v| v.is_finite()));
        let error = y
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        println!("pool max absolute error {error}");
        assert!(error <= 1e-4);
        assert!(pool(&w, &x, &[0, 0, 1, 2, 2, 2, 7]).is_none());
    }
    #[test]
    #[ignore = "requires local checkpoint and reference"]
    fn actual_blocks() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let w = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        for n in [1, 7, 33] {
            let bias: Vec<_> = (0..8 * n * n).map(|i| (i % 13 - 6) as f32 / 16.).collect();
            for layer in 0..3 {
                let mut x: Vec<_> = (0..n * 160).map(|i| (i % 17 - 8) as f32 / 8.).collect();
                super::super::networks::joint_block(&w, layer, &mut x, &bias).unwrap();
                let raw = std::fs::read(dir.join(format!("block-{layer}-{n}.bin"))).unwrap();
                let expected: Vec<_> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                assert_eq!(x.len(), expected.len());
                assert!(x.iter().all(|v| v.is_finite()));
                let error = x
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max);
                println!("block {layer} n={n}: {error}");
                assert!(error <= 1e-4);
            }
        }
    }
    #[test]
    #[ignore = "requires local checkpoint and reference"]
    fn actual_relations() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let w = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        let on = [
            0., 0., 0.001, 0.03, 0.08, 0.15, 0.25, 0.4, 0.7, 1.2, 2., 4., 4.001,
        ];
        let off = on.map(|v| v + 0.08);
        let pitch = [21, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 108];
        let actual = relations(&w, &on, &off, &pitch).unwrap();
        let raw = std::fs::read(dir.join("relation.bin")).unwrap();
        let expected: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(actual.len(), expected.len());
        let error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        println!("relation max absolute error {error}");
        assert!(error <= 1e-6);
    }
    #[test]
    #[ignore = "requires local checkpoint and reference"]
    fn actual_encoder() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let w = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        for n in [1, 7, 33, 129] {
            let x: Vec<_> = (0..n * 98)
                .map(|i| (i as i32 % 17 - 8) as f32 / 8.)
                .collect();
            let a: Vec<_> = (0..n).map(|i| i / 3).collect();
            let on: Vec<_> = a.iter().map(|&i| i as f32 * 0.125).collect();
            let off: Vec<_> = on.iter().map(|v| v + 0.25).collect();
            let pitch: Vec<_> = (0..n).map(|i| (i % 48 + 40) as i32).collect();
            let y = encode(&w, &x, &on, &off, &pitch, &a).unwrap();
            let raw = std::fs::read(dir.join(format!("encode-{n}.bin"))).unwrap();
            let expected: Vec<_> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            assert_eq!(y.len(), expected.len());
            assert!(y.iter().all(|v| v.is_finite()));
            let error = y
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            println!("encoder n={n}: {error}");
            assert!(error <= 1e-4);
        }
    }
    #[test]
    #[ignore = "requires local checkpoint and reference"]
    fn actual_heads() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let w = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        let check = |name: String, y: Vec<f32>| {
            let raw = std::fs::read(dir.join(format!("{name}.bin"))).unwrap();
            let expected: Vec<_> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            assert_eq!(y.len(), expected.len());
            assert!(y.iter().all(|v| v.is_finite()));
            let error = y
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            println!("{name}: {error}");
            assert!(error <= 1e-4);
        };
        for n in [1, 7, 33] {
            let state: Vec<_> = (0..n * 160).map(|i| (i % 17 - 8) as f32 / 8.).collect();
            let x: Vec<_> = (0..n * 98).map(|i| (i % 19 - 9) as f32 / 8.).collect();
            check(format!("hand-{n}"), hand_logits(&w, &state).unwrap());
            for side in 0..2 {
                check(
                    format!("finger-{side}-{n}"),
                    finger_scores(&w, &state, &x, side == 1).unwrap(),
                );
            }
        }
    }
    #[test]
    fn chain_table_layout() {
        let mut w = load(&vec![0; 7759892]).unwrap();
        for (name, size) in [
            ("pair", 9800),
            ("near", 2450),
            ("triple", 6125),
            ("any", 125),
        ] {
            let i = TENSORS.binary_search_by_key(&name, |(n, _)| *n).unwrap();
            w[i] = (0..size).map(|j| j as f32).collect();
        }
        let (p, t) = chain_tables(&w).unwrap();
        assert_eq!(p.len(), 9800);
        for (i, &value) in p.iter().enumerate() {
            assert_eq!(value, (i + (i / 100) * 25 + i % 25) as f32);
        }
        assert_eq!(t.len(), 6125);
        for (i, &value) in t.iter().enumerate() {
            assert_eq!(value, (i + i % 125) as f32);
        }
    }
    #[test]
    #[ignore = "requires local checkpoint and reference"]
    fn actual_crf() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let w = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        for n in [2, 4, 33] {
            let notes: Vec<_> = (0..n)
                .map(|i| crate::Note {
                    p: (40 + i % 48),
                    on: (i / 3 * 100000),
                    off: (i / 3 * 100000 + 200000),
                })
                .collect();
            let x: Vec<_> = (0..n * 30).map(|i| (i % 17 - 8) as f32 / 8.).collect();
            let y = probabilities(&w, &x, &notes).unwrap();
            let raw = std::fs::read(dir.join(format!("crf-{n}.bin"))).unwrap();
            let expected: Vec<_> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b) as f64)
                .collect();
            assert_eq!(y.len() * 5, expected.len());
            for row in &y {
                assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-9);
            }
            let error = y
                .iter()
                .flatten()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            println!("crf n={n}: {error}");
            assert!(error <= 1e-4);
        }
    }
    #[test]
    fn crf_exhaustive() {
        let mut w = load(&vec![0; 7759892]).unwrap();
        for name in ["pair", "near", "triple", "any"] {
            let i = TENSORS.binary_search_by_key(&name, |(n, _)| *n).unwrap();
            for (j, v) in w[i].iter_mut().enumerate() {
                *v = (j as i32 % 19 - 9) as f32 / 16.;
            }
        }
        for n in [2usize, 3, 4, 5] {
            let notes: Vec<_> = (0..n)
                .map(|i| crate::Note {
                    p: 60 + i as i32,
                    on: (i / 2) as i32,
                    off: (i / 2 + 1) as i32,
                })
                .collect();
            let raw: Vec<_> = (0..n * 30)
                .map(|i| (i as i32 % 17 - 8) as f32 / 8.)
                .collect();
            let actual = probabilities(&w, &raw, &notes).unwrap();
            let (pair, triple) = chain_tables(&w).unwrap();
            let mut total = 0.;
            let mut expected = vec![[0.; 5]; n];
            for mut path in 0..5usize.pow(n as u32) {
                let mut f = vec![0; n];
                for v in &mut f {
                    *v = path % 5;
                    path /= 5;
                }
                let mut score = f64::from(raw[f[0]]);
                for t in 1..n {
                    let same = notes[t].on == notes[t - 1].on;
                    let step = (notes[t].p - notes[t - 1].p).clamp(-24, 24) + 24;
                    let black =
                        |p: i32| usize::from(matches!(p.rem_euclid(12), 1 | 3 | 6 | 8 | 10));
                    let colour = 2 * black(notes[t - 1].p) + black(notes[t].p);
                    let k = f[t - 1] * 5 + f[t];
                    score += f64::from(raw[t * 30 + f[t]])
                        + f64::from(raw[t * 30 + 5 + k])
                        + f64::from(
                            pair[((usize::from(same) * 49 + step as usize) * 4 + colour) * 25 + k],
                        );
                    if same && f[t] <= f[t - 1] {
                        score -= 6.;
                    }
                    if t >= 2 {
                        let wide = (notes[t].p - notes[t - 2].p).clamp(-24, 24) + 24;
                        score += f64::from(triple[wide as usize * 125 + f[t - 2] * 25 + k]);
                    }
                }
                let mass = score.exp();
                total += mass;
                for t in 0..n {
                    expected[t][f[t]] += mass;
                }
            }
            let error = actual
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .map(|(a, b)| (a - b / total).abs())
                .fold(0., f64::max);
            println!("exhaustive n={n}: {error}");
            assert!(error < 1e-12);
        }
        assert_eq!(
            probabilities(
                &w,
                &[0.; 30],
                &[crate::Note {
                    p: 60,
                    on: 0,
                    off: 1
                }]
            )
            .unwrap(),
            vec![[0.2; 5]]
        );
        assert!(probabilities(
            &w,
            &[f32::NAN; 30],
            &[crate::Note {
                p: 60,
                on: 0,
                off: 1
            }]
        )
        .is_err());
    }
    #[test]
    fn feature_boundaries() {
        let notes = [
            crate::Note {
                p: 60,
                on: 0,
                off: 1000,
            },
            crate::Note {
                p: 61,
                on: 0,
                off: 1000,
            },
            crate::Note {
                p: 62,
                on: 500,
                off: 2000,
            },
            crate::Note {
                p: 64,
                on: 30500,
                off: 40000,
            },
        ];
        let x = features(&notes).unwrap();
        assert_eq!(x.len(), 392);
        assert_eq!(x[98], 1.);
        assert_eq!(
            x,
            (0..4)
                .flat_map(|i| crate::bem::window::inputs(&notes, &[0, 0, 1, 31], i))
                .collect::<Vec<_>>()
        );
        assert!(features(&[notes[2], notes[0]]).is_none());
    }
    #[test]
    #[ignore = "requires local Python reference"]
    fn actual_features() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let notes: Vec<_> = [
            (0, 1000, 60),
            (0, 1000, 61),
            (500, 2000, 62),
            (30500, 40000, 64),
            (60500, 90000, 21),
            (60500500, 60501000, 108),
            (60500501, 60501000, 60),
        ]
        .into_iter()
        .map(|(on, off, p)| crate::Note { on, off, p })
        .collect();
        let x = features(&notes).unwrap();
        let raw = std::fs::read(dir.join("features.bin")).unwrap();
        let expected: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(x.len(), expected.len());
        let error = x
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        println!("features: {error}");
        assert!(error <= 1e-5);
    }
    #[test]
    #[ignore = "requires local checkpoint and Python reference"]
    fn actual_windows() {
        let dir = std::path::PathBuf::from(std::env::var("BCNO_JOINT_REFERENCE_DIR").unwrap());
        let w = load(&std::fs::read(dir.join("weights.bin")).unwrap()).unwrap();
        for n in [385, 513, 769] {
            let notes: Vec<_> = (0..n)
                .map(|i| crate::Note {
                    p: 40 + i % 3,
                    on: i / 3 * 50000,
                    off: i / 3 * 50000 + 100000,
                })
                .collect();
            let y = windowed(&w, &notes, 30000).unwrap();
            let raw = std::fs::read(dir.join(format!("window-{n}.bin"))).unwrap();
            let expected: Vec<_> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            assert_eq!(y.len(), expected.len());
            assert!(y.iter().all(|v| v.is_finite()));
            let error = y
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            println!("windows n={n}: {error}");
            assert!(error <= 1e-4);
        }
    }
    #[test]
    fn public_golden_predict() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bem/joint_golden");
        let raw = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("distribution/joint.model"),
        )
        .unwrap();
        let w = load(raw.strip_prefix(b"BCNO-JOINT-F32-V1\n").unwrap()).unwrap();
        for n in [1, 7, 33, 385, 513, 769] {
            let notes: Vec<_> = (0..n)
                .map(|i| crate::Note {
                    p: 40 + i % 3 + 12 * (i / 3 % 4),
                    on: i / 3 * 125000,
                    off: i / 3 * 125000 + 250000,
                })
                .collect();
            let hands: Vec<_> = (0..n).map(|i| i % 2 == 1).collect();
            let (odds, auto) = predict(&w, &notes, None).unwrap();
            let shifted: Vec<_> = micro_times(&notes)
                .into_iter()
                .map(|(a, b)| (a + 3_600_000_000, b + 3_600_000_000))
                .collect();
            let (shift_odds, shift_auto) = predict_timed(&w, &notes, &shifted, None).unwrap();
            assert_eq!(odds, shift_odds);
            assert_eq!(auto, shift_auto);

            let (_, fixed) = predict(&w, &notes, Some(&hands)).unwrap();
            for (name, y) in [
                ("odds", odds),
                (
                    "auto",
                    auto.into_iter().flatten().map(|v| v as f32).collect(),
                ),
                (
                    "fixed",
                    fixed.into_iter().flatten().map(|v| v as f32).collect(),
                ),
            ] {
                let raw = std::fs::read(dir.join(format!("predict-{name}-{n}.bin"))).unwrap();
                let expected: Vec<_> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                assert_eq!(raw.len(), y.len() * 4);
                assert_eq!(y.len(), expected.len());
                assert!(expected.iter().all(|v| v.is_finite()));
                assert!(y.iter().all(|v| v.is_finite()));
                let error = y
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max);
                println!("predict {name} n={n}: {error}");
                assert!(error <= 1e-4);
            }
        }
    }
    #[test]
    fn linear_layout() {
        assert_eq!(
            linear(&[2., 3.], &[1., 4., -2., 1.], &[1., 2.]),
            Some(vec![15., 1.])
        );
        assert!(linear(&[2.], &[1., 4., -2.], &[1., 2.]).is_none());
        assert!(TENSORS.windows(2).all(|w| w[0].0 < w[1].0));
    }
    #[test]
    fn validates_length_and_finiteness() {
        let mut bytes = vec![0; 7_759_892];
        assert_eq!(load(&bytes).unwrap().len(), 126);
        assert!(load(&bytes[..bytes.len() - 1]).is_none());
        bytes.extend([0]);
        assert!(load(&bytes).is_none());
        bytes.pop();
        bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(load(&bytes).is_none());
    }
}
