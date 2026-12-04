use super::{verify, DecodeState};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::time::{Duration, Instant};

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    Some((values[(n - 1) / 2] + values[n / 2]) / 2.0)
}

/// Run one complete autoregressive stream. Only tensor execution, cache trimming and emission
/// cross the language boundary. Target decisions always take priority over speculative IDs.
#[pyfunction]
#[pyo3(signature=(first, limit, width, vocab, stops, prompt, lookup, draft, target, trim, emit, margins, threshold, copy_limit=15))]
#[allow(clippy::too_many_arguments)]
pub fn decode_stream<'py>(
    py: Python<'py>,
    first: u32,
    limit: usize,
    width: usize,
    vocab: u32,
    stops: Vec<u32>,
    prompt: Vec<u32>,
    lookup: bool,
    draft: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    trim: &Bound<'py, PyAny>,
    emit: &Bound<'py, PyAny>,
    margins: &Bound<'py, PyList>,
    threshold: Option<f64>,
    copy_limit: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if limit == 0 || first >= vocab {
        return Err(PyValueError::new_err(
            "Invalid initial token or output budget",
        ));
    }
    if !(1..=63).contains(&copy_limit) {
        return Err(PyValueError::new_err("copy_limit must be 1 to 63"));
    }
    let stream_start = Instant::now();
    let mut target_time = Duration::ZERO;
    let mut drafter_time = Duration::ZERO;
    let mut context = DecodeState::create(prompt, lookup);
    context.copy_limit = copy_limit;
    let mut ids = vec![first];
    context.append_verified(&ids);
    if !emit.is_none() {
        emit.call1((&ids,))?;
    }
    let mut proposed = 0;
    let mut accepted = 0;
    let mut invalid = 0;
    let mut copied_blocks = 0;
    let mut copied_accepted = 0;
    let mut verified = 0;
    let mut rechecked = 0;
    let (mut draft_times, mut verification_times, mut steps) = (Vec::new(), Vec::new(), Vec::new());
    while ids.len() < limit {
        let anchor = *ids.last().expect("seed token");
        if stops.contains(&anchor) {
            break;
        }
        let start = Instant::now();
        let room = limit - ids.len() - 1;
        let n = if invalid == 0 { width.min(room) } else { 0 };
        let mut from_copy = false;
        let guesses = if n == 0 {
            Vec::new()
        } else if let Some(next) = context.copy_proposal(room) {
            from_copy = true;
            copied_blocks += 1;
            next
        } else {
            let before_draft = Instant::now();
            let next: Vec<i64> = draft.call1((anchor, n))?.extract()?;
            drafter_time += before_draft.elapsed();
            if next.len() != n || next.iter().any(|&v| v < 0 || v >= i64::from(vocab)) {
                invalid += 1;
                Vec::new()
            } else {
                next.into_iter().map(|v| v as u32).collect()
            }
        };
        let mut inputs = Vec::with_capacity(1 + guesses.len());
        inputs.push(anchor);
        inputs.extend_from_slice(&guesses);
        let speculative = !guesses.is_empty();
        let verify_start = Instant::now();
        let decisions: Vec<u32> = target.call1((inputs, speculative))?.extract()?;
        target_time += verify_start.elapsed();
        let (matched, mut tokens) = verify(&guesses, &decisions)
            .ok_or_else(|| PyValueError::new_err("Unexpected number of target decisions"))?;
        if speculative {
            verified += 1;
            draft_times.push((verify_start - start).as_secs_f64() * 1000.0);
            verification_times.push(verify_start.elapsed().as_secs_f64() * 1000.0);
            proposed += guesses.len();
            if from_copy {
                copied_accepted += matched;
                if matched < 4.min(guesses.len()) {
                    context.lookup = false;
                }
            }
            let mut ambiguous = None;
            if let Some(cutoff) = threshold {
                if margins.len() != decisions.len() {
                    return Err(PyValueError::new_err("Missing target margins"));
                }
                for (i, item) in margins.iter().take(matched + 1).enumerate() {
                    if item.extract::<f64>()? <= cutoff {
                        ambiguous = Some(i);
                        break;
                    }
                }
            }
            if let Some(i) = ambiguous {
                trim.call1((guesses.len() + 1 - i,))?;
                let replay = if i == 0 { anchor } else { guesses[i - 1] };
                let replay_start = Instant::now();
                let decision: Vec<u32> = target.call1((vec![replay], false))?.extract()?;
                target_time += replay_start.elapsed();
                if decision.len() != 1 {
                    return Err(PyValueError::new_err("Expected one scalar decision"));
                }
                accepted += i + usize::from(guesses.get(i) == decision.first());
                tokens.truncate(i);
                tokens.push(decision[0]);
                rechecked += 1;
            } else {
                accepted += matched;
                if matched < guesses.len() {
                    trim.call1((guesses.len() - matched,))?;
                }
            }
        }
        if let Some(i) = tokens.iter().position(|v| stops.contains(v)) {
            tokens.truncate(i + 1);
        }
        context.append_verified(&tokens);
        ids.extend_from_slice(&tokens);
        if !emit.is_none() {
            emit.call1((tokens,))?;
        }
        steps.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let elapsed = stream_start.elapsed();
    let d = PyDict::new(py);
    d.set_item("target_ms", target_time.as_secs_f64() * 1000.0)?;
    d.set_item("drafter_ms", drafter_time.as_secs_f64() * 1000.0)?;
    d.set_item(
        "other_decode_ms",
        (elapsed - target_time - drafter_time).as_secs_f64() * 1000.0,
    )?;
    d.set_item("generated_tokens", ids.len())?;
    d.set_item("ids", ids)?;
    d.set_item("native_verified_blocks", verified)?;
    d.set_item("lookup_blocks", copied_blocks)?;
    d.set_item("lookup_accepted", copied_accepted)?;
    d.set_item("draft_proposed", proposed)?;
    d.set_item("draft_accepted", accepted)?;
    d.set_item("discarded_draft_blocks", invalid)?;
    d.set_item("rechecked", rechecked)?;
    d.set_item("steps", steps.len())?;
    d.set_item("p50_step_ms", median(steps))?;
    d.set_item("p50_draft_ms", median(draft_times))?;
    d.set_item("p50_verify_ms", median(verification_times))?;
    Ok(d)
}
