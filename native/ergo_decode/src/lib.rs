#[cfg(feature = "python")]
mod stream;
use std::collections::HashMap;

const SUFFIX: usize = 6;
const BLOCK: usize = 15;

#[derive(Clone, Copy)]
enum Source {
    Prompt(usize),
    Output(usize),
}

/// Index only suffixes with a complete continuation available on this rank.
#[cfg_attr(feature = "python", pyo3::pyclass)]
pub struct DecodeState {
    prompt: Vec<u32>,
    output: Vec<u32>,
    index: HashMap<[u32; SUFFIX], Source>,
    lookup: bool,
    copy_limit: usize,
}

impl DecodeState {
    fn create(prompt: Vec<u32>, lookup: bool) -> Self {
        let mut index = HashMap::new();
        if lookup {
            for (start, span) in prompt.windows(SUFFIX + BLOCK).enumerate() {
                let key = span[..SUFFIX].try_into().expect("fixed suffix");
                index.insert(key, Source::Prompt(start + SUFFIX));
            }
        }
        Self {
            prompt,
            output: Vec::new(),
            index,
            lookup,
            copy_limit: BLOCK,
        }
    }

    fn append_verified(&mut self, tokens: &[u32]) {
        if !self.lookup {
            return;
        }
        for &token in tokens {
            self.output.push(token);
            if let Some(start) = self.output.len().checked_sub(SUFFIX + BLOCK) {
                let end = start + SUFFIX;
                let key = self.output[start..end].try_into().expect("fixed suffix");
                self.index.insert(key, Source::Output(end));
            }
        }
    }

    fn copy_proposal(&self, remaining: usize) -> Option<Vec<u32>> {
        if !self.lookup || remaining == 0 {
            return None;
        }
        let start = self.output.len().checked_sub(SUFFIX)?;
        let key: &[u32; SUFFIX] = self.output[start..].try_into().ok()?;
        let (tokens, pos) = match *self.index.get(key)? {
            Source::Prompt(i) => (&self.prompt, i),
            Source::Output(i) => (&self.output, i),
        };
        let count = remaining.min(self.copy_limit).min(tokens.len() - pos);
        Some(tokens[pos..pos + count].to_vec())
    }
}

fn verify(proposed: &[u32], target: &[u32]) -> Option<(usize, Vec<u32>)> {
    if target.len() != proposed.len() + 1 {
        return None;
    }
    let matched = proposed
        .iter()
        .zip(target)
        .take_while(|(a, b)| a == b)
        .count();
    // The target supplies the replacement or the bonus token after a full match.
    Some((matched, target[..=matched].to_vec()))
}

#[cfg(feature = "python")]
mod bindings {
    use super::*;
    use pyo3::{exceptions::PyValueError, prelude::*};

    #[pymethods]
    impl DecodeState {
        #[new]
        #[pyo3(signature=(prompt, lookup, copy_limit=15))]
        fn new(prompt: Vec<u32>, lookup: bool, copy_limit: usize) -> PyResult<Self> {
            if !(1..=63).contains(&copy_limit) {
                return Err(PyValueError::new_err("copy_limit must be 1 to 63"));
            }
            let mut state = Self::create(prompt, lookup);
            state.copy_limit = copy_limit;
            Ok(state)
        }
        fn append(&mut self, tokens: Vec<u32>) {
            self.append_verified(&tokens);
        }
        fn propose(&self, remaining: usize) -> Option<Vec<u32>> {
            self.copy_proposal(remaining)
        }
    }

    #[pyfunction]
    fn verify_block(proposed: Vec<u32>, target: Vec<u32>) -> PyResult<(usize, Vec<u32>)> {
        verify(&proposed, &target)
            .ok_or_else(|| PyValueError::new_err("Wrong number of target decisions"))
    }

    #[pymodule]
    fn ergo_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<DecodeState>()?;
        m.add_function(wrap_pyfunction!(crate::stream::decode_stream, m)?)?;
        m.add_function(wrap_pyfunction!(verify_block, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_decision_wins_at_every_boundary() {
        for mismatch in 0..=7 {
            let draft: Vec<u32> = (0..7).collect();
            let mut decisions: Vec<u32> = (0..8).collect();
            decisions[mismatch] = 99;
            let (matched, out) = verify(&draft, &decisions).unwrap();
            assert_eq!(matched, mismatch);
            assert_eq!(out.last(), Some(&99));
            assert_eq!(out.len(), mismatch + 1);
        }
        assert_eq!(verify(&[], &[6]), Some((0, vec![6])));
        assert!(verify(&[2], &[2]).is_none());
    }
    #[test]
    fn source_lookup_obeys_remaining_and_cannot_cross_lanes() {
        let mut a = DecodeState::create((0..40).collect(), true);
        let mut b = DecodeState::create(vec![100; 48], true);
        for s in [&mut a, &mut b] {
            s.append_verified(&[3, 4, 5, 6, 7, 8]);
        }
        assert_eq!(a.copy_proposal(4), Some(vec![9, 10, 11, 12]));
        assert_eq!(b.copy_proposal(4), None);
        assert_eq!(a.copy_proposal(0), None);
    }
    #[test]
    fn earlier_verified_output_can_supply_a_continuation() {
        let mut s = DecodeState::create(vec![], true);
        s.append_verified(&(0..30).collect::<Vec<_>>());
        s.append_verified(&[0, 1, 2, 3, 4, 5]);
        assert_eq!(s.copy_proposal(15), Some((6..21).collect()));
    }
}
