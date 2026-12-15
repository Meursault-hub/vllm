// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! Python bindings for the core compiled by Verus.
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::{HashMap, HashSet};
use verified_batch::input_batch::Batch;

#[pyclass]
struct NativeBatch {
    core: Batch,
    vocab: usize,
    next_id: u64,
    ids: HashMap<String, u64>,
    names: HashMap<u64, String>,
    constrained: HashSet<u64>,
    calls: u64,
}

#[pymethods]
impl NativeBatch {
    #[new]
    fn new(capacity: usize, vocab: usize) -> PyResult<Self> {
        if capacity == 0 || vocab == 0 {
            return Err(PyValueError::new_err("capacity and vocab must be positive"));
        }
        Ok(Self {
            core: Batch::new(capacity, vocab),
            vocab,
            next_id: 1,
            ids: HashMap::new(),
            names: HashMap::new(),
            constrained: HashSet::new(),
            calls: 0,
        })
    }

    #[pyo3(signature = (req_id, allowed=None))]
    fn add(&mut self, req_id: String, allowed: Option<Vec<usize>>) -> PyResult<usize> {
        if self.ids.contains_key(&req_id) {
            return Err(PyValueError::new_err("duplicate request ID"));
        }
        let allow = allowed.unwrap_or_default();
        if allow.iter().any(|&token| token >= self.vocab) {
            return Err(PyValueError::new_err("token outside vocabulary"));
        }
        let id = self.next_id;
        let next = id
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("request ID exhausted"))?;
        let index = self
            .core
            .admit(id, &allow)
            .ok_or_else(|| PyValueError::new_err("batch is full"))?;
        self.ids.insert(req_id.clone(), id);
        self.names.insert(id, req_id);
        if !allow.is_empty() {
            self.constrained.insert(id);
        }
        self.next_id = next;
        self.calls += 1;
        Ok(index)
    }

    fn remove(&mut self, req_id: &str) -> Option<usize> {
        let id = *self.ids.get(req_id)?;
        let index = self.core.remove_id(id)?;
        self.ids.remove(req_id);
        self.names.remove(&id);
        self.constrained.remove(&id);
        self.calls += 1;
        Some(index)
    }

    fn lookup(&self, req_id: &str) -> Option<usize> {
        self.ids.get(req_id).and_then(|&id| self.core.lookup(id))
    }

    fn layout(&self) -> Vec<Option<String>> {
        self.core
            .ids()
            .into_iter()
            .map(|id| self.names.get(&id).cloned())
            .collect()
    }

    fn swap(&mut self, a: usize, b: usize) -> PyResult<()> {
        if !self.core.swap_slots(a, b) {
            return Err(PyIndexError::new_err("slot outside batch"));
        }
        self.calls += 1;
        Ok(())
    }

    fn condense(&mut self) -> Vec<(usize, usize)> {
        let before = self.core.ids();
        self.core.condense();
        let after = self.core.ids();
        let old: HashMap<u64, usize> = before
            .iter()
            .enumerate()
            .filter(|(_, &id)| id != 0)
            .map(|(i, &id)| (id, i))
            .collect();
        self.calls += 1;
        after
            .iter()
            .enumerate()
            .filter(|(_, &id)| id != 0)
            .filter_map(|(dst, id)| {
                let src = old[id];
                (src != dst).then_some((src, dst))
            })
            .collect()
    }

    fn mask<'py>(&self, py: Python<'py>, req_id: &str) -> PyResult<Bound<'py, PyBytes>> {
        let id = self
            .ids
            .get(req_id)
            .ok_or_else(|| PyValueError::new_err("unknown request"))?;
        let row = self
            .core
            .mask_for(*id)
            .ok_or_else(|| PyRuntimeError::new_err("ID map mismatch"))?;
        let bytes: Vec<u8> = row.iter().map(|&b| u8::from(b)).collect();
        Ok(PyBytes::new(py, &bytes))
    }

    fn mask_prefix<'py>(&self, py: Python<'py>, active: usize) -> PyResult<Bound<'py, PyBytes>> {
        if active > self.ids.len() {
            return Err(PyValueError::new_err("prefix exceeds population"));
        }
        let len = active
            .checked_mul(self.vocab)
            .ok_or_else(|| PyValueError::new_err("mask size overflow"))?;
        PyBytes::new_with(py, len, |dst| {
            for (i, chunk) in dst.chunks_exact_mut(self.vocab).enumerate() {
                let row = self
                    .core
                    .slot_mask(i)
                    .ok_or_else(|| PyValueError::new_err("non-dense active prefix"))?;
                if row.len() != chunk.len() {
                    return Err(PyRuntimeError::new_err("mask length mismatch"));
                }
                for (out, &bit) in chunk.iter_mut().zip(row) {
                    *out = u8::from(bit);
                }
            }
            Ok(())
        })
    }

    fn mask_rows<'py>(&self, py: Python<'py>, slots: Vec<usize>) -> PyResult<Bound<'py, PyBytes>> {
        let len = slots
            .len()
            .checked_mul(self.vocab)
            .ok_or_else(|| PyValueError::new_err("mask size overflow"))?;
        PyBytes::new_with(py, len, |dst| {
            for (i, chunk) in slots.into_iter().zip(dst.chunks_exact_mut(self.vocab)) {
                let row = self
                    .core
                    .slot_mask(i)
                    .ok_or_else(|| PyValueError::new_err("empty or invalid slot"))?;
                if row.len() != chunk.len() {
                    return Err(PyRuntimeError::new_err("mask length mismatch"));
                }
                for (out, &bit) in chunk.iter_mut().zip(row) {
                    *out = u8::from(bit);
                }
            }
            Ok(())
        })
    }

    fn constrained_count(&self) -> usize {
        self.constrained.len()
    }
    fn call_count(&self) -> u64 {
        self.calls
    }
}

#[pyclass]
struct SparsePolicies {
    rows: Vec<Vec<usize>>,
    vocab: usize,
    limit: usize,
}

#[pymethods]
impl SparsePolicies {
    #[new]
    fn new(capacity: usize, vocab: usize, limit: usize) -> PyResult<Self> {
        if capacity == 0 || vocab == 0 || limit == 0 {
            return Err(PyValueError::new_err("invalid policy dimensions"));
        }
        Ok(Self {
            rows: vec![Vec::new(); capacity],
            vocab,
            limit,
        })
    }

    fn replace(&mut self, slot: usize, tokens: Vec<usize>) -> PyResult<Vec<usize>> {
        if !verified_batch::input_batch::set_sparse(
            &mut self.rows,
            slot,
            tokens,
            self.vocab,
            self.limit,
        ) {
            return Err(PyValueError::new_err(
                "invalid slot, token or allowed list size",
            ));
        }
        self.get(slot)
    }

    fn get(&self, slot: usize) -> PyResult<Vec<usize>> {
        self.rows
            .get(slot)
            .cloned()
            .ok_or_else(|| PyIndexError::new_err("invalid policy slot"))
    }
}

// Match V2 RequestState's LIFO allocation. Tested outside the Verus proof.
#[pyclass]
struct StableSlots {
    free: Vec<usize>,
    active: HashMap<String, usize>,
}

#[pymethods]
impl StableSlots {
    #[new]
    fn new(capacity: usize) -> Self {
        Self {
            free: (0..capacity).collect(),
            active: HashMap::new(),
        }
    }

    fn add(&mut self, rid: String) -> PyResult<usize> {
        if self.active.contains_key(&rid) {
            return Err(PyValueError::new_err("duplicate request"));
        }
        let idx = self
            .free
            .pop()
            .ok_or_else(|| PyValueError::new_err("batch full"))?;
        self.active.insert(rid, idx);
        Ok(idx)
    }

    fn remove(&mut self, rid: &str) -> Option<usize> {
        let idx = self.active.remove(rid)?;
        self.free.push(idx);
        Some(idx)
    }
}

#[pymodule]
fn vllm_verified_batch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeBatch>()?;
    m.add_class::<SparsePolicies>()?;
    m.add_class::<StableSlots>()?;
    m.add("CORE_SOURCE_SHA256", env!("VERIFIED_CORE_SHA256"))?;
    Ok(())
}
