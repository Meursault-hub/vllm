// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
pub mod input_batch {
use vstd::prelude::*;

verus! {

// One owned, dynamically sized mask per active request. True means blocked.
#[derive(PartialEq, Eq)]
pub struct Row {
    pub id: u64, // zero denotes an empty slot
    pub mask: Vec<bool>,
}

pub open spec fn clean(r: Row) -> bool {
    r.id != 0 || r.mask.len() == 0
}

pub open spec fn valid(s: Seq<Row>) -> bool {
    forall|k: int| 0 <= k < s.len() ==> clean(#[trigger] s[k])
}

fn empty() -> (r: Row)
    ensures r.id == 0, r.mask.len() == 0,
{
    Row { id: 0, mask: Vec::new() }
}

fn new_batch(capacity: usize) -> (rows: Vec<Row>)
    ensures rows.len() == capacity,
        forall|k: int| 0 <= k < rows.len() ==> rows[k].id == 0 && clean(rows[k]),
{
    let mut rows: Vec<Row> = Vec::new();
    let mut i = 0;
    while i < capacity
        invariant i <= capacity, rows.len() == i,
            forall|k: int| 0 <= k < rows.len() ==> rows[k].id == 0 && clean(rows[k]),
        decreases capacity - i,
    {
        rows.push(empty());
        i += 1;
    }
    rows
}

fn add(rows: &mut Vec<Row>, index: usize, id: u64, mask: Vec<bool>)
    requires valid(old(rows)@), index < old(rows).len(),
        old(rows)[index as int].id == 0, id != 0,
    ensures valid(final(rows)@), final(rows).len() == old(rows).len(),
        final(rows)[index as int] == (Row { id, mask }),
        forall|k: int| 0 <= k < old(rows).len() && k != index
            ==> final(rows)[k] == old(rows)[k],
{
    rows.set(index, Row { id, mask });
}

fn remove(rows: &mut Vec<Row>, index: usize)
    requires valid(old(rows)@), index < old(rows).len(),
    ensures valid(final(rows)@), final(rows).len() == old(rows).len(),
        final(rows)[index as int].id == 0, final(rows)[index as int].mask.len() == 0,
        forall|k: int| 0 <= k < old(rows).len() && k != index
            ==> final(rows)[k] == old(rows)[k],
{
    rows.set(index, empty());
}

// A two-slot exchange is a permutation of complete request rows.
proof fn swap_preserves_rows(s: Seq<Row>, t: Seq<Row>, a: int, b: int)
    requires 0 <= a < s.len(), 0 <= b < s.len(),
        t =~= s.update(a, s[b]).update(b, s[a]),
    ensures t.to_multiset() == s.to_multiset(),
{
    broadcast use vstd::multiset::group_multiset_axioms;
    if a == b {
        assert(t =~= s);
    } else {
        let mid = s.update(a, s[b]);
        vstd::seq_lib::to_multiset_update(s, a, s[b]);
        vstd::seq_lib::to_multiset_update(mid, b, s[a]);
        assert(mid[b] == s[b]);
        assert(t.to_multiset() =~= s.to_multiset()) by {
            assert forall|r: Row| t.to_multiset().count(r) == s.to_multiset().count(r) by {
                if r == s[a] && r != s[b] {
                    assert(s.to_multiset().contains(r)) by {
                        assert(s.contains(r));
                        vstd::seq_lib::to_multiset_contains(s, r);
                    }
                }
            }
        }
    }
}

// Move out an owned row without copying the mask.
fn replace(rows: &mut Vec<Row>, index: usize, row: Row) -> (prior: Row)
    requires index < old(rows).len(),
    ensures prior == old(rows)[index as int],
        final(rows)@ =~= old(rows)@.update(index as int, row),
{
    let old_row = rows.remove(index);
    rows.insert(index, row);
    old_row
}

fn swap(rows: &mut Vec<Row>, a: usize, b: usize)
    requires valid(old(rows)@), a < old(rows).len(), b < old(rows).len(),
    ensures final(rows)@.to_multiset() == old(rows)@.to_multiset(),
        valid(final(rows)@), final(rows).len() == old(rows).len(),
        final(rows)[a as int] == old(rows)[b as int],
        final(rows)[b as int] == old(rows)[a as int],
        forall|k: int| 0 <= k < old(rows).len() && k != a && k != b
            ==> final(rows)[k] == old(rows)[k],
{
    let ghost before = rows@;
    // Explicit value snapshots: no tensor row-view aliasing.
    if a != b {
        let ra = replace(rows, a, empty());
        let rb = replace(rows, b, ra);
        rows.set(a, rb);
    }
    proof {
        assert(rows@ =~= before.update(a as int, before[b as int])
            .update(b as int, before[a as int]));
        swap_preserves_rows(before, rows@, a as int, b as int);
    }
}

fn move_into_hole(rows: &mut Vec<Row>, src: usize, dst: usize)
    requires valid(old(rows)@), src < old(rows).len(), dst < old(rows).len(),
        src != dst, old(rows)[src as int].id != 0, old(rows)[dst as int].id == 0,
    ensures final(rows)@.to_multiset() == old(rows)@.to_multiset(),
        valid(final(rows)@), final(rows).len() == old(rows).len(),
        final(rows)[dst as int] == old(rows)[src as int],
        final(rows)[src as int].id == 0, final(rows)[src as int].mask.len() == 0,
        forall|k: int| 0 <= k < old(rows).len() && k != src && k != dst
            ==> final(rows)[k] == old(rows)[k],
{
    let ghost before = rows@;
    let hole = replace(rows, dst, empty());
    let row = replace(rows, src, hole);
    rows.set(dst, row);
    proof {
        assert(rows@ =~= before.update(dst as int, before[src as int])
            .update(src as int, before[dst as int]));
        swap_preserves_rows(before, rows@, dst as int, src as int);
    }
}

fn condense(rows: &mut Vec<Row>) -> (active: usize)
    requires valid(old(rows)@),
    ensures final(rows)@.to_multiset() == old(rows)@.to_multiset(),
        valid(final(rows)@), final(rows).len() == old(rows).len(),
        active <= final(rows).len(),
        forall|k: int| 0 <= k < active ==> final(rows)[k].id != 0,
        forall|k: int| active <= k < final(rows).len() ==> final(rows)[k].id == 0,
{
    let mut left: usize = 0;
    let mut end = rows.len();
    while left < end
        invariant rows@.to_multiset() == old(rows)@.to_multiset(),
            valid(rows@), rows.len() == old(rows).len(),
            left <= end <= rows.len(),
            forall|k: int| 0 <= k < left ==> rows[k].id != 0,
            forall|k: int| end <= k < rows.len() ==> rows[k].id == 0,
        decreases end - left,
    {
        if rows[left].id != 0 {
            left += 1;
        } else {
            end -= 1;
            if left < end && rows[end].id != 0 {
                move_into_hole(rows, end, left);
            }
        }
    }
    left
}

// Return the first matching active request, or None if it is absent.
fn find_request(rows: &Vec<Row>, id: u64) -> (index: Option<usize>)
    requires id != 0,
    ensures match index {
        Some(k) => k < rows.len() && rows[k as int].id == id,
        None => forall|k: int| 0 <= k < rows.len() ==> rows[k].id != id,
    },
{
    let mut i = 0;
    while i < rows.len()
        invariant i <= rows.len(),
            forall|k: int| 0 <= k < i ==> rows[k].id != id,
        decreases rows.len() - i,
    {
        if rows[i].id == id {
            return Some(i);
        }
        i += 1;
    }
    None
}

// Insert into a free slot, rejecting zero IDs, duplicates, and full batches.
fn admit(rows: &mut Vec<Row>, id: u64, mask: Vec<bool>) -> (index: Option<usize>)
    requires valid(old(rows)@),
    ensures valid(final(rows)@), final(rows).len() == old(rows).len(),
        match index {
            Some(k) => k < final(rows).len() && old(rows)[k as int].id == 0
                && final(rows)[k as int] == (Row { id, mask })
                && id != 0
                && (forall|j: int| 0 <= j < old(rows).len() ==> old(rows)[j].id != id)
                && (forall|j: int| 0 <= j < old(rows).len() && j != k
                    ==> final(rows)[j] == old(rows)[j]),
            None => final(rows)@ == old(rows)@
                && (id == 0 || (exists|j: int| 0 <= j < old(rows).len() && old(rows)[j].id == id)
                    || (forall|j: int| 0 <= j < old(rows).len() ==> old(rows)[j].id != 0)),
        },
{
    if id == 0 {
        return None;
    }
    if let Some(k) = find_request(rows, id) {
        assert(exists|j: int| 0 <= j < rows.len() && rows[j].id == id);
        return None;
    }
    let mut i = 0;
    while i < rows.len()
        invariant rows@ == old(rows)@, valid(rows@), id != 0, i <= rows.len(),
            forall|j: int| 0 <= j < rows.len() ==> rows[j].id != id,
            forall|j: int| 0 <= j < i ==> rows[j].id != 0,
        decreases rows.len() - i,
    {
        if rows[i].id == 0 {
            add(rows, i, id, mask);
            return Some(i);
        }
        i += 1;
    }
    None
}

// The dense mask encoder works for any vocabulary length that fits in memory.
fn listed(allow: &Vec<usize>, token: usize) -> (found: bool)
    ensures found == allow@.contains(token),
{
    let mut i = 0;
    while i < allow.len()
        invariant i <= allow.len(),
            forall|j: int| 0 <= j < i ==> allow[j] != token,
        decreases allow.len() - i,
    {
        if allow[i] == token {
            assert(allow@.contains(token));
            return true;
        }
        i += 1;
    }
    false
}

pub fn encode_mask(vocab: usize, allow: &Vec<usize>) -> (mask: Vec<bool>)
    ensures mask.len() == vocab,
        forall|j: int| 0 <= j < vocab ==> mask[j] ==
            (allow.len() != 0 && !allow@.contains(j as usize)),
{
    let mut mask: Vec<bool> = Vec::new();
    let mut i = 0;
    while i < vocab
        invariant i <= vocab, mask.len() == i,
            forall|j: int| 0 <= j < i ==> mask[j] ==
                (allow.len() != 0 && !allow@.contains(j as usize)),
        decreases vocab - i,
    {
        mask.push(allow.len() != 0 && !listed(allow, i));
        i += 1;
    }
    mask
}

// Runner V2 assigns stable slots. Preserve order and duplicates for staged writes.
pub fn set_sparse(rows: &mut Vec<Vec<usize>>, slot: usize, tokens: Vec<usize>,
                  vocab: usize, limit: usize) -> (ok: bool)
    ensures
        ok == (slot < old(rows).len() && tokens.len() <= limit &&
            forall|i: int| 0 <= i < tokens.len() ==> tokens[i] < vocab),
        ok ==> final(rows)@ == old(rows)@.update(slot as int, tokens),
        !ok ==> final(rows)@ == old(rows)@,
{
    if slot >= rows.len() || tokens.len() > limit { return false; }
    let mut i = 0;
    while i < tokens.len()
        invariant i <= tokens.len(),
            forall|k: int| 0 <= k < i ==> tokens[k] < vocab,
        decreases tokens.len() - i,
    {
        if tokens[i] >= vocab { return false; }
        i += 1;
    }
    rows.set(slot, tokens);
    true
}

/// Fixed-capacity batch; raw slot operations stay private to this module.
pub struct Batch {
    rows: Vec<Row>,
    vocab: usize,
}

impl View for Batch {
    type V = Seq<Row>;
    closed spec fn view(&self) -> Seq<Row> { self.rows@ }
}

impl Batch {
    pub closed spec fn vocabulary(&self) -> usize { self.vocab }

    /// Export a value snapshot so adapters can apply the same slot layout.
    pub fn ids(&self) -> (ids: Vec<u64>)
        ensures ids.len() == self@.len(),
            forall|i: int| 0 <= i < ids.len() ==> ids[i] == self@[i].id,
    {
        let mut ids: Vec<u64> = Vec::new();
        let mut i = 0;
        while i < self.rows.len()
            invariant i <= self.rows.len(), ids.len() == i,
                forall|j: int| 0 <= j < i ==> ids[j] == self@[j].id,
            decreases self.rows.len() - i,
        {
            ids.push(self.rows[i].id);
            i += 1;
        }
        ids
    }

    pub fn new(capacity: usize, vocab: usize) -> (b: Self)
        ensures b@.len() == capacity, valid(b@), b.vocabulary() == vocab,
            forall|i: int| 0 <= i < b@.len() ==> b@[i].id == 0,
    {
        Batch { rows: new_batch(capacity), vocab }
    }

    pub fn lookup(&self, id: u64) -> (index: Option<usize>)
        ensures match index {
            Some(i) => i < self@.len() && self@[i as int].id == id && id != 0,
            None => forall|i: int| 0 <= i < self@.len() ==> self@[i].id == 0 || self@[i].id != id,
        },
    {
        if id == 0 { None } else { find_request(&self.rows, id) }
    }

    fn admit_mask(&mut self, id: u64, mask: Vec<bool>) -> (index: Option<usize>)
        requires valid(old(self)@),
        ensures valid(final(self)@), final(self)@.len() == old(self)@.len(),
            final(self).vocabulary() == old(self).vocabulary(),
            match index {
                Some(i) => i < final(self)@.len()
                    && old(self)@[i as int].id == 0 && id != 0
                    && final(self)@[i as int] == (Row { id, mask })
                    && (forall|j: int| 0 <= j < old(self)@.len() ==> old(self)@[j].id != id)
                    && (forall|j: int| 0 <= j < old(self)@.len() && j != i
                        ==> final(self)@[j] == old(self)@[j]),
                None => final(self)@ == old(self)@,
            },
    {
        admit(&mut self.rows, id, mask)
    }

    /// Encode and install the request's allowlist as one operation.
    pub fn admit(&mut self, id: u64, allow: &Vec<usize>) -> (index: Option<usize>)
        requires valid(old(self)@),
        ensures valid(final(self)@), final(self)@.len() == old(self)@.len(),
            final(self).vocabulary() == old(self).vocabulary(),
            match index {
                Some(i) => i < final(self)@.len() && final(self)@[i as int].id == id
                    && old(self)@[i as int].id == 0 && id != 0
                    && final(self)@[i as int].mask.len() == old(self).vocabulary()
                    && (forall|token: int| 0 <= token < old(self).vocabulary() ==>
                        final(self)@[i as int].mask[token] ==
                            (allow.len() != 0 && !allow@.contains(token as usize)))
                    && (forall|j: int| 0 <= j < old(self)@.len() ==> old(self)@[j].id != id)
                    && (forall|j: int| 0 <= j < old(self)@.len() && j != i
                        ==> final(self)@[j] == old(self)@[j]),
                None => final(self)@ == old(self)@,
            },
    {
        let mask = encode_mask(self.vocab, allow);
        self.admit_mask(id, mask)
    }

    pub fn remove_id(&mut self, id: u64) -> (index: Option<usize>)
        requires valid(old(self)@),
        ensures valid(final(self)@), final(self)@.len() == old(self)@.len(),
            final(self).vocabulary() == old(self).vocabulary(),
            match index {
                Some(i) => i < old(self)@.len() && id != 0 && old(self)@[i as int].id == id
                    && final(self)@[i as int].id == 0 && final(self)@[i as int].mask.len() == 0
                    && (forall|j: int| 0 <= j < old(self)@.len() && j != i
                        ==> final(self)@[j] == old(self)@[j]),
                None => final(self)@ == old(self)@
                    && (forall|i: int| 0 <= i < old(self)@.len()
                        ==> old(self)@[i].id == 0 || old(self)@[i].id != id),
            },
    {
        if let Some(i) = self.lookup(id) {
            remove(&mut self.rows, i);
            Some(i)
        } else { None }
    }

    pub fn slot_mask(&self, i: usize) -> (out: Option<&Vec<bool>>)
        ensures match out {
            Some(m) => i < self@.len() && self@[i as int].id != 0
                && m@ == self@[i as int].mask@,
            None => i >= self@.len() || self@[i as int].id == 0,
        },
    {
        if i >= self.rows.len() || self.rows[i].id == 0 { None }
        else { Some(&self.rows[i].mask) }
    }

    pub fn mask_for(&self, id: u64) -> (result: Option<&Vec<bool>>)
        requires valid(self@),
        ensures match result {
            Some(mask) => id != 0 && (exists|i: int| 0 <= i < self@.len()
                && self@[i].id == id && self@[i].mask@ == mask@),
            None => forall|i: int| 0 <= i < self@.len() ==> self@[i].id == 0 || self@[i].id != id,
        },
    {
        if let Some(i) = self.lookup(id) {
            let mask = &self.rows[i].mask;
            assert(clean(self@[i as int]));
            assert(exists|j: int| 0 <= j < self@.len() && self@[j].id == id && self@[j].mask@ == mask@);
            Some(mask)
        } else { None }
    }

    pub fn swap_slots(&mut self, a: usize, b: usize) -> (ok: bool)
        requires valid(old(self)@),
        ensures valid(final(self)@), final(self)@.len() == old(self)@.len(),
            final(self).vocabulary() == old(self).vocabulary(),
            final(self)@.to_multiset() == old(self)@.to_multiset(),
            ok == (a < old(self)@.len() && b < old(self)@.len()),
            !ok ==> final(self)@ == old(self)@,
    {
        if a >= self.rows.len() || b >= self.rows.len() {
            false
        } else {
            swap(&mut self.rows, a, b);
            true
        }
    }

    pub fn condense(&mut self) -> (active: usize)
        requires valid(old(self)@),
        ensures valid(final(self)@), final(self)@.len() == old(self)@.len(),
            final(self).vocabulary() == old(self).vocabulary(),
            final(self)@.to_multiset() == old(self)@.to_multiset(),
            active <= final(self)@.len(),
            forall|i: int| 0 <= i < active ==> final(self)@[i].id != 0,
            forall|i: int| active <= i < final(self)@.len() ==> final(self)@[i].id == 0,
    {
        condense(&mut self.rows)
    }
}

} // verus!

} // mod input_batch

fn main() {
    use input_batch::Batch;
    let mut batch = Batch::new(3, 130);
    let unrestricted = vec![];
    let restricted = vec![13, 129];
    assert_eq!(batch.admit(0, &unrestricted), None);
    assert_eq!(batch.admit(1, &unrestricted), Some(0));
    assert_eq!(batch.admit(2, &unrestricted), Some(1));
    let policy = input_batch::encode_mask(130, &vec![13, 129]);
    assert_eq!(batch.admit(3, &restricted), Some(2));
    assert_eq!(batch.admit(3, &unrestricted), None);
    assert_eq!(batch.admit(4, &unrestricted), None);
    assert_eq!(batch.remove_id(1), Some(0));
    assert_eq!(batch.condense(), 2);
    assert_eq!(batch.lookup(3), Some(0));
    assert_eq!(batch.admit(4, &unrestricted), Some(2));
    assert_eq!(batch.mask_for(4), Some(&vec![false; 130]));
    assert!(batch.swap_slots(0, 2));
    assert!(!batch.swap_slots(0, 3));
    assert_eq!(batch.lookup(3), Some(2));
    assert_eq!(batch.mask_for(3), Some(&policy));
    assert_eq!(batch.remove_id(9), None);
    let dense = input_batch::encode_mask(130, &vec![13, 129]);
    assert_eq!(dense.len(), 130);
    assert!(!dense[13] && !dense[129] && dense[128]);
    assert_eq!(input_batch::encode_mask(3, &vec![]), vec![false; 3]);
    println!("PASS: batch API and token masks");
}
