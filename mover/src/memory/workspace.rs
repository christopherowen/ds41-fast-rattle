//! Owners of the TP2 prefill buffers lent to the doorbell proxy during decode.
//! A physical allocation continues to own its lease when Rows::turn swaps the
//! two stream buffers. Only address triples are shared with the proxy thread.

use super::{Buffer, Memory, Plain};
use crate::check;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::layers::Rows;
use crate::layers::attention::Attention;
use crate::long::experts::{PICKED, Pairs};
use crate::model::{EXPERTS, HIDDEN, INNER, RANKS};
use mover_paging::ws_loan::tp2::{loan_runs, shared_slots, tail_slots};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

struct Tail {
    memory: Rc<Memory>,
    bytes: Rc<[Range<usize>]>,
    name: Rc<str>,
}

#[derive(Default)]
pub(crate) struct WorkspaceLoans {
    owners: Rc<[Tail]>,
    active: bool,
}

fn register<T: Plain>(
    owners: &mut Vec<Tail>,
    slots: &mut Vec<[u64; 3]>,
    buffer: &Buffer<T>,
    width: usize,
) -> Result<()> {
    register_with(owners, slots, buffer, false, |base, bytes| {
        tail_slots(base, bytes, width * size_of::<T>())
    })
}

fn register_with<T: Plain>(
    owners: &mut Vec<Tail>,
    slots: &mut Vec<[u64; 3]>,
    buffer: &Buffer<T>,
    sparse: bool,
    plan: impl FnOnce(u64, usize) -> Option<Vec<[u64; 3]>>,
) -> Result<()> {
    let memory = &buffer.memory;
    let bytes = memory.raw.len_bytes();
    let base = memory.raw.cu_deviceptr();
    check!(
        !memory.fixed.get()
            && buffer.start == 0
            && bytes == buffer.len() * size_of::<T>()
            && owners.iter().all(|tail| !Rc::ptr_eq(&tail.memory, memory)),
        "expected an independent mutable buffer for WS_LOAN: {}",
        buffer.name()
    );
    let triples = plan(base, bytes).ok_or_else(|| Error::new("invalid TP2 workspace geometry"))?;
    if !triples.is_empty() {
        let runs: Rc<[Range<usize>]> = if sparse {
            loan_runs(base, bytes, &triples)
                .ok_or_else(|| Error::new("invalid TP2 workspace slots"))?
                .into()
        } else {
            // Keep the dense lease through the end, including any alignment padding.
            Rc::from([(triples[0][0] - base) as usize..bytes])
        };
        if sparse {
            if let Some(saved) = memory.loan_runs.get() {
                check!(saved == &runs, "changed TP2 workspace layout");
            } else {
                check!(
                    memory.loan_runs.set(Rc::clone(&runs)).is_ok(),
                    "duplicate TP2 loan registration"
                );
            }
        }
        owners.push(Tail {
            memory: Rc::clone(memory),
            name: Rc::clone(&buffer.name),
            bytes: runs,
        });
        slots.extend(triples);
    }
    Ok(())
}

impl WorkspaceLoans {
    pub(crate) fn new(
        rows: &Rows,
        arena: Option<(&Pairs, &Attention)>,
    ) -> Result<(Self, Arc<[[u64; 3]]>)> {
        let mut owners = Vec::new();
        let mut slots = Vec::new();
        // Maintain the original five allocations and their order.
        register(&mut owners, &mut slots, &rows.streams, 4 * HIDDEN)?;
        register(&mut owners, &mut slots, &rows.next, 4 * HIDDEN)?;
        register(&mut owners, &mut slots, &rows.input, HIDDEN)?;
        register(&mut owners, &mut slots, &rows.output, HIDDEN)?;
        let count = rows.input.len() / HIDDEN;
        check!(
            count > 0 && rows.codes.len().is_multiple_of(count),
            "unknown TP2 code row pitch"
        );
        register(
            &mut owners,
            &mut slots,
            &rows.codes,
            rows.codes.len() / count,
        )?;
        if let Some((pairs, attention)) = arena {
            // Sparse scratch has a fixed pitch for graph replay. Keep every live
            // region and lend only complete triples in the intervening gaps.
            check!(
                rows.scale.len() == count && rows.output.len() == count * HIDDEN,
                "TP2 scratch row mismatch"
            );
            register_with(
                &mut owners,
                &mut slots,
                &rows.shared,
                true,
                |base, bytes| shared_slots(base, bytes, count),
            )?;
            register(&mut owners, &mut slots, &rows.attended, HIDDEN)?;
            register(&mut owners, &mut slots, &rows.made, HIDDEN)?;
            register(
                &mut owners,
                &mut slots,
                &pairs.codes,
                PICKED * (INNER * RANKS / 2),
            )?;
            register(&mut owners, &mut slots, &pairs.shared_codes, INNER * RANKS)?;
            register(&mut owners, &mut slots, &pairs.scores, EXPERTS)?;
            for (buffer, width) in attention.loan_buffers() {
                register(&mut owners, &mut slots, buffer, width)?;
            }
        }
        Ok((
            Self {
                owners: owners.into(),
                active: false,
            },
            slots.into(),
        ))
    }

    pub(crate) fn active(&self) -> bool {
        self.active
    }

    /// Check only the tail. Draft catch-up can still be running in the head.
    pub(crate) fn check_idle(&self) -> Result<()> {
        for tail in self.owners.iter() {
            let memory = &tail.memory;
            check!(
                tail.bytes
                    .iter()
                    .all(|run| memory.log.is_idle_at(memory.device.order(), run)),
                "workspace tail of {} is still in use",
                tail.name
            );
        }
        Ok(())
    }

    pub(crate) fn activate(&mut self) -> Result<()> {
        if !self.active && !self.owners.is_empty() {
            self.check_idle()?;
            for tail in self.owners.iter() {
                tail.memory.available.set(tail.bytes[0].start);
            }
            self.active = true;
        }
        Ok(())
    }

    /// Register the indirect reads alongside the MatrixSlots reads. Recheck
    /// the lease on replay, before a captured kernel sees its pointer table.
    pub(crate) fn read(&self, stream: &Stream) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        let owners = Rc::clone(&self.owners);
        stream.uses(move |stream| {
            for tail in owners.iter() {
                check!(
                    tail.memory.available.get() == tail.bytes[0].start,
                    "inactive TP2 workspace loan"
                );
                for run in tail.bytes.iter() {
                    tail.memory.log.used_by(
                        stream.device().order(),
                        stream.id(),
                        &tail.name,
                        run.clone(),
                        false,
                    )?;
                }
            }
            Ok(())
        })
    }

    /// Called only after proxy drain, compute completion and all keep-hot
    /// copies and pointer updates have completed on the default stream.
    pub(crate) fn release(&mut self) {
        for tail in self.owners.iter() {
            tail.memory.available.set(tail.memory.raw.len_bytes());
        }
        self.active = false;
    }
}
