//! Owners of the TP2 prefill buffers lent to the doorbell proxy during decode.
//! A physical allocation continues to own its lease when Rows::turn swaps the
//! two stream buffers. Only address triples are shared with the proxy thread.

use super::{Buffer, Memory, Plain};
use crate::check;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::layers::Rows;
use crate::model::HIDDEN;
use mover_paging::ws_loan::tp2::tail_slots;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

struct Tail {
    memory: Rc<Memory>,
    bytes: Range<usize>,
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
    let triples =
        tail_slots(base, bytes, width * size_of::<T>()).ok_or_else(|| Error::new("invalid TP2 workspace geometry"))?;
    if let Some(first) = triples.first() {
        let start = (first[0] - base) as usize;
        owners.push(Tail {
            memory: Rc::clone(memory),
            name: Rc::clone(&buffer.name),
            bytes: start..bytes,
        });
        slots.extend(triples);
    }
    Ok(())
}

impl WorkspaceLoans {
    pub(crate) fn new(rows: &Rows) -> Result<(Self, Arc<[[u64; 3]]>)> {
        let mut owners = Vec::new();
        let mut slots = Vec::new();
        // All five allocations are dense from row zero. Rows::shared uses
        // high offsets even for a single row and is deliberately excluded.
        register(&mut owners, &mut slots, &rows.streams, 4 * HIDDEN)?;
        register(&mut owners, &mut slots, &rows.next, 4 * HIDDEN)?;
        register(&mut owners, &mut slots, &rows.input, HIDDEN)?;
        register(&mut owners, &mut slots, &rows.output, HIDDEN)?;
        let count = rows.input.len() / HIDDEN;
        check!(
            count > 0 && rows.codes.len().is_multiple_of(count),
            "unknown TP2 code row pitch"
        );
        register(&mut owners, &mut slots, &rows.codes, rows.codes.len() / count)?;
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
                memory.log.is_idle_at(memory.device.order(), &tail.bytes),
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
                tail.memory.available.set(tail.bytes.start);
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
                    tail.memory.available.get() == tail.bytes.start,
                    "inactive TP2 workspace loan"
                );
                tail.memory.log.used_by(
                    stream.device().order(),
                    stream.id(),
                    &tail.name,
                    tail.bytes.clone(),
                    false,
                )?;
            }
            Ok(())
        })
    }

    /// Called only after proxy drain, compute completion and all keep-hot
    /// copies and pointer updates have completed on the default stream.
    pub(crate) fn release(&mut self) {
        for tail in self.owners.iter() {
            tail.memory.available.set(tail.bytes.end);
        }
        self.active = false;
    }
}
