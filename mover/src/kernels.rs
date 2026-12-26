//! The kernels on the GPU, and how they are launched.
//!
//! Each crate in `kernels/` is a library that ends in a `programs!` list. A launch looks like this:
//!
//! ```ignore
//! let small = &kernels.core.small;
//! let launch = kernels.one(rows, 256, |shape| small.prepare_embed_tokens(shape))?;
//! small.embed_tokens(stream, &launch, &*stream.read(&tokens, ..rows)?, &mut *stream.write(&mut x, ..)?)?;
//! ```
//!
//! The launch method exists because the kernel has a `launch_contract`: it checks the block's shape when the launch is
//! prepared, and the lengths of the buffers at each launch. A kernel without one can't be launched without `unsafe`,
//! and the mover has none for that.

use crate::device::{Device, Side, Stream};
use crate::error::{During, Result};
use crate::ring::Ring;
use cuda_core::{LaunchConfig1D, LaunchConfig2D, LaunchContractError};
use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// What each launch needs.
#[derive(Clone, Copy)]
pub struct On<'a> {
    pub kernels: &'a Kernels,
    pub stream: &'a Stream,
    /// The other streams, for work beside that.
    pub side: &'a Side,
    pub ring: &'a dyn Ring,
}

/// Blocks, threads in a block, and bytes of shared memory that the launch asks for.
type Shape = [u32; 7];
type Prepared<L> = std::result::Result<L, LaunchContractError>;

pub struct Kernels {
    // One time word per captured marker. Graphs keep the same addresses on replay.
    pub(crate) decode_clock: std::cell::OnceCell<RefCell<crate::memory::Pinned<u64>>>,
    pub attention: ds41_attention::Programs,
    pub core: ds41_core::Programs,
    pub draft_body: ds41_draft_body::Programs,
    pub draft_head: ds41_draft_head::Programs,
    pub head: ds41_head::Programs,
    pub moe: ds41_moe::Programs,
    pub prefill: ds41_prefill::Programs,
    pub ring: ds41_ring::Programs,
    pub streams: ds41_streams::Programs,
    /// Preparing a launch asks the driver about a dozen things. The answers don't change.
    prepared: RefCell<HashMap<(TypeId, Shape), Rc<dyn Any>>>,
}

impl Kernels {
    pub fn load(device: &Device) -> Result<Self> {
        let context = device.context();
        Ok(Self {
            attention: ds41_attention::Programs::load(context).during("load the kernels of `attention`")?,
            core: ds41_core::Programs::load(context).during("load the kernels of `core`")?,
            draft_body: ds41_draft_body::Programs::load(context).during("load the kernels of `draft_body`")?,
            draft_head: ds41_draft_head::Programs::load(context).during("load the kernels of `draft_head`")?,
            head: ds41_head::Programs::load(context).during("load the kernels of `head`")?,
            moe: ds41_moe::Programs::load(context).during("load the kernels of `moe`")?,
            prefill: ds41_prefill::Programs::load(context).during("load the kernels of `prefill`")?,
            ring: ds41_ring::Programs::load(context).during("load the kernels of `ring`")?,
            streams: ds41_streams::Programs::load(context).during("load the kernels of `streams`")?,
            decode_clock: Default::default(),
            prepared: RefCell::default(),
        })
    }

    fn get<L: 'static>(&self, shape: Shape, prepare: impl FnOnce() -> Prepared<L>) -> Result<Rc<L>> {
        let key = (TypeId::of::<L>(), shape);
        if let Some(ready) = self.prepared.borrow().get(&key).cloned() {
            // The key has the type, so this is one.
            if let Ok(ready) = ready.downcast() {
                return Ok(ready);
            }
        }
        let ready = Rc::new(prepare()?);
        self.prepared.borrow_mut().insert(key, ready.clone());
        Ok(ready)
    }

    /// A launch of so many blocks in a row, with so many threads each.
    pub fn one<L: 'static>(
        &self, blocks: usize, threads: u32, prepare: impl FnOnce(LaunchConfig1D) -> Prepared<L>,
    ) -> Result<Rc<L>> {
        self.one_sharing(blocks, threads, 0, prepare)
    }

    /// The same, with so many bytes of shared memory that the kernel's code doesn't have: `dynamic_shared`.
    pub fn one_sharing<L: 'static>(
        &self, blocks: usize, threads: u32, bytes: u32, prepare: impl FnOnce(LaunchConfig1D) -> Prepared<L>,
    ) -> Result<Rc<L>> {
        let blocks = count(blocks)?;
        self.get([blocks, 1, 1, threads, 1, 1, bytes], || prepare(LaunchConfig1D::new(blocks, threads, bytes)))
    }

    pub fn two<L: 'static>(
        &self, blocks: [usize; 2], threads: [u32; 2], prepare: impl FnOnce(LaunchConfig2D) -> Prepared<L>,
    ) -> Result<Rc<L>> {
        self.two_sharing(blocks, threads, 0, prepare)
    }

    pub fn two_sharing<L: 'static>(
        &self, blocks: [usize; 2], threads: [u32; 2], bytes: u32, prepare: impl FnOnce(LaunchConfig2D) -> Prepared<L>,
    ) -> Result<Rc<L>> {
        let ([x, y], [tx, ty]) = ([count(blocks[0])?, count(blocks[1])?], threads);
        self.get([x, y, 1, tx, ty, 1, bytes], || prepare(LaunchConfig2D::new((x, y), (tx, ty), bytes)))
    }
}

fn count(blocks: usize) -> Result<u32> {
    crate::check!(blocks > 0 && blocks <= u32::MAX as usize, "a launch of {blocks} blocks");
    Ok(blocks as u32)
}
