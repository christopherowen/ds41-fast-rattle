//! The GPU, its streams, events and graphs.

use crate::check;
use crate::error::{During, Result};
use crate::order::{DEFAULT, Moment, Order};
use cuda_core::sys::{self, CUevent, CUstream};
use cuda_core::{CudaContext, CudaEvent, CudaStream, IntoResult};
use std::cell::{Cell, RefCell};
use std::ops::Deref;
use std::ptr::null_mut;
use std::rc::Rc;
use std::sync::Arc;

/// What is told of each thing on the GPU that gets a name. The traces use it; nothing else does.
pub enum Named {
    Bytes(u64),
    Stream(u64),
    Event(u64),
}
pub type Names = Rc<dyn Fn(Named, &str)>;

/// The GPU of this rank.
#[derive(Clone)]
pub struct Device {
    context: Arc<CudaContext>,
    default: Arc<CudaStream>,
    order: Rc<Order>,
    names: Option<Names>,
    recording: Rc<RefCell<Recording>>,
}

/// The graph that is being recorded, if there is one.
#[derive(Default)]
struct Recording {
    /// How many there were, with this one.
    number: u64,
    /// The streams whose work goes into it. The first one began it.
    streams: Vec<usize>,
    uses: Uses,
}

/// The parts of buffers that a graph uses, to be noted again at each run.
type Uses = Vec<Box<dyn Fn(&Stream) -> Result<()>>>;

impl Device {
    pub fn new(names: Option<Names>) -> Result<Self> {
        crate::driver::is_whole()?;
        let context = CudaContext::new(0).during("open the GPU")?;
        let (order, recording) = Default::default();
        Ok(Self { default: context.default_stream(), context, order, names, recording })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    pub(crate) fn order(&self) -> &Rc<Order> {
        &self.order
    }

    pub(crate) fn name(&self, what: Named, name: &str) {
        if let Some(names) = &self.names {
            names(what, name);
        }
    }

    /// The highest priority, which is the least number, and the lowest.
    pub fn priorities(&self) -> Result<(i32, i32)> {
        let range = self.context.stream_priority_range()?;
        Ok((range.greatest(), range.least()))
    }

    /// A stream. A `tied` one and the default stream wait for each other, which CUDA does for streams without
    /// `cudaStreamNonBlocking`.
    pub fn stream(&self, name: &'static str, priority: i32, tied: bool) -> Result<Stream> {
        self.context.bind_to_thread()?;
        let flags = if tied { 0 } else { sys::CUstream_flags_enum_CU_STREAM_NON_BLOCKING };
        let mut made: CUstream = null_mut();
        // SAFETY: the context is current, and `made` is there to be written.
        unsafe { sys::cuStreamCreateWithPriority(&mut made, flags, priority) }
            .result()
            .during(format_args!("make stream {name}"))?;
        let owner = Arc::new(StreamOwner { handle: made as usize, context: Arc::clone(&self.context) });
        // SAFETY: this is a new stream in this context. The owner keeps both alive until cuda-core
        // has finished querying the stream, including when it retires work still in flight.
        let cuda = unsafe { CudaStream::borrow_with_owner(made.cast(), &self.context, owner) };
        self.name(Named::Stream(made as u64), name);
        let id = self.order.stream(name, tied);
        Ok(Stream { cuda, device: self.clone(), name, id })
    }

    /// The stream of the copies that the host waits for. It has no name of its own, and is always there.
    pub(crate) fn default_stream(&self) -> Stream {
        Stream { cuda: Arc::clone(&self.default), device: self.clone(), name: "default", id: DEFAULT }
    }

    pub(crate) fn recording(&self) -> bool {
        !self.recording.borrow().streams.is_empty()
    }

    /// An event, without times, as all of the original's are that something waits for.
    pub fn event(&self, name: &str) -> Result<Event> {
        let cuda = self.context.new_event_with_flags(None).during(format_args!("make event {name}"))?;
        self.name(Named::Event(cuda.cu_event() as u64), name);
        Ok(Event { cuda, name: name.into(), moment: RefCell::default(), graph: Cell::new(0) })
    }

    /// An event with a time, for `milliseconds`.
    pub(crate) fn timed_event(&self, name: &str) -> Result<Event> {
        let flags = Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
        let cuda = self.context.new_event_with_flags(flags).during(format_args!("make event {name}"))?;
        self.name(Named::Event(cuda.cu_event() as u64), name);
        Ok(Event { cuda, name: name.into(), moment: RefCell::default(), graph: Cell::new(0) })
    }

    /// The time between two events that have happened. Both have to be timed, or CUDA says that it knows none.
    pub(crate) fn milliseconds(&self, from: &Event, to: &Event) -> Result<f32> {
        let mut time = 0.0;
        // SAFETY: both events are alive, and `time` is there to be written.
        unsafe { sys::cu_event_elapsed_time(&mut time, from.raw(), to.raw()) }
            .result()
            .during(format_args!("ask how long it took from {} to {}", from.name, to.name))?;
        Ok(time)
    }

    /// The host waits for an event.
    pub fn reach(&self, event: &Event) -> Result<()> {
        event.is_outside()?;
        event.cuda.synchronize()?;
        self.order.reached(&event.moment.borrow());
        Ok(())
    }

    /// Whether an event has happened. If so, the host knows of all that was in front of it.
    pub fn has_reached(&self, event: &Event) -> Result<bool> {
        event.is_outside()?;
        // SAFETY: the event is alive.
        match unsafe { sys::cuEventQuery(event.cuda.cu_event()) } {
            sys::cudaError_enum_CUDA_SUCCESS => {
                self.order.reached(&event.moment.borrow());
                Ok(true)
            }
            sys::cudaError_enum_CUDA_ERROR_NOT_READY => Ok(false),
            other => Err(cuda_core::DriverError(other).into()),
        }
    }
}

/// A point in the work of a stream that others can wait for.
pub struct Event {
    cuda: CudaEvent,
    name: Box<str>,
    moment: RefCell<Moment>,
    /// The graph in which it was recorded last, or 0. Nobody outside of that can wait for it.
    graph: Cell<u64>,
}

impl Event {
    fn is_outside(&self) -> Result<()> {
        check!(self.graph.get() == 0, "{} was recorded in a graph, and only that knows when it happens", self.name);
        Ok(())
    }

    pub(crate) fn raw(&self) -> CUevent {
        self.cuda.cu_event()
    }
}

/// Work that runs in the order in which it was given. It derefs to cuda-core's stream, which the launch methods of the
/// kernels take.
pub struct Stream {
    cuda: Arc<CudaStream>,
    device: Device,
    name: &'static str,
    id: usize,
}

/// The streams beside the main one. Their work overlaps with that of the main stream, which waits for it later. The
/// Engram has one of its own.
pub struct Side {
    /// Products that others wait for. Whoever gives it work may let a single part of that be waited for. The rest is
    /// waited for in `join`. `s_aux`.
    pub aux: Stream,
    /// What the main stream needs next, while the ring still sends what it made. `comm_stream`.
    pub comm: Stream,
    /// The mixes of the streams' rows. `s_mhc`.
    pub mhc: Stream,
    /// The last products of the experts in decode passes. `s_w2`.
    pub w2: Stream,
    idle: Event,
}

impl Side {
    pub fn new(device: &Device) -> Result<Self> {
        let (first, _) = device.priorities()?;
        Ok(Self {
            aux: device.stream("s_aux", first, false)?,
            comm: device.stream("comm_stream", first, false)?,
            mhc: device.stream("s_mhc", first, false)?,
            w2: device.stream("s_w2", 0, false)?,
            idle: device.event("ev_aux_idle")?,
        })
    }

    /// Lets `stream` wait for all that any of them was given, so that other work can follow on it. Prompts give
    /// nothing to `w2`. `prefill_join_streams_to_main`.
    pub fn join_all(&self, stream: &Stream) -> Result<()> {
        for other in [&self.comm, &self.aux, &self.mhc] {
            other.record(&self.idle)?;
            stream.wait_for(&self.idle)?;
        }
        Ok(())
    }

    /// Says that `aux` has got all that `wait_for_aux` is to wait for.
    pub fn end_aux(&self) -> Result<()> {
        self.aux.record(&self.idle)
    }

    pub fn wait_for_aux(&self, stream: &Stream) -> Result<()> {
        stream.wait_for(&self.idle)
    }

    /// Lets `stream` wait for all that `aux` was given, if it hasn't. A graph has to end with this, and so does a pass.
    /// `rejoin_aux_stream_checked`.
    pub fn join(&self, stream: &Stream) -> Result<()> {
        if stream.device.order.is_behind(stream.id, self.aux.id) {
            return Ok(());
        }
        self.aux.record(&self.idle)?;
        stream.wait_for(&self.idle)
    }
}

impl Deref for Stream {
    type Target = CudaStream;

    fn deref(&self) -> &CudaStream {
        &self.cuda
    }
}

/// A non-default stream created by Device::stream. cuda-core borrows the handle.
struct StreamOwner {
    handle: usize,
    context: Arc<CudaContext>,
}

impl Drop for StreamOwner {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            // As in cuda-core's RetiredStream, keep the context when cleanup is unsafe.
            std::mem::forget(Arc::clone(&self.context));
            return;
        }
        // SAFETY: the last borrower has retired and only this owner destroys the stream.
        let _ = unsafe { sys::cuStreamDestroy_v2(self.handle as CUstream) };
    }
}

impl Stream {
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub(crate) fn id(&self) -> usize {
        self.id
    }

    /// What the driver calls it, for stand-ins of other libraries.
    pub fn address(&self) -> usize {
        self.raw() as usize
    }

    pub(crate) fn raw(&self) -> CUstream {
        self.cuda.cu_stream()
    }

    pub fn record(&self, event: &Event) -> Result<()> {
        // SAFETY: both are alive and of the same context.
        unsafe { sys::cuEventRecord(event.raw(), self.raw()) }.result()?;
        let recording = self.device.recording.borrow();
        event.graph.set(if recording.streams.contains(&self.id) { recording.number } else { 0 });
        *event.moment.borrow_mut() = self.device.order.moment(self.id);
        Ok(())
    }

    /// What comes next on this stream waits for an event. If that is in the graph that is being recorded, the stream
    /// joins the graph, and what comes next is in it too.
    pub fn wait_for(&self, event: &Event) -> Result<()> {
        let mut recording = self.device.recording.borrow_mut();
        let joined = recording.streams.contains(&self.id);
        if recording.streams.is_empty() || event.graph.get() != recording.number {
            event.is_outside()?;
            check!(!joined, "{} is in a graph, which can't wait for {} outside of it", self.name, event.name);
        } else if !joined {
            recording.streams.push(self.id);
        }
        drop(recording);
        self.cuda.wait_event(&event.cuda)?;
        self.device.order.wait(self.id, &event.moment.borrow());
        Ok(())
    }

    /// The host waits for all that this stream was given. If that fails, nothing on the GPU can be trusted any more.
    pub fn finish(&self) -> Result<()> {
        self.cuda.synchronize().during(format_args!("finish {}", self.name))?;
        self.device.order.finished(self.id);
        Ok(())
    }

    /// Notes that the next work here uses something, now and in each run of the graph that is being recorded.
    pub(crate) fn uses(&self, note: impl Fn(&Stream) -> Result<()> + 'static) -> Result<()> {
        note(self)?;
        let mut recording = self.device.recording.borrow_mut();
        if !recording.streams.is_empty() {
            // It would run at once, and never again.
            check!(recording.streams.contains(&self.id), "{} isn't in the graph that is being recorded", self.name);
            recording.uses.push(Box::new(note));
        }
        Ok(())
    }

    /// The number of the graph that is being recorded, if there is one.
    pub(crate) fn recording(&self) -> Option<u64> {
        let recording = self.device.recording.borrow();
        (!recording.streams.is_empty()).then_some(recording.number)
    }

    /// Records what `give` puts on this stream into a graph, without running it. Another stream joins when it waits for
    /// an event of the graph. In the end this one has to have waited for all that the others do in it.
    pub fn capture(&self, give: impl FnOnce() -> Result<()>) -> Result<Graph> {
        check!(self.device.recording.borrow().streams.is_empty(), "{} began a graph inside of another", self.name);
        self.context().bind_to_thread()?;
        let mode = sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
        // SAFETY: the stream is alive.
        unsafe { sys::cuStreamBeginCapture_v2(self.raw(), mode) }.result().during("begin a graph")?;
        let mut recording = self.device.recording.borrow_mut();
        recording.number += 1;
        recording.streams.push(self.id);
        drop(recording);
        let given = give();
        let Recording { streams, uses, .. } = {
            let mut recording = self.device.recording.borrow_mut();
            let number = recording.number;
            std::mem::replace(&mut *recording, Recording { number, ..Default::default() })
        };
        let given = given.and_then(|()| self.device.order.has_waited(self.id, &streams));
        let mut plan = null_mut();
        // SAFETY: the capture began above. It is ended also after an error, since the stream is of no use otherwise.
        let ended = unsafe { sys::cuStreamEndCapture(self.raw(), &mut plan) }.result().during("end a graph");
        given.and(ended)?;
        let mut made = null_mut();
        // SAFETY: `plan` is the graph that the capture gave.
        let ready = unsafe { sys::cuGraphInstantiateWithFlags(&mut made, plan, 0) }.result().during("prepare a graph");
        // SAFETY: the finished graph needs its plan no longer.
        unsafe { sys::cuGraphDestroy(plan) }.result()?;
        ready?;
        Ok(Graph { made, uses })
    }

    /// Runs a graph as one piece of work.
    pub fn run(&self, graph: &Graph) -> Result<()> {
        for uses in &graph.uses {
            uses(self)?;
        }
        // SAFETY: both are alive, and of the same context.
        unsafe { sys::cuGraphLaunch(graph.made, self.raw()) }.result().during("run a graph")
    }
}

/// Work that was recorded once and runs as often as one likes, with the same buffers and numbers. It keeps the memory
/// that it uses.
pub struct Graph {
    made: sys::CUgraphExec,
    uses: Uses,
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: nobody else has the handle. CUDA lets a run that hasn't ended finish.
        let _ = unsafe { sys::cuGraphExecDestroy(self.made) };
    }
}
