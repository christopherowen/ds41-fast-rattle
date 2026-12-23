//! The GPU, its streams, events and graphs.

use crate::check;
use crate::error::{During, Result};
use crate::order::{DEFAULT, Moment, Order};
use cuda_core::sys::{self, CUevent, CUstream};
use cuda_core::{CudaContext, CudaEvent, CudaStream, IntoResult};
use std::cell::RefCell;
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
}

impl Device {
    pub fn new(names: Option<Names>) -> Result<Self> {
        let context = CudaContext::new(0).during("open the GPU")?;
        Ok(Self { default: context.default_stream(), context, order: Rc::default(), names })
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
        // SAFETY: the stream is new, of this context, and `Stream` destroys it only when it goes away.
        let cuda = unsafe { CudaStream::borrow_raw(made.cast(), &self.context) };
        self.name(Named::Stream(made as u64), name);
        let id = self.order.stream(name, tied);
        Ok(Stream { cuda, device: self.clone(), name, id, capture: RefCell::default() })
    }

    /// The stream of the copies that the host waits for. It has no name of its own, and is always there.
    pub(crate) fn default_stream(&self) -> Stream {
        Stream {
            cuda: Arc::clone(&self.default),
            device: self.clone(),
            name: "default",
            id: DEFAULT,
            capture: RefCell::default(),
        }
    }

    /// An event, without times, as all of the original's are that something waits for.
    pub fn event(&self, name: &str) -> Result<Event> {
        let cuda = self.context.new_event_with_flags(None).during(format_args!("make event {name}"))?;
        self.name(Named::Event(cuda.cu_event() as u64), name);
        Ok(Event { cuda, moment: RefCell::default() })
    }

    /// The host waits for an event.
    pub fn reach(&self, event: &Event) -> Result<()> {
        event.cuda.synchronize()?;
        self.order.reached(&event.moment.borrow());
        Ok(())
    }

    /// Whether an event has happened. If so, the host knows of all that was in front of it.
    pub fn has_reached(&self, event: &Event) -> Result<bool> {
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
    moment: RefCell<Moment>,
}

impl Event {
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
    /// What is being recorded into a graph, if anything is.
    capture: RefCell<Option<Uses>>,
}

/// The parts of buffers that a graph uses, to be noted again at each run.
type Uses = Vec<Box<dyn Fn(&Stream) -> Result<()>>>;

impl Deref for Stream {
    type Target = CudaStream;

    fn deref(&self) -> &CudaStream {
        &self.cuda
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.id != DEFAULT {
            // SAFETY: nobody else has the handle: `cuda` is only lent. CUDA lets the work that is left on it finish.
            let _ = unsafe { sys::cuStreamDestroy_v2(self.cuda.cu_stream()) };
        }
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
        *event.moment.borrow_mut() = self.device.order.moment(self.id);
        Ok(())
    }

    /// What comes next on this stream waits for an event.
    pub fn wait_for(&self, event: &Event) -> Result<()> {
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
        if let Some(uses) = &mut *self.capture.borrow_mut() {
            uses.push(Box::new(note));
        }
        Ok(())
    }

    /// Records what `give` puts on this stream into a graph, without running it. Work that `give` puts on another
    /// stream is in the graph too, if that one waited for an event out of it before, and this one waits for it at the
    /// end. `others` are those streams.
    pub fn capture(&self, others: &[&Stream], give: impl FnOnce() -> Result<()>) -> Result<Graph> {
        check!(self.capture.borrow().is_none(), "{} is in a graph already", self.name);
        self.context().bind_to_thread()?;
        let mode = sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
        // SAFETY: the stream is alive.
        unsafe { sys::cuStreamBeginCapture_v2(self.raw(), mode) }.result().during("begin a graph")?;
        for stream in others.iter().chain([&self]) {
            *stream.capture.borrow_mut() = Some(Vec::new());
        }
        let given = give();
        let mut uses = Uses::new();
        for stream in others.iter().chain([&self]) {
            uses.append(&mut stream.capture.borrow_mut().take().unwrap_or_default());
        }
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
