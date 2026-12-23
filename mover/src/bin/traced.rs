//! Runs parts of the mover with the stand-ins of `tests/trace` in place of the GPU, and writes what it asked of CUDA:
//! `traced PACK OUT`. `tests/trace/compare.py` compares that with what ds41-fast asks for the same work.

use mover::check;
use mover::device::{Device, Named};
use mover::error::{Error, Result};
use mover::kernels::Kernels;
use mover::pack::Pack;
use mover::weights::Weights;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::rc::Rc;

/// What the stand-in for the driver has beside the driver's own functions: `tests/trace/recorder.hpp`.
#[derive(Clone, Copy)]
struct Recorder {
    phase: unsafe extern "C" fn(*const c_char),
    name: unsafe extern "C" fn(*const c_void, *const c_char),
    name_stream: unsafe extern "C" fn(*const c_void, *const c_char),
    name_event: unsafe extern "C" fn(*const c_void, *const c_char),
    write: unsafe extern "C" fn(*const c_char),
}

impl Recorder {
    fn find() -> Result<Self> {
        // SAFETY: loading the driver runs nothing but its own start.
        let driver = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW) };
        check!(!driver.is_null(), "there is no libcuda.so.1");
        let find = |name: &CStr| {
            // SAFETY: the library is open, and stays so.
            let found = unsafe { libc::dlsym(driver, name.as_ptr()) };
            check!(!found.is_null(), "this is a real driver, and not the stand-in of tests/trace");
            Ok(found)
        };
        // SAFETY: `recorder.hpp` declares these functions with these arguments.
        unsafe {
            Ok(Self {
                phase: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_char)>(find(c"trace_phase")?),
                name: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, *const c_char)>(
                    find(c"trace_name")?,
                ),
                name_stream: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, *const c_char)>(
                    find(c"trace_name_stream")?,
                ),
                name_event: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, *const c_char)>(
                    find(c"trace_name_event")?,
                ),
                write: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_char)>(find(c"trace_write")?),
            })
        }
    }

    fn phase(self, name: &str) {
        let name = text(name);
        // SAFETY: the text lives until the call has ended, and the recorder keeps a copy.
        unsafe { (self.phase)(name.as_ptr()) };
    }

    fn named(self, what: Named, name: &str) {
        // The first tensor has the same address, and the recorder keeps the first name that it hears.
        if name == "pack" {
            return;
        }
        // The recorder keeps the address of the name.
        let name = text(name).into_raw();
        // SAFETY: the recorder looks the address up and doesn't follow it. The name is never freed.
        unsafe {
            match what {
                Named::Bytes(at) => (self.name)(at as *const c_void, name),
                Named::Stream(at) => (self.name_stream)(at as *const c_void, name),
                Named::Event(at) => (self.name_event)(at as *const c_void, name),
            }
        }
    }

    fn write(self, path: &str) {
        let path = text(path);
        // SAFETY: the text lives until the call has ended.
        unsafe { (self.write)(path.as_ptr()) };
    }
}

fn text(text: &str) -> CString {
    CString::new(text).expect("names have no zeros")
}

fn run(recorder: Recorder, pack: &str) -> Result<()> {
    let device = Device::new(Some(Rc::new(move |what, name| recorder.named(what, name))))?;
    let kernels = Kernels::load(&device)?;
    recorder.phase("load");
    let pack = Pack::load(&device, Path::new(pack), false)?;
    let _weights = Weights::bind(&pack, &kernels)?;
    recorder.phase("end");
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let done = match arguments.as_slice() {
        [pack, out] => Recorder::find().and_then(|recorder| {
            let done = run(recorder, pack);
            recorder.write(out);
            done
        }),
        _ => Err(Error::new("traced PACK OUT")),
    };
    if let Err(error) = done {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
