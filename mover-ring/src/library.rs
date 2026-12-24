//! Libraries of C functions that are opened when they are first needed.
//!
//! So a machine without them can build the mover, and gets an error only if it asks for what they do.

use crate::error::{Error, Result};
use libc::c_void;
use std::ffi::CStr;

/// Opens a library. It is never closed.
pub fn open(name: &CStr) -> Result<*mut c_void> {
    // SAFETY: the name ends with a 0. What the library does when it is loaded is as safe as if it were linked.
    let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
    if !library.is_null() {
        return Ok(library);
    }
    // SAFETY: this returns a text that ends with a 0 and stays until the next call of its kind in this thread, or
    // nothing.
    let why = unsafe {
        let why = libc::dlerror();
        if why.is_null() { name } else { CStr::from_ptr(why) }
    };
    Err(Error(format!("can't load a library: {}", why.to_string_lossy())))
}

/// Declares a struct with functions of a library, and `find`, which looks them up.
macro_rules! functions {
    ($library:literal: $($field:ident = $name:literal: fn($($argument:ty),*) $(-> $result:ty)?;)*) => {
        /// The functions of the library.
        pub struct Library { $(pub $field: unsafe extern "C" fn($($argument),*) $(-> $result)?,)* }

        impl Library {
            /// # Safety
            ///
            /// `library` is open, stays so, and is the one that this struct describes.
            pub unsafe fn find(library: *mut c_void) -> std::result::Result<Self, String> {
                $(
                    // SAFETY: the library is open, and the name ends with a 0.
                    let $field = unsafe { libc::dlsym(library, $name.as_ptr()) };
                    if $field.is_null() {
                        return Err(format!("{} has no {:?}", $library, $name));
                    }
                )*
                // SAFETY: these are the types that the library's header declares for them.
                Ok(unsafe {
                    Self { $($field: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn($($argument),*) $(-> $result)?
                    >($field),)* }
                })
            }
        }
    };
}
pub(crate) use functions;
