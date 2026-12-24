//! Why the mover stopped. Nothing here is tried again: whoever gets an error passes it on, the engine hears of it, and
//! the process ends.

use cuda_core::{DriverError, LaunchContractError};
use cuda_host::EmbeddedModuleError;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// What went wrong, for a person to read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(what: impl Into<String>) -> Self {
        Self(what.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        to.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<DriverError> for Error {
    fn from(error: DriverError) -> Self {
        Self(error.to_string())
    }
}

impl From<LaunchContractError> for Error {
    fn from(error: LaunchContractError) -> Self {
        Self(error.to_string())
    }
}

impl From<EmbeddedModuleError> for Error {
    fn from(error: EmbeddedModuleError) -> Self {
        Self(error.to_string())
    }
}

impl From<mover_common::error::Error> for Error {
    fn from(error: mover_common::error::Error) -> Self {
        Self(error.0)
    }
}

/// Says what was being done when something failed.
pub trait During<T> {
    fn during(self, what: impl fmt::Display) -> Result<T>;
}

impl<T, E: Into<Error>> During<T> for std::result::Result<T, E> {
    fn during(self, what: impl fmt::Display) -> Result<T> {
        self.map_err(|error| Error(format!("{what}: {}", error.into().0)))
    }
}

impl<T> During<T> for std::io::Result<T> {
    fn during(self, what: impl fmt::Display) -> Result<T> {
        self.map_err(|error| Error(format!("{what}: {error}")))
    }
}

/// Fails with a message unless something holds.
#[macro_export]
macro_rules! check {
    ($holds:expr, $($what:tt)+) => {
        if !$holds {
            return Err($crate::error::Error(format!($($what)+)));
        }
    };
}

/// Stands where something isn't ported yet. The mover stops there, like at anything else that goes wrong. Only the
/// traced program goes on without it, so that all the rest can be compared: see `leave_out_what_is_missing`.
#[macro_export]
macro_rules! not_ported {
    ($what:literal) => {
        $crate::error::missing($what)
    };
}

static LEFT_OUT: AtomicBool = AtomicBool::new(false);

/// For `bin/traced.rs`, which only runs with stand-ins. The mover never calls it: its answers would be wrong.
pub fn leave_out_what_is_missing() {
    LEFT_OUT.store(true, Relaxed);
}

/// Whether this is the traced program.
pub fn leaves_out() -> bool {
    LEFT_OUT.load(Relaxed)
}

pub fn missing(what: &str) -> Result<()> {
    crate::check!(leaves_out(), "{what} is not ported yet");
    Ok(())
}
