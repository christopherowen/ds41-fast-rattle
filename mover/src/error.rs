//! Why the mover stopped. Nothing here is tried again: whoever gets an error passes it on, the engine hears of it, and
//! the process ends.

use cuda_core::{DriverError, LaunchContractError};
use cuda_host::EmbeddedModuleError;
use std::fmt;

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

/// Ends a function of which only the start is ported. The mover then stops, like at anything else that goes wrong.
#[macro_export]
macro_rules! not_ported {
    ($what:literal) => {
        Err($crate::error::Error::new(concat!($what, " is not ported yet")))
    };
}
