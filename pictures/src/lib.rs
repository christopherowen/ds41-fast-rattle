//! Reads the pixels of a PNG or a JPEG, and makes from them what the vision model reads. `README.md` says what goes
//! through the pipes.
//!
//! A port of `front/img/decode.c`, of the parts of `front/img/vendor/stb_image.h` that it uses, and of the second half
//! of `front/src/vision.rs`. The pixels are the same, bit for bit, and what the original refuses is refused.

#![forbid(unsafe_code)]

pub mod budget;
pub mod bytes;
pub mod decode;
pub mod huffman;
pub mod inflate;
pub mod jpeg;
pub mod patches;
pub mod pipe;
pub mod png;
pub mod prepare;
pub mod resize;
pub mod scan;
pub mod transform;
pub mod widen;
