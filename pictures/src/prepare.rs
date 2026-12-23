//! From a request to the patches of its image. `prepare_vision_image`.

use crate::decode::{LONGEST, MOST_PIXELS, Reason, Size, decode};
use crate::patches::{SIDE, pack};
use crate::resize::{fit, inner};

/// `MAX_VIT_PATCHES_PER_IMAGE`
const MOST_PATCHES: u32 = 16384;
/// The most rows or columns of patches. `MAX_VIT_DIM`.
const MOST_IN_LINE: u32 = 3072;

/// What the engine asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wanted {
    /// How large the image is.
    pub image: Size,
    /// Rows and columns of patches. `plan_image_grid_1214` says them.
    pub rows: u32,
    pub columns: u32,
}

impl Wanted {
    /// The pixels of the patches, if there can be such a request.
    ///
    /// The image is first made as wide as its patches. If its shape is very different from theirs, that alone could
    /// take gigabytes. No plan is like that.
    pub fn space(self) -> Option<Size> {
        let is_grid = |count: u32| (1..=MOST_IN_LINE).contains(&count);
        if !is_grid(self.rows) || !is_grid(self.columns) || self.rows * self.columns > MOST_PATCHES {
            return None;
        }
        let Size { width, height } = self.image;
        if width == 0 || height == 0 || width > LONGEST || height > LONGEST {
            return None;
        }
        let space = Size { width: self.columns * SIDE as u32, height: self.rows * SIDE as u32 };
        let wide = Size { width: inner(self.image, space).width, height };
        if wide.pixels() > MOST_PIXELS { None } else { Some(space) }
    }
}

/// The patches of an image, 588 numbers for each.
pub fn prepare(raw: &[u8], wanted: Wanted) -> Result<Vec<f32>, Reason> {
    let space = wanted.space().ok_or(Reason::Request)?;
    let pixels = fit(decode(raw, wanted.image)?, wanted.image, space);
    Ok(pack(&pixels, space.width as usize))
}
