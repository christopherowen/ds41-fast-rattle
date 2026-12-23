//! Makes the color planes as large as the image, and RGB from them.

/// One color of a JPEG, as it was stored.
pub struct Plane {
    pub pixels: Vec<u8>,
    /// Bytes from row to row.
    pub stride: usize,
    /// The rows that belong to the image.
    pub rows: usize,
}

/// Goes down the rows of one plane. `stbi__resample`.
struct Rows<'a> {
    plane: &'a Plane,
    /// How many pixels of the image one of the plane covers, across and down.
    across: usize,
    down: usize,
    /// Pixels in a row of the plane.
    width: usize,
    /// How far down the image is in a row of the plane.
    step: usize,
    /// The rows of the plane above and below, and how many have been passed.
    above: usize,
    below: usize,
    passed: usize,
    wide: Vec<u8>,
}

impl<'a> Rows<'a> {
    fn new(plane: &'a Plane, (across, down): (usize, usize), width: usize) -> Rows<'a> {
        let narrow = width.div_ceil(across);
        let wide = vec![0; narrow * across];
        Rows { plane, across, down, width: narrow, step: down / 2, above: 0, below: 0, passed: 0, wide }
    }

    /// Makes the next row of the image in `wide`.
    fn next(&mut self) {
        let lower = self.step >= self.down / 2;
        let (near, far) = if lower { (self.below, self.above) } else { (self.above, self.below) };
        let row = |at: usize| &self.plane.pixels[at * self.plane.stride..][..self.width];
        let to = &mut self.wide[..];
        match (self.across, self.down) {
            (1, 2) => half_down(to, row(near), row(far), if near > far { 1 } else { 2 }),
            (2, 1) if self.width > 2 => half_across(to, row(near)),
            (2, 2) if self.width > 2 => half_both(to, row(near), row(far)),
            (1, _) => to.copy_from_slice(row(near)),
            (across, _) => {
                for (to, &from) in to.chunks_exact_mut(across).zip(row(near)) {
                    to.fill(from);
                }
            }
        }
        self.step += 1;
        if self.step >= self.down {
            self.step = 0;
            self.above = self.below;
            self.passed += 1;
            if self.passed < self.plane.rows {
                self.below += 1;
            }
        }
    }
}

/// `stbi__resample_row_v_2`
fn half_down(to: &mut [u8], near: &[u8], far: &[u8], more: u32) {
    for ((to, &near), &far) in to.iter_mut().zip(near).zip(far) {
        *to = ((3 * near as u32 + far as u32 + more) >> 2) as u8;
    }
}

/// `stbi__resample_row_h_2`, for rows of more than one pixel.
fn half_across(to: &mut [u8], from: &[u8]) {
    let last = from.len() - 1;
    let of = |at: usize| from[at] as u32;
    to[0] = from[0];
    to[1] = ((of(0) * 3 + of(1) + 2) >> 2) as u8;
    for at in 1..last {
        let most = 3 * of(at) + 2;
        to[at * 2] = ((most + of(at - 1) - 1) >> 2) as u8;
        to[at * 2 + 1] = ((most + of(at + 1)) >> 2) as u8;
    }
    to[last * 2] = ((of(last) * 3 + of(last - 1) + 1) >> 2) as u8;
    to[last * 2 + 1] = from[last];
}

/// `stbi__resample_row_hv_2`, for rows of more than one pixel.
fn half_both(to: &mut [u8], near: &[u8], far: &[u8]) {
    let of = |at: usize| 3 * near[at] as u32 + far[at] as u32;
    let mut this = of(0);
    to[0] = ((this + 2) >> 2) as u8;
    for at in 1..near.len() {
        let before = this;
        this = of(at);
        to[at * 2 - 1] = ((3 * before + this + 7) >> 4) as u8;
        to[at * 2] = ((3 * this + before + 8) >> 4) as u8;
    }
    to[near.len() * 2 - 1] = ((this + 1) >> 2) as u8;
}

/// What the three planes of an image are.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Colors {
    Rgb,
    /// Brightness, blueness and redness.
    YCbCr,
}

/// The second half of `load_jpeg_image`: RGB from one gray plane or from three. `scales` says how many pixels of the
/// image one of each plane covers, across and down.
pub fn to_rgb(planes: &[Plane], scales: &[(usize, usize)], colors: Colors, width: usize, height: usize) -> Vec<u8> {
    let mut rows: Vec<Rows> = planes.iter().zip(scales).map(|(plane, &scale)| Rows::new(plane, scale, width)).collect();
    let mut rgb = vec![0; width * height * 3];
    for to in rgb.chunks_exact_mut(width * 3) {
        rows.iter_mut().for_each(Rows::next);
        let to = to.chunks_exact_mut(3);
        match &rows[..] {
            [one, two, three] => {
                let from = one.wide.iter().zip(&two.wide).zip(&three.wide);
                match colors {
                    Colors::Rgb => to.zip(from).for_each(|(to, ((&r, &g), &b))| to.copy_from_slice(&[r, g, b])),
                    Colors::YCbCr => to.zip(from).for_each(|(to, ((&y, &cb), &cr))| {
                        to.copy_from_slice(&from_ycbcr(y as i32, cb as i32 - 128, cr as i32 - 128));
                    }),
                }
            }
            _ => to.zip(&rows[0].wide).for_each(|(to, &gray)| to.fill(gray)),
        }
    }
    rgb
}

/// `stbi__YCbCr_to_RGB_row`
fn from_ycbcr(y: i32, cb: i32, cr: i32) -> [u8; 3] {
    let red = y + ((91881 * cr + 32768) >> 16);
    let green = y + ((-46802 * cr - 22554 * cb + 32768) >> 16);
    let blue = y + ((116130 * cb + 32768) >> 16);
    [red, green, blue].map(|color| color.clamp(0, 255) as u8)
}
