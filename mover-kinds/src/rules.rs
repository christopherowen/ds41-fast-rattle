//! Which pages of memory the weights get. The Rattle package `kinds` has the same functions with proofs. `kinds_table`
//! answers the questions of `tests/kinds_diff.cpp`, so both are compared with ds41-fast.

/// `kPageBytes`: a page.
pub const PAGE: u64 = 2 << 20;
/// `kDraft`: what stands for the drafter and the head, which are read together. The layers are those below it.
pub const DRAFT: u32 = 40;
/// `kBlock`: added to a layer, it stands for that layer's experts. A stretch of them is one piece of memory.
pub const EXPERTS: u32 = 64;
/// `kCold`: no pass reads this, or not often.
pub const COLD: u32 = 128;

/// Two of the sections that a pack puts its tensors in: the experts, and the images' encoder.
const OF_EXPERTS: u32 = 3;
const OF_IMAGES: u32 = 6;

/// `read_in_layer`: who reads a tensor of the pack, as in `Span::layer`. A pass reads only a few rows of the table of
/// the embedding, and nothing of the images' encoder.
pub fn reader_of(name: &[u8], section: u32) -> u32 {
    if section == OF_IMAGES || name == b"embed.weight" {
        return COLD;
    }
    let its = if section == OF_EXPERTS { EXPERTS } else { 0 };
    let Some(rest) = name.strip_prefix(b"layers.") else { return its + DRAFT };
    let digits = rest.iter().take_while(|byte| byte.is_ascii_digit()).count();
    let (number, rest) = rest.split_at(digits);
    let next = |layer: u32, digit: &u8| layer.saturating_mul(10).saturating_add(u32::from(digit - b'0'));
    let layer = number.iter().fold(0, next);
    if digits > 0 && layer < DRAFT && rest.first() == Some(&b'.') { its + layer } else { COLD }
}

/// A part of the weights that a pass reads together.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub from: u64,
    pub len: u64,
    /// A layer or `DRAFT`, with or without `EXPERTS`. Anything else is as good as `COLD`.
    pub layer: u32,
}

/// `pages_for`: how many pages it takes for so many bytes.
pub fn pages_for(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE)
}

/// `layers_of`: for each page of `bytes` bytes, the layer that has the most bytes in it, or the first of those that do.
/// `COLD` if none has any.
pub fn layers_of(bytes: u64, spans: &[Span]) -> Vec<u32> {
    let mut pages: Vec<Vec<(u32, u64)>> = vec![Vec::new(); pages_for(bytes) as usize];
    for span in spans {
        if !(span.layer <= DRAFT || (EXPERTS..=EXPERTS + DRAFT).contains(&span.layer)) {
            continue;
        }
        let end = bytes.min(span.from.saturating_add(span.len));
        let mut at = span.from;
        while at < end {
            let page = at / PAGE;
            let next = end.min((page + 1).saturating_mul(PAGE));
            let found = &mut pages[page as usize];
            match found.iter_mut().find(|(layer, _)| *layer == span.layer) {
                Some((_, had)) => *had = had.saturating_add(next - at),
                None => found.push((span.layer, next - at)),
            }
            at = next;
        }
    }
    let first_of_most = |found: &Vec<(u32, u64)>| {
        let first = (COLD, 0);
        found.iter().fold(first, |best, one| if one.1 > best.1 { *one } else { best }).0
    };
    pages.iter().map(first_of_most).collect()
}

/// The places of all layers below `layer`: those that the layer reads itself, and those of its experts.
fn places_below(layers: &[u32], layer: u32) -> usize {
    layers.iter().filter(|one| **one < COLD && **one % EXPERTS < layer).count()
}

/// `border_of`: the layers below this one take pages of kind 1, and the others kind 2. It is the middle, or as near to
/// it as both kinds suffice. If they nowhere do, kind 1 goes to as many layers as it has pages for.
pub fn border_of(layers: &[u32], one: usize, two: usize) -> u32 {
    let below: Vec<usize> = (0..=DRAFT).map(|layer| places_below(layers, layer)).collect();
    let fits = |border: &u32| {
        let first = below[*border as usize];
        first <= one && below[DRAFT as usize] - first <= two
    };
    let middle = DRAFT / 2;
    let nearest = (0..=middle).flat_map(|away| [middle - away, middle + away]).find(fits);
    nearest.unwrap_or_else(|| (0..DRAFT).take_while(|border| below[*border as usize + 1] <= one).count() as u32)
}

/// `Piles`: the pages that nobody has yet, by kind. What isn't kind 1 or 2 is unclear, and is in the first pile. The
/// last one of a pile is the next to go.
struct Piles([Vec<usize>; 3]);

impl Piles {
    fn new(kinds: &[u8]) -> Piles {
        let mut piles = Piles([const { Vec::new() }; 3]);
        for (page, kind) in kinds.iter().enumerate().rev() {
            piles.0[if matches!(kind, 1 | 2) { usize::from(*kind) } else { 0 }].push(page);
        }
        piles
    }

    /// `Piles::pick`: a page of the wanted kind, or an unclear one, or one of the other kind.
    fn pick(&mut self, is_one: bool) -> Option<usize> {
        let [unclear, one, two] = &mut self.0;
        let (wanted, other) = if is_one { (one, two) } else { (two, one) };
        wanted.pop().or_else(|| unclear.pop()).or_else(|| other.pop())
    }
}

/// Who gets which page. Pages and places have their numbers.
#[derive(Debug, PartialEq, Eq)]
pub struct Shared {
    /// The layers below this one have pages of kind 1, as far as there are any.
    pub border: u32,
    /// Whether the drafter and the head have kind 1, too. They take the kind of which more is left.
    pub draft: bool,
    /// The page of each place that has one of its own.
    pub own: Vec<Option<usize>>,
    /// The page that goes back to the driver for each place of an expert, right before their piece is taken. The driver
    /// gives out first what came back last.
    pub back: Vec<Option<usize>>,
    /// All other pages.
    pub left: Vec<usize>,
}

impl Shared {
    /// `kind_for`: whether what stands for `layer` should have kind 1, rather than kind 2.
    pub fn is_one(&self, layer: u32) -> bool {
        is_one(layer, self.border, self.draft)
    }
}

fn is_one(layer: u32, border: u32, draft: bool) -> bool {
    let its = layer % EXPERTS;
    if its == DRAFT { draft } else { its < border }
}

/// `Piles` and the loops of `build`: gives the sorted pages away. `kinds` has the kind of each page, and `layers` who
/// reads each place, as in `Span::layer`. The places that nobody reads get nothing here. If there are as many pages as
/// places with one of their own, each of these has one.
pub fn share(kinds: &[u8], layers: &[u32]) -> Shared {
    let mut piles = Piles::new(kinds);
    let (one, two) = (piles.0[1].len(), piles.0[2].len());
    let border = border_of(layers, one, two);
    let below = places_below(layers, border);
    let draft = two + below <= one + (places_below(layers, DRAFT) - below);
    let mut serve = |is_mine: fn(u32) -> bool| -> Vec<Option<usize>> {
        let page = |layer: &u32| if is_mine(*layer) { piles.pick(is_one(*layer, border, draft)) } else { None };
        layers.iter().map(page).collect()
    };
    let own = serve(|layer| layer < EXPERTS);
    let back = serve(|layer| (EXPERTS..COLD).contains(&layer));
    let left = piles.0.iter().flat_map(|pile| pile.iter().rev().copied()).collect();
    Shared { border, draft, own, back, left }
}

/// A part of the weights that is one piece of memory: a page of its own, or a stretch of experts of one layer, or one
/// that nobody reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// Its first place, and how many there are.
    pub at: usize,
    pub len: usize,
    pub layer: u32,
}

/// The pieces of the weights in their order. They have every place once.
pub fn cut_up(layers: &[u32]) -> Vec<Piece> {
    let stays = |one: &u32, next: &u32| one == next && *one >= EXPERTS;
    let mut at = 0;
    layers
        .chunk_by(stays)
        .map(|part| {
            let piece = Piece { at, len: part.len(), layer: part[0] };
            at += part.len();
            piece
        })
        .collect()
}

/// `room` and `build`: how many pages to take and sort if `free` MiB are free and `keep` have to stay so. All that fit
/// beside the places that nobody reads and 1 GiB more, but at least one for each place that has its own. A page with a
/// handle of its own costs 64 KiB of the kernel's memory.
pub fn to_sort(layers: &[u32], free: u32, keep: u32) -> usize {
    let own = layers.iter().filter(|layer| **layer < EXPERTS).count();
    let unread = layers.iter().filter(|layer| **layer >= COLD).count();
    let taken = u64::from(keep) + 2 * (unread as u64 + 512);
    let room = u64::from(free).saturating_sub(taken) * 16 / 33;
    own.max(room as usize)
}

/// `room_for`: whether `free` MiB suffice for so many pages with so many handles, and `keep` stay free. The driver
/// doesn't refuse memory that isn't there. Linux ends processes then.
pub fn is_enough(free: u32, keep: u32, pages: u32, handles: u32) -> bool {
    u64::from(keep) + 2 * u64::from(pages) + u64::from(handles) / 16 <= u64::from(free)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look random, below `n`.
    fn below(state: &mut u64, n: u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 33) % n
    }

    /// The statement `each_once` of the Rattle package, for what this code does.
    #[test]
    fn every_page_is_used_once_and_the_pieces_are_the_whole() {
        let mut state = 7;
        for _ in 0..2000 {
            let kinds: Vec<u8> = (0..below(&mut state, 60)).map(|_| below(&mut state, 4) as u8).collect();
            let count = below(&mut state, 60);
            let choices = [0, 5, 19, 20, 39, DRAFT, 64, 70, 103, 104, COLD];
            let layers: Vec<u32> = (0..count).map(|_| choices[below(&mut state, 11) as usize]).collect();
            let shared = share(&kinds, &layers);
            let given = shared.own.iter().chain(&shared.back).flatten().chain(&shared.left);
            let mut pages: Vec<usize> = given.copied().collect();
            pages.sort_unstable();
            assert_eq!(pages, (0..kinds.len()).collect::<Vec<_>>());
            let own = layers.iter().filter(|layer| **layer < EXPERTS).count();
            assert_eq!(shared.own.iter().flatten().count(), own.min(kinds.len()));
            let mut at = 0;
            for piece in cut_up(&layers) {
                assert_eq!(piece.at, at);
                assert!(piece.len > 0 && layers[at..at + piece.len].iter().all(|layer| *layer == piece.layer));
                at += piece.len;
            }
            assert_eq!(at, layers.len());
        }
    }
}
