//! Checks the crate's kernels on the GPU: `ds41-core [FOLDER]`, where the folder gets the inputs and outputs.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = std::env::args().nth(1);
    ds41_core::check(folder.as_deref().map(std::path::Path::new))
}
