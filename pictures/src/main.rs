//! The process that reads the pixels of images. `README.md` says what goes through the pipes.

#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    match pictures::pipe::serve(&mut std::io::stdin().lock(), &mut std::io::stdout().lock()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("pictures: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
