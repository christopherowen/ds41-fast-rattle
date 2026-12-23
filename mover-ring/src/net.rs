//! The sockets that the ranks find each other with. Every wait has an end.
//!
//! In the C++ `tcp_open` accepts and `tcp_xchg` and `recv_all` read without one, so a rank whose peer dies while they
//! connect hangs for ever. Here it gives up.

#![forbid(unsafe_code)]

use crate::check;
use crate::error::{During, Result};
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::time::{Duration, Instant};

const PAUSE: Duration = Duration::from_millis(100);

/// Waits for somebody to connect.
pub fn accept(listener: &TcpListener, end: Instant) -> Result<TcpStream> {
    listener.set_nonblocking(true).during("can't change a socket")?;
    loop {
        match listener.accept() {
            Ok((stream, _)) => return ready(stream),
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::WouldBlock | ErrorKind::Interrupted | ErrorKind::ConnectionAborted
                ) => {}
            Err(error) => return Err(error).during("can't accept a connection"),
        }
        check!(Instant::now() < end, "nobody connected in time");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Connects, and tries again until `end` as long as nobody listens there.
pub fn connect(to: SocketAddrV4, end: Instant) -> Result<TcpStream> {
    loop {
        let left = end.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
        match TcpStream::connect_timeout(&to.into(), left) {
            Ok(stream) => return ready(stream),
            Err(error) if Instant::now() + PAUSE >= end => return Err(error).during(format!("can't connect to {to}")),
            Err(_) => std::thread::sleep(PAUSE),
        }
    }
}

pub fn listen(address: Ipv4Addr, port: u16) -> Result<TcpListener> {
    TcpListener::bind((address, port)).during(format!("can't listen at {address}:{port}"))
}

fn ready(stream: TcpStream) -> Result<TcpStream> {
    stream.set_nonblocking(false).during("can't change a socket")?;
    stream.set_nodelay(true).during("can't change a socket")?;
    Ok(stream)
}

pub fn send(mut to: &TcpStream, bytes: &[u8], end: Instant) -> Result<()> {
    let mut sent = 0;
    while sent < bytes.len() {
        let left = end.saturating_duration_since(Instant::now());
        check!(!left.is_zero(), "another rank doesn't read in time");
        to.set_write_timeout(Some(left)).during("can't change a socket")?;
        match to.write(&bytes[sent..]) {
            Ok(0) => check!(false, "another rank has hung up"),
            Ok(count) => sent += count,
            Err(error)
                if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
            Err(error) => return Err(error).during("can't send to another rank"),
        }
    }
    Ok(())
}

pub fn receive<const N: usize>(mut from: &TcpStream, end: Instant) -> Result<[u8; N]> {
    let (mut bytes, mut got) = ([0; N], 0);
    while got < N {
        let left = end.saturating_duration_since(Instant::now());
        check!(!left.is_zero(), "another rank doesn't answer in time");
        from.set_read_timeout(Some(left)).during("can't change a socket")?;
        match from.read(&mut bytes[got..]) {
            Ok(0) => check!(false, "another rank has hung up"),
            Ok(count) => got += count,
            Err(error)
                if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
            Err(error) => return Err(error).during("can't hear from another rank"),
        }
    }
    Ok(bytes)
}
