//! Dedicated async buffered frame writer for ACP and RPC stdio transports.
//!
//! Replaces synchronous `std::io::stdout()` behind `std::sync::Mutex` with a bounded
//! `mpsc::channel<Vec<u8>>` feeding a dedicated blocking `BufWriter` task that drains queued
//! frames before flushing and signals `transport_closed` on `BrokenPipe` or write error.

use std::io::{BufWriter, Write};
use std::time::Duration;

use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

/// Bounded frame queue capacity (prevents unbounded memory growth if peer stops reading stdout).
pub(crate) const DEFAULT_WRITER_QUEUE_CAPACITY: usize = 1024;
/// Maximum time an async caller waits on a full stdout queue before treating the pipe as stalled.
const WRITE_STALL_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub(crate) struct AsyncFrameWriter {
    tx: mpsc::Sender<Vec<u8>>,
    writer_closed_tx: watch::Sender<bool>,
    transport_closed_tx: watch::Sender<bool>,
}

impl AsyncFrameWriter {
    /// Spawns a dedicated buffered writer task owning `writer`, returning the cloneable handle,
    /// a `writer_closed` watch receiver (which flips to `true` on `BrokenPipe` / write error /
    /// write stall), and the join handle for graceful drain/flush on shutdown.
    ///
    /// Also signals `transport_closed_tx` on write error so any in-flight reverse RPCs abort immediately.
    pub(crate) fn spawn(
        writer: Box<dyn Write + Send>,
        capacity: usize,
        transport_closed_tx: watch::Sender<bool>,
    ) -> (Self, watch::Receiver<bool>, JoinHandle<()>) {
        let (tx, mut rx) = mpsc::channel::<Vec<u8>>(capacity.max(1));
        let (writer_closed_tx, writer_closed_rx) = watch::channel(false);
        let closed_for_task = writer_closed_tx.clone();
        let transport_for_task = transport_closed_tx.clone();
        let handle = tokio::task::spawn_blocking(move || {
            let mut bw = BufWriter::with_capacity(64 * 1024, writer);
            while let Some(frame) = rx.blocking_recv() {
                if bw.write_all(&frame).is_err() {
                    let _ = closed_for_task.send(true);
                    let _ = transport_for_task.send(true);
                    return;
                }
                // Drain any already-queued frames before flushing so bursts coalesce cleanly.
                while let Ok(next) = rx.try_recv() {
                    if bw.write_all(&next).is_err() {
                        let _ = closed_for_task.send(true);
                        let _ = transport_for_task.send(true);
                        return;
                    }
                }
                if bw.flush().is_err() {
                    let _ = closed_for_task.send(true);
                    let _ = transport_for_task.send(true);
                    return;
                }
            }
            let _ = bw.flush();
        });
        (
            Self {
                tx,
                writer_closed_tx,
                transport_closed_tx,
            },
            writer_closed_rx,
            handle,
        )
    }

    fn mark_broken(&self) {
        let _ = self.writer_closed_tx.send(true);
        let _ = self.transport_closed_tx.send(true);
    }

    /// Serializes `val` as a newline-terminated JSON frame and enqueues it asynchronously.
    ///
    /// Uses a lock-free `try_send` fast path; if the bounded channel is full, applies bounded
    /// async backpressure while still aborting promptly if the writer fails or the peer
    /// stalls indefinitely (preventing bidirectional stdio pipe deadlocks).
    pub(crate) async fn send_json<T: serde::Serialize + ?Sized>(&self, val: &T) -> bool {
        let Some(buf) = encode_json_line(val) else {
            return true;
        };
        if *self.writer_closed_tx.borrow() {
            return false;
        }
        match self.tx.try_send(buf) {
            Ok(()) => true,
            Err(TrySendError::Closed(_)) => {
                self.mark_broken();
                false
            }
            Err(TrySendError::Full(buf)) => {
                let mut closed_rx = self.writer_closed_tx.subscribe();
                tokio::select! {
                    res = tokio::time::timeout(WRITE_STALL_TIMEOUT, self.tx.send(buf)) => {
                        match res {
                            Ok(Ok(())) => true,
                            _ => {
                                self.mark_broken();
                                false
                            }
                        }
                    }
                    _ = wait_transport_closed(&mut closed_rx) => false,
                }
            }
        }
    }

    /// Non-blocking enqueue for synchronous callers (e.g., `EventSink::emit`).
    /// Signals `transport_closed` if the writer task exited or the bounded queue saturated.
    pub(crate) fn try_send_json<T: serde::Serialize + ?Sized>(&self, val: &T) -> bool {
        let Some(buf) = encode_json_line(val) else {
            return true;
        };
        if *self.writer_closed_tx.borrow() {
            return false;
        }
        match self.tx.try_send(buf) {
            Ok(()) => true,
            Err(TrySendError::Closed(_) | TrySendError::Full(_)) => {
                self.mark_broken();
                false
            }
        }
    }
}

fn encode_json_line<T: serde::Serialize + ?Sized>(val: &T) -> Option<Vec<u8>> {
    let mut buf = Vec::with_capacity(256);
    serde_json::to_writer(&mut buf, val).ok()?;
    buf.push(b'\n');
    Some(buf)
}

/// Awaits until `closed_rx` observes `true` (or sender drops).
pub(crate) async fn wait_transport_closed(closed_rx: &mut watch::Receiver<bool>) {
    if *closed_rx.borrow() {
        return;
    }
    loop {
        match closed_rx.changed().await {
            Ok(()) if *closed_rx.borrow() => return,
            Ok(()) => {}
            Err(_) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::sync::{Arc, Mutex};

    struct BrokenPipeWriter;
    impl Write for BrokenPipeWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
    }

    struct CaptureWriter(Arc<Mutex<Vec<u8>>>);
    impl Write for CaptureWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn signals_transport_closed_on_broken_pipe() {
        let (closed_tx, mut closed_rx) = watch::channel(false);
        let (writer, mut writer_closed_rx, handle) =
            AsyncFrameWriter::spawn(Box::new(BrokenPipeWriter), 8, closed_tx);
        assert!(writer.send_json(&serde_json::json!({"hello": 1})).await);
        tokio::time::timeout(Duration::from_secs(2), wait_transport_closed(&mut closed_rx))
            .await
            .expect("transport_closed should fire on BrokenPipe");
        assert!(*closed_rx.borrow());
        tokio::time::timeout(Duration::from_secs(2), wait_transport_closed(&mut writer_closed_rx))
            .await
            .expect("writer_closed should fire on BrokenPipe");
        assert!(*writer_closed_rx.borrow());
        drop(writer);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn coalesces_and_flushes_all_frames_before_shutdown() {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let (closed_tx, closed_rx) = watch::channel(false);
        let (writer, writer_closed_rx, handle) =
            AsyncFrameWriter::spawn(Box::new(CaptureWriter(captured.clone())), 64, closed_tx);
        for i in 0..25 {
            assert!(writer.send_json(&serde_json::json!({"i": i})).await);
        }
        drop(writer);
        handle.await.unwrap();
        assert!(!*closed_rx.borrow());
        assert!(!*writer_closed_rx.borrow());
        let text = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 25);
        assert_eq!(lines[0], r#"{"i":0}"#);
        assert_eq!(lines[24], r#"{"i":24}"#);
    }
}
