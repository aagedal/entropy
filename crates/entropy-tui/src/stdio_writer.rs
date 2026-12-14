//! Dedicated async buffered frame writer for ACP and RPC stdio transports.
//!
//! Replaces synchronous `std::io::stdout()` behind `std::sync::Mutex` with a bounded
//! `mpsc::channel<Vec<u8>>` feeding a dedicated blocking `BufWriter` task that drains queued
//! frames before flushing and signals `transport_closed` on `BrokenPipe` or write error.

use std::io::{BufWriter, Write};
use std::time::Duration;

use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, oneshot, watch};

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
    /// Spawns a dedicated buffered writer thread owning `writer`, returning the cloneable handle,
    /// a `writer_closed` watch receiver (which flips to `true` on `BrokenPipe` / write error /
    /// write stall), and a completion receiver for graceful drain/flush on shutdown.
    ///
    /// Uses a detached OS thread rather than `tokio::task::spawn_blocking` so a stalled stdout
    /// pipe never hangs Tokio runtime teardown on shutdown.
    /// Also signals `transport_closed_tx` on write error so any in-flight reverse RPCs abort immediately.
    pub(crate) fn spawn(
        writer: Box<dyn Write + Send>,
        capacity: usize,
        transport_closed_tx: watch::Sender<bool>,
    ) -> (Self, watch::Receiver<bool>, oneshot::Receiver<()>) {
        let (tx, mut rx) = mpsc::channel::<Vec<u8>>(capacity.max(1));
        let (writer_closed_tx, writer_closed_rx) = watch::channel(false);
        let (done_tx, done_rx) = oneshot::channel::<()>();
        let closed_for_task = writer_closed_tx.clone();
        let transport_for_task = transport_closed_tx.clone();
        let spawned = std::thread::Builder::new()
            .name("entropy-stdio-writer".into())
            .spawn(move || {
                let mut bw = BufWriter::with_capacity(64 * 1024, writer);
                while let Some(frame) = rx.blocking_recv() {
                    if bw.write_all(&frame).is_err() {
                        let _ = closed_for_task.send(true);
                        let _ = transport_for_task.send(true);
                        let _ = done_tx.send(());
                        return;
                    }
                    // Drain any already-queued frames before flushing so bursts coalesce cleanly.
                    while let Ok(next) = rx.try_recv() {
                        if bw.write_all(&next).is_err() {
                            let _ = closed_for_task.send(true);
                            let _ = transport_for_task.send(true);
                            let _ = done_tx.send(());
                            return;
                        }
                    }
                    if bw.flush().is_err() {
                        let _ = closed_for_task.send(true);
                        let _ = transport_for_task.send(true);
                        let _ = done_tx.send(());
                        return;
                    }
                }
                let _ = bw.flush();
                let _ = done_tx.send(());
            });
        if spawned.is_err() {
            let _ = writer_closed_tx.send(true);
            let _ = transport_closed_tx.send(true);
        }
        (
            Self {
                tx,
                writer_closed_tx,
                transport_closed_tx,
            },
            writer_closed_rx,
            done_rx,
        )
    }

    fn mark_broken(&self) {
        let _ = self.writer_closed_tx.send(true);
        let _ = self.transport_closed_tx.send(true);
    }

    pub(crate) fn is_closed(&self) -> bool {
        *self.writer_closed_tx.borrow()
    }

    /// Serializes `val` as a newline-terminated JSON frame and enqueues it asynchronously.
    ///
    /// Uses a lock-free `try_send` fast path; if the bounded channel is full, applies bounded
    /// async backpressure while still aborting promptly if the writer fails or the peer
    /// stalls indefinitely (preventing bidirectional stdio pipe deadlocks).
    pub(crate) async fn send_json<T: serde::Serialize + ?Sized>(&self, val: &T) -> bool {
        let buf = match encode_json_line(val) {
            Ok(buf) => buf,
            Err(err) => {
                eprintln!("entropy: failed to serialize stdio JSON frame: {err}");
                return false;
            }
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
    /// Sheds the frame on `TrySendError::Full` without tearing down the transport;
    /// signals `transport_closed` only if the writer thread has exited (`Closed`).
    pub(crate) fn try_send_json<T: serde::Serialize + ?Sized>(&self, val: &T) -> bool {
        let buf = match encode_json_line(val) {
            Ok(buf) => buf,
            Err(err) => {
                eprintln!("entropy: failed to serialize stdio JSON frame: {err}");
                return false;
            }
        };
        if *self.writer_closed_tx.borrow() {
            return false;
        }
        match self.tx.try_send(buf) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) => false,
            Err(TrySendError::Closed(_)) => {
                self.mark_broken();
                false
            }
        }
    }
}

fn encode_json_line<T: serde::Serialize + ?Sized>(val: &T) -> Result<Vec<u8>, serde_json::Error> {
    let mut buf = Vec::with_capacity(256);
    serde_json::to_writer(&mut buf, val)?;
    buf.push(b'\n');
    Ok(buf)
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

    #[tokio::test]
    async fn try_send_full_sheds_frame_without_marking_transport_closed() {
        struct GatedWriter {
            entered_tx: Option<std::sync::mpsc::Sender<()>>,
            release_rx: Option<std::sync::mpsc::Receiver<()>>,
            captured: Arc<Mutex<Vec<u8>>>,
        }
        impl Write for GatedWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if let Some(tx) = self.entered_tx.take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.take() {
                    let _ = rx.recv();
                }
                self.captured.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let captured = Arc::new(Mutex::new(Vec::new()));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (closed_tx, closed_rx) = watch::channel(false);
        let (writer, writer_closed_rx, done_rx) = AsyncFrameWriter::spawn(
            Box::new(GatedWriter {
                entered_tx: Some(entered_tx),
                release_rx: Some(release_rx),
                captured: captured.clone(),
            }),
            1,
            closed_tx,
        );

        // Frame 1 is popped by the writer thread and blocks inside `flush()` -> `write()`.
        assert!(writer.try_send_json(&serde_json::json!({"n": 1})));
        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("writer thread should enter gated write");

        // Frame 2 fills the 1-slot bounded queue; frame 3 hits `TrySendError::Full` and is shed.
        assert!(writer.try_send_json(&serde_json::json!({"n": 2})));
        assert!(!writer.try_send_json(&serde_json::json!({"n": 3})));
        assert!(!*closed_rx.borrow(), "Full queue must not flip transport_closed");
        assert!(!*writer_closed_rx.borrow(), "Full queue must not flip writer_closed");

        let _ = release_tx.send(());
        drop(writer);
        tokio::time::timeout(Duration::from_secs(2), done_rx)
            .await
            .expect("writer thread should drain cleanly")
            .unwrap();
        assert!(!*closed_rx.borrow());
        assert!(!*writer_closed_rx.borrow());

        let text = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines, vec![r#"{"n":1}"#, r#"{"n":2}"#]);
    }

    #[tokio::test]
    async fn returns_false_on_non_serializable_value_without_closing_transport() {
        struct AlwaysFailSerialize;
        impl serde::Serialize for AlwaysFailSerialize {
            fn serialize<S: serde::Serializer>(&self, _s: S) -> Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("intentional serialization error"))
            }
        }

        let captured = Arc::new(Mutex::new(Vec::new()));
        let (closed_tx, closed_rx) = watch::channel(false);
        let (writer, writer_closed_rx, done_rx) =
            AsyncFrameWriter::spawn(Box::new(CaptureWriter(captured.clone())), 8, closed_tx);

        assert!(!writer.send_json(&AlwaysFailSerialize).await);
        assert!(!writer.try_send_json(&AlwaysFailSerialize));
        assert!(!writer.is_closed());
        assert!(!*closed_rx.borrow());
        assert!(!*writer_closed_rx.borrow());

        // Subsequent valid frames must still be delivered normally.
        assert!(writer.send_json(&serde_json::json!({"ok": true})).await);
        drop(writer);
        tokio::time::timeout(Duration::from_secs(2), done_rx)
            .await
            .expect("writer thread should drain cleanly")
            .unwrap();
        let text = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
        assert_eq!(text.lines().collect::<Vec<_>>(), vec![r#"{"ok":true}"#]);
    }
}
