//! Image parts: JPEG encoding, a bitrate budget and newest-wins skipping.
//!
//! An [`ImagePublisher`] wraps a [`SamplePublisher`] for a part whose single field is a uint8
//! `[H, W, 3]` image. Each [`ImagePublisher::offer`] of a captured frame:
//!
//! 1. is skipped before any encoding when the stream's publication plan (or its `send` rate
//!    ceiling) would coalesce it, or while the bitrate budget (`send: latest(max_mbps=…)`) is
//!    spent. The budget is a token bucket holding the larger of 100 ms of budget and one
//!    maximum-size frame; a frame is admitted while it is positive and its actual bytes are then
//!    subtracted;
//! 2. is encoded as the part declares (`jpeg` at its quality, or `raw`);
//! 3. lands in a one-frame mailbox that a sender thread drains: while the link is congested a
//!    new frame replaces the unsent one, so no queue of stale frames builds up.
//!
//! Subscribers decode with [`decode_image`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::wire::part::MAX_ENCODED_OVERHEAD;
use crate::wire::{Encoding, Sample, StreamSpec};
use bytes::Bytes;
use tracing::warn;

use crate::error::SessionError;
use crate::sample::SamplePublisher;

const BUCKET_NS: i64 = 100_000_000;

/// What happened to one offered frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Offer {
    /// Encoded and handed to the sender.
    Queued {
        /// The encoded size.
        bytes: usize,
    },
    /// Over the bitrate budget: not encoded, not sent.
    OverBudget,
    /// Coalesced by the publication plan or the rate ceiling: not encoded,
    /// not sent.
    Coalesced,
}

/// Counts for one image publisher.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediaStats {
    /// Frames offered.
    pub offered: u64,
    /// Skipped before encoding: over the bitrate budget.
    pub skipped_over_budget: u64,
    /// Skipped before encoding: the publication plan coalesced it.
    pub coalesced: u64,
    /// Frames encoded.
    pub encoded: u64,
    /// Frames offered already encoded ([`ImagePublisher::offer_jpeg`]),
    /// passed through without decoding.
    pub passed_through: u64,
    /// Encoded, then replaced by a newer frame before the sender got to it.
    pub superseded: u64,
    /// Frames sent.
    pub sent: u64,
    /// Encoded bytes sent.
    pub bytes_sent: u64,
    /// Sends that failed.
    pub send_errors: u64,
    /// Total encode time.
    pub encode_ns_total: u64,
    /// Longest encode.
    pub encode_ns_max: u64,
}

#[derive(Debug)]
struct Bucket {
    rate: Option<f64>,
    tokens: f64,
    capacity: f64,
    last_ns: i64,
}

impl Bucket {
    fn new(max_bitrate_bps: Option<u64>, max_frame: usize, now_ns: i64) -> Self {
        let rate = max_bitrate_bps.map(|bps| bps as f64 / 8.0);
        let capacity = rate.map_or(0.0, |r| (r * BUCKET_NS as f64 / 1e9).max(max_frame as f64));
        Self {
            rate,
            tokens: capacity,
            capacity,
            last_ns: now_ns,
        }
    }

    fn refill(&mut self, now_ns: i64) {
        if let Some(rate) = self.rate {
            let elapsed = (now_ns - self.last_ns).max(0) as f64 / 1e9;
            self.tokens = (self.tokens + elapsed * rate).min(self.capacity);
        }
        self.last_ns = now_ns;
    }

    fn has_budget(&mut self, now_ns: i64) -> bool {
        self.refill(now_ns);
        self.rate.is_none() || self.tokens >= 0.0
    }

    fn spend(&mut self, bytes: usize) {
        if self.rate.is_some() {
            self.tokens -= bytes as f64;
        }
    }

    fn refund(&mut self, bytes: usize) {
        if self.rate.is_some() {
            self.tokens = (self.tokens + bytes as f64).min(self.capacity);
        }
    }
}

struct Frame {
    capture_ns: i64,
    bytes: Bytes,
}

/// The one-frame mailbox between `offer` and the sender thread.
#[derive(Default)]
struct Mailbox {
    slot: Mutex<Option<Frame>>,
    ready: Condvar,
    stop: AtomicBool,
}

impl Mailbox {
    /// Puts `frame` in the slot, returning the unsent frame it replaced.
    fn put(&self, frame: Frame) -> Option<Frame> {
        let replaced = self
            .slot
            .lock()
            .map(|mut slot| slot.replace(frame))
            .ok()
            .flatten();
        self.ready.notify_one();
        replaced
    }

    /// The next frame, waiting for one; `None` once stopped.
    fn take(&self) -> Option<Frame> {
        let mut slot = self.slot.lock().ok()?;
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(frame) = slot.take() {
                return Some(frame);
            }
            slot = self.ready.wait(slot).ok()?;
        }
    }

    fn stop(&self) {
        // Under the slot lock: `take` checks the flag under it before it waits, so the
        // wakeup cannot fall between its check and its wait.
        let slot = self.slot.lock();
        self.stop.store(true, Ordering::Relaxed);
        drop(slot);
        self.ready.notify_all();
    }
}

struct Inner {
    publisher: SamplePublisher,
    width: u16,
    height: u16,
    epoch: Instant,
    bucket: Mutex<Bucket>,
    mailbox: Mailbox,
    stats: Mutex<MediaStats>,
}

impl Inner {
    fn now_ns(&self) -> i64 {
        i64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(i64::MAX)
    }

    fn bump(&self, f: impl FnOnce(&mut MediaStats)) {
        if let Ok(mut stats) = self.stats.lock() {
            f(&mut stats);
        }
    }

    fn send_loop(&self) {
        while let Some(frame) = self.mailbox.take() {
            let len = frame.bytes.len() as u64;
            // A BLOCK channel waits here while the link is congested; newer
            // frames meanwhile replace each other in the slot.
            match self.publisher.publish(frame.capture_ns, frame.bytes) {
                Ok(Some(_)) => self.bump(|s| {
                    s.sent += 1;
                    s.bytes_sent += len;
                }),
                Ok(None) => self.bump(|s| s.coalesced += 1),
                Err(err) => {
                    let spec = self.publisher.spec();
                    warn!(part = %spec.qualified(), %err, "frame send failed");
                    self.bump(|s| s.send_errors += 1);
                }
            }
        }
    }
}

/// Publishes frames of one image channel. Dropping it stops its sender.
pub struct ImagePublisher {
    inner: Arc<Inner>,
    sender: Option<JoinHandle<()>>,
}

impl ImagePublisher {
    /// Wraps the publisher of a uint8 `[H, W, 3]` image part, with its
    /// bitrate budget (`None`: no budget).
    pub fn new(
        publisher: SamplePublisher,
        max_bitrate_bps: Option<u64>,
    ) -> Result<Self, SessionError> {
        let spec = publisher.spec();
        let (height, width) = image_dims(spec)?;
        let max_frame = usize::from(height) * usize::from(width) * 3 + MAX_ENCODED_OVERHEAD;
        let inner = Arc::new(Inner {
            width,
            height,
            epoch: Instant::now(),
            bucket: Mutex::new(Bucket::new(max_bitrate_bps, max_frame, 0)),
            mailbox: Mailbox::default(),
            stats: Mutex::new(MediaStats::default()),
            publisher,
        });
        let sender = std::thread::Builder::new()
            .name(format!("rlmesh-media-{}", inner.publisher.spec().channel))
            .spawn({
                let inner = inner.clone();
                move || inner.send_loop()
            })
            .map_err(|err| SessionError::Media(format!("sender thread: {err}")))?;
        Ok(Self {
            inner,
            sender: Some(sender),
        })
    }

    /// The stream.
    pub fn spec(&self) -> &StreamSpec {
        self.inner.publisher.spec()
    }

    /// The counters so far.
    pub fn stats(&self) -> MediaStats {
        self.inner.stats.lock().map(|s| *s).unwrap_or_default()
    }

    /// Offers one frame captured at `capture_ns` (this participant's clock),
    /// as `H * W * 3` row-major RGB bytes. Never blocks on the link.
    pub fn offer(&self, capture_ns: i64, rgb: &[u8]) -> Result<Offer, SessionError> {
        let inner = &self.inner;
        let expected = usize::from(inner.width) * usize::from(inner.height) * 3;
        if rgb.len() != expected {
            return Err(SessionError::InvalidValue {
                part: self.spec().qualified(),
                reason: format!("frame is {} bytes, not {expected}", rgb.len()),
            });
        }
        if let Some(skipped) = self.admit() {
            return Ok(skipped);
        }
        let started = Instant::now();
        let bytes = match self.spec().encoding {
            Encoding::Raw => Bytes::copy_from_slice(rgb),
            Encoding::Jpeg { quality } => {
                Bytes::from(encode_jpeg(rgb, inner.width, inner.height, quality)?)
            }
        };
        let encode_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let len = bytes.len();
        let superseded = self.enqueue(capture_ns, bytes);
        inner.bump(|s| {
            s.encoded += 1;
            s.encode_ns_total += encode_ns;
            s.encode_ns_max = s.encode_ns_max.max(encode_ns);
            s.superseded += u64::from(superseded);
        });
        Ok(Offer::Queued { bytes: len })
    }

    /// Offers one frame captured at `capture_ns` already encoded as JPEG (a
    /// camera's MJPEG output, say), sent as it is: for a part declared
    /// `encoding: jpeg`. Its header must give the declared width and
    /// height, in 1 (grey) or 3 components. Never blocks on the link.
    pub fn offer_jpeg(&self, capture_ns: i64, jpeg: Bytes) -> Result<Offer, SessionError> {
        let inner = &self.inner;
        if !matches!(self.spec().encoding, Encoding::Jpeg { .. }) {
            return Err(SessionError::WrongChannel {
                part: self.spec().qualified(),
                reason: "a JPEG frame for a part not declared `encoding: jpeg`".into(),
            });
        }
        let max = usize::from(inner.width) * usize::from(inner.height) * 3 + MAX_ENCODED_OVERHEAD;
        let header = jpeg_header(&jpeg).ok_or_else(|| SessionError::InvalidValue {
            part: self.spec().qualified(),
            reason: "not a JPEG (no start-of-frame header)".into(),
        })?;
        if (header.height, header.width) != (inner.height, inner.width)
            || !matches!(header.components, 1 | 3)
            || jpeg.len() > max
        {
            return Err(SessionError::InvalidValue {
                part: self.spec().qualified(),
                reason: format!(
                    "jpeg is {}x{} in {} components ({} bytes), declared {}x{} rgb (at most {max})",
                    header.width,
                    header.height,
                    header.components,
                    jpeg.len(),
                    inner.width,
                    inner.height,
                ),
            });
        }
        if let Some(skipped) = self.admit() {
            return Ok(skipped);
        }
        let len = jpeg.len();
        let superseded = self.enqueue(capture_ns, jpeg);
        inner.bump(|s| {
            s.passed_through += 1;
            s.superseded += u64::from(superseded);
        });
        Ok(Offer::Queued { bytes: len })
    }

    fn admit(&self) -> Option<Offer> {
        let inner = &self.inner;
        inner.bump(|s| s.offered += 1);
        let now = inner.now_ns();
        // The rate gate runs on the publisher's clock, not the bucket's.
        if !inner.publisher.due(inner.publisher.now_ns()) {
            inner.bump(|s| s.coalesced += 1);
            return Some(Offer::Coalesced);
        }
        let budget = inner
            .bucket
            .lock()
            .map(|mut b| b.has_budget(now))
            .unwrap_or(true);
        if !budget {
            let mut first = false;
            inner.bump(|s| {
                first = s.skipped_over_budget == 0;
                s.skipped_over_budget += 1;
            });
            if first {
                let part = inner.publisher.spec().qualified();
                warn!(%part, "{part} drops frames: they are more than its max_mbps allows");
            }
            return Some(Offer::OverBudget);
        }
        None
    }

    fn enqueue(&self, capture_ns: i64, bytes: Bytes) -> bool {
        let inner = &self.inner;
        if let Ok(mut bucket) = inner.bucket.lock() {
            bucket.spend(bytes.len());
        }
        let replaced = inner.mailbox.put(Frame { capture_ns, bytes });
        if let Some(old) = &replaced
            && let Ok(mut bucket) = inner.bucket.lock()
        {
            bucket.refund(old.bytes.len());
        }
        replaced.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JpegHeader {
    width: u16,
    height: u16,
    components: u8,
}

fn jpeg_header(jpeg: &[u8]) -> Option<JpegHeader> {
    if !jpeg.starts_with(&[0xFF, 0xD8]) {
        return None;
    }
    let mut at = 2;
    loop {
        // Fill bytes (0xFF) may precede a marker.
        while *jpeg.get(at)? == 0xFF && *jpeg.get(at + 1)? == 0xFF {
            at += 1;
        }
        if *jpeg.get(at)? != 0xFF {
            return None;
        }
        let marker = *jpeg.get(at + 1)?;
        at += 2;
        match marker {
            // Standalone markers: TEM, RSTn.
            0x01 | 0xD0..=0xD7 => continue,
            // End of image or start of scan before any frame header.
            0xD9 | 0xDA => return None,
            _ => {}
        }
        let length = usize::from(u16::from_be_bytes([*jpeg.get(at)?, *jpeg.get(at + 1)?]));
        // SOF0..SOF15, less DHT (C4), JPG (C8) and DAC (CC).
        if matches!(marker, 0xC0..=0xCF) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            let sof = jpeg.get(at + 2..at + 8)?;
            return Some(JpegHeader {
                height: u16::from_be_bytes([sof[1], sof[2]]),
                width: u16::from_be_bytes([sof[3], sof[4]]),
                components: sof[5],
            });
        }
        if length < 2 {
            return None;
        }
        at += length;
    }
}

impl Drop for ImagePublisher {
    fn drop(&mut self) {
        self.inner.mailbox.stop();
        if let Some(sender) = self.sender.take() {
            let _ = sender.join();
        }
    }
}

fn image_dims(spec: &StreamSpec) -> Result<(u16, u16), SessionError> {
    let dims = match spec.fields.as_slice() {
        [field] => field
            .rgb8_dims()
            .and_then(|(h, w)| Some((u16::try_from(h).ok()?, u16::try_from(w).ok()?))),
        _ => None,
    };
    dims.ok_or_else(|| SessionError::WrongChannel {
        part: spec.qualified(),
        reason: "not one uint8 [H, W, 3] image field with 16-bit dimensions".into(),
    })
}

/// A baseline 4:2:0 JPEG of `rgb` (the subsampling every mainstream encoder
/// uses at every quality).
pub fn encode_jpeg(
    rgb: &[u8],
    width: u16,
    height: u16,
    quality: u8,
) -> Result<Vec<u8>, SessionError> {
    let mut encoded = Vec::with_capacity(rgb.len() / 8);
    let mut encoder = jpeg_encoder::Encoder::new(&mut encoded, quality);
    encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_0);
    encoder
        .encode(rgb, width, height, jpeg_encoder::ColorType::Rgb)
        .map_err(|err| SessionError::Media(format!("jpeg encode: {err}")))?;
    Ok(encoded)
}

/// A received image sample as `H * W * 3` RGB bytes: decoded from JPEG, or
/// the raw payload as is. Checks the declared dimensions (a mismatch is the
/// spec's `decode_mismatch`).
pub fn decode_image(spec: &StreamSpec, sample: &Sample) -> Result<Vec<u8>, SessionError> {
    decode_payload(spec, &sample.payload)
}

/// [`decode_image`] on a payload.
pub fn decode_payload(spec: &StreamSpec, leaf: &[u8]) -> Result<Vec<u8>, SessionError> {
    let (height, width) = image_dims(spec)?;
    let pixels = match spec.encoding {
        Encoding::Raw => leaf.to_vec(),
        Encoding::Jpeg { .. } => {
            let decoded = image::load_from_memory_with_format(leaf, image::ImageFormat::Jpeg)
                .map_err(|err| SessionError::Media(format!("{} jpeg: {err}", spec.qualified())))?;
            if (decoded.width(), decoded.height()) != (u32::from(width), u32::from(height)) {
                return Err(SessionError::InvalidValue {
                    part: spec.qualified(),
                    reason: format!(
                        "jpeg is {}x{}, declared {width}x{height}",
                        decoded.width(),
                        decoded.height()
                    ),
                });
            }
            decoded.to_rgb8().into_raw()
        }
    };
    let expected = usize::from(width) * usize::from(height) * 3;
    if pixels.len() != expected {
        return Err(SessionError::InvalidValue {
            part: spec.qualified(),
            reason: format!("image is {} bytes, not {expected}", pixels.len()),
        });
    }
    Ok(pixels)
}

/// A synthetic camera frame with the statistics of a real one (smooth
/// gradients, edges that move with `t`, and sensor noise), so encoded sizes
/// are realistic. For tests, demos and the benchmark.
pub fn synthetic_frame(width: usize, height: usize, t: u32, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(width * height * 3);
    let mut noise = 0x9E37_79B9_u32 ^ t.wrapping_mul(0x85EB_CA6B);
    let shift = (t as usize).wrapping_mul(7);
    for y in 0..height {
        for x in 0..width {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            let n = (noise & 0x1F) as i32 - 16;
            let band = (((x + shift) / 40 + y / 40) % 2) as i32 * 60;
            let r = (x * 255 / width.max(1)) as i32 + band + n;
            let g = (y * 255 / height.max(1)) as i32 + n;
            let b = (((x + y + shift) % 256) as i32 / 2) + band / 2 + n;
            out.extend([r, g, b].map(|v| v.clamp(0, 255) as u8));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stop_while_the_sender_checks_its_slot_still_wakes_it() {
        let mailbox = Arc::new(Mailbox::default());
        let checked = mailbox.slot.lock().expect("slot");
        let (stopped, stop_returned) = std::sync::mpsc::channel();
        let stopper = std::thread::spawn({
            let mailbox = mailbox.clone();
            move || {
                mailbox.stop();
                let _ = stopped.send(());
            }
        });
        assert!(
            stop_returned
                .recv_timeout(std::time::Duration::from_millis(100))
                .is_err(),
            "stopped while the sender held its slot between its check and its wait"
        );
        let (slot, waited) = mailbox
            .ready
            .wait_timeout_while(checked, std::time::Duration::from_secs(10), |_| {
                !mailbox.stop.load(Ordering::Relaxed)
            })
            .expect("slot");
        assert!(!waited.timed_out(), "the stop's wakeup was lost");
        drop(slot);
        stopper.join().expect("stopper");
        assert!(mailbox.take().is_none());
    }

    #[test]
    fn the_bucket_skips_frames_over_budget_and_refills_at_the_cap() {
        let mut bucket = Bucket::new(Some(8_000_000), 50_000, 0);
        let mut sent = 0_usize;
        for i in 0..100_i64 {
            if bucket.has_budget(i * 10_000_000) {
                bucket.spend(50_000);
                sent += 1;
            }
        }
        let rate = sent * 50_000;
        assert!((1_000_000..=1_150_000).contains(&rate), "{sent} frames");
        let mut free = Bucket::new(None, 0, 0);
        assert!(free.has_budget(0));
        let mut raw = Bucket::new(Some(8_000_000), 921_600, 0);
        let sent = (0..300_i64)
            .filter(|i| {
                let ok = raw.has_budget(i * 10_000_000);
                if ok {
                    raw.spend(921_600);
                }
                ok
            })
            .count();
        assert!((3..=5).contains(&sent), "{sent} raw frames in 3 s");
    }

    #[test]
    fn the_jpeg_header_gives_the_frame_size_without_decoding() {
        let mut frame = Vec::new();
        synthetic_frame(64, 48, 0, &mut frame);
        let jpeg = encode_jpeg(&frame, 64, 48, 80).expect("encode");
        assert_eq!(
            jpeg_header(&jpeg),
            Some(JpegHeader {
                width: 64,
                height: 48,
                components: 3
            })
        );
        let mut padded = vec![0xFF, 0xD8, 0xFF, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00];
        padded.extend([0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x20, 0x01]);
        assert_eq!(
            jpeg_header(&padded),
            Some(JpegHeader {
                width: 32,
                height: 16,
                components: 1
            })
        );
        let mut empty_segment = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x02];
        empty_segment.extend([0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x20, 0x03]);
        assert_eq!(
            jpeg_header(&empty_segment),
            Some(JpegHeader {
                width: 32,
                height: 16,
                components: 3
            })
        );
        assert_eq!(jpeg_header(b"not a jpeg"), None);
        assert_eq!(
            jpeg_header(&jpeg[..20]),
            None,
            "cut before its frame header"
        );
        assert_eq!(jpeg_header(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]), None);
    }

    #[test]
    fn jpeg_round_trips_within_a_lossy_bound() {
        let (w, h) = (64_usize, 48_usize);
        let mut frame = Vec::new();
        synthetic_frame(w, h, 3, &mut frame);
        let jpeg = encode_jpeg(&frame, w as u16, h as u16, 90).expect("encode");
        assert!(jpeg.len() < frame.len(), "{} bytes", jpeg.len());
        let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)
            .expect("decode")
            .to_rgb8()
            .into_raw();
        let mean_err = frame
            .iter()
            .zip(&decoded)
            .map(|(a, b)| f64::from(a.abs_diff(*b)))
            .sum::<f64>()
            / frame.len() as f64;
        assert!(mean_err < 12.0, "mean error {mean_err}");
    }
    #[test]
    fn a_raw_image_payload_must_fill_its_declared_frame() {
        let part = crate::spec::normalise(
            &crate::wire::ParticipantId::new("robot").expect("id"),
            crate::wire::version::SPEC_VERSION,
            r#"{"cam": {"kind": "camera", "width": 4, "height": 2, "hz": 30}}"#,
        )
        .expect("part")
        .remove(0);
        let spec = part.stream().expect("stream");
        assert_eq!(spec.encoding, Encoding::Raw);
        assert_eq!(decode_payload(&spec, &[7; 24]).expect("a frame"), [7; 24]);
        for len in [2, 23, 25] {
            assert!(
                matches!(
                    decode_payload(&spec, &vec![7; len]),
                    Err(SessionError::InvalidValue { .. })
                ),
                "{len} bytes"
            );
        }
    }
}
