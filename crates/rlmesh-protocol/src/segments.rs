//! A message held in several buffers, so a large payload is never copied to join it to the
//! bytes around it: [`Segments`] writes one, [`SegmentBuf`] reads one.

use bytes::buf::UninitSlice;
use bytes::{Buf, BufMut, Bytes};

use crate::prelude::*;

/// A buffer of at least this many bytes is kept as a segment of its own when written, and
/// lands 64-byte aligned when read.
pub const SHARED_MIN: usize = 4096;

/// What a large buffer read from a [`SegmentBuf`] is aligned to: what zero-copy tensor
/// consumers need.
pub const ALIGN: usize = 64;

/// A message being written: its bytes in order, each large [`Bytes`] put into it shared
/// rather than copied.
#[derive(Debug, Default)]
pub struct Segments {
    done: Vec<Bytes>,
    open: Vec<u8>,
}

impl Segments {
    /// An empty message.
    pub fn new() -> Self {
        Self::default()
    }

    /// The message's length.
    pub fn len(&self) -> usize {
        self.done.iter().map(Bytes::len).sum::<usize>() + self.open.len()
    }

    /// Whether nothing was written.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends a buffer as a segment of its own, whatever its size.
    pub fn push(&mut self, segment: Bytes) {
        if segment.is_empty() {
            return;
        }
        self.close();
        self.done.push(segment);
    }

    fn close(&mut self) {
        if !self.open.is_empty() {
            self.done.push(Bytes::from(core::mem::take(&mut self.open)));
        }
    }

    /// The message's segments, in order: none is empty.
    pub fn finish(mut self) -> Vec<Bytes> {
        self.close();
        self.done
    }

    /// Calls `each` on the message's bytes, buffer by buffer.
    pub fn for_each(&self, mut each: impl FnMut(&[u8])) {
        for segment in &self.done {
            each(segment);
        }
        if !self.open.is_empty() {
            each(&self.open);
        }
    }

    /// The message in one buffer with room for `spare` more bytes: its bytes are not copied
    /// when nothing in it was shared.
    pub fn into_vec(mut self, spare: usize) -> Vec<u8> {
        if self.done.is_empty() {
            self.open.reserve(spare);
            return self.open;
        }
        let mut out = Vec::with_capacity(self.len() + spare);
        self.for_each(|segment| out.extend_from_slice(segment));
        out
    }
}

// SAFETY: every method forwards to `Vec<u8>`'s own `BufMut`, or appends whole segments
// without handing out uninitialised memory.
#[allow(unsafe_code)]
unsafe impl BufMut for Segments {
    fn remaining_mut(&self) -> usize {
        self.open.remaining_mut()
    }

    unsafe fn advance_mut(&mut self, cnt: usize) {
        // SAFETY: the caller initialised `cnt` bytes of `chunk_mut`, which is `open`'s.
        unsafe { self.open.advance_mut(cnt) }
    }

    fn chunk_mut(&mut self) -> &mut UninitSlice {
        self.open.chunk_mut()
    }

    fn put<T: Buf>(&mut self, mut src: T) {
        if src.remaining() >= SHARED_MIN {
            let shared = src.copy_to_bytes(src.remaining());
            self.push(shared);
        } else {
            self.open.put(src);
        }
    }

    fn put_slice(&mut self, src: &[u8]) {
        self.open.put_slice(src);
    }

    fn put_bytes(&mut self, val: u8, cnt: usize) {
        self.open.put_bytes(val, cnt);
    }
}

/// A message being read from the buffers it arrived in. A large field read out of it
/// ([`Buf::copy_to_bytes`]) is copied once, into a buffer of its own aligned to [`ALIGN`].
#[derive(Debug, Clone)]
pub struct SegmentBuf<'a> {
    segments: &'a [&'a [u8]],
    at: usize,
    remaining: usize,
}

impl<'a> SegmentBuf<'a> {
    /// A reader over `segments` in order.
    pub fn new(segments: &'a [&'a [u8]]) -> Self {
        let mut buf = Self {
            segments,
            at: 0,
            remaining: segments.iter().map(|s| s.len()).sum(),
        };
        buf.skip_empty();
        buf
    }

    /// The bytes from `start` up to `end`, both counted from this reader's position, or
    /// `None` past its end.
    pub fn slice(&self, start: usize, end: usize) -> Option<Self> {
        if start > end || end > self.remaining {
            return None;
        }
        let mut buf = self.clone();
        buf.advance(start);
        buf.remaining = end - start;
        Some(buf)
    }

    /// The next `N` bytes, without moving, or `None` when fewer are left.
    pub fn peek<const N: usize>(&self) -> Option<[u8; N]> {
        let mut buf = self.slice(0, N)?;
        let mut out = [0u8; N];
        buf.copy_to_slice(&mut out);
        Some(out)
    }

    /// Calls `each` on what is left, buffer by buffer, without moving.
    pub fn for_each_chunk(&self, mut each: impl FnMut(&[u8])) {
        let mut buf = self.clone();
        while buf.has_remaining() {
            let chunk = buf.chunk();
            each(chunk);
            buf.advance(chunk.len());
        }
    }

    fn skip_empty(&mut self) {
        while let Some((first, rest)) = self.segments.split_first()
            && self.at == first.len()
        {
            self.segments = rest;
            self.at = 0;
        }
    }
}

impl Buf for SegmentBuf<'_> {
    fn remaining(&self) -> usize {
        self.remaining
    }

    fn chunk(&self) -> &[u8] {
        let Some(first) = self.segments.first() else {
            return &[];
        };
        let rest = &first[self.at..];
        &rest[..rest.len().min(self.remaining)]
    }

    fn advance(&mut self, mut cnt: usize) {
        assert!(cnt <= self.remaining, "advance past the end");
        self.remaining -= cnt;
        while cnt > 0 {
            let Some(first) = self.segments.first() else {
                return;
            };
            let step = cnt.min(first.len() - self.at);
            self.at += step;
            cnt -= step;
            self.skip_empty();
        }
    }

    fn copy_to_bytes(&mut self, len: usize) -> Bytes {
        assert!(len <= self.remaining, "copy past the end");
        let pad = if len >= SHARED_MIN { ALIGN - 1 } else { 0 };
        let mut out: Vec<u8> = Vec::with_capacity(len + pad);
        let lead = if pad == 0 {
            0
        } else {
            out.as_ptr().addr().wrapping_neg() % ALIGN
        };
        out.resize(lead, 0);
        while out.len() < lead + len {
            let chunk = self.chunk();
            let step = chunk.len().min(lead + len - out.len());
            out.extend_from_slice(&chunk[..step]);
            self.advance(step);
        }
        Bytes::from(out).slice(lead..)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(len: usize, salt: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(salt))
            .collect()
    }

    #[test]
    fn a_large_buffer_is_shared_and_small_ones_are_joined() {
        let large = Bytes::from(bytes(SHARED_MIN, 1));
        let mut out = Segments::new();
        assert!(out.is_empty());
        out.put_slice(b"head");
        out.put(Bytes::from_static(b"-small-"));
        out.put(large.clone());
        out.put_u8(7);
        out.put_bytes(9, 2);
        assert_eq!(out.len(), 4 + 7 + SHARED_MIN + 3);

        let segments = out.finish();
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0], &b"head-small-"[..]);
        assert_eq!(segments[1].as_ptr(), large.as_ptr());
        assert_eq!(segments[2], &[7, 9, 9][..]);
    }

    #[test]
    fn a_buffer_under_the_threshold_is_copied() {
        let small = Bytes::from(bytes(SHARED_MIN - 1, 2));
        let mut out = Segments::new();
        out.put(small.clone());
        let segments = out.finish();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0], small);
        assert_ne!(segments[0].as_ptr(), small.as_ptr());
    }

    #[test]
    fn pushed_segments_keep_their_order_and_empty_ones_vanish() {
        let mut out = Segments::new();
        out.push(Bytes::new());
        out.put_slice(b"a");
        out.push(Bytes::from_static(b"b"));
        out.push(Bytes::new());
        out.put_slice(b"c");
        assert_eq!(out.finish(), [&b"a"[..], &b"b"[..], &b"c"[..]]);
        assert!(Segments::new().finish().is_empty());
    }

    #[test]
    fn into_vec_joins_the_segments_and_keeps_a_lone_one() {
        let mut out = Segments::new();
        out.put_slice(b"only");
        out.open.reserve(8);
        let pointer = out.open.as_ptr();
        let joined = out.into_vec(8);
        assert_eq!(joined.as_ptr(), pointer);

        let mut out = Segments::new();
        out.put_slice(b"a");
        out.push(Bytes::from_static(b"bc"));
        out.put_slice(b"d");
        let mut seen = Vec::new();
        out.for_each(|segment| seen.push(segment.to_vec()));
        assert_eq!(seen, [&b"a"[..], &b"bc"[..], &b"d"[..]]);
        let joined = out.into_vec(3);
        assert_eq!(joined, b"abcd");
        assert!(joined.capacity() >= 7);
    }

    #[test]
    fn reads_across_segments_as_one_message() {
        let whole = bytes(300, 3);
        for cuts in [
            vec![],
            vec![0, 0, 300],
            vec![1, 2, 150, 299],
            vec![100, 100, 200],
        ] {
            let mut parts = Vec::new();
            let mut at = 0;
            for cut in cuts.iter().copied() {
                parts.push(&whole[at..cut]);
                at = cut;
            }
            parts.push(&whole[at..]);

            let mut buf = SegmentBuf::new(&parts);
            assert_eq!(buf.remaining(), 300);
            assert_eq!(buf.peek::<5>().unwrap(), whole[..5]);
            let mut seen = Vec::new();
            buf.for_each_chunk(|chunk| seen.extend_from_slice(chunk));
            assert_eq!(seen, whole);

            assert_eq!(buf.get_u8(), whole[0]);
            assert_eq!(buf.copy_to_bytes(120), whole[1..121]);
            let mut rest = vec![0u8; 179];
            buf.copy_to_slice(&mut rest);
            assert_eq!(rest, whole[121..]);
            assert!(!buf.has_remaining());
            assert!(buf.chunk().is_empty());
        }
    }

    #[test]
    fn a_slice_is_bounded_on_both_sides() {
        let whole = bytes(64, 4);
        let parts = [&whole[..10], &whole[10..40], &whole[40..]];
        let buf = SegmentBuf::new(&parts);
        let mut middle = buf.slice(5, 45).unwrap();
        assert_eq!(middle.remaining(), 40);
        assert_eq!(middle.copy_to_bytes(40), whole[5..45]);
        assert_eq!(buf.slice(64, 64).unwrap().remaining(), 0);
        assert!(buf.slice(0, 65).is_none());
        assert!(buf.slice(9, 8).is_none());
        assert!(buf.peek::<65>().is_none());
        assert!(middle.peek::<1>().is_none());
    }

    #[test]
    fn a_large_field_is_read_into_an_aligned_buffer_of_its_own() {
        let whole = bytes(3 * SHARED_MIN, 5);
        let parts = [
            &whole[..7],
            &whole[7..SHARED_MIN + 100],
            &whole[SHARED_MIN + 100..],
        ];
        let mut buf = SegmentBuf::new(&parts);
        buf.advance(3);
        let small = buf.copy_to_bytes(SHARED_MIN - 1);
        assert_eq!(small, whole[3..SHARED_MIN + 2]);
        let large = buf.copy_to_bytes(SHARED_MIN);
        assert_eq!(large, whole[SHARED_MIN + 2..2 * SHARED_MIN + 2]);
        assert_eq!(large.as_ptr().addr() % ALIGN, 0);
        assert_eq!(buf.remaining(), SHARED_MIN - 2);
    }
}
