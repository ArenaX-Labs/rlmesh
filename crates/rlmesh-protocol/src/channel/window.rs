//! A connection's completed requests and their replies, kept for a retry: bounded by count
//! and by bytes, the oldest completed first out.

use alloc::collections::VecDeque;

use super::Plain;
use crate::crypto::Kind;
use crate::prelude::*;

/// One reply as sent: its kind and its encoded `ChannelReply`, sealed again for each send.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Stored {
    pub(super) kind: Kind,
    pub(super) plain: Plain,
}

#[derive(Debug)]
pub(super) struct ReplyWindow {
    max: usize,
    max_bytes: usize,
    bytes: usize,
    entries: VecDeque<(u64, Vec<Stored>)>,
}

fn size(replies: &[Stored]) -> usize {
    replies.iter().map(|r| r.plain.len()).sum()
}

impl ReplyWindow {
    pub(super) fn new(max: usize, max_bytes: usize) -> Self {
        Self {
            max,
            max_bytes,
            bytes: 0,
            entries: VecDeque::new(),
        }
    }

    pub(super) fn get(&self, request_id: u64) -> Option<&[Stored]> {
        self.entries
            .iter()
            .find(|(id, _)| *id == request_id)
            .map(|(_, replies)| replies.as_slice())
    }

    /// Keeps `replies`, or an empty entry (completed, its replies not kept) when they alone
    /// are over the byte bound, dropping the oldest entries until both bounds hold.
    pub(super) fn insert(&mut self, request_id: u64, mut replies: Vec<Stored>) {
        if self.max == 0 {
            return;
        }
        let mut bytes = size(&replies);
        if bytes > self.max_bytes {
            replies = Vec::new();
            bytes = 0;
        }
        while self.entries.len() >= self.max || self.bytes + bytes > self.max_bytes {
            let Some((_, old)) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= size(&old);
        }
        self.bytes += bytes;
        self.entries.push_back((request_id, replies));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(len: usize) -> Vec<Stored> {
        let mut plain = Plain::new(crate::wire::codec::ChannelMessage::reply(
            &crate::wire::channel::ChannelReply {
                request_id: 1,
                result: Ok(None),
                index: 0,
                last: true,
                sent_ns: 0,
            },
        ));
        plain.len = len;
        vec![Stored {
            kind: Kind::ChannelReply,
            plain,
        }]
    }

    #[test]
    fn the_oldest_request_goes_when_the_count_is_reached() {
        let mut window = ReplyWindow::new(2, 100);
        for id in 1..=3 {
            window.insert(id, reply(1));
        }
        assert!(window.get(1).is_none());
        assert!(window.get(2).is_some() && window.get(3).is_some());
    }

    #[test]
    fn the_oldest_requests_go_until_the_bytes_fit() {
        let mut window = ReplyWindow::new(8, 10);
        window.insert(1, reply(4));
        window.insert(2, reply(4));
        window.insert(3, reply(5));
        assert!(window.get(1).is_none());
        assert!(window.get(2).is_some());
        assert_eq!(window.get(3), Some(reply(5).as_slice()));
        assert_eq!(window.bytes, 9);
    }

    #[test]
    fn replies_over_the_byte_bound_are_not_kept_but_still_take_their_place() {
        let mut window = ReplyWindow::new(1, 10);
        window.insert(1, reply(4));
        window.insert(2, reply(11));
        assert!(window.get(1).is_none());
        assert_eq!(window.get(2), Some(&[][..]));
        assert_eq!(window.bytes, 0);
    }
}
