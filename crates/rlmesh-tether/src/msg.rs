//! The errors and receivers every message shares. Lengths are exact;
//! reserved bits must be zero.

/// Why a frame's payload isn't a valid message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsgError {
    /// An unknown `type`.
    UnknownType,
    /// A message without the magic.
    Magic,
    /// A message of another protocol version (checked before its length).
    Version(u8),
    /// Not the message's exact length.
    Length,
    /// A reserved bit is set.
    Reserved,
    /// A field out of range (a name or address too long, too many addresses).
    Range,
    /// A message type that travels the other way: the computer hearing its
    /// own messages (an echoing adapter), or a board hearing a board one.
    Direction,
    /// A name isn't UTF-8.
    Utf8,
}

/// Which end is receiving: it decides which message types are valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receiver {
    /// The computer: accepts board → computer types (below 0x80).
    Bridge,
    /// The board: accepts computer → board types (0x80 and up).
    Board,
}
