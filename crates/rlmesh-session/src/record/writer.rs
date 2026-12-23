//! The writer thread: queued messages into one MCAP file or rolling segments.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc;

use crate::record::capture::{Entry, Metadata, Topic, TopicKey, Tx, ns};
use crate::record::rolling::RollingSink;
use crate::record::{RECORDING_FORMAT, RECORDING_METADATA, RecordError, RecordStats};
use crate::wire::codec;

pub(super) fn write_loop(
    mut sink: Sink,
    rx: &mpsc::Receiver<Entry>,
    queue: &Tx,
) -> Result<RecordStats, RecordError> {
    let mut stats = RecordStats::default();
    let mut metadata = Metadata::new();
    let mut authority_seen = false;
    let mut last: BTreeMap<String, (i64, i64)> = BTreeMap::new();
    while let Ok(entry) = rx.recv() {
        match entry {
            Entry::Message {
                topic,
                log_time,
                publish_time,
                sequence,
                data,
            } => {
                queue.queued.fetch_sub(data.len(), Ordering::Relaxed);
                authority_seen |= topic.key == TopicKey::Authority;
                if !authority_seen {
                    continue;
                }
                let (log_time, publish_time) = match last.get_mut(&topic.name) {
                    Some(prev) => {
                        *prev = (log_time.max(prev.0), publish_time.max(prev.1));
                        *prev
                    }
                    None => *last
                        .entry(topic.name.clone())
                        .or_insert((log_time, publish_time)),
                };
                let message = Message {
                    topic,
                    log_time,
                    publish_time,
                    sequence,
                    data,
                };
                match &mut sink {
                    Sink::File(segment) => segment.write(&message, &mut stats)?,
                    Sink::Rolling(rolling) => rolling.write(message, &mut stats),
                }
            }
            Entry::Incident { label, log_time } => {
                if let Sink::Rolling(rolling) = &mut sink {
                    rolling.incident(label, log_time);
                }
            }
            Entry::Finish { metadata: m } => {
                metadata = m;
                break;
            }
        }
    }
    stats.overflow_drops = queue.dropped.load(Ordering::Relaxed);
    match sink {
        Sink::File(segment) => segment.finish(&metadata, &mut stats)?,
        Sink::Rolling(rolling) => {
            if let Some(segment) = rolling.current {
                segment.finish(&metadata, &mut stats)?;
            }
        }
    }
    Ok(stats)
}

pub(super) enum Sink {
    File(Box<Segment>),
    Rolling(Box<RollingSink>),
}

pub(super) struct Message {
    pub(super) topic: Arc<Topic>,
    pub(super) log_time: i64,
    publish_time: i64,
    sequence: u64,
    data: Vec<u8>,
}

pub(super) struct Segment {
    writer: mcap::Writer<BufWriter<File>>,
    path: PathBuf,
    pub(super) started: i64,
    schemas: BTreeMap<&'static str, u16>,
    /// MCAP channel and its newest log time, by topic.
    channels: BTreeMap<TopicKey, (u16, u64)>,
    /// The first message's log time: none is written before it, so the
    /// snapshot a segment opens with reads back first. (A sample's log time
    /// is its receipt, which can precede the stamp the recorder's own
    /// snapshot subscriber gives the snapshot that declared its part.)
    floor: Option<u64>,
}

impl Segment {
    pub(super) fn create(path: &Path, started: i64) -> Result<Self, RecordError> {
        let file = File::create(path).map_err(|source| RecordError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut writer = mcap::WriteOptions::new()
            .compression(Some(mcap::Compression::Zstd))
            .compression_level(1)
            .profile("rlmesh")
            .library(concat!("rlmesh-session ", env!("CARGO_PKG_VERSION")))
            .create(BufWriter::new(file))?;
        writer.write_metadata(&mcap::records::Metadata {
            name: RECORDING_METADATA.into(),
            metadata: BTreeMap::from([
                ("format".to_string(), RECORDING_FORMAT.to_string()),
                (
                    "protocol_generation".to_string(),
                    crate::wire::version::GENERATION.to_string(),
                ),
                (
                    "protocol_minor".to_string(),
                    crate::wire::version::PROTOCOL_MINOR.to_string(),
                ),
            ]),
        })?;
        Ok(Self {
            writer,
            path: path.to_path_buf(),
            started,
            schemas: BTreeMap::new(),
            channels: BTreeMap::new(),
            floor: None,
        })
    }

    pub(super) fn write(
        &mut self,
        m: &Message,
        stats: &mut RecordStats,
    ) -> Result<(), RecordError> {
        let (channel_id, last_log) = match self.channels.get(&m.topic.key) {
            Some(c) => *c,
            None => {
                let schema_id = match self.schemas.get(m.topic.schema) {
                    Some(id) => *id,
                    None => {
                        let id = self.writer.add_schema(
                            m.topic.schema,
                            "protobuf",
                            codec::FILE_DESCRIPTOR_SET,
                        )?;
                        self.schemas.insert(m.topic.schema, id);
                        id
                    }
                };
                let id = self.writer.add_channel(
                    schema_id,
                    &m.topic.name,
                    "protobuf",
                    &m.topic.metadata,
                )?;
                stats.channels += 1;
                (id, 0)
            }
        };
        let mut log_time = ns(m.log_time);
        let floor = *self.floor.get_or_insert(log_time);
        if log_time < last_log.max(floor) {
            log_time = last_log.max(floor);
            stats.log_time_clamped += 1;
        }
        self.channels.insert(m.topic.key, (channel_id, log_time));
        self.writer.write_to_known_channel(
            &mcap::records::MessageHeader {
                channel_id,
                sequence: u32::try_from(m.sequence & u64::from(u32::MAX)).unwrap_or(0),
                log_time,
                publish_time: ns(m.publish_time),
            },
            &m.data,
        )?;
        stats.messages += 1;
        stats.bytes += m.data.len() as u64;
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        metadata: &Metadata,
        stats: &mut RecordStats,
    ) -> Result<(), RecordError> {
        for (name, metadata) in metadata {
            self.writer.write_metadata(&mcap::records::Metadata {
                name: name.clone(),
                metadata: metadata.clone(),
            })?;
        }
        self.writer.finish()?;
        stats.segments += 1;
        stats.path = self.path;
        Ok(())
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::os::fd::AsRawFd;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::record::Rolling;
    use crate::wire::{Health, SessionId};

    #[allow(unsafe_code)]
    fn on_a_full_disk(dir: &Path) -> Segment {
        let path = dir.canonicalize().expect("dir").join("full.mcap");
        let segment = Segment::create(&path, 0).expect("opens");
        let fd = std::fs::read_dir("/proc/self/fd")
            .expect("descriptors")
            .flatten()
            .find(|fd| std::fs::read_link(fd.path()).is_ok_and(|open| open == path))
            .and_then(|fd| fd.file_name().to_str()?.parse().ok())
            .expect("the segment's descriptor");
        let full = File::options()
            .write(true)
            .open("/dev/full")
            .expect("/dev/full");
        // SAFETY: `fd` is the open descriptor the segment holds.
        assert_eq!(unsafe { libc::dup2(full.as_raw_fd(), fd) }, fd);
        segment
    }

    #[test]
    fn rolling_capture_goes_on_after_a_segment_that_cannot_be_finished() {
        const SECOND: i64 = 1_000_000_000;
        let dir = tempfile::tempdir().expect("tempdir");
        let session = SessionId::new();
        let mut rolling = Rolling::new(dir.path());
        rolling.segment = Duration::from_secs(1);
        rolling.min_free_bytes = 0;
        let health = Arc::new(Mutex::new(Vec::new()));
        let reported = health.clone();
        let mut sink = RollingSink {
            dir: rolling.session_dir(session),
            rolling,
            session,
            report: Box::new(move |health| reported.lock().expect("health").push(health)),
            current: Some(on_a_full_disk(dir.path())),
            retry_at: i64::MIN,
            authority: None,
            paused: false,
            keeping: Vec::new(),
        };
        let topic = Arc::new(Topic {
            key: TopicKey::Authority,
            name: "/_session/authority".into(),
            schema: codec::schema::AUTHORITY_STATE,
            metadata: BTreeMap::new(),
        });
        let mut stats = RecordStats::default();
        for (log_time, reports) in [
            (SECOND, &[Health::Degraded][..]),
            (2 * SECOND - 1, &[Health::Degraded]),
            (2 * SECOND, &[Health::Degraded, Health::Ok]),
        ] {
            let message = Message {
                topic: topic.clone(),
                log_time,
                publish_time: log_time,
                sequence: 0,
                data: vec![0; 8],
            };
            sink.write(message, &mut stats);
            assert_eq!(*health.lock().expect("health"), reports, "at {log_time}");
        }
        assert_eq!(stats.paused_drops, 2);
        let segment = sink.current.take().expect("records again");
        segment
            .finish(&Metadata::new(), &mut stats)
            .expect("finishes");
        assert_eq!(stats.segments, 1);
    }
}
