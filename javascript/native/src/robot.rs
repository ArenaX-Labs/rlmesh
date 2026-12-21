use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::{BigInt, Either, Uint8Array};
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh_session::edge::{Due, Rejection, Robot};
use rlmesh_session::sdk::{self, EmbeddedHost};
use rlmesh_session::wire::{Encoding, ParticipantId, ReasonCode};

use crate::errors::{exception, invalid, session_err};
use crate::health::{
    EdgeClockRefusal, EdgeStats, ModeCount, RejectionCount, SessionHealth, read_health,
};
use crate::values::{PartInfo, TensorData, part_info, tensor_out};
use crate::{ns, place, seq, timeout};

#[napi(object)]
pub struct InputSeqs {
    pub path: String,
    pub seq_first: i64,
    pub seq_last: i64,
}

#[napi(object)]
pub struct Handover {
    pub group: String,
    pub from: String,
    pub to: String,
}

#[napi(object)]
pub struct DueTick {
    pub path: String,
    pub mode: String,
    pub fields: Option<Vec<TensorData>>,
    pub safe: Option<String>,
    pub handover: Option<Handover>,
    pub lease_token: Option<BigInt>,
    pub chunk_seq: Option<i64>,
    pub index: Option<u32>,
    pub received_ns: Option<BigInt>,
    pub slot_ns: Option<BigInt>,
    pub based_on: Vec<InputSeqs>,
}

fn due_tick(robot: &Robot, due: Due) -> Result<DueTick> {
    let fields = sdk::due_fields(robot, &due)
        .map_err(exception)?
        .map(|fields| {
            fields
                .into_iter()
                .map(|(name, tensor)| tensor_out(Some(name), tensor))
                .collect()
        });
    let based_on = sdk::due_based_on(robot, &due)
        .into_iter()
        .map(|(path, first, last)| InputSeqs {
            path,
            seq_first: seq(first),
            seq_last: seq(last),
        })
        .collect();
    let Due {
        path,
        mode,
        action,
        safe,
        handover,
    } = due;
    let chunk = action.as_ref().map(|a| &a.chunk);
    Ok(DueTick {
        mode: sdk::mode_name(mode).to_string(),
        fields,
        safe: safe.map(|s| s.to_string()),
        handover: handover.map(|h| Handover {
            group: h.group,
            from: h.from,
            to: h.to,
        }),
        lease_token: chunk.map(|c| BigInt::from(c.lease_token.0)),
        chunk_seq: chunk.map(|c| seq(c.seq)),
        index: action.as_ref().map(|a| a.index),
        received_ns: chunk.map(|c| BigInt::from(c.receive_ns)),
        slot_ns: action.as_ref().map(|a| BigInt::from(a.slot_ns)),
        based_on,
        path,
    })
}

#[napi]
pub struct NativeRobot {
    name: String,
    robot: sdk::RobotSlot,
    keeper: Mutex<Option<tokio::task::JoinHandle<()>>>,
    encoder: Mutex<Option<Encoder>>,
    session: EmbeddedHost,
}

type Frame = (String, i64, Vec<u8>);

/// The robot's JPEG encoder thread. A JPEG part's `offer` encodes on the caller's thread (2 ms for 640x480,
/// 6 ms for 1280x720), which in Node is the JS thread every loop shares; frames queue to one thread instead, in order.
struct Encoder {
    frames: SyncSender<Frame>,
    thread: std::thread::JoinHandle<()>,
}

impl Encoder {
    const QUEUE: usize = 2;

    fn start(slot: sdk::RobotSlot) -> std::io::Result<Self> {
        let (frames, queued) = mpsc::sync_channel::<Frame>(Self::QUEUE);
        let thread = std::thread::Builder::new()
            .name("rlmesh-encoder".into())
            .spawn(move || {
                for (path, capture, pixels) in queued {
                    let Some(robot) = slot.lock().ok().and_then(|r| r.clone()) else {
                        break;
                    };
                    let _ = robot.publish(&path, capture, &[pixels.as_slice()]);
                }
            })?;
        Ok(Self { frames, thread })
    }
}

/// Attaches as `name` (the robot's participant id) to the session
/// `address` names, placed by the hosting rule, declares `robot_json` (the
/// authored map) and starts its publishers and edges. When the host drops it
/// (a network gap past its presence grace) it joins again on its own.
#[napi]
pub async fn connect_robot(
    address: String,
    name: String,
    robot_json: String,
    timeout_s: f64,
) -> Result<NativeRobot> {
    let wait = timeout(timeout_s)?;
    let session = place(&address).await?;
    let address = session.address().clone();
    let robot = sdk::connect_robot(&address, &name, &robot_json, wait)
        .await
        .map_err(|err| match err {
            rlmesh_session::edge::EdgeError::Session(err) => session_err(err),
            other => exception(other.to_string()),
        })?;
    let slot: sdk::RobotSlot = Arc::new(Mutex::new(Some(Arc::new(robot))));
    let keeper = sdk::keep_joined(slot.clone(), address, name.clone(), robot_json);
    Ok(NativeRobot {
        name,
        robot: slot,
        keeper: Mutex::new(Some(keeper)),
        encoder: Mutex::new(None),
        session,
    })
}

impl NativeRobot {
    fn robot(&self) -> Result<Arc<Robot>> {
        self.robot
            .lock()
            .ok()
            .and_then(|r| r.clone())
            .ok_or_else(|| exception(format!("robot {} is closed", self.name)))
    }
}

#[napi]
impl NativeRobot {
    #[napi(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    /// The robot's participant address, `{ip}:{port}[/{session}]#{key}/{name}`:
    /// its host's real port, and its key (a credential).
    #[napi(getter)]
    pub fn address(&self) -> String {
        self.session.address().participant_invite(&self.name)
    }

    #[napi]
    pub fn parts(&self) -> Result<Vec<PartInfo>> {
        Ok(self.robot()?.parts().iter().map(part_info).collect())
    }

    /// Publishes one sample of `path` from its fields in declaration order
    /// (packed bytes; a string for text), captured at `capture_ns` (now by
    /// default). The values are copied before this returns. Returns the
    /// sample's seq, or `null` when coalesced or handed to the image
    /// encoder (a JPEG part's frame is encoded off the JS thread).
    #[napi]
    pub fn publish(
        &self,
        path: String,
        fields: Vec<Either<String, Uint8Array>>,
        capture_ns: Option<BigInt>,
    ) -> Result<Option<i64>> {
        let robot = self.robot()?;
        let mut owned: Vec<Vec<u8>> = fields
            .into_iter()
            .map(|field| match field {
                Either::A(text) => text.into_bytes(),
                Either::B(bytes) => bytes.to_vec(),
            })
            .collect();
        let capture = match capture_ns {
            Some(at) => ns(&at, "captureNs")?,
            None => robot.participant().clock().now_ns(),
        };
        if let Some(part) = robot.part(&path)
            && matches!(part.encoding, Encoding::Jpeg { .. })
            && let [pixels] = owned.as_mut_slice()
        {
            let expected: u64 = part
                .fields
                .iter()
                .flat_map(|f| &f.shape)
                .map(|d| u64::from(*d))
                .product();
            if u64::try_from(pixels.len()).ok() != Some(expected) {
                return Err(invalid(format!(
                    "{path}: frame is {} bytes, not {expected}",
                    pixels.len()
                )));
            }
            let frame = (path, capture, std::mem::take(pixels));
            let mut encoder = self.encoder.lock().map_err(|_| exception("poisoned"))?;
            if encoder.is_none() {
                *encoder =
                    Some(Encoder::start(self.robot.clone()).map_err(|e| exception(e.to_string()))?);
            }
            if let Some(encoder) = encoder.as_ref() {
                let _ = encoder.frames.try_send(frame);
            }
            return Ok(None);
        }
        let sent = sdk::publish(robot.published(), &path, capture, owned).map_err(session_err)?;
        Ok(sent.map(seq))
    }

    /// Publishes one frame of the camera `path` already encoded as JPEG,
    /// sent as it is: for a part declared `encoding: jpeg`, at its declared
    /// size. Captured at `capture_ns` (now by default); copied before this
    /// returns.
    #[napi]
    pub fn publish_jpeg(
        &self,
        path: String,
        jpeg: Uint8Array,
        capture_ns: Option<BigInt>,
    ) -> Result<()> {
        let robot = self.robot()?;
        let capture = match capture_ns {
            Some(at) => ns(&at, "captureNs")?,
            None => robot.participant().clock().now_ns(),
        };
        robot
            .published()
            .publish_jpeg(&path, capture, bytes::Bytes::copy_from_slice(&jpeg))
            .map_err(session_err)
    }

    /// One control tick of the edge serving `path` and its command group:
    /// what to dispatch now, or `null`. Call it once per tick per group.
    #[napi]
    pub fn due(&self, path: String) -> Result<Option<DueTick>> {
        let robot = self.robot()?;
        let due = robot.due(&path).map_err(session_err)?;
        due.map(|due| due_tick(&robot, due)).transpose()
    }

    /// The robot switched control modes after a handover of `path`'s group:
    /// the group may dispatch again.
    #[napi]
    pub fn handover_done(&self, path: String) -> Result<()> {
        self.robot()?.handover_done(&path).map_err(session_err)
    }

    #[napi]
    pub async fn arm(&self) -> Result<()> {
        let robot = self.robot()?;
        robot.participant().arm().await.map_err(session_err)?;
        Ok(())
    }

    /// Lets `robot`, stopped on its own, take leases again, in a session
    /// already armed.
    #[napi]
    pub async fn rearm(&self, robot: String) -> Result<()> {
        let id = ParticipantId::new(robot).map_err(|e| invalid(e.to_string()))?;
        let handle = self.robot()?;
        handle.participant().rearm(&id).await.map_err(session_err)?;
        Ok(())
    }

    #[napi]
    pub async fn disarm(&self) -> Result<()> {
        let robot = self.robot()?;
        robot.participant().disarm().await.map_err(session_err)?;
        Ok(())
    }

    /// The session's live link health as the host last published it (once
    /// a second); with `wait`, the next publication. The first call
    /// subscribes and waits for one.
    #[napi]
    pub async fn health(&self, wait: bool, timeout_s: f64) -> Result<SessionHealth> {
        let robot = self.robot()?;
        read_health(robot.participant(), wait, timeout_s).await
    }

    /// Asks the host to keep its recent recording as an incident named
    /// `label`.
    #[napi]
    pub async fn keep(&self, label: String) -> Result<()> {
        let robot = self.robot()?;
        robot.participant().keep(&label).await.map_err(session_err)
    }

    /// Emergency stop, latched locally with no network (any thread): the
    /// next `due` purges every queue and returns `estop`, and the host is
    /// told in the background. Latched until `clearEstop`, then disarm and
    /// arm.
    #[napi]
    pub fn estop(&self, reason: String) -> Result<()> {
        self.robot()?.estop(reason);
        Ok(())
    }

    /// Clears the local e-stop latch and tells the host `Clear` (after any
    /// unsent e-stop): the session stays ESTOP, unlatched, until disarm and
    /// arm.
    #[napi]
    pub fn clear_estop(&self) -> Result<()> {
        self.robot()?.clear_estop();
        Ok(())
    }

    /// Tells the host the robot fell back on its own account (a device
    /// watchdog fired): the host ends its leases and holds it until `rearm`.
    /// Never blocks.
    #[napi]
    pub fn report_safe(&self, reason: String) -> Result<()> {
        let robot = self.robot()?;
        let participant = robot.participant();
        participant.report_safe(
            participant.authority_view().epoch(),
            ReasonCode::DeviceWatchdog,
            reason,
        );
        Ok(())
    }

    #[napi(getter)]
    pub fn mode(&self) -> Result<String> {
        Ok(self
            .robot()?
            .participant()
            .authority()
            .map_or_else(|| "disarmed".into(), |v| v.mode.to_string().to_lowercase()))
    }

    #[napi(getter)]
    pub fn mode_reason(&self) -> Result<String> {
        Ok(sdk::reason_name(
            self.robot()?
                .participant()
                .authority_view()
                .with(|v| v.map_or(ReasonCode::Unspecified, |v| v.mode_reason.code)),
        ))
    }

    #[napi]
    pub fn now_ns(&self) -> Result<BigInt> {
        Ok(BigInt::from(self.robot()?.participant().clock().now_ns()))
    }

    #[napi]
    pub fn edge_stats(&self, path: String) -> Result<EdgeStats> {
        let robot = self.robot()?;
        let stats = robot.edge_stats(&path).map_err(session_err)?;
        let count = |n: u64| seq(n);
        let clock_refused = stats.clock_refused.as_ref().map(|r| {
            let part = robot.path_of(r.channel).unwrap_or(&path);
            EdgeClockRefusal {
                part: part.to_string(),
                participant: r.participant.to_string(),
                error_ms: r.error_ns as f64 * 1e-6,
                bound_ms: r.bound_ns as f64 * 1e-6,
                message: r.explain(robot.participant().id(), part),
            }
        });
        let timing = robot
            .part(&path)
            .and_then(|part| stats.timing(part.channel).copied())
            .unwrap_or_default();
        Ok(EdgeStats {
            accepted: count(stats.accepted),
            rejected: count(stats.rejected_total()),
            rejected_by: Rejection::ALL
                .into_iter()
                .filter(|r| stats.rejected(*r) > 0)
                .map(|r| RejectionCount {
                    reason: sdk::rejection_name(r),
                    count: count(stats.rejected(r)),
                })
                .collect(),
            clock_refused,
            clamped: count(stats.clamped),
            handovers: count(stats.handovers),
            safe_reports: count(stats.safe_reports),
            modes: sdk::EDGE_MODES
                .into_iter()
                .map(|mode| {
                    let m = stats.mode(mode);
                    ModeCount {
                        mode: sdk::mode_name(mode).to_string(),
                        ticks: count(m.ticks),
                        entries: count(m.entries),
                    }
                })
                .collect(),
            received: count(timing.received),
            lost: i64::from(timing.lost),
            late_ms: timing.late_ms.to_vec(),
            late_max_ms: f64::from(timing.late_max_us) * 1e-3,
            gap_max_ms: f64::from(timing.gap_max_us) * 1e-3,
        })
    }

    /// Detaches: the edges and publishers go, the host drops the parts, and
    /// a session hosted here stops.
    #[napi]
    pub async fn close(&self) -> Result<()> {
        if let Some(keeper) = self.keeper.lock().ok().and_then(|mut k| k.take()) {
            keeper.abort();
        }
        // The encoder finishes its queued frames and lets go of the robot.
        let encoder = self.encoder.lock().map(|mut e| e.take()).unwrap_or(None);
        if let Some(Encoder { frames, thread }) = encoder {
            drop(frames);
            let _ = tokio::task::spawn_blocking(move || thread.join()).await;
        }
        let taken = self.robot.lock().map(|mut r| r.take()).unwrap_or(None);
        let detached = match taken {
            Some(robot) => sdk::close_robot(robot).await.map_err(session_err),
            None => Ok(()),
        };
        // A session hosted here stops even when detaching failed.
        let stopped = self.session.close().await.map_err(session_err);
        detached.and(stopped)
    }
}
