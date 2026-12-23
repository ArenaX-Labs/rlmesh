use std::collections::HashMap;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use napi::bindgen_prelude::{BigInt, Either, PromiseRaw, Uint8Array};
use napi::{Env, Result, tokio};
use napi_derive::napi;
use rlmesh_session::SessionError;
use rlmesh_session::edge::{Rejection, Robot};
use rlmesh_session::sdk::{self, EmbeddedHost};
use rlmesh_session::spec::apply::Tensor;
use rlmesh_session::wire::{Encoding, FieldSpec, PartSpec, ParticipantId, ReasonCode};

use crate::errors::{error, failed, invalid, session_err};
use crate::{join_or_host, seconds};

/// How long the host has to answer a cleared e-stop.
const CLEAR_WAIT: Duration = Duration::from_secs(2);

/// Packed values, or a text.
type Bytes = Either<String, Uint8Array>;

#[napi(object)]
pub struct Field {
    pub name: String,
    pub dtype: String,
    pub elements: u32,
}

#[napi(object)]
pub struct FieldValue {
    pub name: String,
    pub dtype: String,
    pub data: Uint8Array,
}

#[napi(object)]
pub struct Due {
    pub path: String,
    pub value: Option<Vec<FieldValue>>,
    pub safe: Option<String>,
    /// The part that has to stop before the next one moves.
    pub handover_from: Option<String>,
}

#[napi(object)]
pub struct EdgeStats {
    pub accepted: i64,
    pub rejected: HashMap<String, i64>,
    pub clock_refused: Option<String>,
    pub clamped: i64,
    pub lost: i64,
    pub late_max_ms: f64,
    pub modes: HashMap<String, i64>,
}

#[napi]
pub struct NativeRobot {
    name: String,
    robot: sdk::RobotSlot,
    /// The safe behaviours its closing left for a loop still asking.
    parting: sdk::Parting,
    /// Joins the session again when the host drops the robot.
    rejoin_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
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
    timeout: f64,
) -> Result<NativeRobot> {
    let wait = seconds(timeout)?;
    let hosted = join_or_host(&address).await?;
    let address = hosted.address().clone();
    let robot = sdk::connect_robot(&address, &name, &robot_json, wait)
        .await
        .map_err(|err| match err {
            rlmesh_session::edge::EdgeError::Session(err) => session_err(err),
            other => failed(other),
        })?;
    let slot: sdk::RobotSlot = Arc::new(Mutex::new(Some(Arc::new(robot))));
    let rejoin_task = sdk::keep_joined(slot.clone(), address, name.clone(), robot_json);
    Ok(NativeRobot {
        name,
        robot: slot,
        parting: sdk::Parting::default(),
        rejoin_task: Mutex::new(Some(rejoin_task)),
        encoder: Mutex::new(None),
        session: hosted,
    })
}

impl NativeRobot {
    fn robot(&self) -> Result<Arc<Robot>> {
        self.robot
            .lock()
            .ok()
            .and_then(|r| r.clone())
            .ok_or_else(|| error("CLOSED", format!("robot {} is closed", self.name)))
    }

    /// Gives a raw frame to the encoder thread, which publishes it. A frame that comes while its queue
    /// is full is dropped.
    fn encode(&self, path: String, capture: i64, frame: Vec<u8>) -> Result<()> {
        let mut encoder = self.encoder.lock().map_err(failed)?;
        let encoder = match &mut *encoder {
            Some(encoder) => encoder,
            none => none.insert(Encoder::start(self.robot.clone()).map_err(failed)?),
        };
        let _ = encoder.frames.try_send((path, capture, frame));
        Ok(())
    }
}

fn capture(robot: &Robot, at: Option<BigInt>) -> Result<i64> {
    match at.map(|at| at.get_i64()) {
        None => Ok(robot.participant().clock().now_ns()),
        Some((ns, true)) => Ok(ns),
        Some(_) => Err(invalid("captureNs: out of range for nanoseconds")),
    }
}

#[napi]
impl NativeRobot {
    /// `{ip}:{port}[/{session}]#{key}/{name}`: its host's real port, and its key (a credential).
    #[napi(getter)]
    pub fn address(&self) -> String {
        self.session.address().participant_invite(&self.name)
    }

    /// Each part's published fields, by path.
    #[napi(getter)]
    pub fn fields(&self) -> Result<HashMap<String, Vec<Field>>> {
        let field = |f: &FieldSpec| Field {
            name: f.name.clone(),
            dtype: f.dtype.name().to_string(),
            elements: f.shape.iter().product(),
        };
        let parts = self.robot()?.parts().to_vec();
        Ok(parts
            .iter()
            .map(|p| (p.path.to_string(), p.fields.iter().map(field).collect()))
            .collect())
    }

    /// Publishes one sample of `path`, its fields in declaration order. Never waits.
    #[napi]
    pub fn publish(
        &self,
        path: String,
        fields: Vec<Bytes>,
        capture_ns: Option<BigInt>,
    ) -> Result<()> {
        let robot = self.robot()?;
        let at = capture(&robot, capture_ns)?;
        let mut fields: Vec<Vec<u8>> = fields
            .into_iter()
            .map(|field| match field {
                Either::A(text) => text.into_bytes(),
                Either::B(bytes) => bytes.to_vec(),
            })
            .collect();
        let is_jpeg = |part: &PartSpec| matches!(part.encoding, Encoding::Jpeg { .. });
        if fields.len() == 1 && robot.part(&path).is_some_and(is_jpeg) {
            return self.encode(path, at, fields.remove(0));
        }
        sdk::publish(robot.published(), &path, at, fields)
            .map(drop)
            .map_err(session_err)
    }

    /// Publishes a frame that is already a JPEG of the part's declared size.
    #[napi]
    pub fn publish_jpeg(
        &self,
        path: String,
        jpeg: Uint8Array,
        capture_ns: Option<BigInt>,
    ) -> Result<()> {
        let robot = self.robot()?;
        let at = capture(&robot, capture_ns)?;
        let jpeg = bytes::Bytes::copy_from_slice(&jpeg);
        robot
            .published()
            .publish_jpeg(&path, at, jpeg)
            .map_err(session_err)
    }

    /// One control tick of the edge serving `path` and its command group. A group a command drove
    /// answers with its safe behaviour first after the robot joined again, and once after `close`.
    #[napi]
    pub fn due(&self, path: String) -> Result<Option<Due>> {
        let robot = self.robot();
        let due = match &robot {
            Ok(robot) => robot.due(&path).map_err(session_err)?,
            Err(_) => self.parting.due(&path),
        };
        let Some(due) = due else {
            return robot.map(|_| None);
        };
        let value = |(name, t): (String, Tensor)| FieldValue {
            name,
            dtype: t.dtype.name().to_string(),
            data: t.data.into(),
        };
        let fields = match &robot {
            Ok(robot) => sdk::due_fields(robot, &due).map_err(failed)?,
            Err(_) => None,
        };
        Ok(Some(Due {
            path: due.path,
            value: fields.map(|fields| fields.into_iter().map(value).collect()),
            safe: due.safe.map(|s| s.to_string()),
            handover_from: due.handover.map(|h| h.from),
        }))
    }

    /// What a control loop has to make safe: the parts whose last command still stands, and in an
    /// e-stop, after `reportsSafe(true)`, each whose `safe` has not worked since.
    #[napi]
    pub fn standing(&self) -> Vec<String> {
        self.robot()
            .map_or_else(|_| self.parting.standing(), |robot| robot.standing())
    }

    /// A control loop begins or ends that says with `madeSafe` whether each part's `safe` worked,
    /// which an e-stop then waits for.
    #[napi]
    pub fn reports_safe(&self, reports: bool) {
        if let Some(robot) = &*sdk::current(&self.robot) {
            robot.reports_safe(reports);
        }
    }

    /// What a control loop has to make safe as it begins and as it ends: `standing`, also for an
    /// e-stop that no `due` has seen yet, and what this robot left unsafe before it was back.
    #[napi]
    pub fn owed(&self) -> Vec<String> {
        self.robot()
            .map_or_else(|_| self.parting.standing(), |robot| robot.owed())
    }

    /// The `safe` of `path` returned: it `worked`, or the part may still move. Nothing on a closed
    /// robot.
    #[napi]
    pub fn made_safe(&self, path: String, worked: bool) -> Result<()> {
        let robot = sdk::current(&self.robot);
        robot.as_ref().map_or(Ok(()), |robot| {
            robot.made_safe(&path, worked).map_err(session_err)
        })
    }

    /// The robot switched control modes after a handover: the group may dispatch again. Nothing on
    /// a closed robot.
    #[napi]
    pub fn handover_done(&self, path: String) -> Result<()> {
        self.robot().map_or(Ok(()), |robot| {
            robot.handover_done(&path).map_err(session_err)
        })
    }

    /// Asks the host for `arm`, `disarm`, `rearm` (of the robot `arg`) or `keep` (labelled `arg`).
    #[napi]
    pub async fn ask(&self, verb: String, arg: String) -> Result<()> {
        let robot = self.robot()?;
        let host = robot.participant();
        match verb.as_str() {
            "arm" => host.arm().await.map(drop),
            "disarm" => host.disarm().await.map(drop),
            "keep" => host.keep(&arg).await,
            _ => {
                let id = ParticipantId::new(arg).map_err(invalid)?;
                host.rearm(&id).await.map(drop)
            }
        }
        .map_err(session_err)
    }

    /// Latches a local e-stop with no network: the next `due` returns `estop`.
    #[napi]
    pub fn estop(&self, reason: String) -> Result<()> {
        self.robot()?.estop(reason);
        Ok(())
    }

    /// Clears the local latch before it returns, so an `estop` after it stands. The promise is the
    /// host's answer.
    #[napi]
    pub fn clear_estop<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        let answer = self.robot()?.clear_estop();
        env.spawn_future(async move {
            match tokio::time::timeout(CLEAR_WAIT, answer.wait()).await {
                Err(_) | Ok(Err(SessionError::Closed)) => Err(error(
                    "TIMEOUT",
                    "the host did not answer: this robot's own e-stop is cleared, the session's may not be",
                )),
                Ok(answer) => answer.map_err(session_err),
            }
        })
    }

    /// Tells the host this robot stopped on its own: it is held until `rearm`.
    #[napi]
    pub fn report_safe(&self, reason: String) -> Result<()> {
        let robot = self.robot()?;
        let host = robot.participant();
        host.report_safe(
            host.authority_view().epoch(),
            ReasonCode::DeviceWatchdog,
            reason,
        );
        Ok(())
    }

    /// The session's mode and why, as its host last published them.
    #[napi(getter)]
    pub fn mode(&self) -> Result<Vec<String>> {
        let view = self.robot()?.participant().authority();
        Ok(view.map_or_else(
            || vec!["disarmed".into(), "unspecified".into()],
            |v| {
                vec![
                    v.mode.to_string().to_lowercase(),
                    sdk::reason_name(v.mode_reason.code),
                ]
            },
        ))
    }

    #[napi]
    pub fn edge_stats(&self, path: String) -> Result<EdgeStats> {
        let robot = self.robot()?;
        let stats = robot.edge_stats(&path).map_err(session_err)?;
        let timing = robot
            .part(&path)
            .and_then(|part| stats.timing(part.channel).copied())
            .unwrap_or_default();
        Ok(EdgeStats {
            accepted: stats.accepted as i64,
            rejected: Rejection::ALL
                .into_iter()
                .filter(|r| stats.rejected(*r) > 0)
                .map(|r| (sdk::rejection_name(r), stats.rejected(r) as i64))
                .collect(),
            clock_refused: stats.clock_refused.as_ref().map(|r| {
                r.explain(
                    robot.participant().id(),
                    robot.path_of(r.channel).unwrap_or(&path),
                )
            }),
            clamped: stats.clamped as i64,
            lost: i64::from(timing.lost),
            late_max_ms: f64::from(timing.late_max_us) * 1e-3,
            modes: sdk::EDGE_MODES
                .into_iter()
                .map(|mode| {
                    (
                        sdk::mode_name(mode).to_string(),
                        stats.mode(mode).ticks as i64,
                    )
                })
                .collect(),
        })
    }

    /// Detaches: the edges and publishers go, the host drops the parts, and
    /// a session hosted here stops.
    #[napi]
    pub async fn close(&self) -> Result<()> {
        if let Some(task) = self.rejoin_task.lock().ok().and_then(|mut t| t.take()) {
            // Until it has ended it may still hold the robot, which then would not detach.
            task.abort();
            let _ = task.await;
        }
        // The encoder finishes its queued frames and lets go of the robot.
        let encoder = self.encoder.lock().map(|mut e| e.take()).unwrap_or(None);
        if let Some(Encoder { frames, thread }) = encoder {
            drop(frames);
            let _ = tokio::task::spawn_blocking(move || thread.join()).await;
        }
        let taken = self.parting.close(&self.robot);
        let detached = match taken {
            Some(robot) => sdk::close_robot(robot).await.map_err(session_err),
            None => Ok(()),
        };
        // A session hosted here stops even when detaching failed.
        let stopped = self.session.close().await.map_err(session_err);
        detached.and(stopped)
    }
}
