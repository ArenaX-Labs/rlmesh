use super::{EpisodeRecord, MediaRef, RecorderCaptureOptions, State, lock, os};
use crate::lock::Mutex;
use crate::value::repr::{py_repr, py_str};
use crate::{
    EpisodeResult, Error, Flow, Result, RunContext, RunHooks, RunResult, StepEvent, Value,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};

pub(super) fn sanitize(part: &str) -> String {
    let mut out = String::new();
    let mut unsafe_run = false;
    for c in part.chars() {
        if c.is_ascii_alphanumeric() || "._-".contains(c) {
            out.push(c);
            unsafe_run = false;
        } else if !unsafe_run {
            out.push('_');
            unsafe_run = true;
        }
    }
    let out = out.trim_matches(['.', '_', '-']);
    if out.is_empty() {
        "unnamed".into()
    } else {
        out.into()
    }
}
/// The highest number an episode's folder under `root` has; 0 for none.
fn last_episode(root: &Path) -> u32 {
    std::fs::read_dir(root.join("episodes"))
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let name = entry.ok()?.file_name();
            name.to_str()?.strip_prefix("ep")?.parse().ok()
        })
        .max()
        .unwrap_or(0)
}
fn warn(message: impl Into<String>) {
    let _ = crate::warnings::warn(crate::WarningCategory::UserWarning, message);
}
struct Camera {
    writer: super::video::VideoWriter,
    staged: PathBuf,
    rel: String,
}
pub(super) struct Capture {
    state: Arc<Mutex<State>>,
    index: usize,
    prefix: String,
    options: RecorderCaptureOptions,
    context: Option<Arc<dyn RunContext>>,
    explicit_context: bool,
    cameras: Option<Vec<String>>,
    explicit: bool,
    render_camera: Option<String>,
    writers: BTreeMap<String, Camera>,
    disabled: BTreeSet<String>,
    captured: BTreeSet<String>,
    first_index: i64,
    video_paths: BTreeMap<i64, String>,
    tap: Option<super::ArtifactTap>,
    render_warned: bool,
}
impl Capture {
    pub(super) fn new(
        state: Arc<Mutex<State>>,
        index: usize,
        prefix: String,
        options: RecorderCaptureOptions,
        tap: Option<super::ArtifactTap>,
    ) -> Self {
        Self {
            tap,
            state,
            index,
            prefix,
            context: options.binding.clone(),
            explicit_context: options.binding.is_some(),
            cameras: options.cameras.clone(),
            explicit: options.cameras.is_some(),
            render_camera: options.cameras.as_ref().map(|_| "render".into()),
            writers: BTreeMap::new(),
            disabled: BTreeSet::new(),
            captured: BTreeSet::new(),
            first_index: 0,
            video_paths: BTreeMap::new(),
            render_warned: false,
            options,
        }
    }
    fn sources(&mut self) {
        if self.cameras.is_some() {
            return;
        }
        let sources = self
            .context
            .as_ref()
            .and_then(|ctx| ctx.frame_sources().ok());
        self.render_camera = sources.as_ref().and_then(|s| s.render_label.clone());
        let cameras = sources.map(|s| s.labels()).unwrap_or_default();
        if cameras.is_empty() {
            warn(
                "recorder: no render() or image roles discovered from the session; recording metrics only",
            );
        }
        self.cameras = Some(cameras);
    }
    fn read(&mut self, event: &StepEvent, camera: &str) -> Option<crate::view::Frame> {
        if Some(camera) == self.render_camera.as_deref() {
            if self.explicit
                && let Some(frame) = crate::view::read_frame(&event.read, camera)
            {
                return Some(frame);
            }
            let ctx = Arc::clone(self.context.as_ref()?);
            let mut sources = ctx.frame_sources().ok()?;
            let rendered = sources.render.as_mut()?.call();
            drop(sources);
            let frame = match rendered {
                Ok(frame) => frame,
                Err(err) => {
                    self.missed_render(event, &err);
                    return None;
                }
            };
            return crate::view::frame(&frame);
        }
        crate::view::read_frame(&event.read, camera)
    }
    fn missed_render(&mut self, event: &StepEvent, err: &Error) {
        if std::mem::replace(&mut self.render_warned, true) {
            return;
        }
        warn(format!(
            "recorder: the environment failed to render lane 0 at tick {} of episode {}: {err}. \
             The recording goes on without that frame and does not warn again for this episode.",
            event.step + 1,
            event.episode
        ));
    }
    fn episode_index(&self, episode: i64) -> i64 {
        lock(&self.state).workloads[self.index].free_index(self.first_index + episode)
    }
    fn write_frame(&mut self, episode: i64, camera: &str, frame: crate::view::Frame) -> Result<()> {
        if !self.writers.contains_key(camera) {
            let index = self.episode_index(episode);
            let mut state = lock(&self.state);
            let (staged, rel) =
                state.stage(&self.prefix, index, &format!("{}.mp4", sanitize(camera)))?;
            let writer = super::video::VideoWriter::create(
                &staged,
                frame.width,
                frame.height,
                state.fps.min(u32::MAX as u64) as u32,
                &state.encoding,
            )
            .map_err(os)?;
            self.writers.insert(
                camera.into(),
                Camera {
                    writer,
                    staged,
                    rel,
                },
            );
        }
        let cam = self
            .writers
            .get_mut(camera)
            .expect("camera was just opened");
        cam.writer
            .push(&frame.data, frame.width, frame.height, frame.channels)
            .map_err(os)?;
        self.captured.insert(camera.into());
        Ok(())
    }
    fn tree_prefix(&self) -> String {
        lock(&self.state).trees[self.index]
            .as_ref()
            .map(|(prefix, _)| prefix.clone())
            .unwrap_or_default()
    }
    /// The videos and the seed of the episode that just ended.
    fn adopt_episode(&self) -> (Vec<MediaRef>, Option<i64>) {
        let Some(tap) = &self.tap else {
            return Default::default();
        };
        let (record, root) = {
            let mut artifacts = lock(tap);
            (artifacts.take_finished(), artifacts.root().to_path_buf())
        };
        let Some(record) = record else {
            return Default::default();
        };
        let prefix = self.tree_prefix();
        let dir = super::artifacts::schema::episode_dir(record.episode_index);
        let mut state = lock(&self.state);
        for path in record
            .files
            .iter()
            .map(|file| file.path.clone())
            .chain([format!("{dir}/{}", super::artifacts::schema::EPISODE_JSON)])
        {
            state.adopt(root.join(&path), format!("{prefix}/{path}"));
        }
        let media = record
            .recordings
            .iter()
            .map(|r| MediaRef {
                camera: format!("{}.{}", r.camera, r.stream.as_str()),
                kind: "video".into(),
                path: format!("{prefix}/{}", r.path),
                format: "mp4".into(),
                frame_count: Some(r.frames as i64),
                width: Some(i64::from(r.width)),
                height: Some(i64::from(r.height)),
                fps: Some(f64::from(r.fps)),
            })
            .collect();
        (media, record.seed)
    }
    fn carry(&self, source: &str, index: i64) -> Result<Option<MediaRef>> {
        let root = std::env::current_dir()
            .and_then(std::fs::canonicalize)
            .map_err(os)?;
        let Ok(source) = std::fs::canonicalize(root.join(source)) else {
            return Ok(None);
        };
        if !source.starts_with(&root) || !source.is_file() {
            return Ok(None);
        }
        let ext = source
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("bin")
            .to_ascii_lowercase();
        let mut state = lock(&self.state);
        let (staged, rel) = state.stage(&self.prefix, index, &format!("default.{ext}"))?;
        std::fs::copy(source, &staged).map_err(os)?;
        state.assets.push((staged, rel.clone()));
        Ok(Some(MediaRef {
            camera: "default".into(),
            kind: "video".into(),
            path: rel,
            format: ext,
            ..Default::default()
        }))
    }
}
impl RunHooks for Capture {
    fn on_run_start(&mut self, context: Arc<dyn RunContext>) -> Result<()> {
        if context.on_wall_clock() {
            return Err(super::no_episodes());
        }
        if !self.explicit_context {
            self.context = Some(context);
            if !self.explicit {
                self.cameras = None;
                self.render_camera = None;
            }
            self.disabled.clear();
            self.captured.clear();
        }
        let last = lock(&self.state).workloads[self.index]
            .episodes
            .last()
            .map(|e| e.index);
        self.first_index = last.map_or(0, |index| index + 1);
        if let Some(tap) = &self.tap {
            let mut tap = lock(tap);
            // Left by a run that failed.
            while tap.take_finished().is_some() {}
            self.first_index = self.first_index.max(last_episode(tap.root()).into());
            tap.set_episode_offset(u32::try_from(self.first_index).unwrap_or(u32::MAX));
        }
        Ok(())
    }
    fn artifacts(&mut self) -> Option<super::ArtifactTap> {
        self.tap.clone()
    }
    fn on_episode_start(&mut self, episode: i64, _seed: Option<i64>) -> Result<Flow> {
        if (self.cameras.as_ref().is_none_or(|c| !c.is_empty()))
            && let Some(ctx) = &self.context
            && ctx.num_envs()? > 1
        {
            return Err(Error::invalid_argument(
                "recorder captures frames from a single env: a vector env's episodes interleave. Pass cameras=[] to record metrics only.",
            ));
        }
        self.writers.clear();
        self.video_paths.remove(&episode);
        self.render_warned = false;
        Ok(Flow::Continue)
    }
    fn on_step(&mut self, event: &StepEvent) -> Result<Flow> {
        self.sources();
        for key in &self.options.video_info_keys {
            if let Some(Value::Text(path)) = event.info.get(key)
                && !path.is_empty()
            {
                self.video_paths.insert(event.episode, path.clone());
                break;
            }
        }
        let final_read = event
            .final_observation
            .clone()
            .zip(self.context.clone())
            .map(|(observation, context)| crate::run::read::read_fn(context, observation));
        for camera in self.cameras.clone().unwrap_or_default() {
            if self.disabled.contains(&camera) {
                continue;
            }
            // A role frame is the observation before each step; the episode's last one
            // comes back only on its final step. render() runs after it.
            let last = final_read.as_ref().filter(|_| {
                self.explicit || Some(camera.as_str()) != self.render_camera.as_deref()
            });
            let written = match self.read(event, &camera) {
                Some(frame) => self.write_frame(event.episode, &camera, frame),
                None => Ok(()),
            }
            .and_then(|()| {
                match last.and_then(|read| crate::view::read_frame(read, &camera)) {
                    Some(frame) => self.write_frame(event.episode, &camera, frame),
                    None => Ok(()),
                }
            });
            if let Err(err) = written {
                self.disabled.insert(camera.clone());
                self.writers.remove(&camera);
                warn(format!(
                    "recorder: disabling camera {} after an error: {err}",
                    py_str(&camera)
                ));
            }
        }
        Ok(Flow::Continue)
    }
    fn on_episode_end(&mut self, result: &EpisodeResult) -> Result<()> {
        let index = self.episode_index(result.index);
        let (mut media, seed) = self.adopt_episode();
        for (camera, cam) in std::mem::take(&mut self.writers) {
            match cam.writer.finish() {
                Ok(stats) => {
                    let mut state = lock(&self.state);
                    state.assets.push((cam.staged, cam.rel.clone()));
                    media.push(MediaRef {
                        camera,
                        kind: "video".into(),
                        path: cam.rel,
                        format: "mp4".into(),
                        frame_count: Some(stats.frame_count as i64),
                        width: Some(stats.width as i64),
                        height: Some(stats.height as i64),
                        fps: Some(state.fps as f64),
                    });
                }
                Err(err) => warn(format!(
                    "recorder: dropping video for {}: {err}",
                    py_str(&camera)
                )),
            }
        }
        if let Some(path) = self.video_paths.remove(&result.index) {
            match self.carry(&path, index) {
                Ok(Some(reference)) => media.push(reference),
                Ok(None) => warn(format!(
                    "recorder: env video {} is not a readable local file under the run directory; skipping",
                    py_str(&path)
                )),
                Err(err) => warn(format!("recorder: dropping env video: {err}")),
            }
        }
        let mut record =
            EpisodeRecord::from_result(result, index, self.options.included_in_metrics, media);
        record.seed = record.seed.or(seed);
        lock(&self.state).workloads[self.index].insert(record);
        Ok(())
    }
    fn on_run_end(&mut self, result: &RunResult) -> Result<()> {
        self.writers.clear();
        if let Some(tap) = &self.tap {
            let root = lock(tap).root().to_path_buf();
            let windows = root.join(super::artifacts::schema::TELEMETRY_WINDOWS);
            if windows.is_file() {
                let rel = format!(
                    "{}/{}",
                    self.tree_prefix(),
                    super::artifacts::schema::TELEMETRY_WINDOWS
                );
                lock(&self.state).adopt(windows, rel);
            }
        }
        let mut state = lock(&self.state);
        state.telemetry[self.index].extend(result.telemetry.iter().cloned());
        let workload = &mut state.workloads[self.index];
        if workload.stop_reason.is_none() {
            workload.stop_reason.clone_from(&result.stop_reason);
        }
        drop(state);
        let missing: Vec<_> = self
            .cameras
            .as_ref()
            .into_iter()
            .flatten()
            .filter(|c| !self.captured.contains(*c) && !self.disabled.contains(*c))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !missing.is_empty() {
            warn(format!(
                "recorder: no frames captured for {} (role absent or not a 1/3/4-channel image)",
                py_repr(&Value::List(missing.into_iter().map(Value::Text).collect()))
            ));
        }
        Ok(())
    }
}
