use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tiny_http::Server;

use super::Hud;
use super::http::{self, HttpShared};
use crate::viewer::frame::{self, FrameFormat};
use crate::viewer::terminal::Terminal;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Terminal,
    Http(u16),
}

/// Draws on the caller's thread, at most `fps` times a second.
pub struct Viewer {
    shared: Arc<HttpShared>,
    format: FrameFormat,
    frame_interval: Duration,
    last_render: Mutex<Option<Instant>>,
    fps: Mutex<f64>,
    terminal: Option<Terminal>,
    server: Option<Arc<Server>>,
    warnings: Vec<String>,
}

impl Viewer {
    pub fn new(backends: &[Backend], fps: u32, format: FrameFormat) -> Self {
        let shared = Arc::new(HttpShared::new(format.content_type()));
        let mut terminal = None;
        let mut server = None;
        let mut warnings = Vec::new();
        for backend in backends {
            match backend {
                Backend::Terminal => {
                    terminal = Terminal::new(Arc::clone(&shared));
                    if terminal.is_none() {
                        warnings
                            .push("terminal backend unavailable (stdout not a TTY?)".to_string());
                    }
                }
                Backend::Http(port) => match http::spawn(*port, Arc::clone(&shared)) {
                    Ok(handle) => server = Some(handle),
                    Err(err) => {
                        warnings.push(format!("HTTP backend failed to bind port {port}: {err}"));
                    }
                },
            }
        }
        Self {
            shared,
            format,
            frame_interval: Duration::from_secs_f64(1.0 / f64::from(fps.max(1))),
            last_render: Mutex::new(None),
            fps: Mutex::new(0.0),
            terminal,
            server,
            warnings,
        }
    }

    pub fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    pub fn should_quit(&self) -> bool {
        self.shared.quit.load(Ordering::Relaxed)
    }

    /// Once per key press, so that one press skips one episode.
    pub fn take_skip(&self) -> bool {
        self.shared.skip.swap(false, Ordering::Relaxed)
    }

    pub fn set_sources(&self, sources: Vec<String>, default: usize) {
        let clamped = default.min(sources.len().saturating_sub(1));
        *http::lock(&self.shared.sources) = sources;
        self.shared.selected.store(clamped, Ordering::Relaxed);
    }

    pub fn selected_source(&self) -> Option<String> {
        let sources = http::lock(&self.shared.sources);
        sources
            .get(self.shared.selected.load(Ordering::Relaxed))
            .cloned()
    }

    /// So that the caller skips a frame it would only drop.
    pub fn wants_frame(&self) -> bool {
        http::lock(&self.last_render).is_none_or(|t| t.elapsed() >= self.frame_interval)
    }

    pub fn feed_frame(&self, buf: &[u8], width: u32, height: u32, channels: u32) {
        {
            let mut last = http::lock(&self.last_render);
            let now = Instant::now();
            if let Some(prev) = *last {
                let dt = now.duration_since(prev);
                if dt < self.frame_interval {
                    return;
                }
                let secs = dt.as_secs_f64();
                if secs > 0.0 {
                    let inst = 1.0 / secs;
                    let mut fps = http::lock(&self.fps);
                    *fps = if *fps <= 0.0 {
                        inst
                    } else {
                        0.85 * *fps + 0.15 * inst
                    };
                }
            }
            *last = Some(now);
        }
        let Some(img) = crate::recorder::video::rgb_from_hwc(buf, width, height, channels) else {
            return;
        };
        if let Some(terminal) = &self.terminal {
            terminal.draw(&img, &self.shared);
        }
        if self.server.is_some()
            && let Some(bytes) = frame::encode(&img, self.format)
        {
            *http::lock(&self.shared.latest_frame) = bytes;
        }
    }

    /// The viewer fills in `fps`. The outcome is the env's own word: a terminal state is not in
    /// itself a success.
    pub fn feed_hud(&self, mut hud: Hud) {
        hud.fps = *http::lock(&self.fps);
        *http::lock(&self.shared.hud) = hud;
    }
}

impl Drop for Viewer {
    fn drop(&mut self) {
        if let Some(server) = &self.server {
            server.unblock();
        }
    }
}
