//! The eframe app: each frame brings the model up to date (a live feed
//! drained, or a replay advanced), renders the model's view and sends the
//! verbs the operator asked for (live only).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rlmesh_session::record;

use crate::feed::Feed;
use crate::model::{Model, ModelConfig, Verb};
use crate::replay::{History, Replay};
use crate::ui::{self, LiveAction, LiveBar, UiState};

/// How often the window repaints without new authority state.
pub const REFRESH: Duration = Duration::from_millis(100);

enum Source {
    Live(Box<Live>),
    Replay {
        replay: Box<Replay>,
        last: Instant,
        path: PathBuf,
        rerun_failed: Option<String>,
    },
}

struct Live {
    feed: Feed,
    model: Model,
    history: History,
    paused: Option<(Replay, Instant)>,
    bar: LiveBar,
    action: Option<LiveAction>,
}

/// The cockpit window.
pub struct CockpitApp {
    source: Source,
    ui: UiState,
}

impl CockpitApp {
    /// A window over a live `feed`, its live bar starting as `bar`.
    pub fn new(feed: Feed, model: Model, bar: LiveBar) -> Self {
        Self {
            source: Source::Live(Box::new(Live {
                feed,
                model,
                history: History::new(History::WINDOW, History::MAX_BYTES),
                paused: None,
                bar,
                action: None,
            })),
            ui: UiState::default(),
        }
    }

    /// A window over the session recorded at `path`.
    pub fn replay(replay: Replay, path: PathBuf) -> Self {
        let mut ui = UiState::default();
        ui.replay = true;
        Self {
            source: Source::Replay {
                replay: Box::new(replay),
                last: Instant::now(),
                path,
                rerun_failed: None,
            },
            ui,
        }
    }
}

fn tick(replay: &mut Replay, last: &mut Instant) {
    let now = Instant::now();
    replay.tick(now - *last);
    *last = now;
}

impl eframe::App for CockpitApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        match &mut self.source {
            Source::Live(live) => {
                live.feed.drain(&mut live.model, Some(&mut live.history));
                let now_ns = live.feed.now_ns();
                #[cfg(feature = "collect")]
                live.bar.episodes.tick(
                    live.model.snapshot().map(|s| s.session),
                    live.model.session_ns(now_ns),
                );
                match live.action.take() {
                    Some(LiveAction::Pause) => {
                        let replay = live
                            .history
                            .replay(live.model.me().clone(), ModelConfig::default());
                        live.paused = Some((replay, Instant::now()));
                    }
                    Some(LiveAction::Resume) => live.paused = None,
                    Some(LiveAction::Keep) => live.feed.send(Verb::Keep),
                    #[cfg(feature = "collect")]
                    Some(LiveAction::Episode(action)) => live.bar.episodes.act(action),
                    None => {}
                }
                live.bar.paused = live.paused.is_some();
                self.ui.paused = live.paused.is_some();
                let view = match &mut live.paused {
                    Some((replay, last)) => {
                        tick(replay, last);
                        if replay.playing {
                            ui.ctx().request_repaint();
                        }
                        replay.model().view(replay.at_ns())
                    }
                    None => live.model.view(now_ns),
                };
                let bar = |ui: &mut egui::Ui| {
                    live.action = ui::live_bar(ui, &mut live.bar);
                    if let Some((replay, _)) = &mut live.paused {
                        ui::replay_bar(ui, replay, "LAST MINUTE", false);
                    }
                };
                for verb in ui::show(ui, &view, &mut self.ui, bar) {
                    live.feed.send(verb);
                }
                if live.action.is_some() {
                    ui.ctx().request_repaint();
                }
                ui.ctx().request_repaint_after(REFRESH);
            }
            Source::Replay {
                replay,
                last,
                path,
                rerun_failed,
            } => {
                tick(replay, last);
                let view = replay.model().view(replay.at_ns());
                let bar = |ui: &mut egui::Ui| {
                    if ui::replay_bar(ui, replay, "REPLAY", true) {
                        *rerun_failed = open_in_rerun(path).err();
                    }
                    if let Some(why) = rerun_failed {
                        ui.label(why.as_str());
                    }
                };
                ui::show(ui, &view, &mut self.ui, bar);
                if replay.playing {
                    ui.ctx().request_repaint();
                } else {
                    ui.ctx().request_repaint_after(REFRESH);
                }
            }
        }
    }
}

fn open_in_rerun(path: &Path) -> Result<(), String> {
    let files = record::mcap_files(path).map_err(|err| err.to_string())?;
    std::process::Command::new("rerun")
        .args(files)
        .spawn()
        .map(drop)
        .map_err(|err| format!("could not start rerun: {err}"))
}
