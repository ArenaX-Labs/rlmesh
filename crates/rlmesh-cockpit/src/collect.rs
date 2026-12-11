//! Episodes from the live bar: type the task, Start episode, then Success,
//! Fail or Discard. A success or a failure links the host's recording of
//! the take into `collected/{dataset}/{unix_ms}/` under the recordings
//! directory of a host on this machine.

use std::path::PathBuf;
use std::time::SystemTime;

use egui::{Button, RichText};
use rlmesh_session::record::Rolling;
use rlmesh_session::record::episode::{Episode, collect};
use rlmesh_session::wire::SessionId;

use crate::timeline::Tone;
use crate::ui::tone_color;

/// Where episodes go.
#[derive(clap::Args, Clone, Debug)]
pub struct Args {
    /// The recordings directory of a host on this machine (`rlmesh host
    /// --record-dir`), for episodes; the host's default when absent.
    #[arg(long, value_name = "DIR")]
    pub record_dir: Option<PathBuf>,
    /// The dataset episodes are collected into (`collected/{dataset}/`
    /// under the recordings directory).
    #[arg(long, default_value = "default")]
    pub dataset: String,
}

/// What an episode control asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Start an episode of the task typed.
    Start,
    /// End the episode and collect it, a success or not.
    Finish {
        /// The operator's verdict.
        success: bool,
    },
    /// End the episode and drop it.
    Discard,
}

/// The live bar's episodes: where they go, the next or running one, and
/// the last one's answer.
#[derive(Clone, Debug, Default)]
pub struct Episodes {
    recordings: Option<Rolling>,
    dataset: String,
    task: String,
    here: Option<SessionId>,
    now_ns: i64,
    running: Option<(SystemTime, i64)>,
    note: Option<Result<String, String>>,
}

impl Episodes {
    /// Episodes where `args` puts them.
    pub fn new(args: &Args) -> Self {
        Self {
            recordings: args
                .record_dir
                .clone()
                .or_else(Rolling::default_dir)
                .map(Rolling::new),
            dataset: args.dataset.clone(),
            ..Self::default()
        }
    }

    /// Brings them up to the live `session`, if known, at session time
    /// `now_ns`: episodes work while the host records it on this machine.
    pub fn tick(&mut self, session: Option<SessionId>, now_ns: i64) {
        self.now_ns = now_ns;
        self.here = session.filter(|session| {
            self.recordings
                .as_ref()
                .is_some_and(|rolling| rolling.session_dir(*session).is_dir())
        });
    }

    /// Does what `action` asks.
    pub fn act(&mut self, action: Action) {
        match action {
            Action::Start => {
                self.running = Some((SystemTime::now(), self.now_ns));
                self.note = None;
            }
            Action::Finish { success } => {
                let started = self.running.take();
                let here = self.here.zip(self.recordings.as_ref());
                self.note = here
                    .zip(started)
                    .map(|((session, rolling), (wall, start_ns))| {
                        let episode = Episode {
                            task: self.task.clone(),
                            start_ns,
                            end_ns: self.now_ns,
                            success: Some(success),
                        };
                        collect(rolling, session, &self.dataset, &episode, wall)
                            .map(|dir| format!("episode in {}", dir.display()))
                            .map_err(|err| format!("episode not collected: {err}"))
                    });
            }
            Action::Discard => {
                self.running = None;
                self.note = Some(Ok("episode discarded".into()));
            }
        }
    }

    /// The episode controls and the last episode's answer.
    pub fn controls(&mut self, ui: &mut egui::Ui) -> Option<Action> {
        let mut action = None;
        let local = self.here.is_some();
        ui.separator();
        match self.running {
            None => {
                ui.add_enabled(
                    local,
                    egui::TextEdit::singleline(&mut self.task)
                        .hint_text("task")
                        .desired_width(260.0),
                )
                .on_hover_text("The episode's task, as a controller is told it");
                if ui
                    .add_enabled(local, Button::new("Start episode"))
                    .on_hover_text("Collect from now until Success, Fail or Discard")
                    .on_disabled_hover_text(
                        "The host does not record into this machine's recordings",
                    )
                    .clicked()
                {
                    action = Some(Action::Start);
                }
            }
            Some((_, start_ns)) => {
                let seconds = (self.now_ns - start_ns) as f64 * 1e-9;
                ui.label(
                    RichText::new(format!("EPISODE {seconds:.1} s"))
                        .strong()
                        .color(tone_color(Tone::Bad)),
                );
                ui.label(RichText::new(&self.task).weak());
                if ui
                    .add(Button::new("Success").fill(tone_color(Tone::Good)))
                    .clicked()
                {
                    action = Some(Action::Finish { success: true });
                }
                if ui
                    .button("Fail")
                    .on_hover_text("Collected, marked failed")
                    .clicked()
                {
                    action = Some(Action::Finish { success: false });
                }
                if ui
                    .button("Discard")
                    .on_hover_text("A bad take: not collected")
                    .clicked()
                {
                    action = Some(Action::Discard);
                }
            }
        }
        match &self.note {
            Some(Ok(note)) => {
                ui.label(RichText::new(note).weak());
            }
            Some(Err(why)) => {
                ui.label(RichText::new(why).color(tone_color(Tone::Warn)));
            }
            None => {}
        }
        action
    }
}
