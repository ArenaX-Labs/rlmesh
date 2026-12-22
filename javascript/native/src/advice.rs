//! What the library warns of while it fits a model to an environment, told to the program as it
//! happens: for a run, and for a served model, whose runs are elsewhere.

use std::fmt::{Debug, Write};

use napi::Status;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;
use tracing::field::{Field, Visit};
use tracing::level_filters::LevelFilter;
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// Where the library fits a model to an environment.
const SOURCE: &str = "rlmesh::model::engine::setup";

/// A function of the program, which keeps no process alive.
type Listener = ThreadsafeFunction<String, (), String, Status, false, true>;

struct Advice(Listener);

impl Subscriber for Advice {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_event() && *metadata.level() == Level::WARN && metadata.target() == SOURCE
    }
    fn max_level_hint(&self) -> Option<LevelFilter> {
        Some(LevelFilter::WARN)
    }
    fn event(&self, event: &Event<'_>) {
        let mut text = Text(String::new());
        event.record(&mut text);
        let advice = text.0.trim_start_matches("adapter advisory: ").to_string();
        self.0.call(advice, ThreadsafeFunctionCallMode::NonBlocking);
    }

    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

/// The message of an event, without its other fields.
struct Text(String);

impl Visit for Text {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "message" {
            let _ = write!(self.0, "{value:?}");
        }
    }
}

/// Calls `listener` with each warning from now on. A process has one listener: the first.
#[napi]
pub fn on_advice(listener: Listener) {
    let _ = tracing::subscriber::set_global_default(Advice(listener));
}
