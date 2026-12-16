extern crate std;

use std::format;
use std::path::Path;
use std::string::String;

/// With `regenerate` set it rewrites a differing file and still panics: a regenerating run never passes.
pub fn assert_golden(path: &Path, actual: &str, regenerate: &str) {
    let rewrite = std::env::var_os(regenerate).is_some();
    if let Err(diff) = compare(path, actual, rewrite) {
        let next = if rewrite {
            format!("rewrote it: review the diff, then rerun without {regenerate}")
        } else {
            format!("rerun with {regenerate}=1 only for a deliberate change")
        };
        panic!("{}: {diff}\n{next}", path.display());
    }
}

pub fn compare(path: &Path, actual: &str, rewrite: bool) -> Result<(), String> {
    let stored = std::fs::read_to_string(path).ok();
    if stored.as_deref() == Some(actual) {
        return Ok(());
    }
    if rewrite {
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("mkdir");
        std::fs::write(path, actual).expect("write");
    }
    let Some(stored) = stored else {
        return Err(String::from("no stored file"));
    };
    let (mut old, mut new) = (stored.lines(), actual.lines());
    let mut line = 1;
    loop {
        match (old.next(), new.next()) {
            (Some(a), Some(b)) if a == b => line += 1,
            (None, None) => return Err(String::from("differs only in its line endings")),
            (a, b) => {
                let shown = |side: Option<&str>| side.map_or("(none)".into(), String::from);
                return Err(format!(
                    "line {line} differs\n  old: {}\n  new: {}",
                    shown(a),
                    shown(b)
                ));
            }
        }
    }
}
