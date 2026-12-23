use std::path::Path;

pub const UPDATE: &str = "RLMESH_UPDATE_FIXTURES";

/// With `UPDATE=1` it rewrites a differing file and still panics: an updating run never passes.
pub fn assert_golden(path: &Path, actual: &str, remedy: &str) {
    let rewrite = std::env::var(UPDATE).as_deref() == Ok("1");
    if let Err(diff) = compare(path, actual, rewrite) {
        let next = if rewrite {
            format!("rewrote it: review the diff, then rerun without {UPDATE}")
        } else {
            remedy.to_string()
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
        std::fs::create_dir_all(path.parent().expect("a golden has a parent directory"))
            .expect("the golden directory is writable");
        std::fs::write(path, actual).expect("the golden is writable");
    }
    let Some(stored) = stored else {
        return Err("no stored file".to_string());
    };
    let (mut old, mut new) = (stored.lines(), actual.lines());
    let mut line = 1;
    loop {
        match (old.next(), new.next()) {
            (Some(a), Some(b)) if a == b => line += 1,
            (None, None) => return Err("differs only in its line endings".to_string()),
            (a, b) => {
                let shown = |side: Option<&str>| side.unwrap_or("(none)").to_string();
                return Err(format!(
                    "line {line} differs\n  old: {}\n  new: {}",
                    shown(a),
                    shown(b)
                ));
            }
        }
    }
}
