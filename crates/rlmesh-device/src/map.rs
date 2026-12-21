use alloc::string::String;
use alloc::vec::Vec;

use rlmesh_protocol::wire::PartPath;

/// One part as its map declares it: what a robot knows of it before a host has normalised it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Authored {
    /// Its path.
    pub path: String,
    /// Whether it takes commands.
    pub commanded: bool,
    /// Its declared safe behaviour.
    pub safe: Option<String>,
}

/// The parts of `json`, in order, or `None` when `json` isn't one JSON object (well formed
/// throughout) whose keys are distinct valid part paths.
pub fn parts(json: &str) -> Option<Vec<Authored>> {
    let mut s = Scanner {
        b: json.as_bytes(),
        at: 0,
    };
    s.ws();
    s.eat(b'{')?;
    let mut parts: Vec<Authored> = Vec::new();
    s.ws();
    if s.peek() == Some(b'}') {
        s.at += 1;
    } else {
        loop {
            s.ws();
            let key = s.string()?;
            PartPath::new(&key).ok()?;
            if parts.iter().any(|p| p.path == key) {
                return None;
            }
            s.ws();
            s.eat(b':')?;
            parts.push(s.part(key)?);
            s.ws();
            match s.next()? {
                b',' => {}
                b'}' => break,
                _ => return None,
            }
        }
    }
    s.ws();
    (s.at == s.b.len()).then_some(parts)
}

const MAX_DEPTH: u32 = 32;

struct Scanner<'a> {
    b: &'a [u8],
    at: usize,
}

impl Scanner<'_> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.at).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.at += 1;
        Some(c)
    }

    fn eat(&mut self, c: u8) -> Option<()> {
        (self.next()? == c).then_some(())
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let mut v = 0;
        for _ in 0..4 {
            v = v * 16 + char::from(self.next()?).to_digit(16)?;
        }
        Some(v)
    }

    fn string(&mut self) -> Option<String> {
        self.eat(b'"')?;
        let mut out = String::new();
        loop {
            match self.next()? {
                b'"' => return Some(out),
                b'\\' => {
                    let c = match self.next()? {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&hi) {
                                self.eat(b'\\')?;
                                self.eat(b'u')?;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return None;
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                hi
                            };
                            char::from_u32(code)?
                        }
                        _ => return None,
                    };
                    out.push(c);
                }
                c if c < 0x20 => return None,
                c if c < 0x80 => out.push(char::from(c)),
                _ => {
                    let start = self.at - 1;
                    let mut end = self.at;
                    while self.b.get(end).is_some_and(|b| b & 0xC0 == 0x80) {
                        end += 1;
                    }
                    out.push_str(core::str::from_utf8(&self.b[start..end]).ok()?);
                    self.at = end;
                }
            }
        }
    }

    fn part(&mut self, path: String) -> Option<Authored> {
        let mut part = Authored {
            path,
            commanded: false,
            safe: None,
        };
        self.ws();
        if self.peek() != Some(b'{') {
            self.value(0)?;
            return Some(part);
        }
        self.at += 1;
        self.ws();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Some(part);
        }
        loop {
            self.ws();
            let key = self.string()?;
            self.ws();
            self.eat(b':')?;
            self.ws();
            if self.peek() == Some(b'"') {
                let value = self.string()?;
                match key.as_str() {
                    "command" => part.commanded = true,
                    "safe" => part.safe = Some(value),
                    _ => {}
                }
            } else {
                self.value(1)?;
            }
            self.ws();
            match self.next()? {
                b',' => {}
                b'}' => return Some(part),
                _ => return None,
            }
        }
    }

    fn value(&mut self, depth: u32) -> Option<()> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.ws();
        match self.peek()? {
            b'"' => self.string().map(|_| ()),
            b'{' => {
                self.at += 1;
                self.ws();
                if self.peek() == Some(b'}') {
                    self.at += 1;
                    return Some(());
                }
                loop {
                    self.ws();
                    self.string()?;
                    self.ws();
                    self.eat(b':')?;
                    self.value(depth + 1)?;
                    self.ws();
                    match self.next()? {
                        b',' => {}
                        b'}' => return Some(()),
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.at += 1;
                self.ws();
                if self.peek() == Some(b']') {
                    self.at += 1;
                    return Some(());
                }
                loop {
                    self.value(depth + 1)?;
                    self.ws();
                    match self.next()? {
                        b',' => {}
                        b']' => return Some(()),
                        _ => return None,
                    }
                }
            }
            b't' => self.word(b"true"),
            b'f' => self.word(b"false"),
            b'n' => self.word(b"null"),
            _ => self.number(),
        }
    }

    fn word(&mut self, w: &[u8]) -> Option<()> {
        let end = self.at + w.len();
        (self.b.get(self.at..end)? == w).then(|| self.at = end)
    }

    fn number(&mut self) -> Option<()> {
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        match self.next()? {
            b'0' => {}
            b'1'..=b'9' => self.digits(),
            _ => return None,
        }
        if self.peek() == Some(b'.') {
            self.at += 1;
            self.digit()?;
            self.digits();
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            self.digit()?;
            self.digits();
        }
        Some(())
    }

    fn digit(&mut self) -> Option<()> {
        self.next()?.is_ascii_digit().then_some(())
    }

    fn digits(&mut self) {
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.at += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use rlmesh_protocol::spec::normalise::{authored_paths, normalise};
    use rlmesh_protocol::wire::ParticipantId;
    use rlmesh_protocol::wire::version::SPEC_VERSION;

    use super::*;

    fn paths(json: &str) -> Option<Vec<String>> {
        Some(parts(json)?.into_iter().map(|p| p.path).collect())
    }

    #[test]
    fn a_parts_safe_behaviour_is_the_normalisers() {
        let map = r#"{
            "arm": {"kind": "joints", "count": 2, "fields": ["pos"], "hz": 50,
                "command": "position", "\u0073afe": "brake", "group": "arm",
                "limits": {"pos": [-1, 1]}},
            "arm/tcp": {"kind": "x/tcp", "hz": 50, "fields": {"safe": ["float32", [3]]},
                "command": "delta", "safe": "brake", "group": "arm"},
            "wheel": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50,
                "command": "velocity", "safe": "stop", "group": null},
            "eyes": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50, "safe": null}}"#;
        let me = ParticipantId::new("robot").unwrap();
        let declared = normalise(&me, SPEC_VERSION, map).unwrap();
        let expected: Vec<Authored> = declared
            .iter()
            .map(|p| Authored {
                path: p.path.as_str().into(),
                commanded: p.command.is_some(),
                safe: p.command.as_ref().map(|c| c.safe_behavior.clone()),
            })
            .collect();
        assert_eq!(parts(map), Some(expected));
    }

    #[test]
    fn the_paths_are_the_normalisers() {
        let maps = [
            r#"{"eyes": {"kind": "joints", "names": ["pan", "tilt"], "fields": ["pos"],
                "hz": 50, "command": "position", "safe": "hold",
                "limits": {"pos": [[-0.6, 0.6], [-0.4, 0.4]]}}}"#,
            r#"{"arm/joints":{"kind":"joints","hz":1e2},"cam":{"kind":"camera","note":"a \"b\" \u00e9 \ud83d\ude00"},"z":[true,false,null,-0.5E-3]}"#,
            "{}",
            " { \"a\" : 1 } ",
        ];
        for map in maps {
            assert_eq!(paths(map), authored_paths(map).ok(), "{map}");
        }
    }

    #[test]
    fn anything_else_is_refused() {
        for bad in [
            "",
            "[]",
            "{",
            "{\"a\":1,}",
            "{\"a\":1} x",
            "{\"a\":01}",
            "{\"a\":1.}",
            "{\"a\":tRue}",
            "{\"a\":\"\x01\"}",
            "{\"a\":1,\"a\":2}",
            "{\"\":1}",
            "{\"a\":[1 2]}",
            "{\"a\":\"\\x\"}",
        ] {
            assert_eq!(paths(bad), None, "{bad:?}");
        }
        let deep = alloc::format!("{{\"a\":{}{}}}", "[".repeat(40), "]".repeat(40));
        assert_eq!(paths(&deep), None);
    }
}
