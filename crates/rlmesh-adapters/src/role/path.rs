//! A `Key` is one step whatever it contains, so a key with a dot in it is not two. Its text form
//! does not tell the two apart.

use core::fmt;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PathSeg {
    Key(String),
    Index(usize),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct NodePath(pub Vec<PathSeg>);

impl NodePath {
    pub fn root() -> Self {
        NodePath(Vec::new())
    }

    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }

    pub fn push_key(&self, key: impl Into<String>) -> Self {
        let mut segments = self.0.clone();
        segments.push(PathSeg::Key(key.into()));
        NodePath(segments)
    }

    pub fn push_index(&self, index: usize) -> Self {
        let mut segments = self.0.clone();
        segments.push(PathSeg::Index(index));
        NodePath(segments)
    }

    pub fn first(&self) -> Option<&PathSeg> {
        self.0.first()
    }

    pub fn rest(&self) -> &[PathSeg] {
        self.0.get(1..).unwrap_or(&[])
    }
}

impl fmt::Display for NodePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("<root>");
        }
        for (position, segment) in self.0.iter().enumerate() {
            match segment {
                PathSeg::Key(key) => {
                    if position > 0 {
                        f.write_str(".")?;
                    }
                    f.write_str(key)?;
                }
                PathSeg::Index(index) => write!(f, "[{index}]")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_and_renders_paths() {
        let root = NodePath::root();
        assert!(root.is_root());
        assert_eq!(root.to_string(), "<root>");

        let nested = root.push_key("robot").push_key("eef_pos");
        assert_eq!(nested.to_string(), "robot.eef_pos");
        assert_eq!(nested.first(), Some(&PathSeg::Key("robot".to_owned())));
        assert_eq!(nested.rest(), &[PathSeg::Key("eef_pos".to_owned())]);

        let tuple = root.push_key("sensors").push_index(0);
        assert_eq!(tuple.to_string(), "sensors[0]");

        let dotted = root.push_key("weird.key");
        assert_eq!(dotted.0.len(), 1);
    }
}
