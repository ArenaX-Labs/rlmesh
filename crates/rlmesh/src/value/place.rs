//! Where a value stands in its space, and whether its shape may stand there.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::Error;
use crate::adapters::{EnvTags, ImageLayout, ObsLeaf, ObsNode, SpecMetadata};

/// A leaf's place in its space, from the root down.
#[derive(Clone, Copy)]
pub struct Place<'a> {
    up: Option<&'a Place<'a>>,
    step: Step<'a>,
    images: Option<&'a ImageLeaves>,
}

#[derive(Clone, Copy)]
enum Step<'a> {
    Root,
    Key(&'a str),
    Item(usize),
}

/// How the elements of a value that fits become those of its space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// They are in order.
    AsIs,
    /// They are an image in the other layout: `rows` runs of `columns`, to be read across.
    Across {
        /// How many runs.
        rows: usize,
        /// How long each is.
        columns: usize,
    },
}

impl Fit {
    /// The elements, `size` bytes each, in the space's order.
    pub fn arrange<'b>(&self, bytes: Cow<'b, [u8]>, size: usize) -> Cow<'b, [u8]> {
        let Self::Across { rows, columns } = *self else {
            return bytes;
        };
        let mut out = vec![0; bytes.len()];
        for (row, run) in bytes.chunks_exact(columns * size).enumerate() {
            for (column, element) in run.chunks_exact(size).enumerate() {
                let at = (column * rows + row) * size;
                out[at..at + size].copy_from_slice(element);
            }
        }
        Cow::Owned(out)
    }
}

impl<'a> Place<'a> {
    /// The whole value. An image of `images` may arrive in the other layout.
    pub fn root(images: Option<&'a ImageLeaves>) -> Self {
        Self {
            up: None,
            step: Step::Root,
            images,
        }
    }

    /// The value under `key` of a Dict.
    pub fn key(&'a self, key: &'a str) -> Self {
        self.below(Step::Key(key))
    }

    /// Item `index` of a Tuple.
    pub fn item(&'a self, index: usize) -> Self {
        self.below(Step::Item(index))
    }

    fn below(&'a self, step: Step<'a>) -> Self {
        Self {
            up: Some(self),
            step,
            images: self.images,
        }
    }

    fn path(&self) -> String {
        let up = self.up.map_or_else(|| "$".to_owned(), Place::path);
        match self.step {
            Step::Root => up,
            Step::Key(key) => format!("{up}.{key}"),
            Step::Item(index) => format!("{up}[{index}]"),
        }
    }

    /// How a value of shape `got` stands for the `declared` one. Dimensions of 1 may be missing or
    /// more, and an image that its tag names may be in the other layout.
    ///
    /// # Errors
    /// The ValueError class for any other shape, naming both and the path.
    pub fn fit(
        &self,
        got: impl ExactSizeIterator<Item = i64> + Clone,
        declared: &[i64],
    ) -> crate::Result<Fit> {
        if got.clone().eq(declared.iter().copied()) {
            return Ok(Fit::AsIs);
        }
        let got: Vec<i64> = got.collect();
        if let Some(images) = self.images
            && let Some(fit) = images.across(self, &got, declared)
        {
            return Ok(fit);
        }
        let wide = |shape: &[i64]| shape.iter().copied().filter(|dim| *dim != 1).collect();
        let (some, others): (Vec<i64>, Vec<i64>) = (wide(&got), wide(declared));
        if some == others || (some.contains(&0) && others.contains(&0)) {
            return Ok(Fit::AsIs);
        }
        Err(self.refused(&shown(&got), declared))
    }

    /// The error for nested lists whose lengths differ.
    pub fn ragged(&self, declared: &[i64]) -> Error {
        self.refused("made of lists of different lengths", declared)
    }

    fn refused(&self, got: &str, declared: &[i64]) -> Error {
        Error::invalid_argument(format!(
            "{}: the value's shape is {got}, and the space's is {}",
            self.path(),
            shown(declared)
        ))
    }
}

fn shown(shape: &[i64]) -> String {
    let dims: Vec<String> = shape.iter().map(i64::to_string).collect();
    match &dims[..] {
        [one] => format!("({one},)"),
        dims => format!("({})", dims.join(", ")),
    }
}

/// The image leaves an env's tags name, by path, with their layouts.
#[derive(Debug, Default)]
pub struct ImageLeaves {
    leaves: BTreeMap<String, ImageLayout>,
    note: Mutex<Note>,
}

#[derive(Debug, Default)]
enum Note {
    #[default]
    None,
    Due(String),
    Told,
}

impl ImageLeaves {
    /// Those of an env whose contract is `contract`. None when it publishes no tags.
    pub fn of(contract: &rlmesh_spaces::EnvContract) -> Self {
        let tags = crate::EnvContract::from_wire(contract)
            .ok()
            .and_then(|contract| EnvTags::from_metadata(contract.metadata()?).ok()?);
        let mut leaves = BTreeMap::new();
        if let Some(tags) = tags {
            collect(&tags.observation, "$".to_owned(), &mut leaves);
        }
        Self {
            leaves,
            note: Mutex::default(),
        }
    }

    fn across(&self, place: &Place<'_>, got: &[i64], declared: &[i64]) -> Option<Fit> {
        if self.leaves.is_empty() {
            return None;
        }
        let path = place.path();
        let layout = *self.leaves.get(&path)?;
        let (&[a, b, c], &[x, y, z]) = (got, declared) else {
            return None;
        };
        let (fits, name, rows, columns) = match layout {
            ImageLayout::Hwc => ([b, c, a] == [x, y, z], "chw", a, b * c),
            ImageLayout::Chw => ([c, a, b] == [x, y, z], "hwc", a * b, c),
        };
        if !fits || rows == 1 || columns == 1 {
            return None;
        }
        let mut note = self.note.lock().unwrap_or_else(|err| err.into_inner());
        if matches!(*note, Note::None) {
            *note = Note::Due(format!(
                "the image {path} arrives as {}, which is layout {name:?}, and its space is {}: \
                 each one is converted, which takes time. Return it as its space declares it, or \
                 declare it as it is, to save that",
                shown(got),
                shown(declared)
            ));
        }
        Some(Fit::Across {
            rows: usize::try_from(rows).ok()?,
            columns: usize::try_from(columns).ok()?,
        })
    }

    /// What to tell the author, once: that images are being converted.
    pub fn take_note(&self) -> Option<String> {
        let mut note = self.note.lock().unwrap_or_else(|err| err.into_inner());
        match std::mem::replace(&mut *note, Note::Told) {
            Note::Due(text) => Some(text),
            other => {
                *note = other;
                None
            }
        }
    }
}

fn collect(node: &ObsNode, path: String, leaves: &mut BTreeMap<String, ImageLayout>) {
    match node {
        ObsNode::Leaf(ObsLeaf::Image(image)) => {
            leaves.insert(path, image.layout);
        }
        ObsNode::Leaf(_) => {}
        ObsNode::Dict(children) => {
            for (key, child) in children {
                collect(child, format!("{path}.{key}"), leaves);
            }
        }
        ObsNode::Tuple(children) => {
            for (index, child) in children.iter().enumerate() {
                collect(child, format!("{path}[{index}]"), leaves);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn images(layout: ImageLayout) -> ImageLeaves {
        ImageLeaves {
            leaves: BTreeMap::from([("$.camera".to_owned(), layout)]),
            note: Mutex::default(),
        }
    }

    #[test]
    fn a_shape_stands_for_the_declared_one_or_is_refused_by_name() {
        use ImageLayout::{Chw, Hwc};
        let across = |rows, columns| Ok(Fit::Across { rows, columns });
        type Case<'a> = (
            &'a [i64],
            &'a [i64],
            Option<ImageLayout>,
            Result<Fit, &'a str>,
        );
        let cases: [Case<'_>; 19] = [
            (&[2, 3], &[2, 3], None, Ok(Fit::AsIs)),
            (&[], &[], None, Ok(Fit::AsIs)),
            (
                &[3, 2],
                &[2, 3],
                None,
                Err("(3, 2), and the space's is (2, 3)"),
            ),
            (&[6], &[2, 3], None, Err("(6,), and the space's is (2, 3)")),
            (&[2, 3], &[6], None, Err("(2, 3), and the space's is (6,)")),
            (&[1, 3], &[3], None, Ok(Fit::AsIs)),
            (&[3], &[1, 3, 1], None, Ok(Fit::AsIs)),
            (&[], &[1], None, Ok(Fit::AsIs)),
            (&[], &[2], None, Err("(), and the space's is (2,)")),
            (&[0], &[0, 3], None, Ok(Fit::AsIs)),
            (
                &[3, 72, 96],
                &[72, 96, 3],
                None,
                Err("(3, 72, 96), and the space's is (72, 96, 3)"),
            ),
            (&[3, 72, 96], &[72, 96, 3], Some(Hwc), across(3, 72 * 96)),
            (&[72, 96, 3], &[3, 72, 96], Some(Chw), across(72 * 96, 3)),
            (&[72, 96, 3], &[72, 96, 3], Some(Hwc), Ok(Fit::AsIs)),
            (
                &[96, 72, 3],
                &[72, 96, 3],
                Some(Hwc),
                Err("(96, 72, 3), and the space's is (72, 96, 3)"),
            ),
            (
                &[72, 96, 3],
                &[3, 72, 96],
                Some(Hwc),
                Err("(72, 96, 3), and the space's is (3, 72, 96)"),
            ),
            (&[1, 72, 96], &[72, 96, 1], Some(Hwc), Ok(Fit::AsIs)),
            (&[3, 3, 1], &[3, 1, 3], Some(Hwc), across(3, 3)),
            (
                &[72, 96],
                &[72, 96, 3],
                Some(Hwc),
                Err("(72, 96), and the space's is (72, 96, 3)"),
            ),
        ];
        for (got, declared, tagged, wanted) in cases {
            let images = tagged.map(images);
            let root = Place::root(images.as_ref());
            let fit = root.key("camera").fit(got.iter().copied(), declared);
            match (fit, wanted) {
                (Ok(fit), Ok(wanted)) => assert_eq!(fit, wanted, "{got:?} {declared:?}"),
                (Err(err), Err(wanted)) => assert_eq!(
                    err.to_string(),
                    format!("$.camera: the value's shape is {wanted}")
                ),
                (fit, _) => panic!("{got:?} for {declared:?}, {tagged:?}: {fit:?}"),
            }
        }
    }

    #[test]
    fn an_image_read_across_has_every_channel_beside_its_pixel_and_goes_back() {
        let (chw, hwc): (Vec<u8>, Vec<u8>) = (
            vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            vec![0, 0, 2, 2, 4, 4, 1, 1, 3, 3, 5, 5],
        );
        let to = |rows, columns, bytes: &[u8]| {
            Fit::Across { rows, columns }
                .arrange(Cow::Borrowed(bytes), 2)
                .into_owned()
        };
        assert_eq!(to(3, 2, &chw), hwc);
        assert_eq!(to(2, 3, &hwc), chw);
    }

    #[test]
    fn a_conversion_is_noted_once() {
        let images = images(ImageLayout::Hwc);
        assert_eq!(images.take_note(), None);
        let root = Place::root(Some(&images));
        for _ in 0..2 {
            root.key("camera")
                .fit([3, 72, 96].into_iter(), &[72, 96, 3])
                .expect("the other layout");
        }
        let note = images.take_note().expect("a note");
        assert!(
            note.starts_with("the image $.camera arrives as (3, 72, 96)"),
            "{note}"
        );
        root.key("camera")
            .fit([3, 72, 96].into_iter(), &[72, 96, 3])
            .expect("the other layout");
        assert_eq!(images.take_note(), None);
    }
}
