//! Where a value stands in its space, and whether its shape may stand there.
#![allow(missing_docs)]

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Display;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Mutex, MutexGuard, PoisonError};

use rlmesh_spaces::DType;

use crate::Error;
use crate::adapters::{EnvTags, ImageLayout, ObsLeaf, ObsNode, SpecMetadata};

const NAMED_KEYS: usize = 16;

/// A leaf's place in its space, from the root down.
#[derive(Clone, Copy)]
pub struct Place<'a> {
    up: Option<&'a Place<'a>>,
    step: Step<'a>,
    edge: Option<&'a Edge>,
}

#[derive(Clone, Copy, Hash)]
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

/// The lowest and the highest number of an integer dtype, or of `bool`.
pub fn range(dtype: DType) -> (i128, i128) {
    let bits = 8 * rlmesh_spaces::dtype_size(dtype) as u32;
    match dtype {
        DType::Bool => (0, 1),
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => (0, (1 << bits) - 1),
        _ => (-(1 << (bits - 1)), (1 << (bits - 1)) - 1),
    }
}

impl<'a> Place<'a> {
    /// The whole value, on its way over `edge`.
    pub fn root(edge: Option<&'a Edge>) -> Self {
        Self {
            up: None,
            step: Step::Root,
            edge,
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
            edge: self.edge,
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
        if let Some(edge) = self.edge
            && let Some(fit) = edge.across(self, &got, declared)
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

    /// `number` as an integer space of `dtype` takes it: any that the dtype and an `i64` hold.
    ///
    /// # Errors
    /// As [`beyond`](Self::beyond), for any other.
    pub fn integer(&self, number: i128, dtype: DType) -> crate::Result<i64> {
        let (low, high) = range(dtype);
        let high = high.min(i64::MAX.into());
        i64::try_from(number)
            .ok()
            .filter(|_| (low..=high).contains(&number))
            .ok_or_else(|| self.beyond(number, dtype, (low, high)))
    }

    /// The bytes of `number` in the integer dtype of a Box.
    ///
    /// # Errors
    /// As [`beyond`](Self::beyond), when the dtype does not hold it.
    pub fn packed(&self, number: i128, dtype: DType, out: &mut Vec<u8>) -> crate::Result<()> {
        let (low, high) = range(dtype);
        if !(low..=high).contains(&number) {
            return Err(self.beyond(number, dtype, (low, high)));
        }
        // Little-endian two's complement: a narrower integer is the first bytes of a wider one.
        out.extend_from_slice(&number.to_le_bytes()[..rlmesh_spaces::dtype_size(dtype)]);
        Ok(())
    }

    /// The ValueError for a `number` that is not in `range`, what the space's `dtype` holds.
    pub fn beyond(&self, number: impl Display, dtype: DType, range: (i128, i128)) -> Error {
        let (low, high) = range;
        Error::invalid_argument(format!(
            "{}: {number} does not fit the space's {dtype}, which holds {low} to {high}",
            self.path()
        ))
    }

    /// The ValueError for a `number` with a fraction, or none at all, where integers go.
    pub fn fraction(&self, number: impl Display) -> Error {
        Error::invalid_argument(format!(
            "{}: {number} is not integral, and the space takes integers",
            self.path()
        ))
    }

    /// The numbers of `tensor`, of any integer dtype, for an integer space of `dtype` and the
    /// shape `declared`.
    ///
    /// # Errors
    /// The ValueError class for a float tensor, and as [`fit`](Self::fit) and
    /// [`integer`](Self::integer).
    pub fn integers(
        &self,
        tensor: &rlmesh_spaces::Tensor,
        declared: &[i64],
        dtype: DType,
    ) -> crate::Result<Vec<i64>> {
        let given = tensor.dtype();
        if !given.is_integer() && given != DType::Bool {
            return Err(Error::invalid_argument(format!(
                "{}: a {given} tensor does not go into the space's {dtype}",
                self.path()
            )));
        }
        self.fit(tensor.shape().iter().copied(), declared)?;
        rlmesh_spaces::decode_scalars(&tensor.to_contiguous_bytes(), given)
            .map_err(|err| Error::invalid_argument(err.to_string()))?
            .into_iter()
            .map(|scalar| {
                let number = match given {
                    DType::Uint64 => scalar.as_u64().into(),
                    _ => scalar.as_i64().into(),
                };
                self.integer(number, dtype)
            })
            .collect()
    }

    /// Notes that the Dict here holds `key`, which its space does not name.
    pub fn undeclared(&self, key: &str) {
        let Some(edge) = self.edge else { return };
        let place = self.key(key);
        let mut hasher = DefaultHasher::new();
        place.hash(&mut hasher);
        let mut said = edge.said();
        if said.keys.len() > NAMED_KEYS || !said.keys.insert(hasher.finish()) {
            return;
        }
        let note = if said.keys.len() > NAMED_KEYS {
            format!(
                "further keys that are not in the {} space are dropped without a word",
                edge.space
            )
        } else {
            format!(
                "{} is not in the {} space, and is dropped",
                place.path(),
                edge.space
            )
        };
        said.due.push(note);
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

impl Hash for Place<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(up) = self.up {
            up.hash(state);
        }
        self.step.hash(state);
    }
}

/// Where values leave the code that made them: the layouts of its tagged images, and what its author
/// was told about them, each thing once.
#[derive(Debug)]
pub struct Edge {
    space: &'static str,
    images: BTreeMap<String, ImageLayout>,
    said: Mutex<Said>,
}

#[derive(Debug, Default)]
struct Said {
    converts: bool,
    keys: HashSet<u64>,
    due: Vec<String>,
}

impl Edge {
    /// The observations of the env that publishes `contract`.
    pub fn of_env(contract: &rlmesh_spaces::EnvContract) -> Self {
        let tags = crate::EnvContract::from_wire(contract)
            .ok()
            .and_then(|contract| EnvTags::from_metadata(contract.metadata()?).ok()?);
        let mut images = BTreeMap::new();
        if let Some(tags) = tags {
            collect(&tags.observation, "$".to_owned(), &mut images);
        }
        Self {
            space: "observation",
            images,
            said: Mutex::default(),
        }
    }

    /// The actions of a model.
    pub fn of_model() -> Self {
        Self {
            space: "action",
            images: BTreeMap::new(),
            said: Mutex::default(),
        }
    }

    fn said(&self) -> MutexGuard<'_, Said> {
        self.said.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn across(&self, place: &Place<'_>, got: &[i64], declared: &[i64]) -> Option<Fit> {
        if self.images.is_empty() {
            return None;
        }
        let path = place.path();
        let layout = *self.images.get(&path)?;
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
        let mut said = self.said();
        if !std::mem::replace(&mut said.converts, true) {
            said.due.push(format!(
                "the image {path} arrives as {}, which is layout {name:?}, and its space is {}: \
                 each one is converted, which takes time. Return it as its space declares it, or \
                 declare it as it is, to save that",
                shown(got),
                shown(declared)
            ));
        }
        drop(said);
        Some(Fit::Across {
            rows: usize::try_from(rows).ok()?,
            columns: usize::try_from(columns).ok()?,
        })
    }

    /// What the author is to be told now.
    pub fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut self.said().due)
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

    fn camera(layout: ImageLayout) -> Edge {
        Edge {
            images: BTreeMap::from([("$.camera".to_owned(), layout)]),
            ..Edge::of_model()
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
            let edge = tagged.map(camera);
            let root = Place::root(edge.as_ref());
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
    fn a_number_goes_into_every_integer_dtype_that_holds_it_and_no_other() {
        let place = Place::root(None);
        let max = i128::from(i64::MAX);
        for (dtype, low, high) in [
            (DType::Bool, 0, 1),
            (DType::Int8, -128, 127),
            (DType::Uint8, 0, 255),
            (DType::Int16, -32_768, 32_767),
            (DType::Uint16, 0, 65_535),
            (DType::Int32, i32::MIN.into(), i32::MAX.into()),
            (DType::Uint32, 0, u32::MAX.into()),
            (DType::Int64, i64::MIN.into(), max),
            (DType::Uint64, 0, max),
        ] {
            for number in [low, high] {
                let held = place.integer(number, dtype).map(i128::from);
                assert_eq!(held.expect("an end of the range"), number);
            }
            for number in [low - 1, high + 1] {
                let err = place.integer(number, dtype).expect_err("beyond the range");
                let text = format!(
                    "$: {number} does not fit the space's {dtype}, which holds {low} to {high}"
                );
                assert_eq!(err.to_string(), text);
            }
        }
    }

    #[test]
    fn a_box_packs_the_ends_of_its_dtype_and_nothing_beyond_them() {
        let place = Place::root(None);
        for (dtype, low, high) in [
            (DType::Int8, vec![0x80], vec![0x7f]),
            (DType::Uint16, vec![0, 0], vec![0xff, 0xff]),
            (
                DType::Int32,
                vec![0, 0, 0, 0x80],
                vec![0xff, 0xff, 0xff, 0x7f],
            ),
            (DType::Uint64, vec![0; 8], vec![0xff; 8]),
        ] {
            let ends = range(dtype);
            for (number, bytes) in [(ends.0, low), (ends.1, high)] {
                let mut out = Vec::new();
                place.packed(number, dtype, &mut out).expect("an end");
                assert_eq!(out, bytes, "{number} as {dtype}");
            }
            for number in [ends.0 - 1, ends.1 + 1] {
                let mut out = Vec::new();
                let err = place.packed(number, dtype, &mut out);
                assert_eq!(
                    err.expect_err("beyond the dtype").to_string(),
                    place.beyond(number, dtype, ends).to_string()
                );
                assert!(out.is_empty());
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
    fn a_conversion_and_each_undeclared_key_are_noted_once() {
        let edge = camera(ImageLayout::Hwc);
        assert!(edge.take_notes().is_empty());
        let root = Place::root(Some(&edge));
        let pass = || {
            root.key("camera")
                .fit([3, 72, 96].into_iter(), &[72, 96, 3])
                .expect("the other layout");
            root.undeclared("a");
            root.key("b").item(1).undeclared("a");
        };
        pass();
        pass();
        let notes = edge.take_notes();
        assert!(notes[0].starts_with("the image $.camera arrives as (3, 72, 96)"));
        assert_eq!(
            notes[1..],
            [
                "$.a is not in the action space, and is dropped",
                "$.b[1].a is not in the action space, and is dropped",
            ]
        );
        pass();
        assert!(edge.take_notes().is_empty());
        for key in 0..100 {
            root.undeclared(&key.to_string());
        }
        let notes = edge.take_notes();
        assert_eq!(notes.len(), NAMED_KEYS - 2 + 1);
        assert_eq!(
            notes.last().map(String::as_str),
            Some("further keys that are not in the action space are dropped without a word")
        );
        root.undeclared("late");
        assert!(edge.take_notes().is_empty());
    }
}
