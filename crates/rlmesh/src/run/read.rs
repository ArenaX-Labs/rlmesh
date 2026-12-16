//! Role-addressed readers and render-source discovery.
use crate::value::repr::py_str;
use crate::{EnvContract, Error, Metadata, Result, Value, adapters as a};
use a::{AdapterBase, SpecMetadata};
use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
/// A role or a model input leaf to extract from an observation. A state leaf is read under the
/// role of its first roled part.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum ReadItem {
    /// Read this role or typed leaf.
    Role(String),
    /// Read this role or typed leaf.
    Image(a::Image),
    /// Read this role or typed leaf.
    State(a::State),
    /// Read this role or typed leaf.
    Text(a::Text),
}
impl From<&str> for ReadItem {
    fn from(s: &str) -> Self {
        Self::Role(s.into())
    }
}
impl From<String> for ReadItem {
    fn from(s: String) -> Self {
        Self::Role(s)
    }
}
macro_rules! item {($($t:ident),*)=>{$(impl From<a::$t> for ReadItem{fn from(v:a::$t)->Self{Self::$t(v)}})*}}
item!(Image, State, Text);
/// A shared observation reader, resolved once against a connected contract.
#[derive(Clone)]
pub struct Reader {
    adapter: a::Adapter,
    roles: Vec<String>,
}
impl Reader {
    /// Construct a reader with its resolved adapter and roles.
    pub fn new(adapter: a::Adapter, roles: Vec<String>) -> Self {
        Self { adapter, roles }
    }
    /// Roles extracted by this reader, in declaration order.
    pub fn roles(&self) -> &[String] {
        &self.roles
    }
    /// Invoke this callable.
    pub fn call(&self, observation: &Value) -> Result<Metadata> {
        self.adapter
            .clone()
            .transform_obs(observation.clone())?
            .as_dict()
            .cloned()
    }
}
fn state(role: &str) -> a::InputNode {
    a::State::new([a::ConcatPart::new(role)]).into()
}
fn find(n: &a::ObsNode, role: &str) -> Option<a::InputNode> {
    match n {
        a::ObsNode::Dict(v) => v.values().find_map(|n| find(n, role)),
        a::ObsNode::Tuple(v) => v.iter().find_map(|n| find(n, role)),
        a::ObsNode::Leaf(l) => match l {
            a::ObsLeaf::Image(t) if t.role == role => Some(
                a::Image {
                    layout: t.layout,
                    ..a::Image::new(role)
                }
                .into(),
            ),
            a::ObsLeaf::State(t) if t.role == role => Some(state(role)),
            a::ObsLeaf::Text(t) if t.role == role => Some(a::Text::new(role).into()),
            a::ObsLeaf::Split(s) if s.fields.iter().any(|f| f.role.as_deref() == Some(role)) => {
                Some(state(role))
            }
            _ => None,
        },
    }
}
fn image_tag_roles(n: &a::ObsNode, out: &mut Vec<String>) {
    match n {
        a::ObsNode::Dict(v) => v.values().for_each(|n| image_tag_roles(n, out)),
        a::ObsNode::Tuple(v) => v.iter().for_each(|n| image_tag_roles(n, out)),
        a::ObsNode::Leaf(a::ObsLeaf::Image(t)) => out.push(t.role.clone()),
        a::ObsNode::Leaf(_) => {}
    }
}
pub(crate) fn reader(contract: &EnvContract, items: &[ReadItem]) -> Result<Reader> {
    if items.is_empty() {
        return Err(Error::Type("reader() needs at least one item".into()));
    }
    let tags = a::EnvTags::from_metadata(contract.metadata().unwrap_or(&Metadata::new()))?
        .ok_or_else(|| {
            Error::adapter_resolution(
                "the env publishes no adapter tags, so there are no roles to read",
            )
        })?;
    let mut pairs = Vec::new();
    let mut roles = Vec::new();
    for item in items {
        let (role, leaf) = match item {
            ReadItem::Role(r) => (
                r.clone(),
                find(&tags.observation, r).ok_or_else(|| {
                    Error::adapter_resolution(format!(
                        "the env declares no observation role {r:?} to read"
                    ))
                })?,
            ),
            ReadItem::Image(i) => (i.role.clone(), i.clone().into()),
            ReadItem::State(s) => (
                s.components
                    .iter()
                    .find_map(|part| part.role.clone())
                    .ok_or_else(|| {
                        Error::adapter_resolution("a state read item needs a roled part")
                    })?,
                s.clone().into(),
            ),
            ReadItem::Text(t) => (t.role.clone(), t.clone().into()),
        };
        if roles.contains(&role) {
            return Err(Error::adapter_resolution("a role is read more than once"));
        }
        roles.push(role.clone());
        pairs.push((role, leaf));
    }
    let mut output = tags.action.clone();
    output.clip = None;
    for c in &mut output.components {
        c.clip = false;
    }
    let spec = a::ModelSpec::new(a::InputNode::Dict(pairs.into_iter().collect()), output);
    Ok(Reader::new(
        a::resolve_from_contract(contract, &spec, Default::default())?,
        roles,
    ))
}
pub(crate) fn image_roles(contract: Option<&EnvContract>) -> Result<Vec<String>> {
    let Some(c) = contract else {
        return Ok(Vec::new());
    };
    Ok(
        a::EnvTags::from_metadata(c.metadata().unwrap_or(&Metadata::new()))?.map_or_else(
            Vec::new,
            |t| {
                let mut roles = Vec::new();
                image_tag_roles(&t.observation, &mut roles);
                roles
            },
        ),
    )
}
/// An observation-bound read callback carried by `StepEvent`.
pub type ReadFn = Arc<dyn Fn(&ReadItem) -> Result<Value> + Send + Sync>;
pub(crate) fn read_fn(context: Arc<dyn super::RunContext>, observation: Value) -> ReadFn {
    Arc::new(move |item| context.read(&observation, item))
}
static NEXT_RENDER: AtomicU64 = AtomicU64::new(1);
/// A borrowed render callable with construction identity.
pub struct RenderFn<'a> {
    id: u64,
    call: Box<dyn FnMut() -> Result<Value> + 'a>,
}
impl<'a> RenderFn<'a> {
    /// Wrap a render callback with a unique identity.
    pub fn new(f: impl FnMut() -> Result<Value> + 'a) -> Self {
        Self {
            id: NEXT_RENDER.fetch_add(1, Ordering::Relaxed),
            call: Box::new(f),
        }
    }
    /// Invoke this callable.
    pub fn call(&mut self) -> Result<Value> {
        (self.call)()
    }
}
impl PartialEq for RenderFn<'_> {
    fn eq(&self, o: &Self) -> bool {
        self.id == o.id
    }
}
impl Eq for RenderFn<'_> {}
impl Hash for RenderFn<'_> {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.id.hash(h)
    }
}
impl fmt::Debug for RenderFn<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<function>")
    }
}
/// Image roles and the render source reachable through one env or context.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct FrameSources<'a> {
    /// Image roles reachable through this environment, in declaration order.
    pub roles: Vec<String>,
    /// The render source's label, when a render source is available.
    pub render_label: Option<String>,
    /// The render callback, when available.
    pub render: Option<RenderFn<'a>>,
}
impl FrameSources<'_> {
    /// Every source label, with render first.
    pub fn labels(&self) -> Vec<String> {
        self.render_label
            .iter()
            .cloned()
            .chain(self.roles.clone())
            .collect()
    }
    /// The first image role, or the render label when there is none.
    pub fn default_label(&self) -> Option<String> {
        self.roles
            .first()
            .cloned()
            .or_else(|| self.render_label.clone())
    }
}
impl fmt::Display for FrameSources<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let roles: Vec<String> = self.roles.iter().map(|role| py_str(role)).collect();
        write!(
            f,
            "FrameSources(roles=({}{}), render_label={}, render={})",
            roles.join(", "),
            if roles.len() == 1 { "," } else { "" },
            self.render_label
                .as_deref()
                .map_or_else(|| "None".into(), py_str),
            self.render
                .as_ref()
                .map_or_else(|| "None".into(), |r| format!("{r:?}"))
        )
    }
}
pub(crate) fn render_label(contract: &EnvContract, roles: &[String]) -> Option<String> {
    contract
        .render_mode()
        .filter(|m| m.to_ascii_lowercase().contains("rgb"))
        .map(|_| {
            if roles.iter().any(|r| r == "render") {
                "render()".into()
            } else {
                "render".into()
            }
        })
}

struct Dispatch<'a> {
    id: u64,
    render: Option<&'a mut (dyn FnMut() -> Result<Value> + 'a)>,
}
impl<'a, 'b: 'a> scoped_tls_hkt::ReborrowMut<'a> for Dispatch<'b> {
    type Result = Dispatch<'a>;
    fn reborrow_mut(&'a mut self) -> Self::Result {
        Dispatch {
            id: self.id,
            render: match &mut self.render {
                Some(r) => Some(&mut **r),
                None => None,
            },
        }
    }
}
scoped_tls_hkt::scoped_thread_local!(static mut DISPATCH: for<'a> Dispatch<'a>);
pub(crate) fn dispatch<R>(
    id: u64,
    env: Option<&mut crate::drive::LocalEnv<'_>>,
    call: impl FnOnce() -> R,
) -> R {
    match env {
        Some(env) => {
            let mut render = || match env {
                crate::drive::LocalEnv::Env(e) => e.render().map(|v| v.unwrap_or(Value::None)),
                crate::drive::LocalEnv::Vector(e) => e.render().map(|v| v.unwrap_or(Value::None)),
            };
            DISPATCH.set(
                Dispatch {
                    id,
                    render: Some(&mut render),
                },
                call,
            )
        }
        None => DISPATCH.set(Dispatch { id, render: None }, call),
    }
}
pub(crate) fn has_local_render(id: u64) -> bool {
    DISPATCH.is_set() && DISPATCH.with(|s| s.id == id && s.render.is_some())
}
pub(crate) fn local_render(id: u64) -> Result<Value> {
    if !has_local_render(id) {
        return Err(Error::Runtime(
            "local render is reachable only on the thread dispatching a hook".into(),
        ));
    }
    DISPATCH.with(|s| {
        s.render
            .expect("the local renderer is reachable in this dispatch")()
    })
}
