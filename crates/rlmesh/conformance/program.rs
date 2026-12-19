#![allow(clippy::print_stderr)]

#[path = "program/values.rs"]
mod values;

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use rlmesh::adapters::EnvTags;
use rlmesh::prelude::*;
use rlmesh::spaces::{Bound, BoxBound, space_from_spec};
use rlmesh::{
    ENV_RESET_OPTIONS_KEY, EnvFactoryServeOptions, EnvServer, EnvServerOptions, ServeOptions,
    VariantOptions,
};
use serde_json::{Value as Json, json};

use values::{FRAME_WORD, decode, decode_dict, digest, encode, generate};

type Out<T> = std::result::Result<T, Fault>;

const OPS: [&str; 9] = [
    "env.report",
    "env.serve",
    "exit",
    "factory.describe",
    "hello",
    "server.contract",
    "server.shutdown",
    "server.wait",
    "space.inspect",
];

pub enum Fault {
    Binding(Error),
    Unsupported(String),
    Program(String),
}

impl Fault {
    fn program(text: impl Into<String>) -> Fault {
        Fault::Program(text.into())
    }

    fn reply(self) -> Json {
        match self {
            Fault::Binding(error) => error_json(&error),
            Fault::Unsupported(reason) => json!({ "unsupported": reason }),
            Fault::Program(text) => json!({ "error": { "class": "ProgramError", "text": text } }),
        }
    }
}

impl From<Error> for Fault {
    fn from(error: Error) -> Fault {
        Fault::Binding(error)
    }
}

impl From<Fault> for Error {
    fn from(fault: Fault) -> Error {
        match fault {
            Fault::Binding(error) => error,
            Fault::Unsupported(text) | Fault::Program(text) => Error::Runtime(text),
        }
    }
}

fn error_json(error: &Error) -> Json {
    json!({ "error": { "class": error.class().name(), "text": error.to_string() } })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Default)]
struct Record {
    resets: Vec<Json>,
    actions: Vec<String>,
    closes: u64,
}

type Records = Vec<Arc<Mutex<Record>>>;

fn report(records: &Records) -> Json {
    let lanes: Vec<Json> = records
        .iter()
        .map(|record| {
            let record = lock(record);
            json!({ "resets": record.resets, "actions": record.actions, "closes": record.closes })
        })
        .collect();
    json!({ "lanes": lanes })
}

fn given(value: Option<&Json>) -> Option<&Json> {
    value.filter(|value| !value.is_null())
}

struct ScriptedEnv {
    script: Arc<Json>,
    seed: i64,
    lane: Option<usize>,
    t: usize,
    calls: [u64; 2],
    failed: bool,
    record: Arc<Mutex<Record>>,
    observation_space: Space,
    action_space: Space,
    metadata: Option<Metadata>,
}

impl ScriptedEnv {
    fn new(script: &Arc<Json>, k: usize, lane: Option<usize>) -> Out<ScriptedEnv> {
        let seed = script["seed"]
            .as_i64()
            .ok_or_else(|| Fault::program("no seed"))?;
        Ok(ScriptedEnv {
            script: Arc::clone(script),
            seed: seed + k as i64,
            lane,
            t: 0,
            calls: [0, 0],
            failed: false,
            record: Arc::default(),
            observation_space: values::build_space(&script["observation_space"])?,
            action_space: values::build_space(&script["action_space"])?,
            metadata: given(script.get("metadata"))
                .map(|metadata| decode_dict(Some(metadata)))
                .transpose()?,
        })
    }

    fn fail(&mut self, phase: usize) -> Result<()> {
        self.calls[phase] += 1;
        let Some(fail) = given(self.script.get("fail")) else {
            return Ok(());
        };
        let named = fail["phase"].as_str() == Some(["reset", "step"][phase]);
        if self.failed || !named || fail["at"].as_u64() != Some(self.calls[phase]) {
            return Ok(());
        }
        self.failed = true;
        let text = fail["text"].as_str().unwrap_or_default();
        Err(if fail["recoverable"].as_bool() == Some(true) {
            Error::environment_recoverable(text)
        } else {
            Error::environment(text)
        })
    }

    fn observation(&self, word: usize) -> Out<Value> {
        let explicit = given(self.script.get("observations")).and_then(|list| list.get(word));
        match given(explicit) {
            Some(value) => decode(value),
            None => generate(
                &self.script["observation_space"],
                self.seed,
                word as u64,
                "$",
            ),
        }
    }
}

impl Env for ScriptedEnv {
    fn observation_space(&self) -> Space {
        self.observation_space.clone()
    }

    fn action_space(&self) -> Space {
        self.action_space.clone()
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        let trial_index = rlmesh::trial_index(options, self.lane)?;
        lock(&self.record).resets.push(json!({
            "seed": seed,
            "options": options.map(|options| encode(&Value::Dict(options.clone()))),
            "trial_index": trial_index,
        }));
        self.fail(0)?;
        self.t = 0;
        Ok((
            self.observation(0)?,
            decode_dict(self.script.get("reset_info"))?,
        ))
    }

    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        let action = action.ok_or_else(|| Error::environment("step got no action"))?;
        let action = digest(&self.script["action_space"], &action)?;
        lock(&self.record).actions.push(action);
        self.fail(1)?;
        self.t += 1;
        let Some(entry) = self.script["steps"].get(self.t - 1) else {
            return Err(Error::environment("script ended"));
        };
        let reward = decode(&entry["reward"])?.as_float()?;
        let flag = |key: &str| entry[key].as_bool().unwrap_or(false);
        let info = decode_dict(entry.get("info"))?;
        Ok((
            self.observation(self.t)?,
            reward,
            flag("terminated"),
            flag("truncated"),
            info,
        ))
    }

    fn render(&mut self) -> Result<Option<Value>> {
        let Some(render) = given(self.script.get("render")) else {
            return Ok(None);
        };
        let word = FRAME_WORD + self.t as u64;
        Ok(Some(generate(&render["frame"], self.seed, word, "$")?))
    }

    fn close(&mut self) -> Result<()> {
        lock(&self.record).closes += 1;
        Ok(())
    }

    fn render_mode(&self) -> Option<String> {
        let render = given(self.script.get("render"))?;
        render["mode"].as_str().map(str::to_string)
    }

    fn metadata(&self) -> Option<Metadata> {
        let mut metadata = Metadata::new();
        metadata.insert(ENV_RESET_OPTIONS_KEY, vec![Value::from("trial_index")]);
        for (key, value) in self.metadata.iter().flatten() {
            metadata.insert(key, value.clone());
        }
        Some(metadata)
    }

    fn id(&self) -> Option<String> {
        self.script["id"].as_str().map(str::to_string)
    }
}

struct ScriptedVectorEnv {
    script: Arc<Json>,
    lanes: Vec<ScriptedEnv>,
}

impl VectorEnv for ScriptedVectorEnv {
    fn num_envs(&self) -> u64 {
        self.lanes.len() as u64
    }

    fn single_observation_space(&self) -> Space {
        self.lanes[0].observation_space.clone()
    }

    fn single_action_space(&self) -> Space {
        self.lanes[0].action_space.clone()
    }

    fn reset(
        &mut self,
        seed: Option<VectorSeed>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        let mut observations = Vec::new();
        for (k, lane) in self.lanes.iter_mut().enumerate() {
            let seed = match &seed {
                None => None,
                Some(VectorSeed::One(seed)) => Some(seed + k as i64),
                Some(VectorSeed::Each(seeds)) => seeds.get(k).copied(),
            };
            observations.push(lane.reset(seed, options)?.0);
        }
        let batched = values::batch(&self.script["observation_space"], observations)?;
        Ok((batched, InfoDict::new()))
    }

    fn step(
        &mut self,
        actions: Value,
    ) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        let (mut observations, mut rewards) = (Vec::new(), Vec::new());
        let (mut terminated, mut truncated) = (Vec::new(), Vec::new());
        for (k, lane) in self.lanes.iter_mut().enumerate() {
            let action = values::lane(&self.script["action_space"], &actions, k)?;
            let (observation, reward, done, cut, _) = lane.step(Some(action))?;
            observations.push(observation);
            rewards.push(reward);
            terminated.push(done);
            truncated.push(cut);
        }
        let batched = values::batch(&self.script["observation_space"], observations)?;
        Ok((batched, rewards, terminated, truncated, InfoDict::new()))
    }

    fn close(&mut self) -> Result<()> {
        self.lanes.iter_mut().try_for_each(Env::close)
    }

    fn metadata(&self) -> Option<Metadata> {
        self.lanes[0].metadata.clone()
    }

    fn id(&self) -> Option<String> {
        self.lanes[0].id()
    }
}

static FACTORY: Mutex<Json> = Mutex::new(Json::Null);

fn factory_script() -> Json {
    lock(&FACTORY).clone()
}

#[derive(Default)]
struct Factory {
    prepares: u64,
    makes: Vec<Json>,
    lanes: Records,
}

impl EnvFactory for Factory {
    fn tags() -> Option<EnvTags> {
        let script = factory_script();
        let tags = given(script.get("tags"))?;
        Some(rlmesh::ext::env_tags_from_json(&tags.to_string()).expect("the factory script's tags"))
    }

    fn tag_params() -> Vec<TagParam> {
        let script = factory_script();
        let Some(params) = given(script.get("params")).and_then(Json::as_object) else {
            return Vec::new();
        };
        params
            .iter()
            .map(|(name, param)| {
                let choices = param["choices"].as_array().into_iter().flatten();
                let choices: Vec<Value> = choices.filter_map(|c| decode(c).ok()).collect();
                let default_ = choices.first().cloned().unwrap_or(Value::None);
                TagParam {
                    name: name.clone(),
                    default_,
                    choices,
                }
            })
            .collect()
    }

    fn reset_options() -> Vec<String> {
        vec!["trial_index".to_string()]
    }

    fn edition() -> Option<String> {
        factory_script()["edition"].as_str().map(str::to_string)
    }

    fn enumerate_variants() -> Result<Option<Vec<Variant>>> {
        let script = factory_script();
        let Some(ids) = given(script.get("variants")).and_then(Json::as_array) else {
            return Ok(None);
        };
        let variant = |id: &Json| {
            Variant::new(
                id.as_str().unwrap_or_default(),
                Kwargs::new(),
                VariantOptions::default(),
            )
        };
        Ok(Some(ids.iter().map(variant).collect()))
    }

    fn prepare(&mut self) -> Result<()> {
        self.prepares += 1;
        Ok(())
    }

    fn make(&mut self, kwargs: &Kwargs) -> Result<MadeEnv> {
        self.makes.push(encode(&Value::Dict(kwargs.clone())));
        let script = Arc::new(factory_script()["env"].clone());
        let env = ScriptedEnv::new(&script, self.lanes.len(), None)?;
        self.lanes.push(Arc::clone(&env.record));
        Ok(MadeEnv::env(env))
    }
}

#[derive(Default)]
struct Program {
    servers: Vec<(EnvServer, Records)>,
}

impl Program {
    fn handle(&mut self, op: &str, args: &Json) -> Out<Json> {
        match op {
            "hello" => Ok(json!({ "binding": "rust", "ops": OPS })),
            "env.serve" => self.env_serve(args),
            "server.wait" => {
                let timeout = args["timeout"].as_f64().map(Duration::from_secs_f64);
                Ok(json!({ "stopped": self.server(args)?.0.wait(timeout)? }))
            }
            "server.contract" => {
                let contract = self.server(args)?.0.env_contract();
                Ok(json!({ "num_envs": contract.num_envs(), "id": contract.id() }))
            }
            "server.shutdown" => {
                self.server(args)?.0.shutdown()?;
                Ok(json!({}))
            }
            "env.report" => Ok(report(&self.server(args)?.1)),
            "factory.describe" => {
                *lock(&FACTORY) = args["factory"].clone();
                Ok(json!({ "describe": encode(&Value::Dict(Factory::describe()?)) }))
            }
            "space.inspect" => space_inspect(args),
            "exit" => Ok(json!({})),
            other => Err(Fault::Unsupported(format!("no operation {other:?}"))),
        }
    }

    fn server(&self, args: &Json) -> Out<&(EnvServer, Records)> {
        let index = args["server"].as_u64().unwrap_or(0) as usize;
        let found = index
            .checked_sub(1)
            .and_then(|index| self.servers.get(index));
        found.ok_or_else(|| Fault::program(format!("no server {index}")))
    }

    fn env_serve(&mut self, args: &Json) -> Out<Json> {
        let script = Arc::new(args["script"].clone());
        let lanes = args["lanes"].as_u64().unwrap_or(1) as usize;
        let vector = args["vector"].as_bool() == Some(true);
        let tags = given(args.get("tags"))
            .map(|tags| rlmesh::ext::env_tags_from_json(&tags.to_string()))
            .transpose()?;
        let options = given(args.get("options")).map(|options| ServeOptions {
            close_timeout: options["close_timeout_seconds"]
                .as_f64()
                .map(Duration::from_secs_f64),
            ..ServeOptions::default()
        });
        let options = EnvServerOptions {
            address: args["address"].as_str().map(str::to_string),
            options,
            tags,
            close_env_on_shutdown: args["close_on_shutdown"].as_bool().unwrap_or(true),
            ..Default::default()
        };
        let lane = |k: usize| ScriptedEnv::new(&script, k, vector.then_some(k));
        let mut envs = (0..lanes).map(lane).collect::<Out<Vec<_>>>()?;
        let records = envs.iter().map(|env| Arc::clone(&env.record)).collect();
        let server = if vector {
            EnvServer::vector(
                ScriptedVectorEnv {
                    script: Arc::clone(&script),
                    lanes: envs,
                },
                options,
            )?
        } else if lanes == 1 {
            EnvServer::new(envs.remove(0), options)?
        } else {
            EnvServer::lanes(envs, options)?
        };
        server.start()?;
        let address = server.address().to_string();
        self.servers.push((server, records));
        Ok(json!({ "server": self.servers.len(), "address": address }))
    }
}

fn bound_json(bound: Option<BoxBound>) -> Json {
    let one = |bound: &Bound| match *bound {
        Bound::Bool(flag) => encode(&Value::Bool(flag)),
        Bound::Int(int) => encode(&Value::Int(int)),
        Bound::Uint(int) => json!(int),
        Bound::Float(float) => encode(&Value::Float(float)),
        _ => Json::Null,
    };
    match bound {
        Some(BoxBound::Uniform(bound)) => one(&bound),
        Some(BoxBound::Elementwise(bounds)) => bounds.iter().map(one).collect(),
        _ => Json::Null,
    }
}

fn space_fields(space: &Space) -> Json {
    let details = if let Some(boxed) = space.as_box() {
        json!({
            "bounds_kind": boxed.bounds_kind().map(|kind| kind.as_str()),
            "low": bound_json(boxed.low()),
            "high": bound_json(boxed.high()),
        })
    } else if let Some(discrete) = space.as_discrete() {
        json!({ "n": discrete.n(), "start": discrete.start() })
    } else if let Some(dict) = space.as_dict() {
        json!({
            "keys": dict.keys().collect::<Vec<_>>(),
            "children": dict.values().len(),
            "items": dict.items().len(),
            "spaces": dict.spaces().len(),
        })
    } else {
        json!({})
    };
    json!({
        "kind": space.kind().as_str(),
        "dtype": space.dtype().as_str(),
        "shape": space.shape(),
        "details": details,
    })
}

fn space_inspect(args: &Json) -> Out<Json> {
    let space = values::build_space(&args["space"])?;
    space.seed(args["seed"].as_u64());
    let sample = space.sample()?;
    let rebuilt = space_from_spec(space.spec().clone())?;
    let mut reply = space_fields(&space);
    reply["contains"] = json!(space.contains(&decode(&args["value"])?));
    reply["sample"] = encode(&sample);
    reply["rebuilt"] = space_fields(&rebuilt);
    Ok(reply)
}

fn outcome(result: Result<()>) -> Json {
    match result {
        Ok(()) => json!({ "ok": {} }),
        Err(error) => error_json(&error),
    }
}

fn serve_blocking(args: &Json) -> Out<Json> {
    let address = args["address"].as_str().unwrap_or(":0/env");
    if let Some(factory) = given(args.get("factory")) {
        *lock(&FACTORY) = factory.clone();
        ScriptedEnv::new(&Arc::new(factory["env"].clone()), 0, None)?;
        let options = EnvFactoryServeOptions {
            make_kwargs: decode_dict(args.get("make_kwargs"))?,
            ..Default::default()
        };
        let mut factory = Factory::default();
        let outcome = outcome(factory.serve(address, options));
        let mut report = report(&factory.lanes);
        report["prepares"] = json!(factory.prepares);
        report["makes"] = json!(factory.makes);
        return Ok(json!({ "outcome": outcome, "report": report }));
    }
    let env = ScriptedEnv::new(&Arc::new(args["script"].clone()), 0, None)?;
    let records = vec![Arc::clone(&env.record)];
    let options = EnvServerOptions {
        address: Some(address.to_string()),
        ..Default::default()
    };
    let result = EnvServer::new(env, options).and_then(|server| server.serve());
    Ok(json!({ "outcome": outcome(result), "report": report(&records) }))
}

fn converse(address: &str) -> std::io::Result<()> {
    let mut stream = TcpStream::connect(address)?;
    let reader = BufReader::new(stream.try_clone()?);
    let mut program = Program::default();
    for line in reader.lines() {
        let request: Json = serde_json::from_str(&line?)?;
        let op = request["op"].as_str().unwrap_or_default();
        let mut reply = match program.handle(op, &request["args"]) {
            Ok(ok) => json!({ "ok": ok }),
            Err(fault) => fault.reply(),
        };
        reply["id"] = request["id"].clone();
        stream.write_all(format!("{reply}\n").as_bytes())?;
        if op == "exit" {
            break;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        let at = args.iter().position(|arg| arg == name)?;
        args.get(at + 1).map(String::as_str)
    };
    let result = match (flag("--connect"), flag("--serve"), flag("--report")) {
        (Some(address), _, _) => converse(address).map_err(|err| err.to_string()),
        (None, Some(serve), Some(report)) => std::fs::read_to_string(serve)
            .map_err(|err| err.to_string())
            .and_then(|text| serde_json::from_str(&text).map_err(|err| err.to_string()))
            .map(|args: Json| {
                serve_blocking(&args).unwrap_or_else(
                    |fault| json!({ "outcome": fault.reply(), "report": { "lanes": [] } }),
                )
            })
            .and_then(|out| std::fs::write(report, out.to_string()).map_err(|err| err.to_string())),
        _ => {
            Err("usage: conformance_program --connect host:port | --serve args --report out".into())
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
