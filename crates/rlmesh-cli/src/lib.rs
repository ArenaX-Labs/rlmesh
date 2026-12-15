mod auth;
mod build;
mod check;
mod cli;
mod container;
mod devices;
mod doctor;
mod eval_run;
mod host;
mod host_identity;
pub mod image_check;
mod manifest;
mod pair;
mod platform;
mod profile;
mod provision;
mod publish;
mod registry;
mod render;
#[cfg(unix)]
mod sys;
pub mod variant;

use std::ffi::{OsStr, OsString};
use std::io::Write;

use anyhow::Result;
use clap::error::ErrorKind;
use clap::{ColorChoice, CommandFactory, FromArgMatches};
use cli::{Cli, Command};
use render::{Style, write_error, write_heading, write_key_value};
use rlmesh::binding::managed::ProfileStore;
pub use rlmesh::binding::managed::Settings;

/// Runs the CLI with settings taken from the environment.
pub async fn run_cli(
    argv: Vec<OsString>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    stdout_is_terminal: bool,
    stderr_is_terminal: bool,
) -> Result<i32> {
    run_cli_in(
        Settings::from_env(),
        argv,
        stdout,
        stderr,
        stdout_is_terminal,
        stderr_is_terminal,
    )
    .await
}

/// Runs the CLI with explicit settings (file locations, keychain use, API key),
/// so a test or an embedder can confine it without touching the process
/// environment.
pub async fn run_cli_in(
    settings: Settings,
    argv: Vec<OsString>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    stdout_is_terminal: bool,
    stderr_is_terminal: bool,
) -> Result<i32> {
    let stdout_style = Style::for_terminal(stdout_is_terminal);
    let stderr_style = Style::for_terminal(stderr_is_terminal);
    let command = Cli::command()
        .color(ColorChoice::Never)
        .version(build::VERSION_LINE.as_str())
        .mut_subcommand("host", |host| {
            host.version(build::VERSION_LINE.as_str())
                .display_name("rlmeshd")
        });
    let cli = match command
        .try_get_matches_from(std::iter::once(OsString::from("rlmesh")).chain(argv))
        .and_then(|matches| Cli::from_arg_matches(&matches))
    {
        Ok(cli) => cli,
        Err(error) => {
            let exit_code = error.exit_code();
            match error.kind() {
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => write!(stdout, "{error}")?,
                _ => write!(stderr, "{error}")?,
            }
            return Ok(exit_code);
        }
    };

    let mut profiles = match &cli.command {
        Command::Version
        | Command::Check(_)
        | Command::CheckImage(_)
        | Command::Describe(_)
        | Command::Host(_)
        | Command::Cockpit(_)
        | Command::Devices(_)
        | Command::Pair(_)
        | Command::HostIdentity(_)
        | Command::Eval(cli::EvalArgs {
            command: cli::EvalCommand::Run(_) | cli::EvalCommand::Report(_),
        })
        | Command::Registry(cli::RegistryArgs {
            command: cli::RegistryCommand::Publish(_),
        }) => None,
        _ => match ProfileStore::load(&settings) {
            Ok(profiles) => Some(profiles),
            Err(error) => {
                write_error(stderr, stderr_style, &error)?;
                return Ok(1);
            }
        },
    };

    let result = match cli.command {
        Command::Version => version(stdout, stdout_style).map(|()| 0),
        Command::Login(args) => {
            auth::login(profile_store(&mut profiles), &args, stdout, stdout_style)
                .await
                .map(|()| 0)
        }
        Command::Logout(args) => {
            auth::logout(profile_store(&mut profiles), &args, stdout, stdout_style)
                .await
                .map(|()| 0)
        }
        Command::Whoami(args) => {
            auth::whoami(profile_store(&mut profiles), &args, stdout, stdout_style).await
        }
        Command::Registry(args) => match args.command {
            cli::RegistryCommand::Login(args) => {
                registry::registry_login(profile_store(&mut profiles), &args, stdout, stdout_style)
                    .await
                    .map(|()| 0)
            }
            cli::RegistryCommand::Publish(args) => publish::publish(&args, stdout, stdout_style),
            cli::RegistryCommand::CredentialHelper(args) => {
                registry::credential_helper(profile_store(&mut profiles), &args, stdout).await
            }
        },
        Command::Profile(args) => match args.command {
            cli::ProfileCommand::List(args) => {
                profile::profile_list(profile_store(&mut profiles), &args, stdout, stdout_style)
                    .map(|()| 0)
            }
            cli::ProfileCommand::Use { name } => {
                profile::profile_use(profile_store(&mut profiles), &name, stdout, stdout_style)
                    .map(|()| 0)
            }
            cli::ProfileCommand::Remove { name } => {
                profile::profile_remove(profile_store(&mut profiles), &name, stdout, stdout_style)
                    .map(|()| 0)
            }
        },
        Command::Org(args) => match args.command {
            cli::OrgCommand::List(args) => {
                auth::org_list(profile_store(&mut profiles), &args, stdout, stdout_style)
                    .await
                    .map(|()| 0)
            }
            cli::OrgCommand::Switch { id, profile } => auth::org_switch(
                profile_store(&mut profiles),
                &id,
                &profile,
                stdout,
                stdout_style,
            )
            .await
            .map(|()| 0),
        },
        Command::Token(args) => platform::token(profile_store(&mut profiles), &args, stdout)
            .await
            .map(|()| 0),
        Command::Eval(args) => match args.command {
            cli::EvalCommand::Submit(args) => {
                platform::submit(profile_store(&mut profiles), &args, stdout, stdout_style).await
            }
            cli::EvalCommand::List(args) => {
                platform::list(profile_store(&mut profiles), &args, stdout, stdout_style)
                    .await
                    .map(|()| 0)
            }
            cli::EvalCommand::Get(args) => {
                platform::get(profile_store(&mut profiles), &args, stdout)
                    .await
                    .map(|()| 0)
            }
            cli::EvalCommand::Wait(args) => {
                platform::wait(profile_store(&mut profiles), &args, stdout, stdout_style).await
            }
            cli::EvalCommand::Cancel(args) => {
                platform::cancel(profile_store(&mut profiles), &args, stdout, stdout_style)
                    .await
                    .map(|()| 0)
            }
            cli::EvalCommand::Report(args) => eval_report(&args, stdout).map(|()| 0),
            cli::EvalCommand::Run(args) => eval_run::eval_run(&args, stdout, stderr),
        },
        Command::Check(args) => check::check_target(&args, stdout, stdout_style),
        Command::CheckImage(args) => check::check_image(&args, stdout, stdout_style),
        Command::Describe(args) => check::describe(&args, stdout, stderr),
        Command::Host(args) => host::host(&args, stdout, stderr).await.map(|()| 0),
        #[cfg(feature = "cockpit")]
        Command::Cockpit(args) => rlmesh_cockpit::cli::run(*args)
            .await
            .map(|()| 0)
            .map_err(|err| anyhow::anyhow!(err)),
        #[cfg(not(feature = "cockpit"))]
        Command::Cockpit(_) => {
            writeln!(
                stderr,
                "this rlmesh build has no cockpit (the Linux ARM wheel leaves it out): \
                 run `rlmesh cockpit` on a desktop machine, or `cargo install rlmesh-cockpit`"
            )?;
            Ok(2)
        }
        Command::Devices(args) => devices::devices(&args, stdout).map(|()| 0),
        Command::Pair(args) => pair::pair(&args, stdout).await.map(|()| 0),
        Command::Doctor(args) => doctor::doctor(&args, stdout, stdout_style),
        Command::Bench(args) => doctor::bench(&args, stdout, stdout_style),
        Command::HostIdentity(args) => host_identity::host_identity(&args, stdout).map(|()| 0),
    };

    match result {
        Ok(code) => Ok(code),
        Err(error) => {
            write_error(stderr, stderr_style, &error)?;
            Ok(1)
        }
    }
}

fn eval_report(args: &cli::EvalReportArgs, stdout: &mut impl Write) -> Result<()> {
    let report = rlmesh::binding::report::EvalReport::load(&args.paths)?;
    if args.json {
        writeln!(
            stdout,
            "{}",
            serde_json::to_string_pretty(&report.to_json())?
        )?;
    } else {
        writeln!(stdout, "{}", report.format_table())?;
    }
    Ok(())
}

/// The arguments the binary stands for when started under another name
/// (a `docker-credential-rlmesh` or `rlmeshd` link to `rlmesh`).
pub fn invoked_as(argv0: &OsStr) -> &'static [&'static str] {
    match std::path::Path::new(argv0)
        .file_stem()
        .and_then(OsStr::to_str)
    {
        Some("docker-credential-rlmesh") => &["registry", "credential-helper"],
        Some("rlmeshd") => &["host"],
        _ => &[],
    }
}

/// Terminal entrypoint shared by the `rlmesh` and `docker-credential-rlmesh`
/// binaries; `prefix` routes the latter to its subcommand.
pub async fn run_terminal(prefix: &[&str]) -> i32 {
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    let stdout_is_terminal = std::io::IsTerminal::is_terminal(&stdout);
    let stderr_is_terminal = std::io::IsTerminal::is_terminal(&stderr);

    let argv = prefix
        .iter()
        .map(OsString::from)
        .chain(std::env::args_os().skip(1))
        .collect();
    match run_cli(
        argv,
        &mut stdout,
        &mut stderr,
        stdout_is_terminal,
        stderr_is_terminal,
    )
    .await
    {
        Ok(code) => code,
        Err(error) => {
            #[allow(clippy::print_stderr)]
            {
                eprintln!("Error: {error:#}");
            }
            1
        }
    }
}

fn profile_store(profiles: &mut Option<ProfileStore>) -> &mut ProfileStore {
    profiles
        .as_mut()
        .expect("profile command has profile state")
}

fn version(stdout: &mut impl Write, style: Style) -> Result<()> {
    let info = rlmesh::build_info();
    write_heading(stdout, style, "RLMesh CLI")?;
    write_key_value(stdout, style, "Version", env!("CARGO_PKG_VERSION"))?;
    write_key_value(
        stdout,
        style,
        "Build",
        &build::build_kind(info.build_source, info.git),
    )?;
    write_key_value(
        stdout,
        style,
        "Edition",
        rlmesh_proto::CURRENT_WORKFLOW_EDITION,
    )?;
    write_key_value(
        stdout,
        style,
        "Session wire",
        &info.session_wire_revision.to_string(),
    )?;
    write_key_value(stdout, style, "Distribution", &cli_distribution())?;
    Ok(())
}

fn cli_distribution() -> String {
    cli_distribution_from(std::env::var_os("RLMESH_CLI_DISTRIBUTION"))
}

fn cli_distribution_from(value: Option<OsString>) -> String {
    value
        .as_deref()
        .and_then(OsStr::to_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("standalone")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn run_for_test(args: &[&str]) -> (i32, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = run_cli(
            args.iter().map(OsString::from).collect(),
            &mut stdout,
            &mut stderr,
            false,
            false,
        )
        .await
        .unwrap();
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn links_to_the_binary_stand_for_their_commands() {
        assert_eq!(
            invoked_as(OsStr::new("/opt/homebrew/bin/docker-credential-rlmesh")),
            ["registry", "credential-helper"]
        );
        assert_eq!(invoked_as(OsStr::new("rlmeshd")), ["host"]);
        assert!(invoked_as(OsStr::new("rlmesh")).is_empty());
        assert!(invoked_as(OsStr::new("/usr/local/bin/rlmesh")).is_empty());
    }

    #[tokio::test]
    async fn help_lists_real_commands_and_omits_viewer() {
        let (code, stdout, stderr) = run_for_test(&["--help"]).await;

        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        assert!(stdout.contains("version"));
        assert!(stdout.contains("login"));
        assert!(stdout.contains("logout"));
        assert!(stdout.contains("registry"));
        assert!(stdout.contains("profile"));
        assert!(stdout.contains("whoami"));
        assert!(stdout.contains("token"));
        assert!(stdout.contains("eval"));
        assert!(stdout.contains("check"));
        assert!(stdout.contains("check-image"));
        assert!(stdout.contains("describe"));
        assert!(stdout.contains("doctor"));
        assert!(stdout.contains("bench"));
        assert!(!stdout.contains("viewer"));

        let mut command = cli::Cli::command();
        let subcommands: Vec<&str> = command.get_subcommands().map(|c| c.get_name()).collect();
        for command_name in ["auth", "init", "probe", "build", "catalog"] {
            assert!(!subcommands.contains(&command_name), "{command_name}");
        }

        let help = command.render_help().to_string();
        assert!(!help.contains("viewer"));
    }

    #[tokio::test]
    async fn version_reports_cli_version_and_distribution() {
        let (code, stdout, stderr) = run_for_test(&["version"]).await;

        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        assert!(stdout.contains(env!("CARGO_PKG_VERSION")));
        assert!(stdout.contains(rlmesh_proto::CURRENT_WORKFLOW_EDITION));
        assert!(stdout.contains("Distribution"));
        let info = rlmesh::build_info();
        assert!(
            stdout.contains(&build::build_kind(info.build_source, info.git)),
            "{stdout}"
        );
        assert!(
            stdout.contains(&format!(
                "Session wire  {}",
                rlmesh_session::wire::version::WIRE_REVISION
            )),
            "{stdout}"
        );
        assert!(!stdout.contains('\x1b'));
    }

    #[tokio::test]
    async fn dash_dash_version_prints_one_short_line() {
        for flag in ["--version", "-V"] {
            let (code, stdout, stderr) = run_for_test(&[flag]).await;

            assert_eq!(code, 0);
            assert!(stderr.is_empty());
            assert_eq!(stdout, format!("rlmesh {}\n", *build::VERSION_LINE));
            assert!(!stdout.contains("edition"), "{stdout}");
            assert!(!stdout.contains("session wire"), "{stdout}");
        }
    }

    #[tokio::test]
    async fn rlmeshd_version_prints_one_short_line_under_its_own_name() {
        for flag in ["--version", "-V"] {
            let (code, stdout, stderr) =
                run_for_test(&[invoked_as(OsStr::new("rlmeshd")), &[flag]].concat()).await;

            assert_eq!(code, 0);
            assert!(stderr.is_empty(), "{stderr}");
            assert_eq!(stdout, format!("rlmeshd {}\n", *build::VERSION_LINE));
        }
    }

    #[tokio::test]
    async fn invalid_command_is_plain_and_goes_to_stderr() {
        let (code, stdout, stderr) = run_for_test(&["not-a-command"]).await;

        assert_eq!(code, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("unrecognized subcommand"));
        assert!(!stderr.contains('\x1b'));
    }

    #[test]
    fn distribution_defaults_to_standalone() {
        assert_eq!(cli_distribution_from(None), "standalone");
        assert_eq!(
            cli_distribution_from(Some(OsString::from("  "))),
            "standalone"
        );
        assert_eq!(
            cli_distribution_from(Some(OsString::from("python-wheel"))),
            "python-wheel"
        );
    }
}
