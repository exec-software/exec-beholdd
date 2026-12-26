//! Offline CPU inference on a single local image.

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;

use anyhow::Context;
use beholdd_runtime::vision::{answer, VisionRequest, MAX_OUTPUT_TOKENS};

use super::{ensure_unset, option_value, CliError};

const DEFAULT_MAX_TOKENS: usize = 16;
const DEFAULT_MEMORY_BYTES: u64 = 1536 << 20;

pub(super) fn parse(
    mut arguments: impl Iterator<Item = OsString>,
) -> Result<VisionRequest, CliError> {
    let mut model = None;
    let mut projector = None;
    let mut image = None;
    let mut prompt = None;
    let mut max_tokens = None;
    let mut memory_budget_bytes = None;

    while let Some(argument) = arguments.next() {
        match argument.to_str() {
            Some("--model") => set_path(&mut model, "--model", &mut arguments)?,
            Some("--projector") => set_path(&mut projector, "--projector", &mut arguments)?,
            Some("--image") => set_path(&mut image, "--image", &mut arguments)?,
            Some("--prompt") => {
                ensure_unset(&prompt, "--prompt")?;
                let text = option_value(&mut arguments, "--prompt")?
                    .into_string()
                    .map_err(|_| CliError::NonUnicodeValue("--prompt"))?;
                if text.trim().is_empty() {
                    return Err(CliError::InvalidValue("--prompt", "nonempty text"));
                }
                prompt = Some(text);
            }
            Some("--max-tokens") => {
                ensure_unset(&max_tokens, "--max-tokens")?;
                let value = option_value(&mut arguments, "--max-tokens")?;
                max_tokens = Some(
                    value
                        .to_str()
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|n| (1..=MAX_OUTPUT_TOKENS).contains(n))
                        .ok_or(CliError::InvalidValue(
                            "--max-tokens",
                            "an integer from 1 through 512",
                        ))?,
                );
            }
            Some("--memory-budget-bytes") => {
                ensure_unset(&memory_budget_bytes, "--memory-budget-bytes")?;
                let value = option_value(&mut arguments, "--memory-budget-bytes")?;
                memory_budget_bytes = Some(
                    value
                        .to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .filter(|n| *n > 0)
                        .ok_or(CliError::InvalidValue(
                            "--memory-budget-bytes",
                            "a positive byte count",
                        ))?,
                );
            }
            _ => return Err(CliError::UnknownArgument(argument)),
        }
    }

    Ok(VisionRequest {
        model: model.ok_or(CliError::MissingArgument("--model"))?,
        projector: projector.ok_or(CliError::MissingArgument("--projector"))?,
        image: image.ok_or(CliError::MissingArgument("--image"))?,
        prompt: prompt.ok_or(CliError::MissingArgument("--prompt"))?,
        max_tokens: max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        memory_budget_bytes: memory_budget_bytes.unwrap_or(DEFAULT_MEMORY_BYTES),
    })
}

fn set_path(
    slot: &mut Option<PathBuf>,
    name: &'static str,
    arguments: &mut impl Iterator<Item = OsString>,
) -> Result<(), CliError> {
    ensure_unset(slot, name)?;
    let value = option_value(arguments, name)?;
    if value.is_empty() {
        return Err(CliError::InvalidValue(name, "a nonempty path"));
    }
    *slot = Some(value.into());
    Ok(())
}

pub(super) async fn run(request: VisionRequest) -> anyhow::Result<()> {
    let text = tokio::task::spawn_blocking(move || answer(request))
        .await
        .context("joining the vision inference task")??;
    writeln!(std::io::stdout().lock(), "{text}").context("writing the vision answer")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse_args_with_env, Command};

    const REQUIRED: [&str; 8] = [
        "--model",
        "local/model.gguf",
        "--projector",
        "projector.gguf",
        "--image",
        "my image.ppm",
        "--prompt",
        "  What color?  ",
    ];

    fn command(options: &[&str]) -> Result<Command, CliError> {
        parse_args_with_env(
            ["beholdd", "vision"]
                .into_iter()
                .chain(options.iter().copied()),
            |key| panic!("offline vision must not inspect {key}"),
        )
    }

    #[test]
    fn parses_vision_without_environment_or_server_configuration() {
        assert_eq!(
            command(&REQUIRED).unwrap(),
            Command::Vision(VisionRequest {
                model: "local/model.gguf".into(),
                projector: "projector.gguf".into(),
                image: "my image.ppm".into(),
                prompt: "  What color?  ".into(),
                max_tokens: 16,
                memory_budget_bytes: 1_610_612_736,
            })
        );
        for n in ["1", "512"] {
            let mut options = vec!["--max-tokens", n, "--memory-budget-bytes", "5000000000"];
            options.extend(REQUIRED);
            let Command::Vision(request) = command(&options).unwrap() else {
                panic!("expected vision");
            };
            assert_eq!(request.max_tokens, n.parse::<usize>().unwrap());
            assert_eq!(request.memory_budget_bytes, 5_000_000_000);
        }
    }

    #[test]
    fn rejects_missing_empty_duplicate_and_unknown_vision_options() {
        for index in (0..REQUIRED.len()).step_by(2) {
            let name = REQUIRED[index];
            let mut omitted = REQUIRED.to_vec();
            omitted.drain(index..index + 2);
            assert_eq!(command(&omitted), Err(CliError::MissingArgument(name)));
            let mut empty = REQUIRED;
            empty[index + 1] = "";
            assert!(matches!(command(&empty), Err(CliError::InvalidValue(_, _))));
        }
        for name in REQUIRED
            .iter()
            .copied()
            .step_by(2)
            .chain(["--max-tokens", "--memory-budget-bytes"])
        {
            let mut options = REQUIRED.to_vec();
            if !options.contains(&name) {
                options.extend([name, "1"]);
            }
            options.extend([name, "1"]);
            assert_eq!(command(&options), Err(CliError::DuplicateArgument(name)));
            assert_eq!(command(&[name, "--bad"]), Err(CliError::MissingValue(name)));
        }
        assert_eq!(
            command(&["--config", "server.yaml"]),
            Err(CliError::UnknownArgument("--config".into()))
        );
    }

    #[test]
    fn rejects_whitespace_prompt_invalid_counts_and_overflow() {
        let mut blank = REQUIRED;
        blank[7] = " \t\n";
        assert_eq!(
            command(&blank),
            Err(CliError::InvalidValue("--prompt", "nonempty text"))
        );
        for (name, bad) in [
            ("--max-tokens", "513"),
            ("--max-tokens", "0"),
            ("--max-tokens", "-1"),
            ("--max-tokens", "1.5"),
            ("--memory-budget-bytes", "0"),
            ("--memory-budget-bytes", "18446744073709551616"),
            ("--memory-budget-bytes", "1 GiB"),
        ] {
            let mut options = REQUIRED.to_vec();
            options.extend([name, bad]);
            assert!(
                matches!(command(&options), Err(CliError::InvalidValue(option, _)) if option == name)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn file_names_remain_native_but_prompt_must_be_unicode() {
        use std::os::unix::ffi::OsStringExt;
        let mut options = REQUIRED.map(OsString::from);
        let bytes = OsString::from_vec(vec![0xff]);
        options[5] = bytes.clone();
        let request = parse(options.clone().into_iter()).unwrap();
        assert_eq!(request.image, PathBuf::from(bytes.clone()));
        options[7] = bytes;
        assert_eq!(
            parse(options.into_iter()),
            Err(CliError::NonUnicodeValue("--prompt"))
        );
    }
}
