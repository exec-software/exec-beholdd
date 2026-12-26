use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{ensure, Result};
use beholdd_runtime::{Generation, ModelProfile};
use serde_json::{json, Value};

static APPEND_LOCK: Mutex<()> = Mutex::new(());

pub(crate) struct InferenceMetrics {
    path: PathBuf,
    started: Instant,
    record: Value,
    finished: bool,
}

impl InferenceMetrics {
    pub(crate) fn new(
        profile: ModelProfile,
        request_id: &str,
        created: u64,
        model: &str,
        prompt_bytes: usize,
        streaming: bool,
        tool_results: usize,
        offered_tools: usize,
    ) -> Option<Self> {
        Some(Self {
            path: profile.metrics_path?,
            started: Instant::now(),
            record: json!({
                "request_id": request_id,
                "created_unix": created,
                "model": model,
                "checkpoint_sha256": profile.checkpoint_sha256,
                "rendered_prompt_bytes": prompt_bytes,
                "offered_tools": offered_tools,
                "tool_results": tool_results,
                "streaming": streaming,
            }),
            finished: false,
        })
    }

    pub(crate) fn finish(
        &mut self,
        generation: &Generation,
        finish_reason: &str,
        tool_calls: usize,
    ) {
        self.record["status"] = json!("completed");
        self.record["prompt_bytes"] = json!(generation.prompt_tokens);
        self.record["dropped_prompt_bytes"] = json!(self.record["rendered_prompt_bytes"]
            .as_u64()
            .unwrap_or_default()
            .saturating_sub(generation.prompt_tokens as u64));
        self.record["generated_bytes"] = json!(generation.completion_tokens);
        self.record["finish_reason"] = json!(finish_reason);
        self.record["generated_tool_calls"] = json!(tool_calls);
        self.finished = true;
    }
}

impl Drop for InferenceMetrics {
    fn drop(&mut self) {
        if !self.finished {
            self.record["status"] = json!("failed_or_cancelled");
        }
        self.record["elapsed_ms"] = json!(self.started.elapsed().as_millis() as u64);
        let mut line = self.record.to_string();
        line.push('\n');
        if let Err(error) = append_record(&self.path, line.as_bytes()) {
            eprintln!("could not append inference metrics: {error}");
        }
    }
}

const MAX_RECORD_BYTES: usize = 16 * 1024;

fn check_file(metadata: &Metadata) -> Result<()> {
    ensure!(metadata.is_file(), "metrics target must be a regular file");
    #[cfg(unix)]
    ensure!(
        metadata.nlink() == 1,
        "metrics target must have a single link"
    );
    Ok(())
}

fn check_journal(file: &mut File) -> Result<()> {
    // Inspect only one bounded record, even if the path names a large binary checkpoint.
    let mut first = Vec::new();
    BufReader::new(Read::by_ref(file).take(MAX_RECORD_BYTES as u64))
        .read_until(b'\n', &mut first)?;
    ensure!(
        first.ends_with(b"\n"),
        "missing or oversized metrics record"
    );
    let row: Value =
        serde_json::from_slice(&first).map_err(|_| anyhow::anyhow!("invalid metrics record"))?;
    ensure!(
        matches!(
            row["status"].as_str(),
            Some("completed" | "failed_or_cancelled")
        ) && ["request_id", "model"]
            .iter()
            .all(|key| row[*key].as_str().is_some_and(|s| !s.is_empty()))
            && row["checkpoint_sha256"].as_str().is_some_and(
                |pin| pin.len() == 64 && pin.bytes().all(|byte| byte.is_ascii_hexdigit())
            )
            && row["streaming"].is_boolean()
            && [
                "created_unix",
                "rendered_prompt_bytes",
                "offered_tools",
                "tool_results",
                "elapsed_ms"
            ]
            .iter()
            .all(|key| row[*key].is_u64()),
        "unrecognized inference metrics record"
    );
    file.seek(SeekFrom::End(-1))?;
    let mut last = [0];
    file.read_exact(&mut last)?;
    ensure!(last == [b'\n'], "incomplete metrics journal");
    Ok(())
}

fn append_record(path: &Path, line: &[u8]) -> Result<()> {
    ensure!(line.len() <= MAX_RECORD_BYTES, "oversized metrics record");
    let _lock = APPEND_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for parent in path
        .ancestors()
        .skip(1)
        .filter(|p| !p.as_os_str().is_empty())
    {
        ensure!(
            fs::symlink_metadata(parent)?.is_dir(),
            "invalid metrics directory"
        );
    }
    // Refuse special files before opening them. A new journal must be created
    // exclusively so a racing writer cannot redirect creation to a dangling link.
    let mut options = OpenOptions::new();
    options.read(true).append(true);
    match fs::symlink_metadata(path) {
        Ok(metadata) => check_file(&metadata)?,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            options.create_new(true);
        }
        Err(error) => return Err(error.into()),
    }
    #[cfg(unix)]
    options
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let mut file = options.open(path)?;
    let opened = file.metadata()?;
    check_file(&opened)?;
    if opened.len() != 0 {
        check_journal(&mut file)?;
    }
    // Retain the validated descriptor for the append. Reject replacement, new
    // aliases, and concurrent changes observed during validation.
    let current = fs::symlink_metadata(path)?;
    check_file(&current)?;
    #[cfg(unix)]
    ensure!(
        (opened.dev(), opened.ino()) == (current.dev(), current.ino()),
        "metrics target replaced"
    );
    ensure!(opened.len() == current.len(), "metrics target changed");
    file.write_all(line)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct JournalDir(PathBuf);

    impl JournalDir {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(crate::next_response_id());
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for JournalDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn failed_request(path: &Path) {
        drop(InferenceMetrics::new(
            ModelProfile {
                display_name: "Byte fixture".into(),
                context_bytes: 128,
                max_output_bytes: 32,
                checkpoint_sha256: "a".repeat(64),
                metrics_path: Some(path.into()),
            },
            "chatcmpl-beholdd-test",
            1,
            "fixture",
            2,
            false,
            0,
            0,
        ));
    }

    #[test]
    fn failed_requests_create_and_extend_a_private_journal() {
        let dir = JournalDir::new();
        let path = dir.0.join("metrics.jsonl");
        failed_request(&path);
        failed_request(&path);
        #[cfg(unix)]
        assert_eq!(path.metadata().unwrap().mode() & 0o777, 0o600);
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 2);
        for line in text.lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            assert_eq!(row["status"], "failed_or_cancelled");
        }
    }

    #[test]
    fn failed_requests_leave_checkpoints_and_unrecognized_journals_untouched() {
        let dir = JournalDir::new();
        let path = dir.0.join("model.pt");
        failed_request(&path);
        let valid = fs::read(&path).unwrap();
        for original in [
            b"PK\x03\x04\0\0archive/data.pkl\n".to_vec(),
            b"{\"request_id\":\"other\",\"status\":\"completed\"}\n".to_vec(),
            [vec![b' '; MAX_RECORD_BYTES], valid.clone()].concat(),
            [valid.as_slice(), b"{\"unfinished\""].concat(),
        ] {
            fs::write(&path, &original).unwrap();
            failed_request(&path);
            assert_eq!(fs::read(&path).unwrap(), original);
        }
    }

    #[cfg(unix)]
    #[test]
    fn reject_links_and_special_files_even_for_an_empty_target() {
        use std::os::unix::fs::symlink;

        let dir = JournalDir::new();
        let target = dir.0.join("checkpoint.pt");
        let link = dir.0.join("metrics.jsonl");
        symlink(&target, &link).unwrap();
        failed_request(&link);
        assert!(!target.exists());
        File::create(&target).unwrap();
        failed_request(&link);
        let linked_dir = dir.0.join("alias");
        symlink(&dir.0, &linked_dir).unwrap();
        failed_request(&linked_dir.join("checkpoint.pt"));
        let hardlink = dir.0.join("hardlink");
        fs::hard_link(&target, &hardlink).unwrap();
        failed_request(&hardlink);
        assert_eq!(target.metadata().unwrap().len(), 0);

        let fifo = dir.0.join("fifo");
        use std::os::unix::ffi::OsStrExt;
        let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: name is NUL-terminated and lives through the call.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        assert!(append_record(&fifo, b"{}\n").is_err());
        assert!(append_record(&dir.0, b"{}\n").is_err());
    }
}
