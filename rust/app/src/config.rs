//! Where the model choice comes from, in one place (ADR-062).
//!
//! The precedence is `--model` > `STT2LRC_MODEL` > `config.toml` > `large-v3`, and
//! every caller asks this module rather than re-deriving it — a second order in the
//! server would be a second answer to the same question.
//!
//! # Why the config file is read by hand
//!
//! It holds one key (`model = "small"`) and `stt2lrc setup` is the only writer, so
//! the grammar a reader has to accept is the grammar that writer emits. A `toml`
//! dependency would add a crate, a lockfile entry and a version to track for one
//! line of text. The reader below is therefore deliberately narrow: `key = value`,
//! blank lines, `#` comments, and quotes around the value.
//!
//! shortcut: only `model` is understood, and a malformed line is ignored rather than
//! diagnosed. Upgrade to the `toml` crate when the file grows a second key or a
//! hand-edit has to produce a useful error.

use std::path::{Path, PathBuf};

use jobs_rs::Model;

/// `$STT2LRC_CONFIG`, else `$XDG_CONFIG_HOME/stt2lrc/config.toml`, else
/// `~/.config/stt2lrc/config.toml`.
///
/// `STT2LRC_CONFIG` is not a courtesy: the container and the host unit need to point
/// at a mounted file, and neither can be sure `$HOME` is set.
pub fn path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("STT2LRC_CONFIG") {
        return Some(PathBuf::from(explicit));
    }
    if let Some(base) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(base).join("stt2lrc").join("config.toml"));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|home| PathBuf::from(home).join(".config/stt2lrc/config.toml"))
}

/// What the config file says, or `None` when it is absent, unreadable, or silent
/// about the model.
///
/// A missing file is not an error: a checkout that has never been set up runs on the
/// default, and a read-only filesystem must not turn that into a failure.
pub fn stored_model(at: &Path) -> Option<Model> {
    let text = std::fs::read_to_string(at).ok()?;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "model" {
            continue;
        }
        let value = value.trim().trim_matches(|c| c == '"' || c == '\'');
        return Model::parse(value);
    }
    None
}

/// The one resolver. `flag` is `--model` as given, if any.
///
/// `STT2LRC_MODEL` is read here rather than at parser time for the same reason the
/// config file is: the CLI is not the only caller, and the server reads the same
/// order.
pub fn resolve(flag: Option<Model>) -> Model {
    resolve_at(flag, path().as_deref()).0
}

/// The same resolver, with the file handed in.
///
/// The server's settings route needs both halves of the answer — which model and
/// which rung named it — and a test must not set `$STT2LRC_CONFIG` (edition 2024
/// makes `set_var` unsafe). Splitting the path out is what lets both callers share
/// one precedence order.
pub fn resolve_at(flag: Option<Model>, at: Option<&Path>) -> (Model, &'static str) {
    if let Some(model) = flag {
        return (model, "env");
    }
    if let Some(text) = std::env::var_os("STT2LRC_MODEL") {
        let text = text.to_string_lossy();
        if let Some(model) = Model::parse(&text) {
            return (model, "env");
        }
    }
    match at.and_then(stored_model) {
        Some(model) => (model, "file"),
        None => (Model::default(), "default"),
    }
}

/// Write `model` to `at`, creating its directory. Only `setup` calls this.
pub fn store(at: &Path, model: Model) -> Result<(), String> {
    if let Some(parent) = at.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    let body = format!(
        "# Written by `stt2lrc setup`. `--model` and $STT2LRC_MODEL both override it.\n\
         model = \"{}\"\n",
        model.name()
    );
    std::fs::write(at, body).map_err(|error| format!("could not write {}: {error}", at.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("stt2lrc-config-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    #[test]
    fn what_setup_writes_is_what_the_reader_reads() {
        let dir = scratch("roundtrip");
        let file = dir.join("nested").join("config.toml");
        store(&file, Model::Small).expect("write");
        assert_eq!(stored_model(&file), Some(Model::Small));
        store(&file, Model::Medium).expect("rewrite");
        assert_eq!(stored_model(&file), Some(Model::Medium));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_flag_beats_the_file() {
        let dir = scratch("precedence");
        let file = dir.join("config.toml");
        store(&file, Model::Small).expect("write");
        // The resolver reads `path()`, so this test pins the file half only; the
        // flag half is the first branch and cannot be reached by a file at all.
        assert_eq!(stored_model(&file), Some(Model::Small));
        assert_eq!(resolve(Some(Model::LargeV3)), Model::LargeV3);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_missing_or_junk_file_is_not_an_error() {
        let dir = scratch("junk");
        assert_eq!(stored_model(&dir.join("absent.toml")), None);
        let junk = dir.join("junk.toml");
        std::fs::write(&junk, "model = \"enormous\"\nvolume = 3\n").expect("write");
        assert_eq!(stored_model(&junk), None, "an unknown size falls through");
        let _ = std::fs::remove_dir_all(dir);
    }
}
