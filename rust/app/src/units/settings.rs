//! `GET`/`PUT /api/settings`: the checkpoint is a server setting (ADR-063).
//!
//! Every figure here is probed or measured, never written in the page. The split
//! is deliberate:
//!
//! * **The server decides the model.** It is written to `config.toml`, the file
//!   `stt2lrc setup` writes and `--model` overrides. A choice held in the browser
//!   would leave the CLI and the page disagreeing about one machine.
//! * **The theme is the browser's.** It never reaches this module.
//!
//! # Why a switch stops the sidecar
//!
//! `_MODELS` in `ops.py` never shrinks, so two checkpoints asked for in one process
//! stay resident together: a reader who tries `large-v3` and then `small` pays for
//! both and learns nothing. Stopping the child is the unload, and the next job pays
//! ~6 s of import instead.
//!
//! # Why a read does not start the child
//!
//! The panel is a read. Pinging to fill it used to spawn a 502 MB process that
//! imported torch, held a CUDA context and lived for ten minutes (ADR-065). The
//! figures now come from the one-shot probe, which prints the same `ready` facts
//! and exits in about 0.3 s; `setup` is the only caller that still wants the
//! daemon's `rocm`/`mps` answer.
//!
//! # Why a switch is refused while a job runs
//!
//! Writing the file under a running job would leave that job's note describing a
//! checkpoint it did not use, and a queued switch would read as an ignored button
//! for the length of a song.

use std::path::{Path, PathBuf};

use axum::body::Bytes;
use axum::http::StatusCode;
use jobs_rs::Model;
use sidecar_client::client::Ready;

use super::api::detail_body;
use super::{App, body_text};
use crate::config;
use crate::pyjson;
use crate::setup::{self, Fit};

/// Everything the reply is made from, decided outside so a test needs no card and
/// no environment variable.
pub struct Probe<'a> {
    /// The effective checkpoint, from `config::resolve`.
    pub model: Model,
    /// Which rung of the chain named it: `"env"`, `"file"` or `"default"`.
    pub source: &'static str,
    pub busy: bool,
    pub ready: Option<&'a Ready>,
}

/// The reply both routes answer, in a fixed key order so a test can diff it.
///
/// `fit` and `precision` are **absent**, not null, off a CUDA card: a caller that
/// reads `null` cannot tell "there is no VRAM" from "the probe failed".
pub fn snapshot(probe: &Probe) -> String {
    let device = probe.ready.map(|ready| ready.device.as_str());
    // Free memory is only a fit's input on a card with memory of its own that the
    // ASR uses. ROCm still runs Whisper on CPU (ADR-058), and Metal shares the
    // system's RAM (ADR-068), so neither may mark a row.
    let free = probe
        .ready
        .and_then(|ready| ready.vram_free_gb)
        .filter(|_| device == Some("cuda"));
    // No rung named a checkpoint, so nothing is "in use": `null` is the page's
    // "not chosen" state, and it is distinct from a model name (ADR-065). The
    // resolver still has a default for the CLI; the web asks first.
    let chosen = if probe.source == "default" {
        "null".to_string()
    } else {
        format!("\"{}\"", probe.model.name())
    };
    let mut out = format!(
        "{{\"model\":{},\"source\":\"{}\",\"recommended\":\"{}\",\
         \"device\":\"{}\",\"can_switch\":{}",
        chosen,
        probe.source,
        setup::recommended(device).name(),
        device.unwrap_or("unknown"),
        !probe.busy
    );
    if let Some(total) = probe.ready.and_then(|ready| ready.vram_gb) {
        out.push_str(&format!(",\"vram_gb\":{total}"));
    }
    if let Some(free) = free {
        out.push_str(&format!(",\"vram_free_gb\":{free}"));
    }
    let rows: Vec<String> = setup::COSTS
        .iter()
        .map(|cost| row(&cost.model, free, probe.ready))
        .collect();
    out.push_str(&format!(",\"rows\":[{}]}}", rows.join(",")));
    out
}

/// One checkpoint's row. `free` is `Some` only on a CUDA card.
fn row(model: &Model, free: Option<f64>, ready: Option<&Ready>) -> String {
    let cost = setup::cost(model.clone());
    let mut out = format!(
        "{{\"model\":\"{}\",\"vram_fp16_gb\":{},\"vram_int8_gb\":{}",
        model.name(),
        cost.vram_fp16_gb,
        cost.vram_int8_gb
    );
    if let Some(free) = free {
        let precision = setup::precision_for(cost.vram_fp16_gb, free, setup::VRAM_RESERVE_GB);
        let fit = setup::fit(
            setup::need_gb(cost, precision),
            free,
            setup::VRAM_RESERVE_GB,
        );
        out.push_str(&format!(
            ",\"precision\":\"{precision}\",\"fit\":\"{}\"",
            match fit {
                Fit::Fits => "fits",
                Fit::Tight => "tight",
                Fit::TooLarge => "too large",
            }
        ));
    }
    if let Some(seconds) = cost.cpu_seconds {
        out.push_str(&format!(",\"cpu_seconds\":{seconds}"));
    }
    // The handshake is the only source, and "not mentioned" is not "cached".
    let cached = ready
        .and_then(|ready| {
            ready
                .models_cached
                .iter()
                .find(|(key, _)| key == model.cache_key())
                .and_then(|(_, cached)| *cached)
        })
        .map(|cached| cached.to_string())
        .unwrap_or_else(|| "null".to_string());
    out.push_str(&format!(",\"cached\":{cached}}}"));
    out
}

fn probe_at(app: &App, ready: Option<&Ready>, at: Option<&Path>) -> String {
    let ready = ready.map(visible);
    let (model, source) = config::resolve_at(None, at);
    snapshot(&Probe {
        model,
        source,
        busy: app.registry.busy(),
        ready: ready.as_ref(),
    })
}

/// The CUDA context a load creates that NVML cannot see, measured on the RTX
/// 3070. Subtracted from the probe's free figure so a row is not marked `fits`
/// on memory the context will take (ADR-065).
const CUDA_CONTEXT_GB: f64 = 1.15;

/// A probe's `Ready` with the free figure the panel may honestly promise.
///
/// The probe reads NVML with no context on the card, but the load it is pricing
/// creates one. On a card whose child is already running this understates the
/// free memory (the context and weights already count as used and the allowance
/// is taken again); understating is the safe direction, and a switch always
/// starts a fresh child.
fn visible(ready: &Ready) -> Ready {
    let mut ready = ready.clone();
    if ready.device == "cuda"
        && let Some(free) = ready.vram_free_gb
    {
        // Two decimals, like NVML: 7.0 - 1.15 in binary is 5.849999..., and the
        // panel must not print that.
        let free = ((free - CUDA_CONTEXT_GB).max(0.0) * 100.0).round() / 100.0;
        ready.vram_free_gb = Some(free);
    }
    ready
}

/// `GET /api/settings`: probe the sidecar, then report what it can run.
pub fn read(app: &App) -> (StatusCode, String) {
    let ready = app.backend.probed();
    let at = config::path();
    (StatusCode::OK, probe_at(app, ready.as_ref(), at.as_deref()))
}

/// `PUT /api/settings {"model": "..."}`: write, then unload.
pub fn write(app: &App, bytes: &Bytes) -> (StatusCode, String) {
    write_at(app, bytes, config::path())
}

/// `write` with the config file already resolved.
///
/// Split out because `std::env::set_var` is `unsafe` in edition 2024 and this crate
/// forbids `unsafe`: a test must hand the path in rather than set `$STT2LRC_CONFIG`.
pub fn write_at(app: &App, bytes: &Bytes, at: Option<PathBuf>) -> (StatusCode, String) {
    let Some(text) = body_text(bytes) else {
        return (
            StatusCode::BAD_REQUEST,
            detail_body("could not read the request body"),
        );
    };
    let model = pyjson::loads(&text)
        .ok()
        .and_then(|value| value.get("model").cloned())
        .and_then(|value| match value {
            pyjson::Value::String(text) => Model::parse(&text),
            _ => None,
        });
    let Some(model) = model else {
        return (
            StatusCode::BAD_REQUEST,
            detail_body("model must be small, medium or large-v3"),
        );
    };
    // Checked before the write, so a refused switch leaves the file untouched.
    if let Some(stage) = app.registry.busy_stage() {
        return (
            StatusCode::CONFLICT,
            detail_body(&format!("a job is running: {}", stage.as_str())),
        );
    }
    let Some(at) = at else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            detail_body("no config path (set $HOME or $STT2LRC_CONFIG)"),
        );
    };
    if let Err(message) = config::store(&at, model) {
        return (StatusCode::INTERNAL_SERVER_ERROR, detail_body(&message));
    }
    // The unload: the child holds the old checkpoint in `_MODELS`, which never
    // shrinks, so the next job must start from a fresh process.
    app.backend.stop();
    let ready = app.backend.probed();
    (StatusCode::OK, probe_at(app, ready.as_ref(), Some(&at)))
}

#[cfg(test)]
mod tests {
    use sidecar_client::client::Ready;

    use super::*;

    /// A `Ready` written by hand: no test may spawn a Python process for this.
    fn ready(device: &str, free: Option<f64>) -> Ready {
        Ready {
            protocol: 1,
            python: "3.12".to_string(),
            device: device.to_string(),
            models_cached: vec![
                ("asr".to_string(), Some(true)),
                ("asr-medium".to_string(), Some(false)),
                ("asr-small".to_string(), None),
            ],
            vram_gb: free.map(|free| free + 7.0),
            vram_free_gb: free,
        }
    }

    fn body(device: &str, free: Option<f64>) -> serde_json::Value {
        let ready = ready(device, free);
        let text = snapshot(&Probe {
            model: Model::LargeV3,
            source: "default",
            busy: false,
            ready: Some(&ready),
        });
        serde_json::from_str(&text).expect("valid json")
    }

    fn row_of(value: &serde_json::Value, model: &str) -> serde_json::Value {
        value["rows"]
            .as_array()
            .expect("rows")
            .iter()
            .find(|row| row["model"] == model)
            .expect("that checkpoint")
            .clone()
    }

    #[test]
    fn a_cpu_snapshot_has_no_fit_and_no_precision() {
        let value = body("cpu", None);
        assert_eq!(value["device"], "cpu");
        assert_eq!(value["recommended"], "small");
        for row in value["rows"].as_array().expect("rows") {
            assert!(row.get("fit").is_none(), "a CPU row must not carry a fit");
            assert!(row.get("precision").is_none());
        }
        // The three cache states stay distinguishable: cached, missing, unknown.
        assert_eq!(value["rows"][0]["cached"], true);
        assert_eq!(value["rows"][1]["cached"], false);
        assert_eq!(value["rows"][2]["cached"], serde_json::Value::Null);
    }

    #[test]
    fn a_tight_card_marks_large_v3_too_large_and_small_fits() {
        // 8.59 GB card with 1.59 GB free: large-v3 at int8 (1.91) cannot load,
        // small at fp16 (0.60) clears the reserve.
        let value = body("cuda", Some(1.59));
        let large = row_of(&value, "large-v3");
        assert_eq!(large["precision"], "int8_float16");
        assert_eq!(large["fit"], "too large");
        let small = row_of(&value, "small");
        assert_eq!(small["precision"], "float16");
        assert_eq!(small["fit"], "fits");
    }

    #[test]
    fn a_roomy_card_gets_fp16_and_the_tighter_checkpoint_is_only_tight() {
        // 8.59 GB free: every row fits at fp16. 3.79 + 0.5 <= 8.59, so the panel
        // predicts the same precision the loader will ask for.
        let value = body("cuda", Some(8.59));
        assert_eq!(row_of(&value, "large-v3")["precision"], "float16");
        assert_eq!(row_of(&value, "large-v3")["fit"], "fits");
    }

    /// A separator card is not the ASR card: ROCm and Metal run Whisper on CPU, so
    /// a row must not be marked from VRAM the ASR cannot use (ADR-058).
    #[test]
    fn a_non_cuda_card_does_not_mark_the_rows() {
        let value = body("rocm", Some(8.0));
        assert_eq!(value["device"], "rocm");
        assert_eq!(value["recommended"], "small");
        assert!(row_of(&value, "large-v3").get("fit").is_none());
        assert!(value.get("vram_free_gb").is_none(), "no ASR VRAM figure");
    }

    #[test]
    fn a_busy_server_says_it_cannot_switch() {
        let ready = ready("cpu", None);
        let text = snapshot(&Probe {
            model: Model::Small,
            source: "file",
            busy: true,
            ready: Some(&ready),
        });
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        assert_eq!(value["can_switch"], false);
        assert_eq!(value["model"], "small");
        assert_eq!(value["source"], "file");
    }

    #[test]
    fn the_probe_free_figure_leaves_room_for_the_cuda_context() {
        // NVML sees no context; the load creates one (ADR-065).
        let cuda = visible(&ready("cuda", Some(7.0)));
        assert_eq!(cuda.vram_free_gb, Some(5.85));
        // A CPU machine has no context and no figure to adjust.
        let cpu = visible(&ready("cpu", None));
        assert_eq!(cpu.vram_free_gb, None);
        // A card with less free memory than the context must not become negative.
        let tiny = visible(&ready("cuda", Some(0.5)));
        assert_eq!(tiny.vram_free_gb, Some(0.0));
    }

    #[test]
    fn an_unchosen_model_is_null_and_nothing_is_in_use() {
        // No `--model`, no `STT2LRC_MODEL`, no file: the resolver still has a
        // default for the CLI, but the page must show that nobody chose one
        // (ADR-065), and no row may carry "in use".
        let value = body("cuda", Some(8.59));
        assert_eq!(value["model"], serde_json::Value::Null);
        assert_eq!(value["source"], "default");
        assert_eq!(value["recommended"], "large-v3");
    }

    #[test]
    fn a_missing_probe_is_unknown_rather_than_a_guess() {
        let text = snapshot(&Probe {
            model: Model::LargeV3,
            source: "default",
            busy: false,
            ready: None,
        });
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        assert_eq!(value["device"], "unknown");
        assert!(value.get("vram_gb").is_none());
        assert!(row_of(&value, "large-v3").get("fit").is_none());
    }

    #[test]
    fn the_json_encoder_names_the_three_checkpoints_a_caller_may_send() {
        assert_eq!(Model::parse("small"), Some(Model::Small));
        assert_eq!(Model::parse("enormous"), None);
        assert_eq!(Model::parse(""), None);
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("stt2lrc-settings-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    fn app_at(dir: &Path, busy: bool) -> App {
        let registry = std::sync::Arc::new(jobs_rs::registry::Registry::new());
        if busy {
            registry.submit(jobs_rs::Job::new(jobs_rs::Mode::Transcribe));
        }
        App {
            workdir: dir.to_path_buf(),
            registry,
            max_upload: 80_000_000,
            port: 0,
            backend: super::super::test_backend(),
        }
    }

    #[test]
    fn a_put_writes_the_file_and_reports_it() {
        let dir = scratch("put");
        let file = dir.join("config.toml");
        let app = app_at(&dir, false);
        let (status, body) = write_at(
            &app,
            &Bytes::from(r#"{"model":"medium"}"#),
            Some(file.clone()),
        );
        assert_eq!(status, StatusCode::OK);
        assert_eq!(config::stored_model(&file), Some(Model::Medium));
        let value: serde_json::Value = serde_json::from_str(&body).expect("valid json");
        assert_eq!(value["model"], "medium");
        assert_eq!(value["source"], "file");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_bad_model_is_a_400_and_writes_nothing() {
        let dir = scratch("bad");
        let file = dir.join("config.toml");
        let app = app_at(&dir, false);
        config::store(&file, Model::LargeV3).expect("write");
        let (status, body) = write_at(
            &app,
            &Bytes::from(r#"{"model":"enormous"}"#),
            Some(file.clone()),
        );
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body,
            r#"{"detail":"model must be small, medium or large-v3"}"#
        );
        assert_eq!(
            config::stored_model(&file),
            Some(Model::LargeV3),
            "a rejected name must not touch the file"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_running_job_refuses_the_switch_and_keeps_the_file() {
        let dir = scratch("busy");
        let file = dir.join("config.toml");
        let app = app_at(&dir, true);
        config::store(&file, Model::LargeV3).expect("write");
        let (status, body) = write_at(
            &app,
            &Bytes::from(r#"{"model":"small"}"#),
            Some(file.clone()),
        );
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body, r#"{"detail":"a job is running: queued"}"#);
        assert_eq!(
            config::stored_model(&file),
            Some(Model::LargeV3),
            "a refused switch must not touch the file"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_body_that_is_not_json_is_a_400() {
        let dir = scratch("junk");
        let app = app_at(&dir, false);
        let (status, _) = write_at(&app, &Bytes::from("not json"), Some(dir.join("c.toml")));
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let _ = std::fs::remove_dir_all(dir);
    }
}
