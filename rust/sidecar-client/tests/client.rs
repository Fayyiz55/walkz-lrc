//! The client's own contract, against a stand-in child.
//!
//! Every test here fails for a real reason if the client regresses, and none of
//! them needs the GPU: `tests/fake_sidecar.py` speaks the protocol and takes its
//! behaviour from `SCENARIO`, set per child in `Config::env` rather than in this
//! process's environment, so the tests can run in parallel.
//!
//! Parity with the real child is a different claim, and
//! `rust/sidecar/tests/test_parity.py` owns it.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sidecar_client::{Config, Sidecar, SidecarError};

fn fake() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fake_sidecar.py")
}

/// The interpreter that runs the stand-in. It is a Python script, so this is the
/// `python3` on `PATH` unless `STT2LRC_TEST_PYTHON` says otherwise.
fn python() -> PathBuf {
    std::env::var_os("STT2LRC_TEST_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("python3"))
}

/// A config that runs the stand-in with one scenario.
fn config(scenario: &str) -> Config {
    Config {
        program: python(),
        args: vec![fake().to_string_lossy().into_owned()],
        probe_args: Vec::new(),
        cwd: Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf(),
        env: vec![
            ("SCENARIO".to_string(), scenario.to_string()),
            // Beat fast enough that a 3 s liveness window is the only thing under
            // test in `slow`, and slow enough in `silent` that no beat arrives.
            ("SCENARIO_HEARTBEAT".to_string(), "0.4".to_string()),
        ],
        ready_timeout: Duration::from_secs(10),
        liveness: Duration::from_secs(3),
        max_spawns: 3,
        spawn_window: Duration::from_secs(30),
        stderr_tail: 20,
    }
}

fn sidecar(scenario: &str) -> Sidecar {
    Sidecar::new(config(scenario))
}

#[test]
fn a_ping_round_trips() {
    let sidecar = sidecar("normal");
    sidecar.ping().expect("the stand-in answers a ping");
    sidecar.stop();
}

/// The handshake is the child's proof that stdout is its own. A client that sent
/// a request before `ready` would race the library imports.
#[test]
fn the_ready_handshake_is_read_before_any_request() {
    let sidecar = sidecar("normal");
    sidecar.ping().expect("a ping spawns and waits for ready");
    let ready = sidecar.ready().expect("ready was recorded");
    assert_eq!(ready.protocol, 1);
    assert_eq!(ready.python, "3.12.14");
    // `separator` is false in the stand-in's handshake, so a partial cache must not
    // be rounded up to "ready".
    assert!(!ready.all_cached());
    sidecar.stop();
}

/// The behaviour a wrong client gets wrong quietly: a heartbeating child must not
/// be declared dead, however long the work takes. The work here lasts twice the
/// liveness window and beats throughout.
#[test]
fn heartbeats_keep_a_long_request_alive_past_the_liveness_window() {
    let mut config = config("slow");
    config
        .env
        .push(("SCENARIO_DELAY".to_string(), "6".to_string()));
    let sidecar = Sidecar::new(config);
    let reply: serde_json::Value = sidecar
        .call(
            "echo",
            serde_json::json!({"text": "x"}),
            Duration::from_secs(30),
        )
        .expect("heartbeats keep it alive");
    assert_eq!(reply["echo"]["text"], "x");
    sidecar.stop();
}

/// A child that reads the request and then says nothing at all is wedged: it must
/// be reported as death, not waited out until the per-op timeout (900 s in real
/// use).
#[test]
fn silence_is_death_not_slowness() {
    let sidecar = sidecar("silent");
    let started = Instant::now();
    let error = sidecar
        .call::<serde_json::Value>("echo", serde_json::json!({}), Duration::from_secs(300))
        .unwrap_err();
    let waited = started.elapsed();
    match &error {
        SidecarError::Died { detail, .. } => {
            assert!(detail.contains("no line"), "unexpected detail: {detail}");
        }
        other => panic!("expected Died, got {other:?}"),
    }
    // The liveness window decided it, not the 300 s budget.
    assert!(waited < Duration::from_secs(30), "waited {waited:?}");
    sidecar.stop();
}

/// A child that exits mid-request fails the request and is not retried: a wedged
/// GPU call may already have written a stem, and a retry doubles VRAM.
#[test]
fn a_child_that_dies_mid_request_fails_it_and_is_not_retried() {
    let sidecar = sidecar("dies");
    let error = sidecar
        .call::<serde_json::Value>("echo", serde_json::json!({}), Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(error, SidecarError::Died { .. }),
        "expected Died, got {error:?}"
    );
    sidecar.stop();
}

/// The sidecar's own exception name has to survive the crossing, because
/// `SeparationError` is distinguishable from a client bug and only one is fatal.
#[test]
fn a_remote_error_keeps_its_python_type_name() {
    let sidecar = sidecar("fail");
    let error = sidecar
        .call::<serde_json::Value>("raise", serde_json::json!({}), Duration::from_secs(30))
        .unwrap_err();
    assert_eq!(
        error,
        SidecarError::Remote {
            kind: "SeparationError".to_string(),
            message: "the separator produced no vocal stem".to_string(),
        }
    );
    // This is the form `jobs` maps back into its own error type.
    assert_eq!(
        error.to_port_string(),
        "SeparationError: the separator produced no vocal stem"
    );
    sidecar.stop();
}

#[test]
fn an_unknown_op_is_a_remote_bad_request() {
    let sidecar = sidecar("normal");
    let error = sidecar
        .call::<serde_json::Value>("unknown", serde_json::json!({}), Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(&error, SidecarError::Remote { kind, .. } if kind == "BadRequest"),
        "expected BadRequest, got {error:?}"
    );
    sidecar.stop();
}

/// A child that never says `ready` is refused inside the ready window, rather than
/// hanging until the first request's timeout.
#[test]
fn a_child_that_never_announces_ready_is_refused() {
    let mut config = config("badready");
    config.ready_timeout = Duration::from_secs(2);
    let sidecar = Sidecar::new(config);
    let started = Instant::now();
    let error = sidecar.ping().unwrap_err();
    let waited = started.elapsed();
    assert!(
        matches!(error, SidecarError::Unavailable { .. }),
        "expected Unavailable, got {error:?}"
    );
    assert!(waited < Duration::from_secs(10), "waited {waited:?}");
    sidecar.stop();
}

/// A non-JSON line is a protocol break, not something to skip: skipping would
/// desynchronise every later reply.
#[test]
fn a_non_json_line_is_a_protocol_error() {
    let sidecar = sidecar("garbage");
    let error = sidecar
        .call::<serde_json::Value>("echo", serde_json::json!({}), Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(error, SidecarError::Protocol { .. }),
        "expected Protocol, got {error:?}"
    );
    sidecar.stop();
}

/// Repeated death inside the window stops the respawns: each attempt loads several
/// gigabytes of weights, and a fifth try fixes nothing.
#[test]
fn respawning_is_capped_inside_the_window() {
    let sidecar = sidecar("dies");
    for _ in 0..3 {
        let _ = sidecar.call::<serde_json::Value>(
            "echo",
            serde_json::json!({}),
            Duration::from_secs(5),
        );
    }
    let error = sidecar
        .call::<serde_json::Value>("echo", serde_json::json!({}), Duration::from_secs(5))
        .unwrap_err();
    assert!(
        matches!(error, SidecarError::Unavailable { .. }),
        "expected Unavailable after the cap, got {error:?}"
    );
    sidecar.stop();
}

/// A missing interpreter is named, with no attempt to run it.
#[test]
fn a_missing_interpreter_is_reported_clearly() {
    let sidecar = Sidecar::new(Config {
        program: PathBuf::from("/nonexistent/python3"),
        ..config("normal")
    });
    let error = sidecar.ping().unwrap_err();
    match error {
        SidecarError::Unavailable { detail, .. } => {
            assert!(detail.contains("interpreter is missing"), "{detail}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
}

/// `romaji` is the op `align` calls, so its reply shape gets one test of its own: a
/// client that returned the envelope would compile and then hand `align` a `Value`.
#[test]
fn romaji_returns_the_string_not_the_envelope() {
    let sidecar = sidecar("normal");
    let text = sidecar.romaji("君").expect("the stand-in answers");
    assert_eq!(text, "romaji:君");
    sidecar.stop();
}

/// A child that exits after answering must be replaced on the next call, because
/// the idle exit is normal (600 s) and not a failure.
#[test]
fn a_clean_exit_is_respawned_on_the_next_request() {
    let sidecar = sidecar("dies");
    // The first call fails: the stand-in exits as soon as it reads something.
    let _ =
        sidecar.call::<serde_json::Value>("echo", serde_json::json!({}), Duration::from_secs(5));
    // The next call must spawn a fresh child rather than reuse a dead handle. It
    // also has to clear the `ready` from the previous child, or `ensure` would
    // return a child that is gone.
    let error = sidecar
        .call::<serde_json::Value>("echo", serde_json::json!({}), Duration::from_secs(5))
        .unwrap_err();
    assert!(
        matches!(error, SidecarError::Died { .. }),
        "expected the fresh child to be used, got {error:?}"
    );
    sidecar.stop();
}

/// The bug this pins: the sidecar idle-exits after 10 minutes (ADR-007), but the
/// handle still holds a dead `Child`. `ensure` returned early on
/// `child.is_some() && ready.is_some()`, so the first request after the exit wrote
/// into a closed pipe and failed the user's job with
/// `SidecarDied: could not write the request: Broken pipe` — even though a
/// respawn was one line of code away.
///
/// A dead child must be noticed *before* the write, not turned into a job error.
#[test]
fn an_idle_exit_is_respawned_instead_of_breaking_the_request() {
    let mut config = config("idle");
    config.env.push(("SCENARIO_IDLE".to_string(), "0.4".to_string()));
    let sidecar = Sidecar::new(config);

    // First call: proves the child is up and answers.
    sidecar.ping().expect("the stand-in answers a ping");
    let first = sidecar.ready().expect("ready was recorded");

    // Let the child print `bye` and exit, exactly as it does after its idle
    // timeout. Nothing tells the client; it has to find out.
    std::thread::sleep(Duration::from_millis(900));

    // The user's job. It must run on a fresh child, not fail on a broken pipe.
    let result = sidecar
        .call::<serde_json::Value>("echo", serde_json::json!({"a": 1}), Duration::from_secs(10))
        .expect("an idle exit must be respawned, not reported as a job failure");
    assert_eq!(result["echo"]["a"], 1, "the fresh child answered: {result:?}");
    sidecar.stop();
    let _ = first;
}

/// The one-shot probe prints the `ready` object and exits; it must never start
/// the daemon's loop (ADR-065). The stand-in here is a `python -c` that prints
/// one JSON line, so the test proves parsing and the no-daemon path at once.
#[test]
fn the_probe_reads_the_ready_object_without_starting_the_daemon() {
    let script = r#"import json
print(json.dumps({
    "protocol": 1,
    "python": "3.12.0",
    "device": "cpu",
    "models_cached": {"asr": True, "asr-small": False, "separator": None},
    "cores": 12,
    "ram_gb": 31.0,
    "vram_gb": 8.0,
    "vram_free_gb": 6.0,
}))"#;
    let config = Config {
        program: python(),
        args: Vec::new(),
        probe_args: vec!["-c".to_string(), script.to_string()],
        ..Config::default()
    };
    let ready = sidecar_client::probe(&config).expect("the probe prints a ready object");
    assert_eq!(ready.protocol, 1);
    assert_eq!(ready.python, "3.12.0");
    assert_eq!(ready.device, "cpu");
    assert_eq!(
        ready.models_cached,
        vec![
            ("asr".to_string(), Some(true)),
            ("asr-small".to_string(), Some(false)),
            ("separator".to_string(), None),
        ]
    );
    assert_eq!(ready.vram_gb, Some(8.0));
    assert_eq!(ready.vram_free_gb, Some(6.0));
}

/// A probe that fails must be an error the settings read can turn into "the
/// machine cannot answer", not a silent default and not a hang.
#[test]
fn a_failing_probe_is_an_error_rather_than_a_guess() {
    let config = Config {
        program: python(),
        args: Vec::new(),
        probe_args: vec!["-c".to_string(), "raise SystemExit(3)".to_string()],
        ..Config::default()
    };
    let error = sidecar_client::probe(&config).expect_err("a non-zero probe is a failure");
    assert!(
        matches!(error, SidecarError::Unavailable { .. }),
        "{error:?}"
    );
}
