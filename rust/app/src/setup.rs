//! `stt2lrc setup`: look at the machine, recommend a checkpoint, write it down.
//!
//! ADR-062 is explicit that this **recommends and never silently picks**. Nothing
//! changes a job's model except `--model`, `STT2LRC_MODEL` or the file this writes,
//! and the reader is shown the hardware the recommendation was made from so they
//! can disagree with it.
//!
//! # It works with no sidecar installed
//!
//! The machine this matters most on is the one with no card and possibly no venv
//! yet: telling it "cannot detect, giving up" would leave the reach story starting
//! at a wall. The sidecar facts are used when the handshake answers and skipped
//! when it does not, and the CPU recommendation is built from `available_parallelism`
//! and the OS's own memory figure, which need nothing installed.

use std::path::Path;

use jobs_rs::Model;

use crate::backend::SidecarBackend;

/// The thresholds ADR-062's table uses.
const ENOUGH_CORES: usize = 8;
const ENOUGH_RAM_GB: f64 = 16.0;

/// What was actually seen, so the print is honest about gaps.
struct Facts {
    cores: usize,
    ram_gb: Option<f64>,
    /// `None` when the sidecar did not answer, which is not the same as `cpu`.
    device: Option<String>,
    /// The handshake's `models_cached`, keyed by what the sidecar calls each set.
    /// `None` when nothing answered, which is not the same as "nothing cached".
    weights: Option<std::collections::BTreeMap<String, Option<bool>>>,
}

fn facts(backend: &SidecarBackend) -> Facts {
    let ready = backend.detected();
    Facts {
        cores: std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1),
        ram_gb: total_ram_gb(),
        device: ready.as_ref().map(|ready| ready.device.clone()),
        weights: ready.map(|ready| ready.models_cached.into_iter().collect()),
    }
}

/// Physical RAM in GiB: `/proc/meminfo` on Linux, `sysctl hw.memsize` on macOS,
/// `None` where neither answers.
fn total_ram_gb() -> Option<f64> {
    if cfg!(target_os = "macos") {
        // A child process rather than `sysctlbyname`: this crate forbids `unsafe`,
        // and `setup` runs once. The absolute path keeps it working when `PATH`
        // has no `/usr/sbin`, as in a launchd job.
        let output = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        return memsize_gb(&String::from_utf8_lossy(&output.stdout));
    }
    meminfo_gb(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// `MemTotal:  16384000 kB` → GiB.
fn meminfo_gb(text: &str) -> Option<f64> {
    let line = text.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1_048_576.0)
}

/// `sysctl -n hw.memsize` prints bytes → GiB.
fn memsize_gb(text: &str) -> Option<f64> {
    let bytes: f64 = text.trim().parse().ok()?;
    Some(bytes / 1_073_741_824.0)
}

/// The recommendation, in the table's order. `device` is `None` when the sidecar
/// could not be asked, and then only the CPU rows can apply.
///
/// **Only a CUDA card changes the checkpoint.** ROCm accelerates the *separator* and
/// nothing else (ADR-058), so it gets the CPU answer. Metal runs both stages
/// (ADR-068), but `mps` in the handshake does not say how much memory the Mac has
/// to share, so it is offered `small` and told what `large-v3` costs.
fn recommend(facts: &Facts) -> Model {
    recommended(facts.device.as_deref())
}

/// The same recommendation, from the two strings a caller already has.
///
/// The settings route has a device name and no `Facts`, and a second table keyed
/// on the device would be the second answer this module exists to prevent.
pub fn recommended(device: Option<&str>) -> Model {
    match device {
        Some("cuda") => Model::LargeV3,
        _ => Model::Small,
    }
}

/// The note that goes with a recommendation, because the table alone does not say
/// *why* this machine got that row.
///
/// Deliberately keyed on the **device only**, not on `(device, model)`. The advice is
/// a statement about the machine, and `recommend` is a function of the device, so a
/// second axis could only produce arms that contradict the first — an earlier version
/// had `(Some(other), _) if other != "cpu"` ahead of the CUDA arm, which would have
/// told a CUDA card "Whisper has no cuda backend".
fn advice(facts: &Facts) -> String {
    match facts.device.as_deref() {
        Some("cuda") => "a CUDA card runs large-v3 at full precision; nothing to trade".to_string(),
        Some("mps") => "Metal runs the separator and Whisper (ADR-068). On an M4 a 198 s \
             song took Whisper 30 s with small and 51 s with large-v3, so try large-v3 \
             if this Mac has 16 GB or more"
            .to_string(),
        Some(other) if other != "cpu" => format!(
            "{other} accelerates the separator, but Whisper has no {other} backend \
             (ADR-058), so the ASR still runs on CPU and takes the CPU setting"
        ),
        Some(_) => {
            let ram = facts
                .ram_gb
                .map(|gb| format!("{gb:.0} GB"))
                .unwrap_or_else(|| "unknown RAM".to_string());
            format!(
                "no card: {} cores, {ram}. small at int8 is the fast mode, and it is \
                 only ~15% faster than large-v3 (ADR-062) — try both on one song before \
                 settling",
                facts.cores
            )
        }
        None => format!(
            "the sidecar did not answer, so only the CPU row is known: {} cores, {} GB RAM",
            facts.cores,
            facts
                .ram_gb
                .map(|gb| format!("{gb:.0}"))
                .unwrap_or_else(|| "unknown".to_string())
        ),
    }
}

/// What the handshake says about `model`'s weights: `Some(Some(true))` cached,
/// `Some(Some(false))` missing, `Some(None)` uninspectable, `None` not reported.
///
/// The nesting is the point. A missing entry and a `None` entry are different
/// answers, and only the first of those is "the handshake did not mention it".
fn cached_state(facts: &Facts, model: &Model) -> Option<Option<bool>> {
    facts
        .weights
        .as_ref()
        .and_then(|weights| weights.get(model.cache_key()).copied())
}

/// The checkpoint that was just recommended may not be on disk, and the failure
/// that produces is ADR-023's: a cold cache plus `HF_HUB_OFFLINE=1` says only
/// "Cannot find an appropriate cached snapshot folder".
fn weights_line(facts: &Facts, model: &Model) -> Option<String> {
    match cached_state(facts, model)? {
        Some(true) => Some(format!("  weights: {} is already cached", model.name())),
        Some(false) => Some(format!(
            "  weights: {} is NOT cached — the first run downloads it \
             (`HF_HUB_OFFLINE=0`), and fails offline until it has",
            model.name()
        )),
        None => None,
    }
}

/// The fixture the offer names, when this binary is running out of the checkout.
///
/// `None` from an installed binary, which has no fixtures next to it: printing a
/// path that does not exist is worse than printing no offer at all.
fn clip25() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    // `<repo>/rust/app/target/<profile>/stt2lrc`: the fifth ancestor is `<repo>`.
    let root = exe.ancestors().nth(5)?;
    let clip = root.join("rust").join("app-fixtures").join("clip25.mp3");
    clip.is_file().then_some(clip)
}

/// Run `stt2lrc setup`. Returns the exit code.
pub fn run() -> i32 {
    let backend = SidecarBackend::with_defaults();
    let facts = facts(&backend);
    let chosen = recommend(&facts);
    backend.stop();

    println!("stt2lrc setup — the hardware this recommendation is based on");
    println!();
    println!("  cores        {}", facts.cores);
    println!(
        "  RAM          {}",
        facts
            .ram_gb
            .map(|gb| format!("{gb:.1} GB"))
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "  sidecar      {}",
        facts
            .device
            .as_deref()
            .map(|device| device.to_string())
            .unwrap_or_else(|| "not reachable".to_string())
    );
    println!();
    println!("  detected                 offer");
    println!("  CUDA                     large-v3, fp16");
    println!("  Metal (mps)              small, fp16 — or large-v3 with 16 GB+");
    println!("  ROCm                     small, int8 — separates the stem, Whisper cannot");
    println!("  CPU, {ENOUGH_CORES}+ cores, {ENOUGH_RAM_GB:.0} GB+    small, int8, all cores");
    println!("  CPU, below that          small, int8, fewer threads");
    println!();
    println!("  recommended: {}", chosen.name());
    println!("  {}", advice(&facts));
    println!();

    // The override line is printed before writing so a reader who disagrees can stop
    // here and be right: nothing has been changed yet.
    println!("  change it with `--model`, or $STT2LRC_MODEL, without touching the file");

    // The checkpoint that was just recommended may not be on disk, and the failure
    // that produces is ADR-023's: a cold cache plus `HF_HUB_OFFLINE=1` says only
    // "Cannot find an appropriate cached snapshot folder". Saying so here is the
    // difference between a recommendation and a trap, and it is deliberately after
    // the override line: it does not change what was chosen.
    if let Some(line) = weights_line(&facts, &chosen) {
        println!("{line}");
    }

    // ADR-062's "offers one clip25 run". It is printed, not executed: `setup` must not
    // block on a keyboard (it is run from install scripts and has no recorded input
    // case), and a first run that downloads 3 GB should be the reader's choice. The
    // command is the recommendation applied to a 25 s clip, so the trade is measured
    // in a minute rather than discovered on their own song.
    if let Some(clip) = clip25() {
        println!();
        println!("  measure the trade on a 25 s clip before trusting it:");
        println!(
            "    {} {} --model {}",
            std::env::current_exe()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|_| "stt2lrc".to_string()),
            clip.display(),
            chosen.name()
        );
    }

    let Some(at) = crate::config::path() else {
        eprintln!("error: no config path (set $HOME or $STT2LRC_CONFIG)");
        return 2;
    };
    match crate::config::store(&at, chosen.clone()) {
        Ok(()) => {
            println!("  wrote {}", at.display());
            0
        }
        Err(message) => {
            eprintln!("error: {message}");
            2
        }
    }
}

/// The measured cost of one checkpoint, in GiB of card memory and seconds of CPU.
///
/// These are ADR-063's numbers, taken on the cached vocal stem of the 237 s
/// reference song: one RTX 3070 (8.59 GB), twelve cores, one run each. The
/// sidecar keeps the same fp16 figures in `ops._FP16_GB` for its loader, and the
/// duplication is accepted in the ADR: the loader must decide at load time, and a
/// round trip to ask Rust would cost more than the comparison.
#[derive(Debug, Clone)]
pub struct Cost {
    pub model: Model,
    pub vram_fp16_gb: f64,
    pub vram_int8_gb: f64,
    /// `None` when the row was not timed on CPU, which is not zero.
    pub cpu_seconds: Option<f64>,
}

/// Room the load must leave free beside it. A load that exactly fills the card
/// OOMs on the first decode, when faster-whisper adds its own scratch buffers.
pub const VRAM_RESERVE_GB: f64 = 0.5;

/// ADR-063's table, in `Model` order, which is also the order the panel shows.
pub const COSTS: [Cost; 3] = [
    Cost {
        model: Model::LargeV3,
        vram_fp16_gb: 3.79,
        vram_int8_gb: 1.91,
        cpu_seconds: Some(192.8),
    },
    Cost {
        model: Model::Medium,
        vram_fp16_gb: 1.88,
        vram_int8_gb: 0.97,
        cpu_seconds: Some(365.3),
    },
    Cost {
        model: Model::Small,
        vram_fp16_gb: 0.60,
        vram_int8_gb: 0.30,
        cpu_seconds: Some(166.5),
    },
];

/// The row for `model`. Total by construction: `COSTS` has every variant.
pub fn cost(model: Model) -> &'static Cost {
    COSTS
        .iter()
        .find(|cost| cost.model == model)
        .expect("COSTS covers every Model")
}

/// The memory `cost` needs at `precision`.
///
/// Takes the precision, not the device: the caller has already chosen it with
/// [`precision_for`], and asking twice invites the two answers to differ.
pub fn need_gb(cost: &Cost, precision: &str) -> f64 {
    if precision == "float16" {
        cost.vram_fp16_gb
    } else {
        cost.vram_int8_gb
    }
}

/// How a checkpoint sits against the memory that is free right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    Fits,
    Tight,
    TooLarge,
}

/// `TooLarge` when the load cannot happen at all, `Fits` when it clears the
/// reserve, `Tight` in between — the row loads, but nothing may sit beside it.
pub fn fit(need: f64, free: f64, reserve: f64) -> Fit {
    if need > free {
        Fit::TooLarge
    } else if need + reserve <= free {
        Fit::Fits
    } else {
        Fit::Tight
    }
}

/// The precision the loader will use, so the panel predicts rather than guesses.
///
/// Must read the same way as the sidecar's `_compute_type`: fp16 only when the
/// whole checkpoint plus the reserve is free now, int8 otherwise. A missing free
/// figure is not a yes, which is why the caller passes `Option` out at the edge.
pub fn precision_for(need_fp16: f64, free: f64, reserve: f64) -> &'static str {
    if need_fp16 + reserve <= free {
        "float16"
    } else {
        "int8_float16"
    }
}

/// Whether `argv` is the setup subcommand. Checked before the song positional, so
/// `stt2lrc setup` never becomes "no such file: setup".
pub fn is_setup(argv: &[std::ffi::OsString]) -> bool {
    argv.first()
        .map(|word| word.to_string_lossy() == "setup")
        .unwrap_or(false)
}

/// The default path, for the tests that assert it resolves somewhere.
#[allow(dead_code)]
pub fn default_path() -> Option<std::path::PathBuf> {
    crate::config::path()
}

/// Kept out of `recommend` so the table's shape can be tested without a sidecar.
#[allow(dead_code)]
fn _thresholds_at(path: &Path) -> bool {
    path.exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts_with(device: Option<&str>, cores: usize, ram: Option<f64>) -> Facts {
        Facts {
            cores,
            ram_gb: ram,
            device: device.map(str::to_string),
            weights: None,
        }
    }

    #[test]
    fn ram_is_read_from_either_platform_format() {
        let linux = "MemFree:  1 kB\nMemTotal:       16777216 kB\n";
        assert_eq!(meminfo_gb(linux), Some(16.0));
        assert_eq!(memsize_gb("17179869184\n"), Some(16.0));
        assert_eq!(meminfo_gb(""), None);
        assert_eq!(memsize_gb(""), None);
    }

    /// `setup` printed "unknown" on every Mac, because only `/proc` was read.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn this_machine_reports_its_ram() {
        let gb = total_ram_gb().expect("Linux and macOS both answer");
        assert!(gb > 0.1, "{gb}");
    }

    #[test]
    fn a_cuda_card_keeps_the_pinned_model() {
        assert_eq!(
            recommend(&facts_with(Some("cuda"), 4, Some(8.0))),
            Model::LargeV3
        );
    }

    #[test]
    fn a_big_cpu_gets_small_and_a_weak_one_also_gets_small() {
        // Both CPU rows offer small: the split is threads, not the checkpoint, and
        // `int8` on a weak machine is still the only setting that finishes.
        assert_eq!(
            recommend(&facts_with(Some("cpu"), ENOUGH_CORES, Some(ENOUGH_RAM_GB))),
            Model::Small
        );
        assert_eq!(
            recommend(&facts_with(Some("cpu"), 2, Some(4.0))),
            Model::Small
        );
    }

    #[test]
    fn an_unknown_device_still_makes_a_choice() {
        // The GPU-less laptop before its venv exists: no handshake, and setup must
        // not be a wall.
        assert_eq!(recommend(&facts_with(None, 8, Some(16.0))), Model::Small);
        assert!(advice(&facts_with(None, 8, Some(16.0))).contains("did not answer"));
    }

    #[test]
    fn a_non_cuda_provider_still_gets_the_cpu_checkpoint() {
        // ADR-058: ROCm runs the separator only, so Whisper is on CPU. ADR-062's
        // measurement then rules out `medium` on CPU (365.3 s against 192.8 s for
        // the larger `large-v3`), so the row is `small`.
        let facts = facts_with(Some("rocm"), 10, Some(32.0));
        assert_eq!(recommend(&facts), Model::Small);
        assert!(
            advice(&facts).contains("still runs on CPU"),
            "{}",
            advice(&facts)
        );
    }

    /// ADR-068: Whisper has a Metal backend now, so the CPU sentence is wrong there.
    #[test]
    fn metal_advice_does_not_claim_whisper_is_on_cpu() {
        let words = advice(&facts_with(Some("mps"), 10, Some(16.0)));
        assert!(
            words.contains("Metal runs the separator and Whisper"),
            "{words}"
        );
        assert!(!words.contains("CPU"), "{words}");
    }

    /// The whole rule in one place: `cuda` is the only provider that changes the
    /// checkpoint that is recommended (ADR-058, ADR-068).
    #[test]
    fn only_cuda_changes_the_checkpoint() {
        // The names `_device()` can actually answer (ADR-058). `coreml`/`directml`
        // are ADR-062's table words for "a provider that is not CUDA"; the handshake
        // spells Metal as `mps`, so those are not asserted as devices here.
        for device in ["cpu", "mps", "rocm"] {
            assert_eq!(
                recommend(&facts_with(Some(device), 16, Some(32.0))),
                Model::Small,
                "{device} is not a CUDA card"
            );
        }
        assert_eq!(
            recommend(&facts_with(Some("cuda"), 16, Some(32.0))),
            Model::LargeV3
        );
    }

    /// The advice must not claim a CUDA card has no CUDA backend. That arm used to
    /// be ordered after `(Some(other), _) if other != "cpu"`, which swallowed it.
    #[test]
    fn cuda_advice_never_denies_cuda() {
        let words = advice(&facts_with(Some("cuda"), 12, Some(32.0)));
        assert!(words.contains("full precision"), "{words}");
        assert!(!words.contains("no cuda backend"), "{words}");
    }

    /// The handshake's keys and the model's keys must be the same strings, or a
    /// fresh laptop is told its recommended checkpoint is cached when it is not —
    /// and then hits ADR-023's error on the one run that mattered.
    #[test]
    fn every_checkpoint_has_a_handshake_key_and_they_are_distinct() {
        let keys: Vec<_> = [Model::LargeV3, Model::Medium, Model::Small]
            .iter()
            .map(Model::cache_key)
            .collect();
        assert_eq!(keys, vec!["asr", "asr-medium", "asr-small"]);
        // `asr` stays the bare name so a client that predates the fast modes keeps
        // reading the pinned default's truth, and the other two cannot collide.
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            keys.len(),
            "two checkpoints share a cache key"
        );
    }

    #[test]
    fn a_missing_checkpoint_is_reported_rather_than_assumed() {
        // The three answers a map can give, driven through the same lookup the print
        // uses. `None` (no number at all) is silence, not a warning, because the
        // handshake could not inspect the cache.
        let mut facts = facts_with(Some("cpu"), 12, Some(24.0));
        let weights = |value: Option<bool>| {
            let mut map = std::collections::BTreeMap::new();
            map.insert(Model::Small.cache_key().to_string(), value);
            map
        };

        facts.weights = Some(weights(Some(false)));
        assert_eq!(
            cached_state(&facts, &Model::Small),
            Some(Some(false)),
            "an uncached checkpoint must be visible"
        );

        facts.weights = Some(weights(Some(true)));
        assert_eq!(cached_state(&facts, &Model::Small), Some(Some(true)));

        facts.weights = Some(weights(None));
        assert_eq!(cached_state(&facts, &Model::Small), Some(None));

        // No handshake at all, and a handshake that never mentioned this checkpoint:
        // both are "we do not know", which prints nothing.
        facts.weights = None;
        assert_eq!(cached_state(&facts, &Model::Small), None);
        facts.weights = Some(std::collections::BTreeMap::new());
        assert_eq!(cached_state(&facts, &Model::Small), None);
    }

    #[test]
    fn the_table_is_the_measured_one() {
        assert_eq!(cost(Model::LargeV3).vram_fp16_gb, 3.79);
        assert_eq!(cost(Model::Medium).vram_int8_gb, 0.97);
        assert_eq!(cost(Model::Small).cpu_seconds, Some(166.5));
        assert_eq!(need_gb(cost(Model::LargeV3), "int8_float16"), 1.91);
        assert_eq!(need_gb(cost(Model::LargeV3), "float16"), 3.79);
    }

    #[test]
    fn a_card_with_room_to_spare_is_the_only_one_that_fits() {
        // 8.59 GB card with 7.0 used leaves 1.59. `small` at fp16 (0.60) fits with
        // the reserve; `large-v3` at int8 (1.91) cannot load at all. 1.88 GB on
        // 2.00 free loads, but leaves only 0.12 spare, so it is tight, not a
        // promise.
        assert_eq!(fit(1.91, 1.59, VRAM_RESERVE_GB), Fit::TooLarge);
        assert_eq!(fit(0.60, 1.59, VRAM_RESERVE_GB), Fit::Fits);
        assert_eq!(fit(1.88, 2.00, VRAM_RESERVE_GB), Fit::Tight);
        // The boundary is the reserve, not a feeling: 0.60 + 0.5 == 1.10 fits.
        assert_eq!(fit(0.60, 1.10, VRAM_RESERVE_GB), Fit::Fits);
        assert_eq!(fit(0.60, 1.09, VRAM_RESERVE_GB), Fit::Tight);
    }

    #[test]
    fn the_panel_predicts_the_precision_the_loader_will_use() {
        assert_eq!(precision_for(3.79, 8.0, VRAM_RESERVE_GB), "float16");
        assert_eq!(precision_for(3.79, 3.5, VRAM_RESERVE_GB), "int8_float16");
    }
}
