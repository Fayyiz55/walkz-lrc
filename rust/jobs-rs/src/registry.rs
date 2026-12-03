//! The job table both halves of the server can reach.
//!
//! The original is `Engine._jobs` plus `Engine._queue`: one dict of mutable `Job`
//! objects and one list of ids, both guarded by a `threading.Lock` that is held only
//! for the dict operations. The worker mutates a `Job` *in place* while
//! `GET /api/jobs/{id}` reads it, and that is what makes the progress bar move.
//!
//! A Rust port cannot share `&mut Job` across threads, so the same behaviour is
//! reached from the other side: every job lives behind its own small mutex, the
//! worker keeps no lock while it runs the GPU stages, and each stage change
//! publishes the job's state into its slot. A reader then takes the registry lock
//! for the length of one `BTreeMap` lookup and the job lock for the length of one
//! `Clone`, so a poll never waits on Demucs.
//!
//! This is also the wake-up channel: [`Registry::pop_wait`] is the worker's idle
//! state and [`Registry::submit`] notifies it, which replaces
//! `_ensure_worker`/`threading.Event` with one condition variable.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use lrc_rs::port::{self as lrc, Line};

use crate::{EditError, Job};

/// A mutex guard that survives a poisoned lock.
///
/// A panic in one request handler must not wedge the whole server, and a job that
/// panics mid-publish leaves the data in a state the next reader can still read:
/// this table holds values, never an invariant across two of them.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What an edit to a job that is not `done` is told, in both implementations.
///
/// One string, not a sentence assembled per stage: the recorded HTTP cases compare
/// the body, and the page shows it verbatim under the sheet.
fn locked_message(stage: crate::Stage) -> String {
    match stage {
        crate::Stage::Building => {
            "the sheet is still being built; try again when the job is done".to_string()
        }
        crate::Stage::Failed => "this job failed, so there are no rows to edit".to_string(),
        _ => format!(
            "this job is still {}; try again when it is done",
            stage.as_str()
        ),
    }
}

struct Table {
    jobs: BTreeMap<String, Arc<Mutex<Job>>>,
    /// Ids in submission order. A `VecDeque` because `run_next` pops the front, and
    /// the original's `list.pop(0)` is the same FIFO.
    queue: VecDeque<String>,
}

/// The shared job table. Cloning the `Arc` is how the HTTP layer and the worker
/// thread see the same jobs.
pub struct Registry {
    table: Mutex<Table>,
    /// Signalled by [`Registry::submit`], waited on by [`Registry::pop_wait`].
    wake: Condvar,
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    pub fn new() -> Self {
        Self {
            table: Mutex::new(Table {
                jobs: BTreeMap::new(),
                queue: VecDeque::new(),
            }),
            wake: Condvar::new(),
        }
    }

    /// Insert a job and queue it. Returns the job as it was stored.
    ///
    /// `Engine.submit` does exactly this under its lock and then nudges the worker;
    /// the nudge is the condition variable, so a submit while the worker is busy is
    /// remembered rather than lost.
    pub fn submit(&self, job: Job) -> Job {
        let stored = {
            let mut table = lock(&self.table);
            table
                .jobs
                .insert(job.id.clone(), Arc::new(Mutex::new(job.clone())));
            table.queue.push_back(job.id.clone());
            job
        };
        self.wake.notify_one();
        stored
    }

    /// One job, cloned.
    pub fn get(&self, job_id: &str) -> Option<Job> {
        self.handle(job_id).map(|job| lock(&job).clone())
    }

    /// The job's slot, for a caller that wants to publish into it.
    pub fn handle(&self, job_id: &str) -> Option<Arc<Mutex<Job>>> {
        let table = lock(&self.table);
        table.jobs.get(job_id).cloned()
    }

    /// `Engine.remove`: forget a job and hand back the one it dropped.
    ///
    /// A queued job also leaves the queue, or `pop_wait` would hand the worker an
    /// id whose slot is gone. A job that is already running keeps the `Arc` the
    /// worker cloned in `pop_wait`, so it runs to the end against an object nothing
    /// can reach; the work is wasted, and that is the cheap half of the trade.
    pub fn remove(&self, job_id: &str) -> Option<Job> {
        let mut table = lock(&self.table);
        if let Some(position) = table.queue.iter().position(|id| id == job_id) {
            table.queue.remove(position);
        }
        table
            .jobs
            .remove(job_id)
            .map(|handle| lock(&handle).clone())
    }

    /// `Engine.rows`: the rows, cloned.
    pub fn rows(&self, job_id: &str) -> Option<Vec<Line>> {
        self.get(job_id).map(|job| job.rows)
    }

    /// Replace a job's rows and recompose its output.
    ///
    /// Port of `Engine.set_rows`. Blank rows are dropped, the rest clamped at zero
    /// and sorted by time, and an empty result is an error rather than an empty
    /// file — the UI shows that message when every row was deleted.
    ///
    /// Refused with [`ErrorKind::Locked`] unless the job has reached `done`. The
    /// check and the write hold the same lock the worker publishes under, so an
    /// edit can never land between `building` being published and the worker
    /// assigning `rows`: either the job is `done` and the edit is the last word, or
    /// the worker still owns the rows and the edit is refused.
    pub fn set_rows(&self, job_id: &str, rows: &[Line]) -> Result<Job, EditError> {
        let handle = self
            .handle(job_id)
            .ok_or_else(|| EditError::refused("unknown job"))?;
        let mut job = lock(&handle);
        if !job.stage.accepts_edits() {
            return Err(EditError::locked(locked_message(job.stage)));
        }
        let mut cleaned: Vec<Line> = rows
            .iter()
            .filter(|row| !row.text.trim().is_empty())
            .map(|row| {
                // One row is one lyric line: a newline would become a second,
                // untimed line in the `.lrc` and misplace every later timestamp.
                let text = row.text.trim().replace('\n', " ");
                Line::new(row.time.max(0.0), text).with_loose(row.loose)
            })
            .collect();
        // Python's `sorted` is stable, and `f64` orders like this for the values that
        // reach here; `partial_cmp` would need a total order for NaN that the source
        // does not define either.
        cleaned.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if cleaned.is_empty() {
            return Err(EditError::refused("there is nothing left to export"));
        }
        let output = lrc::compose(&cleaned, false).map_err(EditError::refused)?;
        job.rows = cleaned;
        job.output = output;
        Ok(job.clone())
    }

    /// Copy a job's current state into its slot.
    ///
    /// Called by the worker at every stage change. The clone is small: `rows` stays
    /// empty until the pipeline is nearly finished, so a ten-minute transcribe
    /// publishes ten cheap snapshots rather than ten copies of a finished song.
    pub fn publish(&self, job: &Job) {
        if let Some(handle) = self.handle(&job.id) {
            *lock(&handle) = job.clone();
        }
    }

    /// How many jobs are still queued.
    pub fn pending(&self) -> usize {
        lock(&self.table).queue.len()
    }

    /// Is anything queued or in flight? ADR-063 refuses a model switch then.
    pub fn busy(&self) -> bool {
        self.busy_stage().is_some()
    }

    /// The stage holding the switch, or `None` when nothing is running.
    ///
    /// The stage, not just a yes: a reader whose button was refused needs to know
    /// whether the song is still decoding or already transcribing. One lock for
    /// both halves — asking the queue and then the table separately could see a
    /// job leave the queue in between and report idle mid-run.
    pub fn busy_stage(&self) -> Option<crate::Stage> {
        let table = lock(&self.table);
        if let Some(id) = table.queue.front() {
            let queued = table
                .jobs
                .get(id)
                .map(|handle| lock(handle).stage)
                .unwrap_or(crate::Stage::Queued);
            return Some(queued);
        }
        table
            .jobs
            .values()
            .map(|handle| lock(handle).stage)
            .find(|stage| !stage.is_finished())
    }

    /// Take the next job, or `None`. The CLI's shape: it must not block.
    pub fn pop(&self) -> Option<Job> {
        let id = lock(&self.table).queue.pop_front()?;
        self.get(&id)
    }

    /// The worker's idle state: block until a job is queued.
    ///
    /// The condition variable is waited on in a loop because `notify_one` may land
    /// on a thread that wakes, finds the queue empty (a second worker took it) and
    /// has to wait again.
    pub fn pop_wait(&self) -> Job {
        let mut table = lock(&self.table);
        loop {
            if let Some(id) = table.queue.pop_front() {
                let handle = table.jobs.get(&id).cloned();
                drop(table);
                if let Some(handle) = handle {
                    return lock(&handle).clone();
                }
                table = lock(&self.table);
                continue;
            }
            table = self
                .wake
                .wait(table)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mode, Stage};

    /// A job whose rows are final. `set_rows` refuses anything else, so every test
    /// about an accepted edit has to start from `done` — which is the whole point
    /// of the guard: a finished job is the only one the editor may touch.
    fn finished(registry: &Registry) -> String {
        let mut job = Job::new(Mode::Transcribe);
        job.stage = Stage::Done;
        job.rows = vec![Line::new(1.0, "a".to_string())];
        let id = job.id.clone();
        registry.submit(job);
        id
    }

    #[test]
    fn a_submitted_job_is_visible_before_it_runs() {
        let registry = Registry::new();
        let job = Job::new(Mode::Romaji);
        let id = job.id.clone();
        registry.submit(job);
        let seen = registry.get(&id).expect("the job was stored");
        assert_eq!(seen.id, id);
        assert_eq!(seen.mode, Mode::Romaji);
        assert_eq!(registry.pending(), 1);
    }

    #[test]
    fn an_unknown_job_is_absent_rather_than_empty() {
        let registry = Registry::new();
        assert!(registry.get("nosuchjob").is_none());
        assert!(registry.rows("nosuchjob").is_none());
        let error = registry
            .set_rows("nosuchjob", &[])
            .expect_err("no such job");
        assert_eq!(error.kind, crate::ErrorKind::Refused);
        assert_eq!(error.message.0, "unknown job");
    }

    /// The queue is FIFO, as `list.pop(0)` is.
    #[test]
    fn jobs_run_in_submission_order() {
        let registry = Registry::new();
        let first = Job::new(Mode::Transcribe);
        let second = Job::new(Mode::Align);
        let (a, b) = (first.id.clone(), second.id.clone());
        registry.submit(first);
        registry.submit(second);
        assert_eq!(
            registry.pop().map(|job| job.id).as_deref(),
            Some(a.as_str())
        );
        assert_eq!(
            registry.pop().map(|job| job.id).as_deref(),
            Some(b.as_str())
        );
        assert!(registry.pop().is_none());
    }

    /// An edit reaches the next reader, which is what the UI's save button relies on.
    #[test]
    fn edited_rows_replace_the_stored_ones() {
        let registry = Registry::new();
        let id = finished(&registry);
        let rows = vec![
            Line::new(2.0, "second".to_string()),
            Line::new(-1.0, "  first  ".to_string()),
            Line::new(3.0, "   ".to_string()),
        ];
        let updated = registry.set_rows(&id, &rows).expect("rows accepted");
        assert_eq!(updated.rows.len(), 2, "the blank row is dropped");
        assert_eq!(updated.rows[0].time, 0.0, "the negative stamp is clamped");
        assert_eq!(updated.rows[0].text, "first");
        assert!(!updated.output.is_empty());
        assert_eq!(registry.get(&id).expect("stored").rows.len(), 2);
    }

    /// The `loose` mark names a line, not a slot: a re-sort must carry it along.
    #[test]
    fn an_edit_keeps_the_loose_mark_on_its_row() {
        let registry = Registry::new();
        let id = finished(&registry);
        // Input order is `second` then `first`; the first is the loose one, and the
        // sort moves it to the end. A stored index would then highlight `first`.
        let rows = vec![
            Line::new(2.0, "second".to_string()).with_loose(true),
            Line::new(1.0, "first".to_string()),
        ];
        let updated = registry.set_rows(&id, &rows).expect("rows accepted");
        assert_eq!(updated.rows[0].text, "first");
        assert!(!updated.rows[0].loose);
        assert!(updated.rows[1].loose, "`second` was loose and it moved");
        let dict = updated.as_dict(true);
        let loose = &dict["rows"][1]["loose"];
        assert_eq!(loose, &serde_json::Value::Bool(true));
        assert!(dict["rows"][0].get("loose").is_none());
    }

    /// A newline in a row would become a second, untimed line in the export.
    #[test]
    fn an_edit_collapses_a_newline_into_one_timed_line() {
        let registry = Registry::new();
        let id = finished(&registry);
        let rows = vec![Line::new(1.0, "line1\nline2".to_string())];
        let updated = registry.set_rows(&id, &rows).expect("rows accepted");
        assert_eq!(updated.output, "[00:01.00]line1 line2");
        assert!(!updated.rows[0].text.contains('\n'));
    }

    /// Every row blank is an error, not an empty export.
    #[test]
    fn deleting_every_row_is_refused() {
        let registry = Registry::new();
        let id = finished(&registry);
        let error = registry
            .set_rows(&id, &[Line::new(1.0, "   ".to_string())])
            .expect_err("nothing left");
        assert_eq!(error.kind, crate::ErrorKind::Refused);
        assert_eq!(error.message.0, "there is nothing left to export");
    }

    /// A job the worker still owns must refuse the edit rather than take one that
    /// the next publish would overwrite. `building` is the window that matters: the
    /// stage is published, and `rows` and `output` are assigned right after it.
    #[test]
    fn an_edit_while_the_job_is_building_is_locked() {
        for stage in [Stage::Queued, Stage::Transcribing, Stage::Building] {
            let registry = Registry::new();
            let mut job = Job::new(Mode::Transcribe);
            job.stage = stage;
            let id = job.id.clone();
            registry.submit(job);

            let error = registry
                .set_rows(&id, &[Line::new(1.0, "a".to_string())])
                .expect_err("not done yet");
            assert_eq!(error.kind, crate::ErrorKind::Locked, "{stage:?}");
            assert!(
                error.message.0.contains(stage.as_str()) || stage == Stage::Building,
                "{stage:?} names itself: {}",
                error.message.0
            );
            // Nothing was taken: the job still has no rows to rewrite.
            assert!(registry.get(&id).expect("stored").rows.is_empty());
        }
    }

    /// A failed job has no rows and no output, so it is refused like a running one
    /// rather than recomposed from nothing.
    #[test]
    fn an_edit_to_a_failed_job_is_locked() {
        let registry = Registry::new();
        let mut job = Job::new(Mode::Transcribe);
        job.stage = Stage::Failed;
        let id = job.id.clone();
        registry.submit(job);
        let error = registry
            .set_rows(&id, &[Line::new(1.0, "a".to_string())])
            .expect_err("failed job");
        assert_eq!(error.kind, crate::ErrorKind::Locked);
        assert_eq!(
            error.message.0,
            "this job failed, so there are no rows to edit"
        );
    }

    /// ADR-063: a switch is refused while a job is queued *or* running.
    #[test]
    fn busy_covers_the_queue_and_a_job_in_flight() {
        let registry = Registry::new();
        assert!(!registry.busy(), "a fresh table is idle");

        registry.submit(Job::new(Mode::Transcribe));
        assert!(registry.busy(), "a queued job counts");

        let mut job = registry.pop().expect("queued");
        assert!(registry.busy(), "a running job counts");

        job.stage = Stage::Done;
        registry.publish(&job);
        assert!(!registry.busy(), "a finished job does not");

        // A failed job is finished too: nothing will ever run again for it.
        let mut failed = Job::new(Mode::Transcribe);
        failed.stage = Stage::Failed;
        registry.submit(failed);
        let failed = registry.pop().expect("queued");
        registry.publish(&failed);
        assert!(!registry.busy(), "a failed job does not hold the switch");
    }

    /// The refusal names the stage, so the page can say what is happening rather
    /// than "busy".
    #[test]
    fn busy_stage_names_the_job_that_holds_the_switch() {
        let registry = Registry::new();
        assert_eq!(registry.busy_stage(), None, "a fresh table is idle");

        registry.submit(Job::new(Mode::Transcribe));
        assert_eq!(
            registry.busy_stage(),
            Some(Stage::Queued),
            "the queued job is the one named"
        );

        let mut job = registry.pop().expect("queued");
        registry.publish(&job);
        assert_eq!(registry.busy_stage(), Some(Stage::Queued), "still queued");

        job.stage = Stage::Transcribing;
        registry.publish(&job);
        assert_eq!(registry.busy_stage(), Some(Stage::Transcribing));

        job.stage = Stage::Done;
        registry.publish(&job);
        assert_eq!(registry.busy_stage(), None);
    }
}
