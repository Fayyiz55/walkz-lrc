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

use crate::{Job, JobError};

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
    pub fn set_rows(&self, job_id: &str, rows: &[Line]) -> Result<Job, JobError> {
        let handle = self
            .handle(job_id)
            .ok_or_else(|| JobError("unknown job".to_string()))?;
        let mut cleaned: Vec<Line> = rows
            .iter()
            .filter(|row| !row.text.trim().is_empty())
            .map(|row| {
                Line::new(row.time.max(0.0), row.text.trim().to_string()).with_loose(row.loose)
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
            return Err(JobError("there is nothing left to export".to_string()));
        }
        let output = lrc::compose(&cleaned, false).map_err(JobError)?;
        let mut job = lock(&handle);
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
    use crate::Mode;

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
        assert_eq!(error.0, "unknown job");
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
        let job = Job::new(Mode::Transcribe);
        let id = job.id.clone();
        registry.submit(job);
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
        let job = Job::new(Mode::Transcribe);
        let id = job.id.clone();
        registry.submit(job);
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

    /// Every row blank is an error, not an empty export.
    #[test]
    fn deleting_every_row_is_refused() {
        let registry = Registry::new();
        let job = Job::new(Mode::Transcribe);
        let id = job.id.clone();
        registry.submit(job);
        let error = registry
            .set_rows(&id, &[Line::new(1.0, "   ".to_string())])
            .expect_err("nothing left");
        assert_eq!(error.0, "there is nothing left to export");
    }
}
