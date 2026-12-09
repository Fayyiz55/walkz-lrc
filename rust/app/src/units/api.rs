//! The ten handlers of `src/stt2lrc/api.py`, ported one for one.
//!
//! `units/mod.rs` owns the Starlette *router* (patterns, 405s, 307s); this module
//! owns what each of the ten routes does once the router has picked it. The order
//! of the checks in [`create_job`] is not a style choice — every recorded 400 pins
//! which check fired, and a lyrics-suffix rejection that ran before the audio one
//! would answer a different body for the same request.
//!
//! # The two body shapes FastAPI distinguishes
//!
//! `POST /api/jobs` takes a *form*, so Starlette reads the body with
//! `request.form()` whatever the content type says. That has a consequence worth
//! naming: a JSON body on this endpoint is not parsed at all — the form is empty and
//! the endpoint answers `400 no file was sent`. `PUT .../rows` takes a *model*, so
//! the body is JSON when the content type is JSON, and otherwise the raw bytes are
//! handed to the model validator, which is why a `text/plain` body returns a 422
//! echoing the body as a string.
//!
//! # What is deliberately not reproduced
//!
//! `FileResponse` also sends `last-modified` and an `etag` computed from
//! `md5(f"{mtime}-{size}")`. Both need a date formatter and a hash that nothing in
//! this binary otherwise wants, and the replay harness skips both headers (they
//! cannot be stable across a re-record). `content-length`, `content-type`,
//! `accept-ranges` and `content-disposition` are reproduced, and no recorded case
//! observes either of the omitted pair — every recorded `/audio` and `/download` is
//! a 404.
//!
//! Omitting those two has one visible consequence: `If-Range` can only be matched
//! against a validator the client already holds, and we never hand one out, so a
//! request carrying `If-Range` gets the whole file rather than a range.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use jobs_rs::{Job, Mode};
use lrc_rs::port::Line;

use super::{App, body_text, content_type};
use crate::multipart::{self, Form, Part};
use crate::pyjson::{self, Value};
use crate::units::openapi;
use crate::units::validate::{self, Failure, FloatOutcome, Input, Loc};

/// The lyric suffixes `api.py` accepts, case-folded at the comparison.
///
/// The empty string is in the set on purpose: a file called `untimed` (no suffix)
/// is a valid lyric file, and the recorded `http-post-untimed-lyrics-accepted` case
/// pins it.
const LYRIC_SUFFIXES: &[&str] = &[".lrc", ".txt", ".srt", ".text", ""];

// -- the responses -----------------------------------------------------

/// `JSONResponse`: compact, `application/json`, no charset parameter.
pub fn json(status: StatusCode, body: &str) -> Response {
    let mut response = Response::new(axum::body::Body::from(body.to_owned()));
    *response.status_mut() = status;
    set_type(&mut response, "application/json".to_string());
    response
}

/// `HTTPException(status, detail)`.
pub fn detail(status: StatusCode, message: &str) -> Response {
    json(status, &detail_body(message))
}

/// The `{"detail": ...}` body alone, for a handler that returns status and text.
pub fn detail_body(message: &str) -> String {
    validate::detail(message)
}

/// `PlainTextResponse`. `init_headers` adds the charset for a `text/` media type.
fn plain(status: StatusCode, body: &str) -> Response {
    let mut response = Response::new(axum::body::Body::from(body.to_owned()));
    *response.status_mut() = status;
    set_type(&mut response, with_charset("text/plain"));
    response
}

/// `500 Internal Server Error` as `PlainTextResponse`; also the reactor's
/// answer when a blocking task it spawned could not be joined.
pub fn internal_error() -> Response {
    plain(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error")
}

fn set_type(response: &mut Response, value: String) {
    if let Ok(value) = HeaderValue::from_str(&value) {
        response.headers_mut().insert(header::CONTENT_TYPE, value);
    }
}

/// `Response.init_headers`: a `text/` media type gains `; charset=utf-8` unless it
/// already names a charset.
fn with_charset(media: &str) -> String {
    if media.starts_with("text/") && !media.to_ascii_lowercase().contains("charset=") {
        format!("{media}; charset=utf-8")
    } else {
        media.to_string()
    }
}

// -- GET / -------------------------------------------------------------

/// `GET /`: the page itself, from the checkout or from the installed package.
///
/// `api.py` looks beside itself first (a wheel copies `web/` into the package) and
/// then two directories up (a checkout keeps it at the repository root). The same
/// two candidates are reached from this crate's manifest directory, which is
/// `rust/app`.
///
/// The frozen Python reference keeps its own copy of the page under `python/web`
/// (ADR-011); the last two candidates are for an installed layout, where the page
/// sits beside the working directory.
pub fn index() -> Response {
    let candidates = [
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/src/stt2lrc/web/index.html"
        ),
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/web/index.html"),
        "src/stt2lrc/web/index.html",
        "web/index.html",
    ];
    for candidate in candidates {
        let path = Path::new(candidate);
        if path.is_file() {
            return match std::fs::read_to_string(path) {
                Ok(text) => {
                    let mut response = Response::new(axum::body::Body::from(text));
                    set_type(&mut response, with_charset("text/html"));
                    response
                }
                // `candidate.read_text("utf-8")` raises instead of returning the
                // page, and an unhandled raise is a 500.
                Err(_) => internal_error(),
            };
        }
    }
    detail(
        StatusCode::INTERNAL_SERVER_ERROR,
        "the UI file is missing from this install",
    )
}

/// `GET /openapi.json`: FastAPI's generated document, captured verbatim.
pub fn openapi() -> Response {
    json(StatusCode::OK, openapi::DOCUMENT)
}

/// `GET /api/health`: `{"ok": true, "queue": len(engine._queue)}`.
pub fn health(app: &App) -> Response {
    json(
        StatusCode::OK,
        &format!("{{\"ok\":true,\"queue\":{}}}", app.registry.pending()),
    )
}

// -- POST /api/jobs ----------------------------------------------------

/// One field of the form, as FastAPI narrows it.
///
/// The three cases are not the same: an absent part takes the field default, an
/// *empty* part also takes the default (`_get_multidict_value` treats `""` and an
/// empty file input as absent), and a part of the wrong kind is a validation error
/// rather than an absence.
enum Field<'a> {
    Absent,
    Text(String),
    File(&'a Part),
}

fn field<'a>(form: &'a Form, name: &str) -> Field<'a> {
    match form.part(name) {
        None => Field::Absent,
        // `_is_empty_file_input`: a browser's unticked file input.
        Some(part) if part.is_empty_file() => Field::Absent,
        // `_get_multidict_value` reads the last part under the name and asks
        // whether it is an `UploadFile`; `Form::file` is that question, and its
        // `None` means the part is a field whose text FastAPI hands over as a `str`.
        Some(_) => match form.file(name) {
            Some(part) => Field::File(part),
            None => Field::Text(form.text(name).unwrap_or_default()),
        },
    }
}

/// `POST /api/jobs`: song alone, song + lyrics, or lyrics alone.
pub async fn create_job(app: &App, headers: &HeaderMap, body: axum::body::Body) -> Response {
    let form = match read_form(app, headers, body).await {
        Ok(form) => form,
        Err(error) => return error.response(),
    };

    // FastAPI validates every parameter before the endpoint body runs, in
    // signature order: audio, lyrics, language, title, mode, replace, romaji.
    let mut failures: Vec<Failure> = Vec::new();
    let mut audio_file: Option<&Part> = None;
    let mut lyrics_file: Option<&Part> = None;

    match field(&form, "audio") {
        Field::Absent => {}
        Field::File(part) => audio_file = Some(part),
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => failures.push(validate::file_for_text("audio", &text, &[])),
    }
    match field(&form, "lyrics") {
        Field::Absent => {}
        Field::File(part) => lyrics_file = Some(part),
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => failures.push(validate::file_for_text("lyrics", &text, &[])),
    }

    let mut language = "auto".to_string();
    match field(&form, "language") {
        Field::Absent => {}
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => language = text,
        Field::File(part) => failures.push(validate::scalar_for_file(
            "string_type",
            validate::STRING_TYPE,
            "language",
            part,
            &[],
        )),
    }

    let mut title = String::new();
    match field(&form, "title") {
        Field::Absent => {}
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => title = text,
        Field::File(part) => failures.push(validate::scalar_for_file(
            "string_type",
            validate::STRING_TYPE,
            "title",
            part,
            &[],
        )),
    }

    let mut mode = String::new();
    match field(&form, "mode") {
        Field::Absent => {}
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => mode = text,
        Field::File(part) => failures.push(validate::scalar_for_file(
            "string_type",
            validate::STRING_TYPE,
            "mode",
            part,
            &[],
        )),
    }

    let mut replace = false;
    match field(&form, "replace") {
        Field::Absent => {}
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => match validate::python_bool(&text) {
            Some(flag) => replace = flag,
            None => failures.push(Failure {
                kind: "bool_parsing",
                loc: vec![Loc::Key("body"), Loc::Key("replace")],
                message: "Input should be a valid boolean, unable to interpret input",
                input: Input::Text(text),
                ctx: None,
            }),
        },
        Field::File(part) => failures.push(validate::scalar_for_file(
            "bool_type",
            validate::BOOL_TYPE,
            "replace",
            part,
            &[],
        )),
    }

    let mut romaji = true;
    match field(&form, "romaji") {
        Field::Absent => {}
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => match validate::python_bool(&text) {
            Some(flag) => romaji = flag,
            None => failures.push(Failure {
                kind: "bool_parsing",
                loc: vec![Loc::Key("body"), Loc::Key("romaji")],
                message: "Input should be a valid boolean, unable to interpret input",
                input: Input::Text(text),
                ctx: None,
            }),
        },
        Field::File(part) => failures.push(validate::scalar_for_file(
            "bool_type",
            validate::BOOL_TYPE,
            "romaji",
            part,
            &[],
        )),
    }

    if !failures.is_empty() {
        return match validate::errors(&failures) {
            Some(body) => json(StatusCode::UNPROCESSABLE_ENTITY, &body),
            None => internal_error(),
        };
    }

    // Two inputs added after the original seven (ADR-058, ADR-062). They are read
    // after validation so the documented field order, and therefore every recorded
    // 422, is unchanged. Both are optional: a client that never sends them gets
    // the resolved checkpoint and a separated run, exactly as before.
    let (mut model, model_source) =
        crate::config::resolve_at(None, crate::config::path().as_deref());
    let mut model_chosen = false;
    match field(&form, "model") {
        Field::Absent => {}
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => match jobs_rs::Model::parse(&text) {
            Some(chosen) => {
                model = chosen;
                model_chosen = true;
            }
            None => return detail(StatusCode::BAD_REQUEST, "model must be small, medium or large-v3"),
        },
        Field::File(_) => return detail(StatusCode::BAD_REQUEST, "model must be a string"),
    }
    let mut separated = true;
    match field(&form, "separated") {
        Field::Absent => {}
        Field::Text(text) if text.is_empty() => {}
        Field::Text(text) => match validate::python_bool(&text) {
            Some(flag) => separated = flag,
            None => {
                return detail(StatusCode::BAD_REQUEST, "separated must be a boolean");
            }
        },
        Field::File(_) => return detail(StatusCode::BAD_REQUEST, "separated must be a boolean"),
    }

    if language != "ja" && language != "en" && language != "auto" {
        return detail(StatusCode::BAD_REQUEST, "language must be ja, en or auto");
    }
    if !matches!(mode.as_str(), "" | "transcribe" | "align" | "romaji") {
        return detail(
            StatusCode::BAD_REQUEST,
            "mode must be transcribe, align or romaji",
        );
    }

    let has_audio =
        audio_file.is_some_and(|part| !part.filename.clone().unwrap_or_default().is_empty());
    let has_lyrics =
        lyrics_file.is_some_and(|part| !part.filename.clone().unwrap_or_default().is_empty());
    if !has_audio && !has_lyrics {
        return detail(StatusCode::BAD_REQUEST, "no file was sent");
    }

    // Every refusal below drops this guard, which deletes the whole directory. The
    // explicit `remove_dir_all` calls it replaces each covered one path, which is how
    // a miss happened: the lyric part failing to save returned with the *audio* part
    // already on disk, so a refused request kept up to 80 MB.
    let staging = Staging::new(app.workdir.join("uploads").join(jobs_rs::new_id()));
    let mut source: Option<PathBuf> = None;
    let mut lyrics_path: Option<PathBuf> = None;

    if has_audio {
        let part = audio_file.expect("has_audio implies a part");
        let suffix = jobs_rs::py_suffix(Path::new(&part.filename.clone().unwrap_or_default()))
            .to_lowercase();
        if !audio_rs::port::AUDIO_SUFFIXES.contains(&suffix.as_str()) {
            let named = if suffix.is_empty() {
                "that file".to_string()
            } else {
                suffix.clone()
            };
            return detail(
                StatusCode::BAD_REQUEST,
                &format!("{named} is not an audio format we handle"),
            );
        }
        let target = staging.join(format!("audio{suffix}"));
        match save(part, &target, app.max_upload) {
            Ok(()) => source = Some(target),
            Err(response) => return response,
        }
    }

    if has_lyrics {
        let part = lyrics_file.expect("has_lyrics implies a part");
        let suffix = jobs_rs::py_suffix(Path::new(&part.filename.clone().unwrap_or_default()))
            .to_lowercase();
        if !LYRIC_SUFFIXES.contains(&suffix.as_str()) {
            return detail(
                StatusCode::BAD_REQUEST,
                "the lyric file must be .lrc, .txt or .srt",
            );
        }
        let named = if suffix.is_empty() {
            "lyrics.txt".to_string()
        } else {
            format!("lyrics{suffix}")
        };
        match save(part, &staging.join(named), app.max_upload) {
            Ok(()) => {
                lyrics_path = Some(staging.join(if suffix.is_empty() {
                    "lyrics.txt".to_string()
                } else {
                    format!("lyrics{suffix}")
                }))
            }
            Err(response) => return response,
        }
    }

    let chosen = if mode == "romaji" || (mode.is_empty() && has_lyrics && !has_audio) {
        Mode::Romaji
    } else if has_lyrics {
        Mode::Align
    } else {
        Mode::Transcribe
    };
    if chosen == Mode::Romaji && !has_lyrics {
        return detail(
            StatusCode::BAD_REQUEST,
            "the romaji mode needs a lyric file with timestamps",
        );
    }

    // The web asks before it spends the GPU (ADR-065). The bare default is not a
    // decision anyone made, and on a card that cannot hold `large-v3` the old
    // behaviour was an OOM after the upload and the separation. Refused after the
    // request's shape is checked, before anything is decoded, so a malformed
    // request still gets its specific 400. Romaji is a text op and needs no
    // checkpoint; the CLI keeps the default and never reaches this route.
    if !model_chosen && model_source == "default" && chosen != Mode::Romaji {
        return detail(
            StatusCode::CONFLICT,
            "choose a local model in Settings first",
        );
    }

    if let Some(path) = &source {
        let name = path
            .file_name()
            .map(|part| part.to_string_lossy().into_owned())
            .unwrap_or_default();
        // ffprobe is a subprocess: on the reactor it would stall every poll in
        // flight, including `/api/health`, for as long as the file takes to read.
        let source = path.to_string_lossy().into_owned();
        let probed =
            tokio::task::spawn_blocking(move || audio_rs::port::probe(&name, &source)).await;
        match probed {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => return detail(StatusCode::BAD_REQUEST, &error.0),
            Err(_) => return internal_error(),
        }
    }

    // Named after what the user uploaded, never the staged copy on disk
    // (`audio.mp3`), which is how a song called "song" once came back as
    // `audio.lrc`. The romaji mode takes the lyric file's name.
    let uploaded = if has_audio {
        audio_file.and_then(|part| part.filename.clone())
    } else {
        lyrics_file.and_then(|part| part.filename.clone())
    }
    .unwrap_or_default();
    let stem = jobs_rs::py_stem(Path::new(&jobs_rs::py_name(Path::new(&uploaded))));
    let named = if title.is_empty() { stem } else { title };

    let mut job = Job::new(chosen);
    job.source = source;
    job.lyrics_path = lyrics_path;
    job.language = if language == "auto" {
        None
    } else {
        Some(language)
    };
    job.title = jobs_rs::py_strip(&named).to_string();
    job.replace_romaji = replace;
    job.with_romaji = romaji;
    job.model = model;
    job.separated = separated;
    let stored = app.registry.submit(job);
    // The job owns the staging directory now, and `/audio` streams from it.
    staging.keep();
    json(StatusCode::ACCEPTED, &stored.as_dict(false).to_string())
}

/// The staging directory an upload is written into, deleted unless the job is kept.
///
/// `create_job` has nine early returns between making the directory and queueing the
/// job, and each one used to be responsible for cleaning up by hand. Two forgot: a
/// lyric file refused after the audio had saved, and an audio file that failed to
/// save after a good lyric had. Both left the bytes on disk until the next restart's
/// sweep. A guard cannot forget.
struct Staging {
    path: PathBuf,
    keep: bool,
}

impl Staging {
    fn new(path: PathBuf) -> Self {
        Self { path, keep: false }
    }

    /// The job now owns these bytes; `/audio` streams them from here.
    fn keep(mut self) {
        self.keep = true;
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

impl std::ops::Deref for Staging {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

/// `_save`: 1 MiB at a time, refusing the first byte past the cap.
#[expect(
    clippy::result_large_err,
    reason = "the error is the 400/413 the route returns verbatim; a Box would only \
              move the Response off the stack at every call site"
)]
fn save(part: &Part, target: &Path, max_upload: u64) -> Result<(), Response> {
    if let Some(parent) = target.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return Err(internal_error());
    }
    let mut file = match std::fs::File::create(target) {
        Ok(file) => file,
        Err(_) => return Err(internal_error()),
    };
    let mut size: u64 = 0;
    for chunk in part.data.chunks(1 << 20) {
        size += chunk.len() as u64;
        if size > max_upload {
            drop(file);
            let _ = std::fs::remove_file(target);
            let limit = max_upload / 1_000_000;
            return Err(detail(
                StatusCode::PAYLOAD_TOO_LARGE,
                &format!(
                    "{} is over {limit} MB",
                    part.filename.clone().unwrap_or_default()
                ),
            ));
        }
        use std::io::Write;
        if file.write_all(chunk).is_err() {
            return Err(internal_error());
        }
    }
    Ok(())
}

/// `await request.form()`, for this endpoint's four content types.
///
/// The body is only read (and only parsed) when the content type selects a parser.
/// A JSON body is not an error here — it is simply not a form, so nothing arrives.
///
/// A multipart body is fed to the parser frame by frame, so the parser's own cap
/// can refuse an oversized part while it is still arriving. That is `api.py`'s
/// shape — it streams to a spooled temp file — and it is why an over-limit song
/// is a 413 naming it rather than a 400 after a second copy in RAM.
async fn read_form(
    app: &App,
    headers: &HeaderMap,
    body: axum::body::Body,
) -> Result<Form, ReadFormError> {
    let Some(value) = content_type(headers) else {
        return Ok(Form::default());
    };
    let (kind, _) = multipart::split_content_type(value);
    if kind == "multipart/form-data" {
        let boundary = multipart::boundary_of(value).map_err(|e| ReadFormError::Form(e.0))?;
        // Starlette resolves the form's `charset` parameter; this endpoint's own
        // recorded bodies never send one, and the reference's default is utf-8.
        return read_multipart(app, body, &boundary).await;
    }
    let bytes = match axum::body::to_bytes(
        body,
        usize::try_from(app.max_upload.saturating_mul(2) + (1 << 20)).unwrap_or(usize::MAX),
    )
    .await
    {
        Ok(bytes) => bytes,
        Err(_) => return Err(ReadFormError::Form("unreadable request body".to_string())),
    };
    if kind == "application/x-www-form-urlencoded" {
        return Ok(urlencoded(&bytes));
    }
    Ok(Form::default())
}

/// The two failures a form read can have: a 400's detail, or a 413's.
enum ReadFormError {
    Form(String),
    TooLarge(String),
}

impl ReadFormError {
    fn response(self) -> Response {
        match self {
            Self::Form(message) => detail(StatusCode::BAD_REQUEST, &message),
            Self::TooLarge(message) => detail(StatusCode::PAYLOAD_TOO_LARGE, &message),
        }
    }
}

/// Feed request frames to [`multipart::Decoder`] until the body ends or a cap trips.
async fn read_multipart(
    app: &App,
    mut body: axum::body::Body,
    boundary: &str,
) -> Result<Form, ReadFormError> {
    use axum::body::HttpBody;
    use std::future::poll_fn;
    use std::pin::Pin;

    let mut decoder = multipart::Decoder::new(
        boundary,
        "utf-8",
        app.max_upload,
        app.max_upload.saturating_mul(2).saturating_add(8 << 20),
    )
    .map_err(|error| ReadFormError::Form(error.0))?;
    // `HttpBody::poll_frame` directly rather than `BodyExt::frame`: `http-body-util`
    // is in the tree but not a declared dependency, and axum re-exports the trait.
    while let Some(frame) = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        let frame =
            frame.map_err(|_| ReadFormError::Form("unreadable request body".to_string()))?;
        // Trailers and other non-data frames carry nothing for a form.
        let Some(data) = frame.data_ref() else {
            continue;
        };
        decoder.write(data).map_err(|error| match error {
            multipart::Error::Form(error) => ReadFormError::Form(error.0),
            multipart::Error::TooLarge(error) => ReadFormError::TooLarge(error.0),
        })?;
    }
    Ok(decoder.finish())
}

/// `QuerystringParser` + `unquote_plus`, for a form that carries no files.
///
/// Every part is a field, so a text field named `audio` is exactly the case the
/// recorded 422 `Expected UploadFile, received: <class 'str'>` covers.
fn urlencoded(body: &[u8]) -> Form {
    let mut form = Form::default();
    for chunk in body.split(|byte| *byte == b'&') {
        // A leading, trailing or doubled `&` is a separator with nothing after it;
        // python-multipart skips those chunks entirely.
        if chunk.is_empty() {
            continue;
        }
        let (name, value) = match chunk.iter().position(|byte| *byte == b'=') {
            Some(at) => (&chunk[..at], &chunk[at + 1..]),
            None => (chunk, &chunk[chunk.len()..]),
        };
        form.parts.push(Part {
            name: unquote_plus(name),
            filename: None,
            content_type: None,
            // The body of `application/x-www-form-urlencoded` is latin-1 in
            // python-multipart's `FormParser`: it decodes the raw bytes as latin-1,
            // unquotes the result, and stores the string. Storing the same bytes and
            // decoding them as latin-1 here is that path, and it round-trips.
            data: unquote_plus(value).into_bytes(),
            charset: "latin-1".to_string(),
        });
    }
    form
}

/// `urllib.parse.unquote_plus`, on the latin-1 view of the raw bytes.
///
/// `unquote_plus(s)` is `unquote(s.replace("+", " "))`, and `unquote` decodes each
/// run of `%XX` triples as UTF-8 (`errors="replace"`) while leaving every other
/// character alone. A `%` that does not begin a triple stays a `%`.
fn unquote_plus(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let byte = bytes[at];
        if byte == b'%' && at + 2 < bytes.len() {
            let hex = |byte: u8| (byte as char).to_digit(16);
            if let (Some(high), Some(low)) = (hex(bytes[at + 1]), hex(bytes[at + 2])) {
                pending.push((high * 16 + low) as u8);
                at += 3;
                continue;
            }
        }
        if !pending.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending));
            pending.clear();
        }
        // A raw high byte is a latin-1 code point, not a UTF-8 fragment.
        out.push(if byte == b'+' { ' ' } else { byte as char });
        at += 1;
    }
    if !pending.is_empty() {
        out.push_str(&String::from_utf8_lossy(&pending));
    }
    out
}

// -- GET /api/jobs/{job_id} --------------------------------------------

/// `GET /api/jobs/{job_id}`: the full job, rows included.
pub fn read_job(app: &App, job_id: &str) -> Response {
    match app.registry.get(job_id) {
        Some(job) => json(StatusCode::OK, &job.as_dict(true).to_string()),
        None => detail(StatusCode::NOT_FOUND, "unknown job"),
    }
}

// -- DELETE /api/jobs/{job_id} -----------------------------------------

/// `DELETE /api/jobs/{job_id}`: forget the job and free the bytes it owns.
///
/// 204 with no body, which is what FastAPI sends for a handler declared
/// `status_code=204` returning `None`.
pub fn delete_job(app: &App, job_id: &str) -> Response {
    if jobs_rs::engine::remove_job(&app.registry, &app.workdir, job_id) {
        let mut response = Response::new(axum::body::Body::empty());
        *response.status_mut() = StatusCode::NO_CONTENT;
        response
    } else {
        detail(StatusCode::NOT_FOUND, "unknown job")
    }
}

// -- PUT /api/jobs/{job_id}/rows ---------------------------------------

/// `PUT /api/jobs/{job_id}/rows`: accept the UI's edited rows.
pub fn update_rows(app: &App, job_id: &str, headers: &HeaderMap, bytes: &Bytes) -> Response {
    // `if body_bytes:` — an empty body leaves FastAPI's `body` as `Undefined`, and
    // the model field is required, so the error is `missing` at `["body"]`.
    if bytes.is_empty() {
        return unprocessable(&[Failure {
            kind: "missing",
            loc: vec![Loc::Key("body")],
            message: "Field required",
            input: Input::Json(Value::Null),
            ctx: None,
        }]);
    }

    let value = if json_content_type(headers) {
        let text = match decode_json_body(bytes) {
            Some(text) => text,
            // `bytes.decode()` raised inside `request.json()`, which the handler's
            // generic `except` turns into a 400.
            None => {
                return detail(
                    StatusCode::BAD_REQUEST,
                    "There was an error parsing the body",
                );
            }
        };
        match pyjson::loads(&text) {
            Ok(value) => value,
            Err(error) => {
                return unprocessable(&[Failure {
                    kind: "json_invalid",
                    loc: vec![Loc::Key("body"), Loc::Index(error.pos)],
                    message: "JSON decode error",
                    // `"input": {}`, not the document.
                    input: Input::Raw("{}".to_string()),
                    ctx: Some(format!(
                        "{{\"error\":{}}}",
                        pyjson::python_string(error.message)
                    )),
                }]);
            }
        }
    } else {
        // Not JSON: the raw bytes go to the model validator as a `str`.
        // `jsonable_encoder(bytes)` is `bytes.decode()`, so invalid UTF-8 raises
        // inside the response and the client sees a 500.
        match body_text(bytes) {
            Some(text) => Value::String(text),
            None => return internal_error(),
        }
    };

    match rows_of(&value) {
        Ok(rows) => match app.registry.set_rows(job_id, &rows) {
            Ok(job) => json(StatusCode::OK, &job.as_dict(true).to_string()),
            Err(error) => match error.kind {
                // The sheet is not the reader's until the worker stops writing it.
                // In `building` the worker publishes the stage and then assigns
                // `rows` and `output`, so an edit accepted here would be overwritten
                // a moment later with no sign it was ever taken.
                jobs_rs::ErrorKind::Locked => detail(StatusCode::CONFLICT, &error.message.0),
                jobs_rs::ErrorKind::Refused => detail(StatusCode::BAD_REQUEST, &error.message.0),
            },
        },
        Err(failures) => unprocessable(&failures),
    }
}

fn unprocessable(failures: &[Failure]) -> Response {
    match validate::errors(failures) {
        Some(body) => json(StatusCode::UNPROCESSABLE_ENTITY, &body),
        None => internal_error(),
    }
}

/// `email.message.Message.get_content_maintype()/get_content_subtype()`, narrowed to
/// the question FastAPI asks: is this a JSON content type?
fn json_content_type(headers: &HeaderMap) -> bool {
    let Some(value) = content_type(headers) else {
        // `strict_content_type=True` (the default) means no header is not JSON.
        return false;
    };
    let bare = value.split(';').next().unwrap_or("").trim();
    let (main, sub) = match bare.split_once('/') {
        Some((main, sub)) => (main.trim().to_lowercase(), sub.trim().to_lowercase()),
        None => (bare.to_lowercase(), String::new()),
    };
    main == "application" && (sub == "json" || sub.ends_with("+json"))
}

/// `json.loads(s)` where `s` is `bytes`: `json.detect_encoding` first, then decode.
///
/// `None` is a decode failure, which CPython raises as `UnicodeDecodeError` and
/// FastAPI reports as a 400 `There was an error parsing the body`. Note that
/// `json.loads` decodes with `surrogatepass`, so a BMP BOM is *stripped* and the
/// rest of the document is what reaches the decoder — the recorded
/// `\xef\xbb\xbf{"rows":[]}` case is a `unknown job` 400, not a `json_invalid`.
fn decode_json_body(bytes: &[u8]) -> Option<String> {
    let encoding = detect_encoding(bytes);
    if encoding == "utf-8" {
        return std::str::from_utf8(bytes).ok().map(str::to_string);
    }
    if encoding == "utf-8-sig" {
        // `utf-8-sig` strips one leading BOM and is otherwise UTF-8.
        let body = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
        return std::str::from_utf8(body).ok().map(str::to_string);
    }
    decode_wide(bytes, encoding)
}

/// `json.detect_encoding`: the BOMs, then the null-byte pattern of a wide encoding.
fn detect_encoding(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0x00, 0x00, 0xfe, 0xff]) || bytes.starts_with(&[0xff, 0xfe, 0x00, 0x00])
    {
        return "utf-32";
    }
    if bytes.starts_with(&[0xfe, 0xff]) || bytes.starts_with(&[0xff, 0xfe]) {
        return "utf-16";
    }
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        return "utf-8-sig";
    }
    if bytes.len() >= 4 {
        if bytes[0] == 0 {
            return if bytes[1] == 0 {
                "utf-32-be"
            } else {
                "utf-16-be"
            };
        }
        if bytes[1] == 0 {
            return if bytes[2] != 0 || bytes[3] != 0 {
                "utf-16-le"
            } else {
                "utf-32-le"
            };
        }
    } else if bytes.len() == 2 {
        if bytes[0] == 0 {
            return "utf-16-be";
        }
        if bytes[1] == 0 {
            return "utf-16-le";
        }
    }
    "utf-8"
}

fn decode_wide(bytes: &[u8], encoding: &str) -> Option<String> {
    let (big, unit) = match encoding {
        "utf-16" => {
            if bytes.starts_with(&[0xfe, 0xff]) {
                (true, 2)
            } else if bytes.starts_with(&[0xff, 0xfe]) {
                (false, 2)
            } else {
                return None;
            }
        }
        "utf-16-be" => (true, 2),
        "utf-16-le" => (false, 2),
        "utf-32" => {
            if bytes.starts_with(&[0x00, 0x00, 0xfe, 0xff]) {
                (true, 4)
            } else if bytes.starts_with(&[0xff, 0xfe, 0x00, 0x00]) {
                (false, 4)
            } else {
                return None;
            }
        }
        "utf-32-be" => (true, 4),
        "utf-32-le" => (false, 4),
        _ => return None,
    };
    let mut units: Vec<u32> = Vec::new();
    let mut at = unit;
    while at + unit <= bytes.len() {
        let chunk = &bytes[at..at + unit];
        let value = if big {
            chunk
                .iter()
                .fold(0u32, |acc, byte| (acc << 8) | *byte as u32)
        } else {
            chunk
                .iter()
                .rev()
                .fold(0u32, |acc, byte| (acc << 8) | *byte as u32)
        };
        units.push(value);
        at += unit;
    }
    let mut out = String::new();
    let mut index = 0;
    while index < units.len() {
        let unit_value = units[index];
        if unit_value == 0xfeff && index == 0 {
            index += 1;
            continue;
        }
        if unit == 2 && (0xd800..0xdc00).contains(&unit_value) {
            let low = units.get(index + 1).copied();
            if let Some(low) = low.filter(|low| (0xdc00..0xe000).contains(low)) {
                let combined = 0x10000 + ((unit_value - 0xd800) << 10) + (low - 0xdc00);
                out.push(char::from_u32(combined).unwrap_or('\u{fffd}'));
                index += 2;
                continue;
            }
            out.push('\u{fffd}');
            index += 1;
            continue;
        }
        out.push(char::from_u32(unit_value).unwrap_or('\u{fffd}'));
        index += 1;
    }
    Some(out)
}

/// `RowsPayload`, validated the way pydantic validates it.
///
/// The order is the field order of both models: the payload's `rows`, then each
/// row's `start` and `text`. Measured: a row with a bad `start` *and* a bad `text`
/// reports both, `start` first.
fn rows_of(value: &Value) -> Result<Vec<Line>, Vec<Failure>> {
    let mut failures = Vec::new();
    if !value.is_object() {
        failures.push(Failure {
            kind: "model_attributes_type",
            loc: vec![Loc::Key("body")],
            message: "Input should be a valid dictionary or object to extract fields from",
            input: Input::Json(value.clone()),
            ctx: None,
        });
        return Err(failures);
    }
    let Some(rows) = value.get("rows") else {
        failures.push(Failure {
            kind: "missing",
            loc: vec![Loc::Key("body"), Loc::Key("rows")],
            message: "Field required",
            input: Input::Json(value.clone()),
            ctx: None,
        });
        return Err(failures);
    };
    let items = match rows {
        Value::Array(items) => items,
        other => {
            failures.push(Failure {
                kind: "list_type",
                loc: vec![Loc::Key("body"), Loc::Key("rows")],
                message: "Input should be a valid list",
                input: Input::Json(other.clone()),
                ctx: None,
            });
            return Err(failures);
        }
    };

    let mut lines = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let base = [Loc::Key("body"), Loc::Key("rows"), Loc::Index(index)];
        if !item.is_object() {
            failures.push(Failure {
                kind: "model_attributes_type",
                loc: base.to_vec(),
                message: "Input should be a valid dictionary or object to extract fields from",
                input: Input::Json(item.clone()),
                ctx: None,
            });
            continue;
        }
        let mut start: Option<f64> = None;
        match item.get("start") {
            None => failures.push(Failure {
                kind: "missing",
                loc: with_key(&base, "start"),
                message: "Field required",
                input: Input::Json(item.clone()),
                ctx: None,
            }),
            Some(raw) => match validate::float_from_value(raw) {
                FloatOutcome::Number(number) => {
                    // pydantic's `ge` is `value >= ge`, so a NaN fails it as well as
                    // a negative number does — measured with `start: "nan"`.
                    if number >= 0.0 {
                        start = Some(number);
                    } else {
                        failures.push(greater_than_equal(&base, raw));
                    }
                }
                FloatOutcome::Unparsable => failures.push(Failure {
                    kind: "float_parsing",
                    loc: with_key(&base, "start"),
                    message: "Input should be a valid number, unable to parse string as a number",
                    input: Input::Json(raw.clone()),
                    ctx: None,
                }),
                FloatOutcome::WrongType => failures.push(Failure {
                    kind: "float_type",
                    loc: with_key(&base, "start"),
                    message: "Input should be a valid number",
                    input: Input::Json(raw.clone()),
                    ctx: None,
                }),
            },
        }

        let mut text: Option<String> = None;
        match item.get("text") {
            None => failures.push(Failure {
                kind: "missing",
                loc: with_key(&base, "text"),
                message: "Field required",
                input: Input::Json(item.clone()),
                ctx: None,
            }),
            Some(Value::String(copied)) => text = Some(copied.clone()),
            Some(raw) => failures.push(Failure {
                kind: "string_type",
                loc: with_key(&base, "text"),
                message: validate::STRING_TYPE,
                input: Input::Json(raw.clone()),
                ctx: None,
            }),
        }

        if let (Some(start), Some(text)) = (start, text) {
            // `loose` is the editor's own "the tool could not place this" mark. It
            // travels with the row so a re-sort keeps it attached; it is not part of
            // the `.lrc` file and `compose` ignores it.
            let loose = matches!(item.get("loose"), Some(Value::Bool(true)));
            lines.push(Line::new(start, text).with_loose(loose));
        }
    }

    if failures.is_empty() {
        Ok(lines)
    } else {
        Err(failures)
    }
}

fn with_key(base: &[Loc], key: &'static str) -> Vec<Loc> {
    let mut loc = base.to_vec();
    loc.push(Loc::Key(key));
    loc
}

fn greater_than_equal(base: &[Loc], raw: &Value) -> Failure {
    Failure {
        kind: "greater_than_equal",
        loc: with_key(base, "start"),
        message: "Input should be greater than or equal to 0",
        input: Input::Json(raw.clone()),
        ctx: Some("{\"ge\":0.0}".to_string()),
    }
}

// -- GET /api/jobs/{job_id}/audio --------------------------------------

/// `GET .../audio`: a transcode the browser can play, or the original if it can.
pub fn audio(app: &App, job_id: &str, request: &HeaderMap) -> Response {
    let Some(job) = app.registry.get(job_id) else {
        return detail(StatusCode::NOT_FOUND, "unknown job");
    };
    let Some(source) = job.source else {
        return detail(StatusCode::NOT_FOUND, "this job has no audio");
    };
    let target = source.with_file_name(format!("preview{}", audio_rs::port::PREVIEW_SUFFIX));
    let name = source
        .file_name()
        .map(|part| part.to_string_lossy().into_owned())
        .unwrap_or_default();
    let target = match audio_rs::port::preview(
        &name,
        &source.to_string_lossy(),
        &target.to_string_lossy(),
    ) {
        Ok(target) => PathBuf::from(target),
        Err(error) => return detail(StatusCode::INTERNAL_SERVER_ERROR, &error.0),
    };
    let media = if jobs_rs::py_suffix(&target).to_lowercase() == audio_rs::port::PREVIEW_SUFFIX {
        Some("audio/mpeg")
    } else {
        None
    };
    file_response(&target, media, None, request)
}

// -- GET /api/jobs/{job_id}/lrc ----------------------------------------

/// `GET .../lrc`: the composed `.lrc` as text.
///
/// Note the order of the source's condition: `job is None or not job.output`. An
/// *unknown* id therefore answers `nothing to show yet`, not `unknown job` — the
/// recorded 404s pin that.
pub fn lrc(app: &App, job_id: &str) -> Response {
    match app.registry.get(job_id) {
        Some(job) if !job.output.is_empty() => plain(StatusCode::OK, &job.output),
        _ => detail(StatusCode::NOT_FOUND, "nothing to show yet"),
    }
}

// -- GET /api/jobs/{job_id}/download -----------------------------------

/// `GET .../download`: the `.lrc` file, named for the song.
pub fn download(app: &App, job_id: &str, request: &HeaderMap) -> Response {
    let Some(job) = app
        .registry
        .get(job_id)
        .filter(|job| !job.output.is_empty())
    else {
        return detail(StatusCode::NOT_FOUND, "nothing to download yet");
    };
    let target = app.workdir.join("exports").join(format!("{job_id}.lrc"));
    if let Some(parent) = target.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return internal_error();
    }
    if std::fs::write(&target, job.output.as_bytes()).is_err() {
        return internal_error();
    }
    let name = job.export_name();
    file_response(
        &target,
        Some("text/plain; charset=utf-8"),
        Some(&name),
        request,
    )
}

/// A `FileResponse`: the bytes, plus the headers Starlette sets from a `stat`.
///
/// A `Range` header is honoured the way Starlette honours it, because the player
/// in the page seeks: an `<audio>` element that wants to jump into the song asks
/// for a byte range, and answering `200` with the whole file would re-send every
/// byte of the preview to move the needle.
fn file_response(
    path: &Path,
    media_type: Option<&str>,
    filename: Option<&str>,
    request: &HeaderMap,
) -> Response {
    // `stat` before reading: the size is what decides a `416` or a bad header, and
    // a player probes for the length of every file it opens. Reading first made a
    // refused range cost the whole file.
    let size = match std::fs::metadata(path) {
        Ok(meta) => meta.len(),
        // `RuntimeError(f"File at path {path} does not exist.")` — unhandled, so a 500.
        Err(_) => return internal_error(),
    };
    let content_type = match media_type {
        Some(value) => with_charset(value),
        None => guess_type(path).to_string(),
    };
    // `If-Range` names a validator the client already has. Starlette compares it to
    // the `last-modified`/`etag` it derives from the stat; this port sends neither
    // (they cannot be stable in a recording), so there is nothing to match and the
    // whole file is the only honest answer. A client cannot have acquired one of
    // our validators, so this branch is unreachable in practice.
    let ranges = match request.get(header::RANGE) {
        Some(value) if request.get(header::IF_RANGE).is_none() => {
            let value = value.to_str().unwrap_or_default();
            match parse_range_header(value, size) {
                Ok(ranges) => ranges,
                Err(RangeFailure::Malformed(message)) => {
                    return plain(StatusCode::BAD_REQUEST, message);
                }
                Err(RangeFailure::Unsatisfiable(size)) => {
                    let mut response = plain(StatusCode::RANGE_NOT_SATISFIABLE, "");
                    if let Ok(value) = HeaderValue::from_str(&format!("bytes */{size}")) {
                        response.headers_mut().insert(header::CONTENT_RANGE, value);
                    }
                    return response;
                }
            }
        }
        _ => Vec::new(),
    };

    // The file is opened and seeked here, in the caller's blocking task, and the
    // bytes are read chunk by chunk as the body is polled — `FileResponse` reads
    // 64 KiB at a time, so a 40 MB preview costs a 64 KiB buffer rather than 40 MB.
    let (status, pieces, content_range) = match ranges.as_slice() {
        // Nothing usable asked for: Starlette sends the file whole.
        [] => (
            StatusCode::OK,
            match span_pieces(path, &[(0, size)]) {
                Ok(pieces) => pieces,
                Err(_) => return internal_error(),
            },
            None,
        ),
        [(start, end)] => (
            StatusCode::PARTIAL_CONTENT,
            match span_pieces(path, &[(*start, *end)]) {
                Ok(pieces) => pieces,
                Err(_) => return internal_error(),
            },
            Some(format!("bytes {start}-{}/{size}", end - 1)),
        ),
        many => {
            return match multipart_response(path, many, size, &content_type, filename) {
                Ok(response) => response,
                Err(_) => internal_error(),
            };
        }
    };

    let total = pieces.iter().map(Piece::len).sum();
    let mut response = Response::new(axum::body::Body::new(FileBody::new(pieces, total)));
    *response.status_mut() = status;
    set_type(&mut response, content_type);
    {
        let headers = response.headers_mut();
        headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        if let Some(range) = content_range
            && let Ok(value) = HeaderValue::from_str(&range)
        {
            headers.insert(header::CONTENT_RANGE, value);
        }
        if let Some(name) = filename
            && let Ok(value) = HeaderValue::from_str(&disposition(name))
        {
            headers.insert(header::CONTENT_DISPOSITION, value);
        }
    }
    response
}

/// One chunk the response body will send: literal bytes, or a span of the file.
///
/// A `FileResponse` interleaves both — the multipart framing around each span is
/// literal — so the body is a list of these rather than a list of ranges.
enum Piece {
    /// The bytes are already in memory: framing, boundaries, `\r\n`.
    Literal(Vec<u8>),
    /// `length` bytes at `start`, read when the body reaches them.
    Span {
        file: tokio::fs::File,
        remaining: u64,
    },
}

impl Piece {
    fn len(&self) -> u64 {
        match self {
            Self::Literal(bytes) => bytes.len() as u64,
            Self::Span { remaining, .. } => *remaining,
        }
    }
}

impl std::fmt::Debug for Piece {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Literal(bytes) => write!(formatter, "Literal({} bytes)", bytes.len()),
            Self::Span { remaining, .. } => write!(formatter, "Span({remaining} bytes)"),
        }
    }
}

/// The pieces for the given spans, in order, with the file positioned for each.
///
/// One `File` is shared through the pieces' order: the response seeks once per
/// range and then reads sequentially, which is what `FileResponse` does with its
/// single handle. Opening is synchronous and happens here, in the caller's
/// blocking task, so a missing file is still the `500` it was before.
fn span_pieces(path: &Path, spans: &[(u64, u64)]) -> std::io::Result<Vec<Piece>> {
    let mut pieces = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        pieces.push(Piece::Span {
            file: open_at(path, *start)?,
            remaining: end - start,
        });
    }
    Ok(pieces)
}

/// A fresh handle positioned at `start`, as a `tokio` file.
///
/// Deliberately a new `open` per span rather than a `try_clone` of one handle:
/// clones and duplicates share a single file offset, so two spans read in sequence
/// would find the second starting wherever the first stopped. Each span needs its
/// own cursor, and an `open` per range is what `FileResponse` does too.
fn open_at(path: &Path, start: u64) -> std::io::Result<tokio::fs::File> {
    use std::io::{Seek, SeekFrom};

    let mut handle = std::fs::File::open(path)?;
    if start > 0 {
        handle.seek(SeekFrom::Start(start))?;
    }
    Ok(tokio::fs::File::from_std(handle))
}

/// The largest chunk a body sends, as `FileResponse.chunk_size`.
const CHUNK_SIZE: usize = 64 * 1024;

/// A body that reads the file as it is polled, so the response costs a chunk
/// rather than the file.
///
/// `FileResponse` reads 64 KiB, sends it, and reads the next; the memory a download
/// needs is therefore independent of the size of the song. Buffering the whole file
/// first is what this replaces: a 9.6 MiB preview cost 9.6 MiB per concurrent
/// listener, and six simultaneous seeks held 66.7 MiB against 16.0 now.
struct FileBody {
    pieces: std::vec::IntoIter<Piece>,
    /// Bytes the current piece has not yielded yet.
    pending: Option<Piece>,
    /// Exact remaining length, so Hyper can send `content-length` without a
    /// `Transfer-Encoding`, which a player's seek logic wants to see.
    remaining: u64,
}

impl FileBody {
    fn new(pieces: Vec<Piece>, total: u64) -> Self {
        Self {
            pieces: pieces.into_iter(),
            pending: None,
            remaining: total,
        }
    }
}

impl http_body::Body for FileBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Bytes>, std::io::Error>>> {
        use std::pin::Pin;
        use std::task::Poll;
        use tokio::io::AsyncRead;

        loop {
            match self.pending.take() {
                None => match self.pieces.next() {
                    // Nothing left: the body ends.
                    None => return Poll::Ready(None),
                    Some(Piece::Literal(bytes)) if bytes.is_empty() => continue,
                    Some(Piece::Literal(bytes)) => {
                        self.remaining = self.remaining.saturating_sub(bytes.len() as u64);
                        return Poll::Ready(Some(Ok(http_body::Frame::data(Bytes::from(bytes)))));
                    }
                    Some(span @ Piece::Span { .. }) => {
                        self.pending = Some(span);
                        continue;
                    }
                },
                Some(Piece::Span {
                    mut file,
                    remaining,
                    ..
                }) => {
                    let want = usize::try_from(remaining.min(CHUNK_SIZE as u64)).unwrap_or(0);
                    let mut buffer = vec![0u8; want];
                    let mut read = tokio::io::ReadBuf::new(&mut buffer);
                    match Pin::new(&mut file).poll_read(cx, &mut read) {
                        Poll::Pending => {
                            // Put the piece back exactly as it was; the waker will
                            // bring us here again.
                            self.pending = Some(Piece::Span { file, remaining });
                            return Poll::Pending;
                        }
                        Poll::Ready(Err(error)) => return Poll::Ready(Some(Err(error))),
                        Poll::Ready(Ok(())) => {
                            let filled = read.filled().len();
                            if filled == 0 {
                                // The file is shorter than its stat said. Answering
                                // with fewer bytes than `content-length` promised
                                // would hang the client, so this is an error.
                                let error = std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    "the file is shorter than expected",
                                );
                                return Poll::Ready(Some(Err(error)));
                            }
                            buffer.truncate(filled);
                            let left = remaining - filled as u64;
                            if left > 0 {
                                self.pending = Some(Piece::Span {
                                    file,
                                    remaining: left,
                                });
                            }
                            self.remaining = self.remaining.saturating_sub(filled as u64);
                            return Poll::Ready(Some(Ok(http_body::Frame::data(Bytes::from(
                                buffer,
                            )))));
                        }
                    }
                }
                // Unreachable: a literal handed to `pending` is never stored.
                Some(Piece::Literal(_)) => continue,
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.remaining == 0
    }

    fn size_hint(&self) -> http_body::SizeHint {
        http_body::SizeHint::with_exact(self.remaining)
    }
}

/// Why a `Range` header was rejected, and the answer each reason gets.
#[derive(Debug, PartialEq)]
enum RangeFailure {
    /// 400: the header is not a byte range, or names a range that cannot exist.
    Malformed(&'static str),
    /// 416: well formed, but past the end of the file.
    Unsatisfiable(u64),
}

/// `FileResponse._parse_range_header`, including its merge of overlapping ranges.
///
/// Signed all the way through because Python's `int` is: `bytes=5--9` parses to
/// `(5, -8)` and is refused as "start must be less than end", not silently widened
/// to the end of the file.
fn parse_range_header(value: &str, size: u64) -> Result<Vec<(u64, u64)>, RangeFailure> {
    let Some((units, ranges)) = value.split_once('=') else {
        return Err(RangeFailure::Malformed("Malformed range header."));
    };
    if !units.trim().eq_ignore_ascii_case("bytes") {
        return Err(RangeFailure::Malformed("Only support bytes range"));
    }
    // More than `max_ranges` parts: Starlette stops parsing and sends the file.
    if ranges.matches(',').count() + 1 > 100 {
        return Ok(Vec::new());
    }
    let mut parsed = parse_ranges(ranges, size as i128);
    if parsed.is_empty() {
        return Err(RangeFailure::Malformed(
            "Range header: range must be requested",
        ));
    }
    if parsed
        .iter()
        .any(|(start, _)| *start < 0 || *start >= size as i128)
    {
        return Err(RangeFailure::Unsatisfiable(size));
    }
    if parsed.iter().any(|(start, end)| start >= end) {
        return Err(RangeFailure::Malformed(
            "Range header: start must be less than end",
        ));
    }
    if parsed.len() == 1 {
        let (start, end) = parsed[0];
        return Ok(vec![(start as u64, end as u64)]);
    }
    parsed.sort_unstable();
    let mut merged: Vec<(i128, i128)> = vec![parsed[0]];
    for (start, end) in &parsed[1..] {
        let last = merged.last_mut().expect("one range to compare with");
        if *start <= last.1 {
            last.1 = last.1.max(*end);
        } else {
            merged.push((*start, *end));
        }
    }
    Ok(merged
        .into_iter()
        .map(|(start, end)| (start as u64, end as u64))
        .collect())
}

/// `FileResponse._parse_ranges`: half-open `(start, end)` pairs, unparseable parts
/// dropped rather than refused.
///
/// Signed all the way through because Python's `int` is: `bytes=5--9` parses to
/// `(5, -8)` and is later refused as "start must be less than end" rather than
/// silently widened to the end of the file.
fn parse_ranges(value: &str, size: i128) -> Vec<(i128, i128)> {
    let mut ranges = Vec::new();
    for part in value.split(',') {
        let part = part.trim();
        if part.is_empty() || part == "-" {
            continue;
        }
        let Some((start_text, end_text)) = part.split_once('-') else {
            continue;
        };
        let start_text = start_text.trim();
        let end_text = end_text.trim();
        let start = if start_text.is_empty() {
            // `bytes=-500`: a suffix of that many bytes, clamped at the start.
            let Some(suffix) = py_int(end_text) else {
                continue;
            };
            size.saturating_sub(suffix).max(0)
        } else {
            let Some(value) = py_int(start_text) else {
                continue;
            };
            value
        };
        // `start_str and end_str and int(end_str) < file_size` — the empty end and
        // the at-or-past-the-end value both mean "to the end of the file". An end
        // that is present but not an integer makes `int()` raise inside Starlette's
        // `try`, so the whole part is dropped: `bytes=5-abc` is "no range requested",
        // not "from 5 to the end of the file".
        let end = if start_text.is_empty() || end_text.is_empty() {
            size
        } else {
            let Some(last) = py_int(end_text) else {
                continue;
            };
            if last < size { last + 1 } else { size }
        };
        ranges.push((start, end));
    }
    ranges
}

/// Python's `int(text)`, or `None` where it raises. Accepts surrounding whitespace,
/// one leading sign, and single underscores between digits.
fn py_int(text: &str) -> Option<i128> {
    let text = text.trim();
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() {
        return None;
    }
    let mut value: i128 = 0;
    let mut previous_underscore = true;
    for ch in digits.chars() {
        if ch == '_' {
            if previous_underscore {
                return None;
            }
            previous_underscore = true;
            continue;
        }
        // Python's `int` also takes other scripts' decimal digits; no HTTP client
        // sends them, and refusing here only turns a header into a whole-file reply.
        let digit = ch.to_digit(10).filter(|_| ch.is_ascii_digit())?;
        // Python's `int` has no ceiling; saturating keeps the answer "past the end of
        // the file" (416) rather than turning an enormous number into a 400.
        value = value.saturating_mul(10).saturating_add(i128::from(digit));
        previous_underscore = false;
    }
    if previous_underscore {
        return None;
    }
    Some(if negative { -value } else { value })
}

/// `FileResponse._handle_multiple_ranges`: one `multipart/byteranges` body when the
/// client asked for more than one disjoint span.
///
/// The boundary is random per response so it cannot appear in the payload; Starlette
/// uses `token_hex(13)`, and thirteen bytes from `/dev/urandom` is the same thing
/// without a dependency.
fn multipart_response(
    path: &Path,
    ranges: &[(u64, u64)],
    size: u64,
    content_type: &str,
    filename: Option<&str>,
) -> std::io::Result<Response> {
    let boundary = random_boundary();
    // Framing and spans interleave exactly as `_handle_multiple_ranges` sends them,
    // so a range of a 40 MB preview still costs a chunk per read.
    let mut pieces = Vec::with_capacity(ranges.len() * 3);
    let mut total = 0u64;
    for (start, end) in ranges {
        let header = multipart_header(*start, *end, size, content_type, &boundary);
        total += header.len() as u64;
        pieces.push(Piece::Literal(header.into_bytes()));
        pieces.push(Piece::Span {
            file: open_at(path, *start)?,
            remaining: end - start,
        });
        total += end - start;
        pieces.push(Piece::Literal(b"\r\n".to_vec()));
        total += 2;
    }
    let tail = format!("--{boundary}--").into_bytes();
    total += tail.len() as u64;
    pieces.push(Piece::Literal(tail));
    let mut response = Response::new(axum::body::Body::new(FileBody::new(pieces, total)));
    *response.status_mut() = StatusCode::PARTIAL_CONTENT;
    set_type(
        &mut response,
        format!("multipart/byteranges; boundary={boundary}"),
    );
    let headers = response.headers_mut();
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    if let Some(name) = filename
        && let Ok(value) = HeaderValue::from_str(&disposition(name))
    {
        headers.insert(header::CONTENT_DISPOSITION, value);
    }
    Ok(response)
}

/// The `multipart/byteranges` payload, boundary included.
///
/// Split out from [`multipart_response`] so a test can pin the exact bytes against
/// `FileResponse.generate_multipart`, which is the only way to know the framing is
/// right: a client does not report "your boundary syntax is off", it reports a
/// corrupt image.
#[cfg(test)]
fn multipart_body(
    ranges: &[(u64, u64)],
    spans: &[Vec<u8>],
    size: u64,
    content_type: &str,
    boundary: &str,
) -> Vec<u8> {
    let mut body: Vec<u8> = Vec::new();
    for ((start, end), span) in ranges.iter().zip(spans) {
        body.extend_from_slice(
            multipart_header(*start, *end, size, content_type, boundary).as_bytes(),
        );
        body.extend_from_slice(span);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--").as_bytes());
    body
}

/// One part's `--boundary` header block, up to and including its blank line.
///
/// Shared with [`multipart_body`] so the streaming path cannot drift from the
/// bytes the recorded cases pin.
fn multipart_header(start: u64, end: u64, size: u64, content_type: &str, boundary: &str) -> String {
    format!(
        "--{boundary}\r\nContent-Type: {content_type}\r\n\
         Content-Range: bytes {start}-{last}/{size}\r\n\r\n",
        last = end - 1,
    )
}

/// Thirteen random bytes, hex-encoded, as `secrets.token_hex(13)`.
///
/// A boundary only has to be unlikely to occur in the bytes it separates; the clock
/// is the fallback if `/dev/urandom` cannot be read, and a repeated boundary over a
/// handful of `.lrc` ranges is harmless either way.
fn random_boundary() -> String {
    let mut raw = [0u8; 13];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut file| std::io::Read::read_exact(&mut file, &mut raw))
        .is_err()
    {
        // shortcut: the clock is not secret; a `.lrc` payload does not need a
        // boundary that is, only one unlikely to occur in it.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        raw.copy_from_slice(&nanos.to_le_bytes()[..13]);
    }
    raw.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `content_disposition_type; filename=...`, with the RFC 5987 form when quoting
/// changes the name (`FileResponse`).
fn disposition(name: &str) -> String {
    let quoted = quote_path(name);
    if quoted != name {
        format!("attachment; filename*=utf-8''{quoted}")
    } else {
        format!("attachment; filename=\"{name}\"")
    }
}

/// `urllib.parse.quote(text)`: everything but the unreserved set and `/`.
fn quote_path(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        let keep = byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-' | b'~' | b'/');
        if keep {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// `mimetypes.guess_type(path)[0]`, for the suffixes a preview can land on.
///
/// Only reached when `media_type` is `None`, which is the branch where `preview`
/// hands back the upload untouched — so the suffix is one of `AUDIO_SUFFIXES`.
/// Python's table for these is stable; anything unknown falls to
/// `application/octet-stream`, which is what `FileResponse` does.
fn guess_type(path: &Path) -> &'static str {
    match jobs_rs::py_suffix(path).to_lowercase().as_str() {
        ".mp3" => "audio/mpeg",
        ".m4a" => "audio/mp4",
        ".mp4" => "video/mp4",
        ".aac" => "audio/aac",
        ".flac" => "audio/flac",
        ".wav" => "audio/x-wav",
        ".wv" => "audio/x-wavpack",
        ".ogg" | ".opus" => "audio/ogg",
        ".aiff" | ".aif" => "audio/x-aiff",
        ".wma" => "audio/x-ms-wma",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::units::test_backend;

    /// The document is a constant, so nothing but a test keeps it honest. This is
    /// the check `units/openapi.rs` names in its own doc comment.
    ///
    /// Two things are asserted, and the second is the one that matters here: the
    /// route list must match the router's, so adding or renaming a handler
    /// invalidates the document; and the create-job form must list every field the
    /// handler reads, so a new input cannot be accepted and left undocumented.
    ///
    /// Every path the router answers is here except `/openapi.json`, which FastAPI's
    /// own generator never describes: that omission is checked rather than dropped
    /// silently.
    #[test]
    fn the_document_still_describes_every_route() {
        let document = crate::pyjson::loads(openapi::DOCUMENT).expect("the document is JSON");
        let paths = document.get("paths").expect("paths");
        let expected = [
            ("/", "get"),
            ("/api/jobs", "post"),
            ("/api/jobs/{job_id}", "get"),
            ("/api/jobs/{job_id}", "delete"),
            ("/api/jobs/{job_id}/rows", "put"),
            ("/api/jobs/{job_id}/audio", "get"),
            ("/api/jobs/{job_id}/lrc", "get"),
            ("/api/jobs/{job_id}/download", "get"),
            ("/api/health", "get"),
            ("/api/settings", "get"),
            ("/api/settings", "put"),
        ];
        for (path, method) in expected {
            let operation = paths
                .get(path)
                .unwrap_or_else(|| panic!("the document lost {path}"))
                .get(method)
                .unwrap_or_else(|| panic!("the document lost {method} {path}"));
            assert!(
                operation
                    .get("operationId")
                    .and_then(|id| id.as_str())
                    .is_some(),
                "{method} {path} has no operationId"
            );
        }
        assert!(
            paths.get("/openapi.json").is_none(),
            "the tenth route is served but not documented, as FastAPI leaves it"
        );

        // The form's fields, in the order the handler validates them. `model` and
        // `separated` are the two that arrived with ADR-058/ADR-062; if a third is
        // ever read, this list is where the omission shows up.
        let form = document
            .get("components")
            .and_then(|components| components.get("schemas"))
            .and_then(|schemas| schemas.get("Body_create_job_api_jobs_post"))
            .and_then(|body| body.get("properties"))
            .expect("the create-job form");
        for field in [
            "audio",
            "lyrics",
            "language",
            "title",
            "mode",
            "replace",
            "romaji",
            "model",
            "separated",
        ] {
            assert!(
                form.get(field).is_some(),
                "the form does not document {field}"
            );
        }
    }

    #[test]
    fn a_urlencoded_form_keeps_last_wins_and_decodes_escapes() {
        let form = urlencoded(b"audio=a&language=ja&audio=b&title=My+Song");
        assert_eq!(
            form.last("audio").map(|part| part.text()),
            Some("b".to_string())
        );
        assert_eq!(form.text("language"), Some("ja".to_string()));
        // `unquote_plus` turns `+` into a space.
        assert_eq!(form.text("title"), Some("My Song".to_string()));
    }

    #[test]
    fn a_doubled_ampersand_is_not_a_field() {
        let form = urlencoded(b"&&mode=romaji&&");
        assert_eq!(form.parts.len(), 1);
        assert_eq!(form.text("mode"), Some("romaji".to_string()));
    }

    #[test]
    fn a_percent_triple_decodes_as_utf8_and_a_bad_one_stays_put() {
        assert_eq!(unquote_plus("%E6%97%A5%E6%9C%AC".as_bytes()), "日本");
        assert_eq!(unquote_plus(b"100%"), "100%");
        assert_eq!(unquote_plus(b"%zz"), "%zz");
        // `%` followed by a truncated triple is not a triple.
        assert_eq!(unquote_plus(b"%4"), "%4");
    }

    #[test]
    fn the_json_content_type_is_starlettes() {
        // `Message.get_content_maintype()`/`get_content_subtype()`, which compares
        // the type case-insensitively and recognises `*+json` by its suffix.
        for (value, expected) in [
            ("application/json", true),
            ("application/json; charset=utf-8", true),
            ("application/vnd.stt2lrc+json", true),
            ("APPLICATION/JSON", true),
            ("text/json", false),
            ("text/plain", false),
            ("application/x-www-form-urlencoded", false),
        ] {
            let mut headers = HeaderMap::new();
            if let Ok(value) = HeaderValue::from_str(value) {
                headers.insert(header::CONTENT_TYPE, value);
            }
            assert_eq!(json_content_type(&headers), expected, "{value}");
        }
        assert!(!json_content_type(&HeaderMap::new()), "absent is not JSON");
    }

    #[test]
    fn a_bom_is_stripped_and_a_utf16_body_is_decoded() {
        assert_eq!(
            decode_json_body(b"\xef\xbb\xbf{\"rows\":[]}"),
            Some("{\"rows\":[]}".to_string())
        );
        let wide: Vec<u8> = "\u{feff}{\"rows\":[]}"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(decode_json_body(&wide), Some("{\"rows\":[]}".to_string()));
        assert_eq!(decode_json_body(b"\xff"), None, "invalid utf-8");
        // `detect_encoding` on a two-byte body ending in NUL reads UTF-16-LE, which
        // then fails to decode; that is a 400, not a lossy read.
        assert_eq!(detect_encoding(b"\xff\xfe"), "utf-16");
        assert_eq!(detect_encoding(b"\xff\xfe\x00\x00"), "utf-32");
    }

    #[test]
    fn rows_report_start_then_text_in_row_order() {
        let value =
            pyjson::loads(r#"{"rows":[{"start":-1,"text":2},{"text":"a"}]}"#).expect("valid JSON");
        let failures = rows_of(&value).expect_err("both rows are invalid");
        assert_eq!(failures.len(), 3);
        assert_eq!(failures[0].kind, "greater_than_equal");
        assert_eq!(failures[1].kind, "string_type");
        assert_eq!(failures[2].kind, "missing");
        assert_eq!(
            failures[2].loc,
            vec![
                Loc::Key("body"),
                Loc::Key("rows"),
                Loc::Index(1),
                Loc::Key("start")
            ]
        );
    }

    #[test]
    fn a_row_that_is_not_an_object_reports_only_the_model_error() {
        let value = pyjson::loads(r#"{"rows":[1]}"#).expect("valid JSON");
        let failures = rows_of(&value).expect_err("not an object");
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].kind, "model_attributes_type");
    }

    #[test]
    fn a_usable_payload_becomes_lines() {
        let value =
            pyjson::loads(r#"{"rows":[{"start":"1_000","text":"hi"},{"start":true,"text":"a"}]}"#)
                .expect("valid JSON");
        let rows = rows_of(&value).expect("valid");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].time, 1000.0);
        // `true` is 1.0 to pydantic's float validator.
        assert_eq!(rows[1].time, 1.0);
    }

    /// The page sends the editor's `loose` mark back on every save; it must survive
    /// the parse, and anything that is not `true` must read as `false` — the field
    /// defaults to false and the page is not the only client.
    #[test]
    fn the_loose_mark_survives_the_parse() {
        let value = pyjson::loads(
            r#"{"rows":[{"start":1,"text":"a","loose":true},
                        {"start":2,"text":"b","loose":false},
                        {"start":3,"text":"c"},
                        {"start":4,"text":"d","loose":"yes"}]}"#,
        )
        .expect("valid JSON");
        let rows = rows_of(&value).expect("valid");
        assert!(rows[0].loose);
        assert!(!rows[1].loose);
        assert!(!rows[2].loose, "an absent mark is not loose");
        assert!(!rows[3].loose, "a non-boolean mark is not loose");
    }

    /// The transcribe tab's toggle: a `romaji` field is a boolean like `replace`,
    /// and absent means on, which is what every older client and recorded case does
    /// not send at all.
    #[test]
    fn the_romaji_toggle_is_a_boolean_field_that_defaults_on() {
        assert_eq!(validate::python_bool("true"), Some(true));
        assert_eq!(validate::python_bool("false"), Some(false));
        assert_eq!(validate::python_bool(" maybe"), None);
        // The clamp is `Form(True)`: a missing field never turns the twins off.
        assert!(Job::new(Mode::Transcribe).with_romaji);
    }

    /// A job the worker still owns answers 409, not 400: the request was well formed
    /// and the moment was wrong. The page reads `stage` and makes the sheet
    /// read-only, so this is the backstop for anything else holding a job id.
    #[test]
    fn an_edit_to_a_running_job_is_a_409() {
        let registry = Arc::new(jobs_rs::registry::Registry::new());
        let job = Job::new(Mode::Transcribe);
        let job_id = job.id.clone();
        registry.submit(job);
        let app = super::super::App {
            workdir: std::env::temp_dir(),
            registry,
            max_upload: 80_000_000,
            port: 8000,
            backend: test_backend(),
        };
        let body = Bytes::from(r#"{"rows":[{"start":1.0,"text":"a"}]}"#.as_bytes());
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let response = update_rows(&app, &job_id, &headers, &body);
        assert_eq!(response.status(), StatusCode::CONFLICT);
    }

    /// The same request against a job whose rows are final is accepted, so the
    /// guard refuses the moment and not the request.
    #[test]
    fn an_edit_to_a_finished_job_is_accepted() {
        let registry = Arc::new(jobs_rs::registry::Registry::new());
        let mut job = Job::new(Mode::Transcribe);
        job.stage = jobs_rs::Stage::Done;
        job.rows = vec![Line::new(1.0, "a".to_string())];
        let job_id = job.id.clone();
        registry.submit(job);
        let app = super::super::App {
            workdir: std::env::temp_dir(),
            registry,
            max_upload: 80_000_000,
            port: 8000,
            backend: test_backend(),
        };
        let body = Bytes::from(r#"{"rows":[{"start":2.0,"text":"b"}]}"#.as_bytes());
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let response = update_rows(&app, &job_id, &headers, &body);
        assert_eq!(response.status(), StatusCode::OK);
    }
}

#[cfg(test)]
mod range_tests {
    use std::sync::Arc;

    use super::*;
    use crate::units::test_backend;

    /// The whole table, measured from Starlette's own `_parse_range_header` against a
    /// 1024-byte file. These are values, not descriptions of values: the Rust parser
    /// has to agree with the Python server case for case, because a browser asks for
    /// ranges and a difference shows up as a stutter in the player rather than an
    /// error anyone reads.
    #[test]
    fn the_range_parser_matches_starlette() {
        let size = 1024;
        let ok = |value: &str| parse_range_header(value, size).expect(value);
        let malformed = |value: &str| match parse_range_header(value, size) {
            Err(RangeFailure::Malformed(message)) => message,
            other => panic!("{value} was {other:?}, not a 400"),
        };

        assert_eq!(ok("bytes=0-9"), vec![(0, 10)]);
        assert_eq!(ok("bytes=1000-"), vec![(1000, 1024)]);
        assert_eq!(ok("bytes=-10"), vec![(1014, 1024)]);
        // A suffix longer than the file is the file.
        assert_eq!(ok("bytes=-2000"), vec![(0, 1024)]);
        assert_eq!(ok("bytes=0-0"), vec![(0, 1)]);
        // An inclusive end past the file clamps to it.
        assert_eq!(ok("bytes=0-9999"), vec![(0, 1024)]);
        assert_eq!(ok("bytes=1023-1023"), vec![(1023, 1024)]);
        // Overlapping and adjacent ranges are merged before the handler is chosen.
        assert_eq!(ok("bytes=0-9,5-29"), vec![(0, 30)]);
        assert_eq!(ok("bytes=0-9,0-9"), vec![(0, 10)]);
        assert_eq!(ok("bytes=0-0,1-1,2-2"), vec![(0, 3)]);
        // Disjoint ones stay separate, because they become a multipart body.
        assert_eq!(ok("bytes=0-9,20-29"), vec![(0, 10), (20, 30)]);
        assert_eq!(
            ok("bytes=0-9,20-29,40-49"),
            vec![(0, 10), (20, 30), (40, 50)]
        );
        // `int()` shapes: underscores between digits, explicit sign, surrounding space.
        assert_eq!(ok("bytes=1_0-1_0"), vec![(10, 11)]);
        assert_eq!(ok("bytes=+5-+9"), vec![(5, 10)]);
        assert_eq!(ok("bytes= 5 - 9 "), vec![(5, 10)]);

        // 416: well formed, but the start is at or past the end.
        for value in ["bytes=2000-3000", "bytes=1024-", "bytes=-0"] {
            assert!(
                matches!(
                    parse_range_header(value, size),
                    Err(RangeFailure::Unsatisfiable(1024))
                ),
                "{value} should be 416"
            );
        }
        // A start beyond even `i128` is still just past the end.
        assert!(matches!(
            parse_range_header("bytes=999999999999999999999-", size),
            Err(RangeFailure::Unsatisfiable(1024))
        ));

        // 400, in Starlette's own words.
        assert_eq!(
            malformed("bytes=9-5"),
            "Range header: start must be less than end"
        );
        // `int()` on a present end raises, so Starlette drops the whole part and is
        // then left with no range: `bytes=5-abc` is not "from 5 to the end".
        for value in ["bytes=5-abc", "bytes=5-1x", "bytes=abc-5"] {
            assert_eq!(
                malformed(value),
                "Range header: range must be requested",
                "{value}"
            );
        }
        // A bad part beside a good one is dropped, leaving the good one.
        assert_eq!(ok("bytes=5-abc,0-0"), vec![(0, 1)]);
        // Python's `int` reads `-9` here, so the end becomes `-8`, not "to the end".
        assert_eq!(
            malformed("bytes=5--9"),
            "Range header: start must be less than end"
        );
        assert_eq!(
            malformed("bytes=0--1"),
            "Range header: start must be less than end"
        );
        for value in ["bytes=abc", "bytes=", "bytes=-", "bytes=,,"] {
            assert_eq!(
                malformed(value),
                "Range header: range must be requested",
                "{value}"
            );
        }
        assert_eq!(malformed("items=0-9"), "Only support bytes range");
        assert_eq!(malformed("garbage"), "Malformed range header.");
    }

    /// `int()` shapes on their own, including the saturating case: Python keeps the
    /// bignum and the caller turns it into a 416, which is what saturating gives.
    #[test]
    fn python_int_shapes_are_read_or_dropped() {
        assert_eq!(py_int("10"), Some(10));
        assert_eq!(py_int(" -10 "), Some(-10));
        assert_eq!(py_int("+10"), Some(10));
        assert_eq!(py_int("1_0"), Some(10));
        assert_eq!(py_int("_10"), None);
        assert_eq!(py_int("10_"), None);
        assert_eq!(py_int(""), None);
        assert_eq!(py_int("1.5"), None);
        assert_eq!(
            py_int("99999999999999999999999999"),
            Some(99_999_999_999_999_999_999_999_999)
        );
        assert_eq!(
            py_int(&"9".repeat(60)),
            Some(i128::MAX),
            "beyond i128 it saturates, which is still past any file"
        );
    }

    /// A refused request must not keep the bytes it already wrote. The audio part
    /// saved, then the lyric part's suffix was rejected: the directory used to stay
    /// on disk until the next restart swept it, which is how a run of bad uploads
    /// could fill the work directory.
    #[tokio::test]
    async fn a_refused_upload_deletes_the_staging_directory() {
        let workdir = std::env::temp_dir().join(format!(
            "stt2lrc-staging-{}",
            std::process::id() as u64
                + std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|elapsed| elapsed.subsec_nanos() as u64)
                    .unwrap_or(0)
        ));
        std::fs::create_dir_all(workdir.join("uploads")).expect("uploads");
        let app = super::super::App {
            workdir: workdir.clone(),
            registry: Arc::new(jobs_rs::registry::Registry::new()),
            max_upload: 80_000_000,
            port: 8000,
            backend: test_backend(),
        };
        let boundary = "stagingtest";
        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; \
                 filename=\"song.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(b"ID3");
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"lyrics\"; \
                 filename=\"words.pdf\"\r\nContent-Type: application/pdf\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(b"not lyrics");
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_str(&format!("multipart/form-data; boundary={boundary}"))
                .expect("a boundary"),
        );

        let response = create_job(&app, &headers, axum::body::Body::from(body)).await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let left: Vec<_> = std::fs::read_dir(workdir.join("uploads"))
            .expect("uploads")
            .flatten()
            .map(|entry| entry.path())
            .collect();
        assert!(left.is_empty(), "the staged audio is still there: {left:?}");
        let _ = std::fs::remove_dir_all(&workdir);
    }

    /// An empty file cannot satisfy any range, including a zero-length one — the
    /// guard is `0 <= start < size`, and no `start` is less than zero bytes.
    #[test]
    fn an_empty_file_satisfies_no_range_at_all() {
        for value in ["bytes=0-", "bytes=0-0", "bytes=-1", "bytes=0-9,20-29"] {
            assert!(
                matches!(
                    parse_range_header(value, 0),
                    Err(RangeFailure::Unsatisfiable(0))
                ),
                "{value}"
            );
        }
    }

    /// More than a hundred parts is not "many ranges": Starlette stops parsing and
    /// sends the file whole.
    #[test]
    fn a_hundred_and_one_ranges_becomes_the_whole_file() {
        let parts: Vec<String> = (0..101).map(|index| format!("{index}-{index}")).collect();
        let header = format!("bytes={}", parts.join(","));
        assert_eq!(parse_range_header(&header, 1024).unwrap(), Vec::new());
    }

    /// Through the real `download` handler: a `Range` on an export answers 206 with
    /// the span asked for, and the whole file plus its headers without one.
    #[tokio::test]
    async fn a_download_honours_a_range() {
        let workdir = std::env::temp_dir().join(format!(
            "stt2lrc-range-{}",
            std::process::id() as u64
                + std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|elapsed| elapsed.subsec_nanos() as u64)
                    .unwrap_or(0)
        ));
        std::fs::create_dir_all(workdir.join("exports")).expect("workdir");
        let registry = Arc::new(jobs_rs::registry::Registry::new());
        let mut job = Job::new(Mode::Transcribe);
        job.stage = jobs_rs::Stage::Done;
        job.rows = vec![Line::new(1.0, "a".to_string())];
        job.output = "[00:01.00]a".to_string();
        let job_id = job.id.clone();
        registry.submit(job);
        let app = super::super::App {
            workdir: workdir.clone(),
            registry,
            max_upload: 80_000_000,
            port: 8000,
            backend: test_backend(),
        };

        let mut headers = HeaderMap::new();
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=0-3"));
        let response = download(&app, &job_id, &headers);
        assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            response
                .headers()
                .get(header::CONTENT_RANGE)
                .and_then(|value| value.to_str().ok()),
            Some("bytes 0-3/11")
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        assert_eq!(&body[..], b"[00:", "four bytes: 0, 1, 2 and 3");

        // A start past the end is 416 with the size, and an empty body.
        let mut headers = HeaderMap::new();
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=99-"));
        let response = download(&app, &job_id, &headers);
        assert_eq!(response.status(), StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(
            response
                .headers()
                .get(header::CONTENT_RANGE)
                .and_then(|value| value.to_str().ok()),
            Some("bytes */11")
        );

        // No header at all is the whole file, as before.
        let response = download(&app, &job_id, &HeaderMap::new());
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(header::ACCEPT_RANGES)
                .and_then(|value| value.to_str().ok()),
            Some("bytes")
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        assert_eq!(&body[..], b"[00:01.00]a");

        let _ = std::fs::remove_dir_all(&workdir);
    }

    /// The two refusals keep Starlette's shapes: a 400 is plain text carrying the
    /// reason, and a 416 is empty with `Content-Range: bytes */<size>` — the header a
    /// player needs to learn how long the file actually is.
    #[test]
    fn a_refused_range_answers_like_starlette() {
        let dir = std::env::temp_dir().join(format!("stt2lrc-range-refuse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("song.mp3");
        std::fs::write(&path, vec![0u8; 100]).expect("file");

        let mut headers = HeaderMap::new();
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=9-5"));
        let response = file_response(&path, None, None, &headers);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            response
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("text/plain; charset=utf-8")
        );

        let mut headers = HeaderMap::new();
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=100-"));
        let response = file_response(&path, None, None, &headers);
        assert_eq!(response.status(), StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(
            response
                .headers()
                .get(header::CONTENT_RANGE)
                .and_then(|value| value.to_str().ok()),
            Some("bytes */100")
        );

        // `If-Range` naming a validator we do not send: the file, whole.
        let mut headers = HeaderMap::new();
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=0-9"));
        headers.insert(header::IF_RANGE, HeaderValue::from_static("\"abc\""));
        let response = file_response(&path, None, None, &headers);
        assert_eq!(response.status(), StatusCode::OK);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The multipart framing is byte-for-byte what
    /// `FileResponse.generate_multipart` produces for the same ranges, boundary and
    /// content type — measured from Starlette, not read off its source.
    #[test]
    fn a_multipart_body_is_starlettes_own_bytes() {
        let bytes: Vec<u8> = (0..16).collect();
        let mut spans: Vec<Vec<u8>> = Vec::new();
        for (start, end) in [(0u64, 2u64), (8, 10)] {
            spans.push(bytes[start as usize..end as usize].to_vec());
        }
        let boundary = "0123456789abcdef0123456789";
        let body = multipart_body(&[(0, 2), (8, 10)], &spans, 16, "audio/mpeg", boundary);
        let mut expected: Vec<u8> = Vec::new();
        expected.extend_from_slice(
            b"--0123456789abcdef0123456789\r\nContent-Type: audio/mpeg\r\n\
              Content-Range: bytes 0-1/16\r\n\r\n",
        );
        expected.extend_from_slice(&bytes[0..2]);
        expected.extend_from_slice(b"\r\n");
        expected.extend_from_slice(
            b"--0123456789abcdef0123456789\r\nContent-Type: audio/mpeg\r\n\
              Content-Range: bytes 8-9/16\r\n\r\n",
        );
        expected.extend_from_slice(&bytes[8..10]);
        expected.extend_from_slice(b"\r\n--0123456789abcdef0123456789--");
        assert_eq!(body, expected);
        // `generate_multipart`'s own `content_length` for this input.
        assert_eq!(body.len(), 212);
    }

    /// The response's headers are Starlette's: the multipart content type replaces
    /// the file's, `accept-ranges` stays, and the disposition still rides along.
    #[test]
    fn a_multipart_response_keeps_the_file_headers() {
        let dir = std::env::temp_dir().join(format!("stt2lrc-mp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("a.lrc");
        std::fs::write(&path, (0..16).collect::<Vec<u8>>()).expect("file");
        let response =
            multipart_response(&path, &[(0, 2), (8, 10)], 16, "audio/mpeg", Some("a.lrc"))
                .expect("a response");
        assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .expect("a content type")
            .to_str()
            .expect("ascii")
            .to_string();
        let boundary = content_type
            .strip_prefix("multipart/byteranges; boundary=")
            .expect("a boundary");
        assert_eq!(boundary.len(), 26, "thirteen hex bytes, as `token_hex(13)`");
        assert!(
            boundary.chars().all(|ch| ch.is_ascii_hexdigit()),
            "{boundary}"
        );
        assert_eq!(
            response
                .headers()
                .get(header::ACCEPT_RANGES)
                .and_then(|value| value.to_str().ok()),
            Some("bytes")
        );
        assert_eq!(
            response
                .headers()
                .get(header::CONTENT_DISPOSITION)
                .and_then(|value| value.to_str().ok()),
            Some("attachment; filename=\"a.lrc\"")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
