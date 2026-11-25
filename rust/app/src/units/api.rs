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
    json(status, &validate::detail(message))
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
pub fn index() -> Response {
    let candidates = [
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../src/stt2lrc/web/index.html"
        ),
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../web/index.html"),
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
    // signature order: audio, lyrics, language, title, mode, replace.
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

    if !failures.is_empty() {
        return match validate::errors(&failures) {
            Some(body) => json(StatusCode::UNPROCESSABLE_ENTITY, &body),
            None => internal_error(),
        };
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

    let staging = app.workdir.join("uploads").join(jobs_rs::new_id());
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
            let _ = std::fs::remove_dir_all(&staging);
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
        let _ = std::fs::remove_dir_all(&staging);
        return detail(
            StatusCode::BAD_REQUEST,
            "the romaji mode needs a lyric file with timestamps",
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
            Ok(Err(error)) => {
                let _ = std::fs::remove_dir_all(&staging);
                return detail(StatusCode::BAD_REQUEST, &error.0);
            }
            Err(_) => {
                let _ = std::fs::remove_dir_all(&staging);
                return internal_error();
            }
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
    let stored = app.registry.submit(job);
    json(StatusCode::ACCEPTED, &stored.as_dict(false).to_string())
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
        let frame = frame.map_err(|_| ReadFormError::Form("unreadable request body".to_string()))?;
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
pub fn audio(app: &App, job_id: &str) -> Response {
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
    file_response(&target, media, None)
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
pub fn download(app: &App, job_id: &str) -> Response {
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
    file_response(&target, Some("text/plain; charset=utf-8"), Some(&name))
}

/// A `FileResponse`: the bytes, plus the headers Starlette sets from a `stat`.
fn file_response(path: &Path, media_type: Option<&str>, filename: Option<&str>) -> Response {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        // `RuntimeError(f"File at path {path} does not exist.")` — unhandled, so a 500.
        Err(_) => return internal_error(),
    };
    let mut response = Response::new(axum::body::Body::from(bytes));
    let content_type = match media_type {
        Some(value) => with_charset(value),
        None => guess_type(path).to_string(),
    };
    set_type(&mut response, content_type);
    {
        let headers = response.headers_mut();
        headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        if let Some(name) = filename
            && let Ok(value) = HeaderValue::from_str(&disposition(name))
        {
            headers.insert(header::CONTENT_DISPOSITION, value);
        }
    }
    response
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