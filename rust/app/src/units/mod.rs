//! The HTTP front door: the ten routes of `src/stt2lrc/api.py`, in its order.
//!
//! Hand-written, not generated. `rust-anything app wire` produced the proxy stub
//! this replaces, but ADR-018 makes `rust/app` hand-owned: a wired file would put
//! `.fallback(...)` back and the replay's fallback rate would stop
//! meaning anything.
//!
//! # Why one `fallback` handler and not ten axum routes
//!
//! The contract here is Starlette's router, not axum's, and they disagree on the
//! three cases the recording covers:
//!
//! * **Trailing slash.** `/api/jobs/` is a 307 to `/api/jobs` with an *absolute*
//!   `Location` built from the `Host` header, and `GET /api/health/` would be one
//!   too. axum has no such rule.
//! * **Wrong method.** 405 with `allow` naming the one method the path takes —
//!   chosen from the *first* route in registration order that matched the path.
//! * **Path decoding.** uvicorn hands Starlette a percent-decoded path, so
//!   `/api/jobs/h%C3%A9llo%20w%C3%B6rld` reaches the handler as `héllo wörld`.
//!   axum matches the raw path.
//!
//! A table of patterns reproduces all three from one place, and keeps the route
//! order that decides which `allow` a 405 gets.

mod api;
mod openapi;
mod validate;

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::Response;
use jobs_rs::registry::Registry;

/// Everything a request can read. Cloned per request, so every field is cheap.
#[derive(Clone)]
pub struct App {
    pub workdir: PathBuf,
    pub registry: Arc<Registry>,
    /// `STT2LRC_MAX_UPLOAD_MB * 1_000_000`, as `api.py` computes it.
    pub max_upload: u64,
    /// The port the server answers on, for the fallback half of `Location`.
    pub port: u16,
}

pub fn router() -> Router<App> {
    Router::new().fallback(dispatch)
}

/// One route: its path pattern, its method, and what answers it.
struct Route {
    pattern: Pattern,
    method: Method,
    handler: Handler,
}

#[derive(Clone, Copy)]
enum Handler {
    Index,
    Openapi,
    Health,
    CreateJob,
    ReadJob,
    Rows,
    DeleteJob,
    Audio,
    Lrc,
    Download,
}

/// A path with at most one `{job_id}` segment.
enum Pattern {
    Exact(&'static str),
    /// `head` + a non-empty segment with no `/` + `tail`.
    Param(&'static str, &'static str),
}

impl Pattern {
    /// The `{job_id}` value if the path matches, `Some("")` for an exact match.
    ///
    /// `None` means no match at all: Starlette's `str` convertor is `[^/]+`, so an
    /// empty segment makes `/api/jobs//rows` a 404 rather than a job named "".
    fn matches<'p>(&self, path: &'p str) -> Option<&'p str> {
        match self {
            Pattern::Exact(exact) => (path == *exact).then_some(""),
            Pattern::Param(head, tail) => {
                let rest = path.strip_prefix(head)?;
                let id = rest.strip_suffix(tail)?;
                if id.is_empty() || id.contains('/') {
                    return None;
                }
                Some(id)
            }
        }
    }
}

/// `app.routes`, in the order FastAPI built it. The order is load-bearing: it picks
/// the route a 405 names in `allow`.
fn routes() -> Vec<Route> {
    use Handler::*;
    let exact = |path: &'static str, method: Method, handler| Route {
        pattern: Pattern::Exact(path),
        method,
        handler,
    };
    let param = |head: &'static str, tail: &'static str, method: Method, handler| Route {
        pattern: Pattern::Param(head, tail),
        method,
        handler,
    };
    vec![
        exact("/", Method::GET, Index),
        exact("/api/jobs", Method::POST, CreateJob),
        param("/api/jobs/", "", Method::GET, ReadJob),
        // Registered right after the GET it shares a path with, so a 405 on
        // `/api/jobs/{id}` names GET — which is what FastAPI reports, and the
        // recorded trap cases pin. Adding DELETE does not change that: the first
        // route whose path matches is the one `allow` names.
        param("/api/jobs/", "", Method::DELETE, DeleteJob),
        param("/api/jobs/", "/rows", Method::PUT, Rows),
        param("/api/jobs/", "/audio", Method::GET, Audio),
        param("/api/jobs/", "/lrc", Method::GET, Lrc),
        param("/api/jobs/", "/download", Method::GET, Download),
        exact("/api/health", Method::GET, Health),
        exact("/openapi.json", Method::GET, Openapi),
    ]
}

async fn dispatch(State(app): State<App>, req: Request) -> Response {
    let method = req.method().clone();
    // uvicorn decodes before Starlette routes; matching the decoded path is what
    // makes `%2F` part of a segment rather than a separator.
    let path = percent_decode(req.uri().path());
    let routes = routes();
    // `URL(scope=...)` reads the first `host` header, and the 307's netloc comes
    // from it, so the redirect branch needs it before the body is consumed.
    let headers = req.headers().clone();

    let mut partial = None;
    for route in &routes {
        let Some(job_id) = route.pattern.matches(&path) else {
            continue;
        };
        if route.method == method {
            return answer(app, route.handler, job_id, req).await;
        }
        partial.get_or_insert(route);
    }

    if let Some(route) = partial {
        // Starlette answers PARTIAL with a 405 whose body the server drops for HEAD.
        let mut response = api::json(
            StatusCode::METHOD_NOT_ALLOWED,
            "{\"detail\":\"Method Not Allowed\"}",
        );
        response.headers_mut().insert(
            header::ALLOW,
            header::HeaderValue::from_str(route.method.as_str())
                .unwrap_or_else(|_| header::HeaderValue::from_static("GET")),
        );
        return response;
    }

    if let Some(location) = redirect_target(&app, &headers, &path, &routes) {
        // `RedirectResponse`: no body and no content-type, just the absolute URL.
        let mut response = Response::new(axum::body::Body::empty());
        *response.status_mut() = StatusCode::TEMPORARY_REDIRECT;
        if let Ok(value) = header::HeaderValue::from_str(&location) {
            response.headers_mut().insert(header::LOCATION, value);
        }
        return response;
    }

    // Starlette's catch-all: the ten routes are all there is, so anything else is
    // `HTTPException(404, "Not Found")` as a `JSONResponse`. `HEAD` keeps the 404
    // status and headers but loses its body, the same rule as the 405 above.
    let mut response = api::detail(StatusCode::NOT_FOUND, "Not Found");
    if method == Method::HEAD {
        *response.body_mut() = axum::body::Body::empty();
    }
    let _ = req;
    response
}

/// The 307 Starlette sends when the other spelling of a path matches a route.
///
/// `Location` is absolute and percent-quoted with `safe=":/%#?=@[]!$&'()*+,;"`, so
/// an already-encoded character stays encoded.
fn redirect_target(app: &App, headers: &HeaderMap, path: &str, routes: &[Route]) -> Option<String> {
    if path == "/" {
        return None;
    }
    let other = if path.ends_with('/') {
        path.trim_end_matches('/').to_string()
    } else {
        format!("{path}/")
    };
    if other.is_empty() || !routes.iter().any(|r| r.pattern.matches(&other).is_some()) {
        return None;
    }
    Some(format!(
        "http://{}{}",
        authority(app, headers),
        quote(&other)
    ))
}

/// `URL(scope=...)`'s netloc: a valid `Host` header, else `scope["server"]`.
///
/// The header wins when it parses as Starlette's `parse_host_header` and the port
/// is usable, and it is echoed verbatim (brackets included), because that is what
/// `netloc` is. A header that fails the check is *not* a reason to fail the
/// redirect: the fallback is the address uvicorn was bound to. The recorded
/// redirects all send `Host: 127.0.0.1:<port>`, so this branch is what they read.
fn authority(app: &App, headers: &HeaderMap) -> String {
    if let Some(value) = headers.get(header::HOST).and_then(|v| v.to_str().ok())
        && valid_host_header(value)
    {
        return value.to_string();
    }
    format!("127.0.0.1:{}", app.port)
}

/// `parse_host_header(host).is_valid_port`, without the IPv6 grammar's corners.
///
/// `_HOST_RE` is
/// `^(?P<host>[a-z0-9._~%!$&'()*+,;=-]+|\[(...)\])(?::(?P<port>[0-9]+))?$`
/// case-insensitively; `is_valid_port` strips leading zeros and allows at most five
/// digits, at most 65535.
fn valid_host_header(value: &str) -> bool {
    let (host, port) = if let Some(rest) = value.strip_prefix('[') {
        let Some((inner, after)) = rest.split_once(']') else {
            return false;
        };
        if !inner.contains(':')
            || !inner
                .chars()
                .all(|ch| ch.is_ascii_hexdigit() || ch == ':' || ch == '.')
        {
            return false;
        }
        match after {
            "" => (inner, None),
            _ => match after.strip_prefix(':') {
                Some(port) => (inner, Some(port)),
                None => return false,
            },
        }
    } else {
        match value.split_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (value, None),
        }
    };
    let host_ok = !host.is_empty()
        && host.chars().all(|ch| {
            ch.is_ascii_alphanumeric()
                || matches!(
                    ch,
                    '.' | '_'
                        | '~'
                        | '%'
                        | '!'
                        | '$'
                        | '&'
                        | '\''
                        | '('
                        | ')'
                        | '*'
                        | '+'
                        | ','
                        | ';'
                        | '='
                        | '-'
                )
        });
    if !host_ok {
        return false;
    }
    match port {
        None => true,
        Some(port) => {
            !port.is_empty() && port.chars().all(|ch| ch.is_ascii_digit()) && {
                let stripped = port.trim_start_matches('0');
                stripped.len() <= 5 && stripped.parse::<u32>().unwrap_or(0) <= 65535
            }
        }
    }
}

async fn answer(app: App, handler: Handler, job_id: &str, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    // A body is buffered before anything can measure it, so the ceiling has to be
    // here rather than in `save`. The two upload routes carry at most a song and a
    // lyric file, each capped at `max_upload`, plus multipart overhead; a row
    // update carries one lyric file's worth of text. Anything past that is refused
    // before it becomes an allocation — the Python original streams to a spooled
    // temp file, so it pays disk, and this must not pay RAM instead.
    let limit = (app.max_upload.saturating_mul(2)).saturating_add(1 << 20);
    let limit = usize::try_from(limit).unwrap_or(usize::MAX);
    // The upload is the one body parsed as it arrives, so an oversized part is a
    // 413 naming the file instead of a 400 after a second copy in RAM. Every other
    // route's body is JSON, a form of text, or nothing.
    let mut response = if matches!(handler, Handler::CreateJob) {
        api::create_job(&app, &parts.headers, body).await
    } else {
        let bytes = match axum::body::to_bytes(body, limit).await {
            Ok(bytes) => bytes,
            Err(_) => return api::detail(StatusCode::BAD_REQUEST, "unreadable request body"),
        };
        match handler {
            Handler::Index => api::index(),
            Handler::Openapi => api::openapi(),
            Handler::Health => api::health(&app),
            Handler::CreateJob => unreachable!("streamed above"),
            Handler::ReadJob => api::read_job(&app, job_id),
            Handler::DeleteJob => api::delete_job(&app, job_id),
            Handler::Rows => api::update_rows(&app, job_id, &parts.headers, &bytes),
            Handler::Audio => {
                // `preview` shells out to ffprobe and ffmpeg, which is seconds on a
                // song; off the reactor so the poll keeps answering meanwhile.
                let app = app.clone();
                let id = job_id.to_string();
                let headers = parts.headers.clone();
                match tokio::task::spawn_blocking(move || api::audio(&app, &id, &headers)).await {
                    Ok(response) => response,
                    Err(_) => api::internal_error(),
                }
            }
            Handler::Lrc => api::lrc(&app, job_id),
            Handler::Download => {
                // Writes the export and reads it back: file work, so off the reactor
                // like `/audio` above.
                let app = app.clone();
                let id = job_id.to_string();
                let headers = parts.headers.clone();
                match tokio::task::spawn_blocking(move || api::download(&app, &id, &headers)).await
                {
                    Ok(response) => response,
                    Err(_) => api::internal_error(),
                }
            }
        }
    };
    // Starlette drops the body of a HEAD response; the request reached a 405 only
    // by being partial, but the rule is the method's.
    if parts.method == Method::HEAD {
        *response.body_mut() = axum::body::Body::empty();
    }
    response
}

/// `urllib.parse.unquote`: valid `%XX` triples decode as UTF-8, anything else is
/// left as it stands. Unmatched bytes become U+FFFD, which is uvicorn's
/// `errors="replace"`.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == b'%' && at + 2 < bytes.len() {
            let hex = |b: u8| (b as char).to_digit(16);
            if let (Some(high), Some(low)) = (hex(bytes[at + 1]), hex(bytes[at + 2])) {
                out.push((high * 16 + low) as u8);
                at += 3;
                continue;
            }
        }
        out.push(bytes[at]);
        at += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `quote(text, safe=":/%#?=@[]!$&'()*+,;")`, as `RedirectResponse` applies it.
fn quote(text: &str) -> String {
    const SAFE: &str = ":/%#?=@[]!$&'()*+,;";
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        let plain = byte.is_ascii_alphanumeric()
            || matches!(byte, b'_' | b'.' | b'-' | b'~')
            || SAFE.contains(byte as char);
        if plain {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Read a request body with the header lookup the handlers need.
pub fn content_type(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
}

/// The request bytes as FastAPI's non-JSON-content-type path turns them into a `str`.
///
/// `jsonable_encoder(bytes)` is `bytes.decode()` — UTF-8, strict — so invalid UTF-8
/// raises inside the response and the client sees a 500, not a lossy echo. `None`
/// is that failure, which `api::update_rows` answers as a 500.
pub fn body_text(bytes: &Bytes) -> Option<String> {
    std::str::from_utf8(bytes).ok().map(str::to_string)
}
