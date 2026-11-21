//! Pydantic's two validators and its error envelope, as far as the routes need them.
//!
//! FastAPI turns a rejected request into a 422 whose body is
//! `{"detail": [<error>, ...]}` — compositionally plain, but every field of every
//! error object is a fact about pydantic's *core* validators rather than about the
//! endpoint. The bodies are recorded (36 of the 284 cases), so each one has to be
//! reproduced rather than approximated:
//!
//! * the error `type` names the core validator that failed (`missing`,
//!   `model_attributes_type`, `list_type`, `string_type`, `float_type`,
//!   `float_parsing`, `bool_type`, `bool_parsing`, `greater_than_equal`,
//!   `value_error`, `json_invalid`);
//! * `loc` is body → field → row index → row field, as strings and integers;
//! * `input` echoes the offending Python object, encoded by `jsonable_encoder`,
//!   which means the whole envelope is compact with `ensure_ascii=False`;
//! * `ctx` appears only where pydantic attaches one, and its shape differs per
//!   validator (`{"ge":0.0}` but `{"error":{}}`).
//!
//! # Why the coercions are spelled out
//!
//! The two endpoints accept `float` (`start`) and `bool` (`replace`) from strings,
//! and pydantic's JSON-mode rules are not Rust's `FromStr`:
//!
//! * `float("1_000")` is `1000.0` and `float(" 2 ")` is `2.0`, but `float("")` is an
//!   error — so `float_parsing` has to be decided by a Python-shaped parser.
//! * `bool` accepts exactly `true/TRUE/True/1/yes/YES/on/ON/t/T/y/Y` and their
//!   false twins, and rejects `2`, `01`, `-1`, `1.0` and `"  true  "`. That list is
//!   measured against `TypeAdapter(bool)`, not read off a spec.
//!
//! Everything here is pure: [`errors`] renders a list of failures into the body
//! FastAPI would have sent, and nothing touches the network or the disk.

#![forbid(unsafe_code)]

use crate::multipart::Part as FormPart;
use crate::pyjson::{self, Value};

/// One element of `loc`: a key or an array index.
#[derive(Clone, Debug, PartialEq)]
pub enum Loc {
    Key(&'static str),
    Index(usize),
}

/// The echoed `input`, in the shapes a 422 can need.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// A value decoded from the request's JSON.
    Json(Value),
    /// Raw request bytes treated as a `str` because the content type was not JSON.
    Text(String),
    /// Already-rendered JSON (the upload-file dump).
    Raw(String),
}

impl Input {
    fn render(&self) -> String {
        match self {
            Self::Json(value) => value.to_python_json(),
            Self::Text(text) => pyjson::python_string(text),
            Self::Raw(text) => text.clone(),
        }
    }

    /// `JSONResponse` renders with `allow_nan=False`, so an echoed `NaN`/`Infinity`
    /// raises inside the response and the client sees a 500 rather than a 422.
    fn has_non_finite(&self) -> bool {
        fn scan(value: &Value) -> bool {
            match value {
                Value::Float(number) => !number.is_finite(),
                Value::Array(items) => items.iter().any(scan),
                Value::Object(pairs) => pairs.iter().any(|(_, item)| scan(item)),
                _ => false,
            }
        }
        match self {
            Self::Json(value) => scan(value),
            _ => false,
        }
    }
}

/// One entry of `detail`.
#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    pub kind: &'static str,
    pub loc: Vec<Loc>,
    pub message: &'static str,
    pub input: Input,
    /// The `ctx` object, already rendered, because its shape is per-validator.
    pub ctx: Option<String>,
}

impl Failure {
    fn render(&self) -> String {
        let loc: Vec<String> = self
            .loc
            .iter()
            .map(|part| match part {
                Loc::Key(key) => pyjson::python_string(key),
                Loc::Index(index) => index.to_string(),
            })
            .collect();
        let mut out = format!(
            "{{\"type\":{},\"loc\":[{}],\"msg\":{},\"input\":{}",
            pyjson::python_string(self.kind),
            loc.join(","),
            pyjson::python_string(self.message),
            self.input.render()
        );
        if let Some(ctx) = &self.ctx {
            out.push_str(",\"ctx\":");
            out.push_str(ctx);
        }
        out.push('}');
        out
    }
}

/// `{"detail": [...]}` — the body of a 422, or `None` when FastAPI could not
/// serialise it (a non-finite echoed number) and the client would have got a 500.
pub fn errors(failures: &[Failure]) -> Option<String> {
    if failures
        .iter()
        .any(|failure| failure.input.has_non_finite())
    {
        return None;
    }
    let rendered: Vec<String> = failures.iter().map(Failure::render).collect();
    Some(format!("{{\"detail\":[{}]}}", rendered.join(",")))
}

/// `{"detail": "..."}` — an `HTTPException`.
pub fn detail(message: &str) -> String {
    format!("{{\"detail\":{}}}", pyjson::python_string(message))
}

/// `{"type":"value_error",...,"msg":"Value error, Expected UploadFile, received:
/// <class 'str'>","input":"x","ctx":{"error":{}}}`
///
/// A text part arriving where an `UploadFile` belongs. The message is pydantic's
/// `UploadFile` validator, and `ctx.error` is the `ValueError` instance, which
/// `jsonable_encoder` cannot serialise and so renders as an empty object.
pub fn file_for_text(field: &'static str, text: &str, base: &[Loc]) -> Failure {
    let mut loc = base.to_vec();
    loc.push(Loc::Key(field));
    Failure {
        kind: "value_error",
        loc,
        message: "Value error, Expected UploadFile, received: <class 'str'>",
        input: Input::Text(text.to_string()),
        ctx: Some("{\"error\":{}}".to_string()),
    }
}

pub const STRING_TYPE: &str = "Input should be a valid string";
pub const BOOL_TYPE: &str = "Input should be a valid boolean";

/// `string_type` / `bool_type` for a file part arriving where a scalar belongs.
pub fn scalar_for_file(
    kind: &'static str,
    message: &'static str,
    field: &'static str,
    part: &FormPart,
    base: &[Loc],
) -> Failure {
    let mut loc = base.to_vec();
    loc.push(Loc::Key(field));
    Failure {
        kind,
        loc,
        message,
        input: Input::Raw(upload_dump(part)),
        ctx: None,
    }
}

/// The `jsonable_encoder` of a Starlette `UploadFile`.
///
/// `jsonable_encoder` tries `dict(obj)`, which fails for `UploadFile` and falls back
/// to `vars(obj)`, giving exactly these five keys in this order. Each value is then
/// encoded the same way, and that is where the quirk lives: a `SpooledTemporaryFile`
/// *is* iterable (over its lines), so `dict(file)` succeeds whenever every line is a
/// two-element iterable — for bytes, a line of exactly two bytes — and produces
/// `{first_byte: second_byte}`. Anything else fails and falls back to `vars()`,
/// which is the `_TemporaryFileArgs` object below.
///
/// The case is a client bug (a file sent to `language`), never a real upload, so it
/// is reproduced from measurement rather than derived. Measured:
///
/// ```text
/// {"filename":"x.txt","file":{"106":97},"size":2,"headers":{...},"_max_mem_size":1048576}
/// ```
fn upload_dump(part: &FormPart) -> String {
    let lines: Vec<&[u8]> = part.data.split_inclusive(|byte| *byte == b'\n').collect();
    let pairs: Option<Vec<(u8, u8)>> = if lines.iter().all(|line| line.len() == 2) {
        Some(lines.iter().map(|line| (line[0], line[1])).collect())
    } else {
        None
    };
    let file = match pairs {
        Some(pairs) => {
            // `json.dumps` turns the integer keys into strings.
            let body: Vec<String> = pairs
                .iter()
                .map(|(key, value)| format!("{}:{value}", pyjson::python_string(&key.to_string())))
                .collect();
            format!("{{{}}}", body.join(","))
        }
        None => concat!(
            "{\"_file\":{},\"_max_size\":1048576,\"_rolled\":false,",
            "\"_TemporaryFileArgs\":{\"mode\":\"w+b\",\"buffering\":-1,\"suffix\":null,",
            "\"prefix\":null,\"encoding\":null,\"newline\":null,\"dir\":null,\"errors\":null}}"
        )
        .to_string(),
    };
    let filename = part.filename.clone().unwrap_or_default();
    let mut headers = vec![(
        "content-disposition".to_string(),
        format!(
            "form-data; name=\"{}\"; filename=\"{}\"",
            part.name, filename
        ),
    )];
    if let Some(content_type) = &part.content_type {
        headers.push(("content-type".to_string(), content_type.clone()));
    }
    let rendered: Vec<String> = headers
        .iter()
        .map(|(name, value)| {
            format!(
                "{}:{}",
                pyjson::python_string(name),
                pyjson::python_string(value)
            )
        })
        .collect();
    format!(
        "{{\"filename\":{},\"file\":{},\"size\":{},\"headers\":{{{}}},\"_max_mem_size\":1048576}}",
        pyjson::python_string(&filename),
        file,
        part.data.len(),
        rendered.join(",")
    )
}

/// Python's `str.isspace()` restricted to what `float()`/`strip()` strip.
fn is_space(ch: char) -> bool {
    matches!(
        ch,
        '\u{09}'..='\u{0d}'
            | '\u{1c}'..='\u{1f}'
            | '\u{20}'
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// `float(value)`, or `None` where CPython raises.
///
/// The rules that matter: leading and trailing Python whitespace are allowed, a
/// leading `+` is allowed, `inf`/`infinity`/`nan` are case-insensitive, and
/// underscores are allowed only between digits (`1_000` yes, `_1` and `1__0` no).
pub fn python_float(text: &str) -> Option<f64> {
    let trimmed = text.trim_matches(is_space);
    if trimmed.is_empty() {
        return None;
    }
    // Rust's parser already handles the decimal spellings, the signs and
    // `inf`/`infinity`/`nan` case-insensitively; the one thing it does not is
    // Python's digit-group underscore.
    let plain = if trimmed.contains('_') && underscores_are_digits(trimmed) {
        trimmed.replace('_', "")
    } else {
        trimmed.to_string()
    };
    plain.parse::<f64>().ok()
}

/// Python allows an underscore only between two digits.
fn underscores_are_digits(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        if *byte != b'_' {
            continue;
        }
        let before = index.checked_sub(1).map(|at| bytes[at]);
        let after = bytes.get(index + 1).copied();
        let digit = |byte: Option<u8>| byte.is_some_and(|b| b.is_ascii_digit());
        if !digit(before) || !digit(after) {
            return false;
        }
    }
    true
}

/// The exact strings pydantic's boolean validator accepts, and their meanings.
///
/// Measured against `TypeAdapter(bool)`: the list is closed, and in particular
/// `"  true  "`, `"2"`, `"01"`, `"-1"` and `"1.0"` all fail.
pub fn python_bool(text: &str) -> Option<bool> {
    Some(match text {
        "true" | "TRUE" | "True" | "1" | "yes" | "YES" | "on" | "ON" | "t" | "T" | "y" | "Y" => {
            true
        }
        "false" | "FALSE" | "False" | "0" | "no" | "NO" | "off" | "OFF" | "f" | "F" | "n" | "N"
        | "" => false,
        _ => return None,
    })
}

/// What pydantic's `float` validator made of one JSON value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FloatOutcome {
    Number(f64),
    /// A string that `float()` refused: `float_parsing`.
    Unparsable,
    /// A list, object or null: `float_type`.
    WrongType,
}

/// The `float` half of one row's `start`.
pub fn float_from_value(value: &Value) -> FloatOutcome {
    match value {
        Value::Int(text) => match text.parse::<f64>() {
            Ok(number) => FloatOutcome::Number(number),
            Err(_) => FloatOutcome::Unparsable,
        },
        Value::Float(number) => FloatOutcome::Number(*number),
        Value::Bool(flag) => FloatOutcome::Number(if *flag { 1.0 } else { 0.0 }),
        Value::String(text) => match python_float(text) {
            Some(number) => FloatOutcome::Number(number),
            None => FloatOutcome::Unparsable,
        },
        _ => FloatOutcome::WrongType,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_envelope_is_compact_and_keeps_the_key_order_fastapi_writes() {
        let failures = vec![Failure {
            kind: "missing",
            loc: vec![Loc::Key("body"), Loc::Key("rows")],
            message: "Field required",
            input: Input::Json(Value::Object(vec![(
                "zebra".to_string(),
                Value::Int("1".to_string()),
            )])),
            ctx: None,
        }];
        assert_eq!(
            errors(&failures).expect("serialisable"),
            "{\"detail\":[{\"type\":\"missing\",\"loc\":[\"body\",\"rows\"],\"msg\":\"Field required\",\"input\":{\"zebra\":1}}]}"
        );
    }

    #[test]
    fn an_indexed_loc_renders_as_a_number_and_ctx_follows_input() {
        let failures = vec![Failure {
            kind: "greater_than_equal",
            loc: vec![
                Loc::Key("body"),
                Loc::Key("rows"),
                Loc::Index(1),
                Loc::Key("start"),
            ],
            message: "Input should be greater than or equal to 0",
            input: Input::Json(Value::Int("-1".to_string())),
            ctx: Some("{\"ge\":0.0}".to_string()),
        }];
        assert_eq!(
            errors(&failures).expect("serialisable"),
            "{\"detail\":[{\"type\":\"greater_than_equal\",\"loc\":[\"body\",\"rows\",1,\"start\"],\"msg\":\"Input should be greater than or equal to 0\",\"input\":-1,\"ctx\":{\"ge\":0.0}}]}"
        );
    }

    #[test]
    fn a_non_json_content_type_echoes_the_bytes_as_a_string() {
        let failures = vec![Failure {
            kind: "model_attributes_type",
            loc: vec![Loc::Key("body")],
            message: "Input should be a valid dictionary or object to extract fields from",
            input: Input::Text("{\"rows\":[]}".to_string()),
            ctx: None,
        }];
        assert_eq!(
            errors(&failures).expect("serialisable"),
            "{\"detail\":[{\"type\":\"model_attributes_type\",\"loc\":[\"body\"],\"msg\":\"Input should be a valid dictionary or object to extract fields from\",\"input\":\"{\\\"rows\\\":[]}\"}]}"
        );
    }

    /// `json.dumps(..., allow_nan=False)` raises, so a NaN in the echo is a 500.
    #[test]
    fn a_nan_in_the_echoed_input_cannot_be_serialised() {
        let failures = vec![Failure {
            kind: "greater_than_equal",
            loc: vec![Loc::Key("body")],
            message: "Input should be greater than or equal to 0",
            input: Input::Json(Value::Float(f64::NAN)),
            ctx: Some("{\"ge\":0.0}".to_string()),
        }];
        assert_eq!(errors(&failures), None);
    }

    #[test]
    fn the_boolean_list_is_exactly_the_measured_one() {
        for (text, expected) in [
            ("true", true),
            ("TRUE", true),
            ("True", true),
            ("1", true),
            ("yes", true),
            ("YES", true),
            ("on", true),
            ("ON", true),
            ("t", true),
            ("T", true),
            ("y", true),
            ("Y", true),
            ("false", false),
            ("FALSE", false),
            ("False", false),
            ("0", false),
            ("no", false),
            ("NO", false),
            ("off", false),
            ("OFF", false),
            ("f", false),
            ("F", false),
            ("n", false),
            ("N", false),
            // An empty field is dropped by FastAPI before validation, so the default
            // applies; `python_bool("")` is only reached through that default.
            ("", false),
        ] {
            assert_eq!(python_bool(text), Some(expected), "{text:?}");
        }
        for text in ["  true  ", "2", "01", "-1", "1.0", "null", "none", "On "] {
            assert_eq!(python_bool(text), None, "{text:?}");
        }
    }

    #[test]
    fn the_float_parser_accepts_pythons_spellings_and_no_others() {
        assert_eq!(python_float("1.5"), Some(1.5));
        assert_eq!(python_float(" 2 "), Some(2.0));
        assert_eq!(python_float("+2"), Some(2.0));
        assert_eq!(python_float(".5"), Some(0.5));
        assert_eq!(python_float("5."), Some(5.0));
        assert_eq!(python_float("1e3"), Some(1000.0));
        assert_eq!(python_float("1_000"), Some(1000.0));
        assert_eq!(python_float("inf"), Some(f64::INFINITY));
        assert_eq!(python_float("-inf"), Some(f64::NEG_INFINITY));
        assert_eq!(python_float("infinity"), Some(f64::INFINITY));
        assert!(python_float("nan").expect("nan").is_nan());
        assert_eq!(python_float("\u{85}7\u{a0}"), Some(7.0));
        for text in ["", " ", "0x10", "1,5", "١", "_1", "1__0", "1_"] {
            assert_eq!(python_float(text), None, "{text:?}");
        }
    }

    #[test]
    fn a_file_sent_to_a_text_field_is_dumped_the_way_jsonable_encoder_dumps_it() {
        // Two bytes on one line: `dict(file)` succeeds and yields {106: 97}.
        let two = FormPart {
            name: "language".to_string(),
            filename: Some("x.txt".to_string()),
            content_type: Some("text/plain".to_string()),
            data: b"ja".to_vec(),
            charset: "utf-8".to_string(),
        };
        assert_eq!(
            upload_dump(&two),
            "{\"filename\":\"x.txt\",\"file\":{\"106\":97},\"size\":2,\"headers\":{\"content-disposition\":\"form-data; name=\\\"language\\\"; filename=\\\"x.txt\\\"\",\"content-type\":\"text/plain\"},\"_max_mem_size\":1048576}"
        );
        // Anything else falls back to `vars()`, with the internal file object empty.
        let six = FormPart {
            data: b"romaji".to_vec(),
            ..two.clone()
        };
        let dump = upload_dump(&six);
        assert!(dump.contains("\"_TemporaryFileArgs\""), "{dump}");
        assert!(dump.contains("\"_file\":{}"), "{dump}");
        assert!(dump.contains("\"size\":6"), "{dump}");
        // No lines at all: `dict()` of nothing is `{}`.
        let empty = FormPart {
            data: Vec::new(),
            ..two
        };
        assert!(upload_dump(&empty).contains("\"file\":{}"));
    }

    #[test]
    fn a_json_value_becomes_the_float_pydantic_would_have() {
        assert_eq!(
            float_from_value(&Value::Float(1.5)),
            FloatOutcome::Number(1.5)
        );
        // `true` is 1.0, measured.
        assert_eq!(
            float_from_value(&Value::Bool(true)),
            FloatOutcome::Number(1.0)
        );
        assert_eq!(
            float_from_value(&Value::String("1e3".to_string())),
            FloatOutcome::Number(1000.0)
        );
        assert_eq!(
            float_from_value(&Value::String("x".to_string())),
            FloatOutcome::Unparsable
        );
        assert_eq!(float_from_value(&Value::Null), FloatOutcome::WrongType);
    }
}
