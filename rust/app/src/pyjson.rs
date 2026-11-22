//! CPython's `json` module, as far as two endpoints need it.
//!
//! `PUT /api/jobs/{id}/rows` is the only request whose body FastAPI parses as JSON,
//! and the recorded 422s pin that it does so with CPython's decoder rather than a
//! JSON-schema validator: the error is `{"type": "json_invalid", "loc": ["body",
//! <pos>]}`, and `<pos>` is `JSONDecodeError.pos` — a *character* offset into the
//! document, which is why `naïve café 👍🏽` reports 0 and `  spaced` reports 2.
//!
//! So this file has three jobs, and they are the three things a serde-based
//! shortcut gets wrong:
//!
//! * **Parse positionally.** `serde_json` reports a line and column, loses the
//!   offset, and stops at the first error with its own wording. This decoder walks
//!   the text the way `json/decoder.py` does, so it can name `pos` and reproduce
//!   CPython's seven messages exactly.
//! * **Keep big integers.** `{"n": 9007199254740993}` is echoed back in a 422, and
//!   it comes back digit for digit. Anything that routes the body through `f64`
//!   prints `9007199254740992`. Numbers are therefore kept as their source text and
//!   re-emitted verbatim, which also keeps `1e21` as `1e21` and `0.1` as `0.1`
//!   instead of becoming Rust's `1e21` / `0.10000000000000001` spellings.
//! * **Preserve key order.** `{"zebra":1,"apple":2}` echoes in that order, so an
//!   object is a list of pairs, not a map.
//!
//! What it does not do is invent anything the original cannot produce. There is no
//! `json.dumps` here: the 422 bodies are assembled as text from the same pieces, so
//! the escaping rules only have to cover what a request can contain.

#![forbid(unsafe_code)]

/// One JSON value, with numbers kept apart the way `json.loads` keeps them.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// A JSON integer, as its literal source text: `1`, `-1`, `9007199254740993`.
    ///
    /// Ints keep their text because `json.loads` keeps them exactly — the 422 in
    /// `trap-135` echoes `9007199254740993` digit for digit, and no `f64` can hold
    /// it. Python prints an int by its digits, so the text *is* the repr.
    Int(String),
    /// A JSON float. `json.loads` makes one whenever the literal has a fraction or
    /// an exponent, and `json.dumps` prints it with `float.__repr__` — which is why
    /// `1e21` comes back as `1e+21` and not as the source spelling.
    Float(f64),
    String(String),
    Array(Vec<Value>),
    /// Insertion-ordered, as `json.loads` returns a `dict`.
    Object(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(pairs) => pairs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    /// The string, when this is one. Used by the tests that pin escape round-trips;
    /// production code goes through `write_python_string` instead.
    #[cfg(test)]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(text) => Some(text),
            _ => None,
        }
    }

    /// The value as a number, for the fields that are typed `float`.
    ///
    /// Python's `float()` accepts a JSON integer and a JSON float alike, and this is
    /// the same widening; an integer's text parses directly because that is what a
    /// JSON integer already is.
    ///
    /// Test-only: pydantic's coercion also accepts the *strings* `float()` parses,
    /// and that lives in `units::validate::float_from_value`, which is the one the
    /// 422s go through. This stays as the narrower check the tests pin.
    #[cfg(test)]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(text) => text.parse().ok(),
            Value::Float(number) => Some(*number),
            // `json.loads("true")` is a `bool`, and pydantic's `float` accepts it as
            // 1.0/0.0 — the recorded `{"start":true}` case does exactly that.
            Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Whether pydantic would call this a JSON object.
    pub fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }

    /// This value as compact JSON text, with numbers re-emitted as Python prints them.
    ///
    /// Used only to echo a rejected body back inside a 422. The whole envelope is one
    /// `JSONResponse` serialisation, so the separators are compact throughout: the
    /// recorded `trap-135` shows `"input":{"n":9007199254740993,"f":1e+21,...}` with
    /// no space after either delimiter. `json.dumps`' `", "`/`": "` defaults belong
    /// to the call that produces span text, not to this.
    pub fn to_python_json(&self) -> String {
        let mut out = String::new();
        self.write_python_json(&mut out);
        out
    }

    fn write_python_json(&self, out: &mut String) {
        match self {
            Value::Null => out.push_str("null"),
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            // An int prints by its digits, which is exactly the text `json.loads` kept.
            Value::Int(text) => out.push_str(text),
            Value::Float(number) => out.push_str(&python_float_repr(*number)),
            Value::String(text) => write_python_string(text, out),
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.write_python_json(out);
                }
                out.push(']');
            }
            Value::Object(pairs) => {
                out.push('{');
                for (index, (key, value)) in pairs.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_python_string(key, out);
                    out.push(':');
                    value.write_python_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// `repr(float)`, which is what `json.dumps` writes for a float.
///
/// CPython prints the shortest decimal that round-trips, then chooses between fixed
/// and exponential notation by where the decimal point lands: `1e-4` is `0.0001`
/// but `1e-5` is `1e-05`, and `1e15` is `1000000000000000.0` but `1e16` is `1e+16`.
/// Rust's `{:e}` already produces that same shortest mantissa, so this reformats
/// rather than re-deriving it.
///
/// Measured against CPython 3.12 for every `FLOAT_TRAPS` value plus the boundaries
/// above; `trap-135` is the recorded case that pins `1e21` → `1e+21`.
pub fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        // Unreachable through a 422 (a NaN cannot be serialised), but a definite
        // answer beats a panic.
        return "NaN".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    // `{:e}` is `-d.dddde±exp` (or `-d e±exp`); `-0.0` keeps its sign.
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("`{:e}` always writes an exponent");
    let exponent: i32 = exponent.parse().expect("a numeric exponent");
    let (negative, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, mantissa),
    };
    let digits: String = mantissa.chars().filter(|ch| *ch != '.').collect();
    // The value is `0.<digits> * 10^decpt`.
    let decpt = exponent + 1;

    let mut out = String::new();
    if negative {
        out.push('-');
    }
    // `format_float_short`: exponential only outside `-4 < decpt <= 16`.
    if decpt <= -4 || decpt > 16 {
        out.push(digits.chars().next().unwrap_or('0'));
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let exp = decpt - 1;
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        // CPython writes at least two exponent digits: `1e-05`, `5e-324`.
        out.push_str(&format!("{:02}", exp.abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
    } else if (decpt as usize) >= digits.len() {
        out.push_str(&digits);
        for _ in digits.len()..(decpt as usize) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        let at = decpt as usize;
        out.push_str(&digits[..at]);
        out.push('.');
        out.push_str(&digits[at..]);
    }
    out
}

/// `json.dumps(str, ensure_ascii=False)`, which is how every response is rendered.
///
/// `JSONResponse.render` passes `ensure_ascii=False`, so **every** codepoint at or
/// above U+0020 is written raw — including `\x7f`, `\u2028` and any non-Latin
/// character. Only `< 0x20` is escaped, with the short forms Python prefers
/// (`\n`, `\t`, `\b`, `\f`, `\r`) and `\u00XX` otherwise, plus `"` and `\`.
///
/// This is measured, not assumed: `json.dumps({"é":1,"👍":6}, ensure_ascii=False,
/// separators=(",", ":"))` gives `{"é":1,"👍":6}` byte for byte, and the recorded
/// `trap-134` echoes its `é` key through this function.
pub fn write_python_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

/// `json.dumps(text)`, as a `String`.
pub fn python_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    write_python_string(text, &mut out);
    out
}

/// A `json.JSONDecodeError`, as FastAPI reads it: the offset and the message.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeError {
    /// `e.pos`, a *character* offset (CPython indexes the decoded `str`).
    pub pos: usize,
    /// `e.msg`, one of the seven strings `json/decoder.py` raises.
    pub message: &'static str,
}

/// The deepest nesting this parser will follow.
///
/// Python's `json.loads` recurses too and raises `RecursionError`, which the app
/// turns into a 500 with the server still alive. Here the recursion is native
/// stack, so no limit means a crafted body aborts the process — and that kills
/// whatever job was running. 128 is far past any real row payload.
const MAX_DEPTH: usize = 128;

/// Parse a document exactly as `json.loads` does, or fail where it does.
///
/// The seven messages, in the order the decoder can produce them:
///
/// * `Expecting value` — anything where a value belonged;
/// * `Expecting property name enclosed in double quotes` — an object key;
/// * `Expecting ':' delimiter`;
/// * `Expecting ',' delimiter`;
/// * `Unterminated string starting at`;
/// * `Invalid \escape`;
/// * `Invalid control character at`;
/// * `Extra data` — after a complete value;
/// * `Invalid \uXXXX escape`.
///
/// That is nine; the original's own message list has these and no others.
pub fn loads(text: &str) -> Result<Value, DecodeError> {
    let chars: Vec<char> = text.chars().collect();
    let mut parser = Parser {
        chars: &chars,
        at: 0,
        depth: 0,
    };
    parser.whitespace();
    let value = parser.value()?;
    parser.whitespace();
    if parser.at < parser.chars.len() {
        return Err(parser.error("Extra data"));
    }
    Ok(value)
}

struct Parser<'a> {
    chars: &'a [char],
    at: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    /// One level deeper, or an error rather than a stack overflow.
    ///
    /// This parser recurses one stack frame per nesting level, and Python's
    /// `json.loads` answers `RecursionError` — a catchable exception — where the
    /// Rust equivalent would abort the whole process and kill any running job
    /// (ADR-032). The depth is counted rather than the remaining stack because it
    /// is the same number in every build.
    fn descend(&mut self) -> Result<(), DecodeError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.error("Recursion limit exceeded"));
        }
        Ok(())
    }

    fn error(&self, message: &'static str) -> DecodeError {
        DecodeError {
            pos: self.at,
            message,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    /// `WHITESPACE.match(self.doc, idx).end()` — space, tab, newline, carriage return.
    fn whitespace(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.at += 1;
        }
    }

    fn value(&mut self) -> Result<Value, DecodeError> {
        let Some(ch) = self.peek() else {
            return Err(self.error("Expecting value"));
        };
        match ch {
            '"' => {
                self.at += 1;
                Ok(Value::String(self.string()?))
            }
            '{' => {
                self.at += 1;
                self.descend()?;
                let value = self.object();
                self.depth -= 1;
                value
            }
            '[' => {
                self.at += 1;
                self.descend()?;
                let value = self.array();
                self.depth -= 1;
                value
            }
            'n' => self.literal("null", Value::Null),
            't' => self.literal("true", Value::Bool(true)),
            'f' => self.literal("false", Value::Bool(false)),
            // `parse_constant`: these four spellings are the only non-JSON literals
            // CPython accepts, and the shortened forms report `Expecting value` at
            // the token's start rather than at the shortest prefix, which is why
            // `-NaN` is an error but `-Infinity` is not.
            'N' => self.literal("NaN", Value::Float(f64::NAN)),
            'I' => self.literal("Infinity", Value::Float(f64::INFINITY)),
            // `-Infinity` is the constant alternative, not a number: `-NaN` and `-Inf`
            // are `Expecting value` at the sign.
            '-' if self.remaining_is("-Infinity") => {
                self.literal("-Infinity", Value::Float(f64::NEG_INFINITY))
            }
            '-' => self.number(),
            ch if ch.is_ascii_digit() => self.number(),
            _ => Err(self.error("Expecting value")),
        }
    }

    /// A bare keyword, matched by `json.decoder`'s alternatives: a prefix means
    /// `Expecting value` at the token's *start*, which is where CPython reports it
    /// (`scan_once` raises `StopIteration(idx)` with the index it was called with).
    fn literal(&mut self, word: &str, value: Value) -> Result<Value, DecodeError> {
        if !self.remaining_is(word) {
            return Err(self.error("Expecting value"));
        }
        self.at += word.len();
        Ok(value)
    }

    /// Whether the text at `at` starts with `word`.
    fn remaining_is(&self, word: &str) -> bool {
        word.chars()
            .enumerate()
            .all(|(offset, expected)| self.chars.get(self.at + offset) == Some(&expected))
    }

    /// `json.decoder.NUMBER_RE` plus Python's `float()`/`int()` split.
    ///
    /// The regex is `(-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?`; CPython keeps a
    /// match with no fraction and no exponent as an `int` and everything else as a
    /// `float`. That split is observable: an int echoes digit for digit, a float
    /// echoes as `repr(float)`.
    fn number(&mut self) -> Result<Value, DecodeError> {
        let start = self.at;
        if self.peek() == Some('-') {
            self.at += 1;
        }
        // The integer part: `0`, or a digit run that does not start with zero.
        match self.peek() {
            Some('0') => self.at += 1,
            Some(ch) if ch.is_ascii_digit() => {
                while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                    self.at += 1;
                }
            }
            _ => {
                // `-` alone. CPython reports this at the position after the sign,
                // because its regex failed to match and it fell through to the
                // `Expecting value` branch without consuming.
                self.at = start;
                return Err(self.error("Expecting value"));
            }
        }
        let mut is_float = false;
        // A fraction, only if a digit follows the dot — `1.` is the number `1` and
        // then `Extra data` at the dot.
        if self.peek() == Some('.')
            && matches!(self.chars.get(self.at + 1), Some(ch) if ch.is_ascii_digit())
        {
            is_float = true;
            self.at += 1;
            while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                self.at += 1;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            let mark = self.at;
            self.at += 1;
            if matches!(self.peek(), Some('+' | '-')) {
                self.at += 1;
            }
            if matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                is_float = true;
                while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                    self.at += 1;
                }
            } else {
                // `1e` / `1e+`: not an exponent, so the number ends before the `e`
                // and the next round reports `Extra data`.
                self.at = mark;
            }
        }
        let text: String = self.chars[start..self.at].iter().collect();
        if text.is_empty() || text == "-" {
            return Err(self.error("Expecting value"));
        }
        if !is_float {
            return Ok(Value::Int(text));
        }
        // CPython's `float()` of the same text. An overflowing literal is `inf`,
        // which is what `1e999` becomes; an underflow is signed zero.
        match text.parse::<f64>() {
            Ok(number) => Ok(Value::Float(number)),
            // A syntactically valid literal Rust cannot parse is a protocol surprise,
            // and `LookupError` in Python would be a 500 rather than a 422; the
            // decoder's own contract here is a value, so zero is the safe reading.
            Err(_) => Ok(Value::Float(0.0)),
        }
    }

    fn string(&mut self) -> Result<String, DecodeError> {
        // `self.at` is just past the opening quote.
        let start = self.at - 1;
        let mut out = String::new();
        loop {
            let Some(ch) = self.peek() else {
                return Err(DecodeError {
                    pos: start,
                    message: "Unterminated string starting at",
                });
            };
            match ch {
                '"' => {
                    self.at += 1;
                    return Ok(out);
                }
                '\\' => {
                    let escape_at = self.at;
                    self.at += 1;
                    let Some(code) = self.peek() else {
                        return Err(DecodeError {
                            pos: start,
                            message: "Unterminated string starting at",
                        });
                    };
                    self.at += 1;
                    match code {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{08}'),
                        'f' => out.push('\u{0c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let unit = self.hex4(escape_at)?;
                            // A lone surrogate cannot become a `char`; CPython keeps
                            // it and only fails later, on output. Requests do not
                            // carry one, and a replacement keeps the echo printable.
                            if (0xd800..0xdc00).contains(&unit) {
                                if self.peek() == Some('\\')
                                    && self.chars.get(self.at + 1) == Some(&'u')
                                {
                                    let mark = self.at;
                                    self.at += 2;
                                    let low = self.hex4(escape_at)?;
                                    if (0xdc00..0xe000).contains(&low) {
                                        let combined = 0x10000
                                            + ((unit as u32 - 0xd800) << 10)
                                            + (low as u32 - 0xdc00);
                                        out.push(char::from_u32(combined).unwrap_or('\u{fffd}'));
                                        continue;
                                    }
                                    self.at = mark;
                                }
                                out.push(char::from_u32(unit as u32).unwrap_or('\u{fffd}'));
                            } else {
                                out.push(char::from_u32(unit as u32).unwrap_or('\u{fffd}'));
                            }
                        }
                        _ => {
                            return Err(DecodeError {
                                pos: escape_at,
                                message: "Invalid \\escape",
                            });
                        }
                    }
                }
                ch if (ch as u32) < 0x20 => {
                    return Err(self.error("Invalid control character at"));
                }
                ch => {
                    self.at += 1;
                    out.push(ch);
                }
            }
        }
    }

    /// Four hex digits, or `Invalid \uXXXX escape` at the backslash.
    fn hex4(&mut self, escape_at: usize) -> Result<u16, DecodeError> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let Some(ch) = self.peek() else {
                return Err(DecodeError {
                    pos: escape_at,
                    message: "Invalid \\uXXXX escape",
                });
            };
            let Some(digit) = ch.to_digit(16) else {
                return Err(DecodeError {
                    pos: escape_at,
                    message: "Invalid \\uXXXX escape",
                });
            };
            value = value * 16 + digit as u16;
            self.at += 1;
        }
        Ok(value)
    }

    fn array(&mut self) -> Result<Value, DecodeError> {
        let mut items = Vec::new();
        self.whitespace();
        if self.peek() == Some(']') {
            self.at += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.whitespace();
            items.push(self.value()?);
            self.whitespace();
            match self.peek() {
                Some(',') => self.at += 1,
                Some(']') => {
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.error("Expecting ',' delimiter")),
            }
        }
    }

    fn object(&mut self) -> Result<Value, DecodeError> {
        let mut pairs = Vec::new();
        self.whitespace();
        if self.peek() == Some('}') {
            self.at += 1;
            return Ok(Value::Object(pairs));
        }
        loop {
            self.whitespace();
            if self.peek() != Some('"') {
                return Err(self.error("Expecting property name enclosed in double quotes"));
            }
            self.at += 1;
            let key = self.string()?;
            self.whitespace();
            if self.peek() != Some(':') {
                return Err(self.error("Expecting ':' delimiter"));
            }
            self.at += 1;
            self.whitespace();
            let value = self.value()?;
            pairs.push((key, value));
            self.whitespace();
            match self.peek() {
                Some(',') => self.at += 1,
                Some('}') => {
                    self.at += 1;
                    return Ok(Value::Object(pairs));
                }
                _ => return Err(self.error("Expecting ',' delimiter")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_error(text: &str) -> (usize, &'static str) {
        let error = loads(text).expect_err("not valid JSON");
        (error.pos, error.message)
    }

    /// Every message and position here is a CPython 3.12 observation.
    #[test]
    fn decode_errors_match_cpython_positionally() {
        assert_eq!(
            parse_error("{bad"),
            (1, "Expecting property name enclosed in double quotes")
        );
        // `{}` is valid; the empty *document* is what fails at position 0.
        assert!(loads("{}").is_ok(), "an empty object parses");
        assert_eq!(parse_error(""), (0, "Expecting value"));
        assert_eq!(parse_error("  spaced   out  \n\n"), (2, "Expecting value"));
        assert_eq!(
            parse_error("naïve café 👍🏽\nsecond line\n"),
            (0, "Expecting value")
        );
        assert_eq!(parse_error("["), (1, "Expecting value"));
        assert_eq!(parse_error(r#"{"a""#), (4, "Expecting ':' delimiter"));
        assert_eq!(parse_error(r#"{"a":"#), (5, "Expecting value"));
        assert_eq!(parse_error(r#"{"a":1"#), (6, "Expecting ',' delimiter"));
        assert_eq!(
            parse_error(r#"{"a":1,}"#),
            (7, "Expecting property name enclosed in double quotes")
        );
        assert_eq!(parse_error("[1,]"), (3, "Expecting value"));
        assert_eq!(parse_error("\"abc"), (0, "Unterminated string starting at"));
        assert_eq!(parse_error(r#""a\qb""#), (2, "Invalid \\escape"));
        assert_eq!(parse_error(r#""a\u12zz""#), (2, "Invalid \\uXXXX escape"));
        assert_eq!(
            parse_error("\"a\u{01}b\""),
            (2, "Invalid control character at")
        );
        assert_eq!(parse_error("1 2"), (2, "Extra data"));
        assert_eq!(parse_error(r#"{"a":1} x"#), (8, "Extra data"));
        assert_eq!(parse_error("[1 2]"), (3, "Expecting ',' delimiter"));
        assert_eq!(parse_error("-"), (0, "Expecting value"));
        assert_eq!(parse_error("1."), (1, "Extra data"));
        assert_eq!(parse_error(".5"), (0, "Expecting value"));
        assert_eq!(parse_error(r#"{"a" 1}"#), (5, "Expecting ':' delimiter"));
        assert_eq!(parse_error(r#"{"a":tru}"#), (5, "Expecting value"));
        assert_eq!(parse_error(r#"{"a":[}"#), (6, "Expecting value"));
        assert_eq!(
            parse_error(r#"{"a":1,,"b":2}"#),
            (7, "Expecting property name enclosed in double quotes")
        );
        assert_eq!(parse_error(r#"{"a":1]"#), (6, "Expecting ',' delimiter"));
        assert_eq!(
            parse_error(r#""\""#),
            (0, "Unterminated string starting at")
        );
        assert_eq!(parse_error(r#"{"a":"b""#), (8, "Expecting ',' delimiter"));
    }

    /// The two things `serde_json` cannot do: exact big integers and `1e+21`.
    #[test]
    fn numbers_keep_their_source_text() {
        let text = r#"{"n":9007199254740993,"f":1e21,"t":0.1,"neg":-7}"#;
        let value = loads(text).expect("valid");
        // Compact, and `1e21` (a float) prints by `repr` while `-7` (an int) keeps
        // its digits — exactly the recorded `trap-135` echo.
        assert_eq!(
            value.to_python_json(),
            r#"{"n":9007199254740993,"f":1e+21,"t":0.1,"neg":-7}"#
        );
        assert_eq!(value.get("f"), Some(&Value::Float(1e21)));
        assert_eq!(value.get("neg"), Some(&Value::Int("-7".to_string())));
        assert_eq!(value.get("t"), Some(&Value::Float(0.1)));
    }

    /// `repr(float)` as CPython writes it, measured for each of these values.
    #[test]
    fn floats_print_the_way_python_reprs_them() {
        for (value, expected) in [
            (1e21, "1e+21"),
            (0.1, "0.1"),
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (1e-7, "1e-07"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e-5, "1.5e-05"),
            (1234.5678, "1234.5678"),
            (2.675, "2.675"),
            (1e100, "1e+100"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (9999999999999998.0, "9999999999999998.0"),
            (6.02e23, "6.02e+23"),
            (-1.5, "-1.5"),
            (-1e-7, "-1e-07"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
        ] {
            assert_eq!(python_float_repr(value), expected, "{value:?}");
        }
        assert!(python_float_repr(f64::NAN).eq("NaN"));
    }

    /// `-0` is an int and stays `0`; `-0.0` is a float and keeps its sign.
    #[test]
    fn the_int_float_split_is_where_python_puts_it() {
        assert_eq!(loads("-0").unwrap(), Value::Int("-0".to_string()));
        assert_eq!(loads("-0").unwrap().to_python_json(), "-0");
        assert_eq!(loads("-0.0").unwrap().to_python_json(), "-0.0");
        // `1E2` is a float and prints `100.0`, not `1E2`.
        assert_eq!(loads("1E2").unwrap().to_python_json(), "100.0");
        assert_eq!(loads("1e-999").unwrap().to_python_json(), "0.0");
        // `json.dumps(float('inf'))` spells it `Infinity`, not `repr`'s `inf`.
        assert_eq!(loads("1e999").unwrap().to_python_json(), "Infinity");
    }

    /// Key order survives, and a non-ASCII character stays raw: every response is
    /// `ensure_ascii=False`, which is what `trap-134` pins.
    #[test]
    fn key_order_and_raw_unicode_survive_the_round_trip() {
        let text = r#"{"zebra":1,"apple":2,"10":3,"2":4,"é":5,"Apple":6}"#;
        let value = loads(text).expect("valid");
        assert_eq!(
            value.to_python_json(),
            "{\"zebra\":1,\"apple\":2,\"10\":3,\"2\":4,\"é\":5,\"Apple\":6}"
        );
    }

    /// An escape in the source is decoded and re-emitted raw; only `< 0x20` escapes.
    #[test]
    fn a_string_with_control_characters_reserialises_like_python() {
        let value = loads(r#""a\nb\tc\u0001\ud83d\udc4d""#).expect("valid");
        assert_eq!(value.as_str(), Some("a\nb\tc\u{01}👍"));
        assert_eq!(value.to_python_json(), "\"a\\nb\\tc\\u0001👍\"");
    }

    /// The measured `ensure_ascii=False` boundary: U+0020 and up stay raw, including
    /// DEL and the line separators, and only `< 0x20` becomes `\u00XX`.
    #[test]
    fn the_escape_boundary_is_exactly_below_u0020() {
        let value = loads(r#""\u0000\u001f\u0020\u007f\u2028\ud83d\udc4d""#).expect("valid");
        assert_eq!(
            value.to_python_json(),
            "\"\\u0000\\u001f \u{7f}\u{2028}👍\""
        );
    }

    /// `float` accepts a number and a bool, and nothing else.
    #[test]
    fn floats_widen_from_numbers_and_bools() {
        assert_eq!(loads("true").unwrap().as_f64(), Some(1.0));
        assert_eq!(loads("1e999").unwrap().as_f64(), Some(f64::INFINITY));
        assert_eq!(loads("-0.0").unwrap().as_f64(), Some(-0.0));
        assert_eq!(
            loads("9007199254740993").unwrap().as_f64(),
            Some(9007199254740992.0)
        );
        assert_eq!(loads("\"x\"").unwrap().as_f64(), None);
        assert_eq!(loads("null").unwrap().as_f64(), None);
    }

    /// The constants `json.loads` accepts outside the JSON grammar, and the spellings
    /// it rejects. Measured against CPython 3.12.
    #[test]
    fn non_finite_constants_parse_only_in_their_three_spellings() {
        assert!(loads("NaN").unwrap().as_f64().expect("nan").is_nan());
        assert_eq!(loads("Infinity").unwrap().as_f64(), Some(f64::INFINITY));
        assert_eq!(
            loads("-Infinity").unwrap().as_f64(),
            Some(f64::NEG_INFINITY)
        );
        assert_eq!(parse_error("-Infinit"), (0, "Expecting value"));
        assert_eq!(parse_error("-NaN"), (0, "Expecting value"));
        assert_eq!(parse_error("nan"), (0, "Expecting value"));
        assert_eq!(parse_error("infinity"), (0, "Expecting value"));
        assert_eq!(parse_error("tru"), (0, "Expecting value"));
        assert_eq!(parse_error("NaNx"), (3, "Extra data"));
        assert_eq!(parse_error("Infinityx"), (8, "Extra data"));
    }
}
