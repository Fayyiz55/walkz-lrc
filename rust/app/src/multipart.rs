//! `python-multipart` + Starlette's `MultiPartParser`, for one endpoint's body.
//!
//! `POST /api/jobs` takes multipart/form-data because a browser sends it, and the
//! recorded 400s pin five different failure texts, so the parser cannot be a
//! "split on the boundary" approximation. Two of them are not the parser's at all:
//!
//! | body | status | detail | who |
//! |---|---|---|---|
//! | `naïve café 👎🏽` under a multipart Content-Type | 400 | `Invalid multipart data.` | the parser |
//! | empty body, or `------boundary--` alone | 400 | `no file was sent` | `api.py`, after an empty form |
//! | a part with no `Content-Disposition` | 400 | `The Content-Disposition header field "name" must be provided.` | the parser |
//! | `multipart/form-data` with no `boundary=` | 400 | `Missing boundary in multipart.` | the parser |
//! | `application/x-www-form-urlencoded` | 400 | `no file was sent` | `api.py` |
//!
//! The first line of that table is the trap: raw text that *starts* with something
//! other than a dash is a parse error, but an empty body is a perfectly valid empty
//! form.
//!
//! # Why this is a state machine and not a split
//!
//! The obvious implementation — find `--boundary`, read headers, read data — gets
//! the *tails* wrong, and the tails are not hypothetical: they are what a browser
//! sends when a connection dies and what a malformed client sends. Measured against
//! python-multipart 0.0.33 with real bodies (`B` is the boundary):
//!
//! ```text
//! --B CRLF headers CRLF data                          -> no part at all
//! --B CRLF headers CRLF data CRLF --B                 -> no part at all
//! --B CRLF headers CRLF data CRLF --B CRLF            -> one part
//! --B CRLF headers CRLF data CRLF -B-- CRLF           -> the `-B--` line is data
//! --B CRLF headers CRLF data CRLF --B--junk           -> one part
//! --B CRLF headers CRLF data CRLF --Bjunk             -> the `--Bjunk` line is data
//! --B CRLF headers CRLF data CRLF junk CRLF --B--     -> `junk` is data
//! ```
//!
//! Only a byte-level transcription of the reference state machine reproduces that
//! table, so this file is one: `START`, `START_BOUNDARY`, `HEADER_FIELD_START`,
//! `HEADER_FIELD`, `HEADER_VALUE_START`, `HEADER_VALUE`, `HEADER_VALUE_ALMOST_DONE`,
//! `HEADERS_ALMOST_DONE`, `PART_DATA_START`, `PART_DATA`, `END_BOUNDARY`, `END`, with
//! the same `index`/`flags`/marks locals. Method names below are the reference's own
//! (`on_part_begin`, `data_callback`, …), so a reader can diff this against
//! `python_multipart/multipart.py` line by line.
//!
//! The two consequences worth knowing:
//!
//! * A part is emitted only when its `part_end` fires, and that needs the boundary
//!   line that follows it. A truncated tail therefore yields *no* part rather than a
//!   short one.
//! * The delimiter is `CRLF--boundary`. A partial match at the end of the body is
//!   *held* — never emitted, never resolved — which is why a body ending in `data
//!   CRLF` keeps `data`, and why a body cut inside a `CRLF--boundary` drops the
//!   matched prefix.

#![forbid(unsafe_code)]

/// A parsed form, in the order the parts arrived.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Form {
    pub parts: Vec<Part>,
}

/// One part. `filename` is `Some` for a file part — including `Some("")`, which is
/// a file input the browser left empty and which `api.py` treats as absent.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: String,
    pub filename: Option<String>,
    /// The part's own `Content-Type` header, if it sent one. Kept because
    /// `UploadFile` carries its part headers, but note that it is *not* what a
    /// field's text is decoded with.
    pub content_type: Option<String>,
    pub data: Vec<u8>,
    /// The charset `_user_safe_decode` uses for a field's text: the *form's*
    /// charset, already resolved through `codecs.lookup`, with an unknown name
    /// folded to `latin-1`.
    pub charset: String,
}

impl Form {
    /// The *last* part under `name`, whatever kind it is.
    ///
    /// Starlette's `FormData` is an `ImmutableMultiDict` built as
    /// `{k: v for k, v in self._items}`, so `__getitem__` returns the last
    /// occurrence — and that is what both `values.get(alias)` in
    /// `_get_multidict_value` and `FormData.__getitem__` see. The precedence is
    /// therefore last-part-wins *across kinds*: measured, an `audio` text field
    /// after an `audio` file gives the 422 `Expected UploadFile, received:
    /// <class 'str'>`, and the reverse order gives the 400 ffprobe failure. A
    /// "first file" lookup would answer the wrong one of those.
    pub fn last(&self, name: &str) -> Option<&Part> {
        self.parts.iter().rev().find(|part| part.name == name)
    }

    /// `form.getvalue(name)`: the value as a `str`, when the last part is a field.
    pub fn text(&self, name: &str) -> Option<String> {
        self.last(name)
            .filter(|part| part.filename.is_none())
            .map(|part| part.text())
    }

    /// The `UploadFile` under `name`, unless FastAPI would have read it as absent.
    ///
    /// Two absences, both from `_get_multidict_value`:
    ///
    /// * the last part under the name is a field, not a file — an `UploadFile`
    ///   field then sees a `str` and reports `value_error`, which the caller has to
    ///   distinguish from "nothing was sent";
    /// * the last part is a file with `filename == ""` and `size == 0`, which is
    ///   `_is_empty_file_input`: a browser's unticked file input. FastAPI drops it,
    ///   the field default applies, and a request that also carried lyrics becomes
    ///   a romaji job rather than a 400.
    pub fn file(&self, name: &str) -> Option<&Part> {
        self.last(name).filter(|part| part.is_file())
    }

    /// The raw last part, so a caller can tell a field from a file before asking
    /// for either.
    pub fn part(&self, name: &str) -> Option<&Part> {
        self.last(name)
    }
}

impl Part {
    /// A file part, and one FastAPI will not read as a missing file input.
    fn is_file(&self) -> bool {
        self.filename.is_some() && !self.is_empty_file()
    }

    /// `_is_empty_file_input`: `filename == ""` and no bytes. A browser sends this
    /// for a file input the user never filled in.
    pub fn is_empty_file(&self) -> bool {
        self.filename.as_deref() == Some("") && self.data.is_empty()
    }

    /// The part's data as Starlette decodes a field: the *form's* charset, else
    /// `latin-1` (`_user_safe_decode`). A part-level `Content-Type` charset is
    /// ignored by the reference, which is why this reads `self.charset`.
    ///
    /// Only two codecs are implemented: `utf-8` and `latin-1`. Anything else has
    /// already been folded to `latin-1` by [`resolve_charset`], and every codec the
    /// fallback would otherwise reach is either UTF-8 or byte-for-byte `latin-1`
    /// over the bytes we see.
    pub fn text(&self) -> String {
        match self.charset.as_str() {
            "utf-8" => std::str::from_utf8(&self.data)
                .map(str::to_string)
                .unwrap_or_else(|_| latin1(&self.data)),
            _ => latin1(&self.data),
        }
    }
}

fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| *byte as char).collect()
}

/// The inverse of [`latin1`]: each `char` back to the one byte it came from.
///
/// Only for text that [`latin1`] itself produced, which is the case for every
/// header value in this file. Anything above U+00FF would be lossy, so it is
/// clamped rather than truncated.
fn latin1_bytes(text: &str) -> Vec<u8> {
    text.chars()
        .map(|ch| if (ch as u32) <= 0xff { ch as u8 } else { b'?' })
        .collect()
}

/// `codecs.lookup(name).name`, with an unknown name folded to `latin-1`.
///
/// `MultiPartParser.parse` looks the parameter up and catches `LookupError`, so an
/// unknown or absent charset is `latin-1` — except that the parameter *default* is
/// `utf-8`, which is why a part with no charset and UTF-8 bytes reads correctly.
fn resolve_charset(name: &str) -> String {
    match name.trim().to_ascii_lowercase().as_str() {
        "utf-8" | "utf8" | "u8" | "utf" | "cp65001" => "utf-8".to_string(),
        _ => "latin-1".to_string(),
    }
}

/// Why a form could not be parsed: the `detail` string the endpoint returns.
#[derive(Clone, Debug, PartialEq)]
pub struct FormError(pub String);

/// A body or a part past its ceiling. Separate from [`FormError`] because it is
/// the one parse failure that is not a 400: `api.py` streams to a spooled file and
/// answers 413 with the name the user uploaded.
#[derive(Clone, Debug, PartialEq)]
pub struct TooLarge(pub String);

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Form(FormError),
    TooLarge(TooLarge),
}

impl From<FormError> for Error {
    fn from(error: FormError) -> Self {
        Self::Form(error)
    }
}

const INVALID: &str = "Invalid multipart data.";
const MISSING_BOUNDARY: &str = "Missing boundary in multipart.";
const MISSING_NAME: &str = "The Content-Disposition header field \"name\" must be provided.";

/// `python-multipart`'s `MAX_BOUNDARY_LENGTH`.
const MAX_BOUNDARY_LENGTH: usize = 256;
/// `MultipartParser`'s `DEFAULT_MAX_HEADER_COUNT`.
const MAX_HEADER_COUNT: usize = 8;
/// `MultipartParser`'s `DEFAULT_MAX_HEADER_SIZE`, `4096 + 128`.
const MAX_HEADER_SIZE: usize = 4096 + 128;
/// `MultiPartParser`'s `max_part_size`; a *field* is capped, a file is not.
const MAX_PART_SIZE: usize = 1024 * 1024;
/// `MultiPartParser`'s `max_fields` and `max_files`.
const MAX_FIELDS: usize = 1000;
const MAX_FILES: usize = 1000;

const FLAG_PART_BOUNDARY: u8 = 1;
const FLAG_LAST_BOUNDARY: u8 = 2;

/// The `boundary` parameter of a `Content-Type`, or `Err` naming the absence.
///
/// `parse_options_header` keys parameters by their lowercased name, and a present
/// but empty value is still a value — only a *missing* key is
/// `Missing boundary in multipart.` (an empty boundary then searches for a bare
/// `CRLF--`, which fails as an ordinary parse error).
pub fn boundary_of(content_type: &str) -> Result<String, FormError> {
    let (kind, params) = split_content_type(content_type);
    if kind != "multipart/form-data" {
        return Err(FormError(MISSING_BOUNDARY.to_string()));
    }
    params
        .iter()
        .find(|(key, _)| key == "boundary")
        .map(|(_, value)| value.clone())
        .ok_or_else(|| FormError(MISSING_BOUNDARY.to_string()))
}

/// The media type and its parameters: lowercased type, unquoted values.
///
/// `parse_options_header`'s general header parser, narrowed to what a browser
/// sends: a type, then `; key=value` (quoted or not). A quoted `;` does not split.
pub fn split_content_type(content_type: &str) -> (String, Vec<(String, String)>) {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    for ch in content_type.chars() {
        match ch {
            '"' => {
                quoted = !quoted;
                // Keep the quote so `unquote` can recognise the pair; it is stripped
                // when the parameter is read.
                current.push(ch);
            }
            ';' if !quoted => {
                fields.push(std::mem::take(&mut current));
            }
            ch => current.push(ch),
        }
    }
    fields.push(current);

    let mut kind = String::new();
    let mut params = Vec::new();
    for (index, field) in fields.iter().enumerate() {
        let field = field.trim();
        if index == 0 {
            kind = field.to_ascii_lowercase();
            continue;
        }
        if let Some((key, value)) = field.split_once('=') {
            params.push((key.trim().to_ascii_lowercase(), unquote(value.trim())));
        }
    }
    (kind, params)
}

/// Strip one pair of surrounding double quotes, as `email`'s parameter decoding does.
fn unquote(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.to_string()
    }
}

/// Parse a multipart body with Starlette's default form charset.
///
/// Tests only: the server streams frames into [`Decoder`] so a part can be
/// refused before the whole body is in memory.
#[cfg(test)]
pub fn parse(body: &[u8], boundary: &str) -> Result<Form, FormError> {
    parse_with_charset(body, boundary, "utf-8")
}

/// Parse a multipart body, decoding field text with the form's charset.
///
/// `charset` is the request's `Content-Type` `charset` parameter, resolved the way
/// Starlette resolves it; it applies to a field's value and to a part's name.
#[cfg(test)]
pub fn parse_with_charset(body: &[u8], boundary: &str, charset: &str) -> Result<Form, FormError> {
    // No cap: this is the whole body already in hand, and the reference's
    // parser-only limits leave a file unbounded.
    let mut parser = Parser::new(boundary, charset)?;
    parser.write(body)?;
    Ok(parser.form)
}

/// The same parser, fed request frames as they arrive.
///
/// The reference streams a file part to a spooled temp file under
/// `MAX_UPLOAD`, so a 30 MB song costs it disk and not RAM; buffering the body
/// first spends a second copy of the song. Feeding `write` one frame at a time
/// is also what lets an oversized part be refused *while* it is read, instead of
/// after the whole body has been buffered and discarded.
pub struct Decoder {
    parser: Parser,
    /// `STT2LRC_MAX_UPLOAD_MB * 1_000_000`, as `api.py`'s `_save` measures it.
    max_part: u64,
    /// The whole body. A legitimate form is two capped files plus headers, so
    /// this only stops a body made of many small parts or a huge preamble from
    /// growing without bound.
    max_total: u64,
    total: u64,
}

impl Decoder {
    pub fn new(
        boundary: &str,
        charset: &str,
        max_part: u64,
        max_total: u64,
    ) -> Result<Self, FormError> {
        Ok(Self {
            parser: Parser::new(boundary, charset)?,
            max_part,
            max_total,
            total: 0,
        })
    }

    pub fn write(&mut self, data: &[u8]) -> Result<(), Error> {
        self.total += data.len() as u64;
        self.parser.write(data)?;
        // Checked after every frame, so the refusal arrives while the upload is
        // still being sent rather than once it is all in memory. A part is either
        // still open, or ended inside this very frame (a single-frame body), so
        // both places are asked. Largest-first, because that is the file the user
        // can shrink.
        let largest = self
            .parser
            .part
            .as_ref()
            .map(|part| (part.data.len(), part.filename.clone()))
            .into_iter()
            .chain(
                self.parser
                    .form
                    .parts
                    .iter()
                    .map(|part| (part.data.len(), part.filename.clone())),
            )
            .max_by_key(|(size, _)| *size);
        if let Some((size, name)) = &largest
            && *size as u64 > self.max_part
        {
            return Err(Error::TooLarge(TooLarge(format!(
                "{} is over {} MB",
                name.clone().unwrap_or_default(),
                self.max_part / 1_000_000
            ))));
        }
        // A form of two capped files plus multipart overhead never reaches this;
        // it only stops many small parts, or a huge preamble, from filling memory.
        if self.total > self.max_total {
            return Err(Error::TooLarge(TooLarge(match largest {
                Some((_, Some(name))) => format!(
                    "{} is over {} MB",
                    name,
                    self.max_total / 1_000_000
                ),
                _ => format!("the request is over {} MB", self.max_total / 1_000_000),
            })));
        }
        Ok(())
    }

    pub fn finish(self) -> Form {
        self.parser.form
    }
}

/// The parser states, in the order `python-multipart` declares them.
#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Start,
    StartBoundary,
    HeaderFieldStart,
    HeaderField,
    HeaderValueStart,
    HeaderValue,
    HeaderValueAlmostDone,
    HeadersAlmostDone,
    PartDataStart,
    PartData,
    EndBoundary,
    End,
}

/// Which mark a data callback is flushing.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mark {
    HeaderField,
    HeaderValue,
    PartData,
}

/// The three marks, each a byte offset into the current chunk.
///
/// A *negative* mark means "some of this data is a delimiter prefix that arrived at
/// the end of the chunk": the reference holds those bytes in `self.marks` as
/// `end - length` and resolves them only if more body arrives.
#[derive(Clone, Copy, Debug, Default)]
struct Marks {
    header_field: Option<isize>,
    header_value: Option<isize>,
    part_data: Option<isize>,
}

impl Marks {
    fn get(&self, mark: Mark) -> Option<isize> {
        match mark {
            Mark::HeaderField => self.header_field,
            Mark::HeaderValue => self.header_value,
            Mark::PartData => self.part_data,
        }
    }

    fn set(&mut self, mark: Mark, value: Option<isize>) {
        match mark {
            Mark::HeaderField => self.header_field = value,
            Mark::HeaderValue => self.header_value = value,
            Mark::PartData => self.part_data = value,
        }
    }
}

/// The part being assembled between `on_part_begin` and `on_part_end`.
#[derive(Clone, Debug, Default)]
struct Building {
    headers: Vec<(Vec<u8>, Vec<u8>)>,
    content_disposition: Option<Vec<u8>>,
    /// `on_headers_finished` reads these out of the disposition.
    name: String,
    filename: Option<String>,
    /// `on_headers_finished`'s `else` branch: a field, not a file.
    is_field: bool,
    data: Vec<u8>,
}

/// The parser, over the whole request body (Starlette feeds it in one chunk).
struct Parser {
    /// `CRLF--boundary`, the delimiter the reference searches for.
    boundary: Vec<u8>,
    charset: String,
    state: State,
    index: usize,
    flags: u8,
    marks: Marks,
    form: Form,
    part: Option<Building>,
    // `_current_partial_header_name`/`_current_partial_header_value`.
    header_name: Vec<u8>,
    header_value: Vec<u8>,
    header_count: usize,
    header_size: usize,
    fields: usize,
    files: usize,
}

impl Parser {
    fn new(boundary: &str, charset: &str) -> Result<Self, FormError> {
        if boundary.len() > MAX_BOUNDARY_LENGTH {
            // `FormParserError` from the constructor, which Starlette reports as its own
            // parse failure rather than with the constructor's message.
            return Err(invalid());
        }
        let mut pattern = Vec::with_capacity(boundary.len() + 4);
        pattern.extend_from_slice(b"\r\n--");
        pattern.extend_from_slice(boundary.as_bytes());
        Ok(Self {
            boundary: pattern,
            charset: resolve_charset(charset),
            state: State::Start,
            index: 0,
            flags: 0,
            marks: Marks::default(),
            form: Form::default(),
            part: None,
            header_name: Vec::new(),
            header_value: Vec::new(),
            header_count: 0,
            header_size: 0,
            fields: 0,
            files: 0,
        })
    }

    /// `MultipartParser._internal_write`, transcribed.
    fn write(&mut self, data: &[u8]) -> Result<(), FormError> {
        let boundary_length = self.boundary.len();
        let length = data.len() as isize;
        let mut state = self.state;
        let mut index = self.index;
        let mut flags = self.flags;
        // The look-behind branch reads `self.flags` rather than the local, because
        // it wants the flags of the byte that *began* the partial match.
        let flags_at_start = self.flags;
        let mut i: isize = 0;

        while i < length {
            // Python re-reads `c = data[i]` after several branches move `i` (the
            // PART_DATA fast path in particular), so this must be `mut`.
            let mut c = data[i as usize];
            match state {
                State::Start => {
                    // Skip leading newlines, then jump to the next dash.
                    if c == b'\r' || c == b'\n' {
                        match find_from(data, b"-", i as usize) {
                            Some(next) => {
                                i = next as isize;
                                continue;
                            }
                            // No boundary candidate anywhere after it: the reference
                            // leaves `i` where the `find` put it and the loop ends.
                            None => break,
                        }
                    }
                    index = 0;
                    state = State::StartBoundary;
                    i -= 1;
                }
                State::StartBoundary => {
                    if index == 0 && data[(i as usize)..].starts_with(&self.boundary[2..]) {
                        index = boundary_length - 2;
                        i += index as isize;
                        continue;
                    }
                    if index == boundary_length - 2 {
                        if c == b'-' {
                            // A potential empty message: `--boundary--`.
                            state = State::EndBoundary;
                        } else if c != b'\r' {
                            return Err(invalid());
                        }
                        index += 1;
                    } else if index == boundary_length - 1 {
                        if c != b'\n' {
                            return Err(invalid());
                        }
                        index = 0;
                        self.on_part_begin();
                        state = State::HeaderFieldStart;
                    } else {
                        if c != self.boundary[index + 2] {
                            return Err(invalid());
                        }
                        index += 1;
                    }
                }
                State::HeaderFieldStart => {
                    index = 0;
                    if c != b'\r' {
                        self.header_count += 1;
                        if self.header_count > MAX_HEADER_COUNT {
                            return Err(invalid());
                        }
                        self.header_size = 0;
                    }
                    self.marks.header_field = Some(i);
                    state = State::HeaderField;
                    i -= 1;
                }
                State::HeaderField => {
                    // A CR at the start of a header field is the blank line that ends
                    // the header block.
                    if c == b'\r' && index == 0 {
                        self.marks.header_field = None;
                        state = State::HeadersAlmostDone;
                        i += 1;
                        continue;
                    }
                    let colon = find_from(data, b":", i as usize).map(|at| at as isize);
                    let end = colon.unwrap_or(length);
                    self.header_size += (end - i) as usize;
                    if colon.is_some() {
                        self.header_size += 1;
                    }
                    if self.header_size > MAX_HEADER_SIZE {
                        return Err(invalid());
                    }
                    let field = &data[i as usize..end as usize];
                    if field.iter().any(|byte| !is_token_char(*byte)) {
                        return Err(invalid());
                    }
                    index += (end - i) as usize;
                    match colon {
                        None => i = length,
                        Some(colon) => {
                            if index == 0 {
                                // `Found 0-length header`.
                                return Err(invalid());
                            }
                            i = colon;
                            self.data_callback(Mark::HeaderField, i, false, data, flags_at_start)?;
                            state = State::HeaderValueStart;
                        }
                    }
                }
                State::HeaderValueStart => {
                    // Skip leading spaces (only spaces, not tabs).
                    if c == b' ' {
                        self.header_size += 1;
                        if self.header_size > MAX_HEADER_SIZE {
                            return Err(invalid());
                        }
                        i += 1;
                        continue;
                    }
                    self.marks.header_value = Some(i);
                    state = State::HeaderValue;
                    i -= 1;
                }
                State::HeaderValue => {
                    // The value runs to the terminating CR.
                    let cr = find_from(data, b"\r", i as usize).map(|at| at as isize);
                    let end = cr.unwrap_or(length);
                    self.header_size += (end - i) as usize;
                    if self.header_size > MAX_HEADER_SIZE {
                        return Err(invalid());
                    }
                    match cr {
                        Some(cr) => {
                            i = cr;
                            self.data_callback(Mark::HeaderValue, i, false, data, flags_at_start)?;
                            self.on_header_end();
                            self.header_size = 0;
                            state = State::HeaderValueAlmostDone;
                        }
                        None => i = length,
                    }
                }
                State::HeaderValueAlmostDone => {
                    if c != b'\n' {
                        return Err(invalid());
                    }
                    state = State::HeaderFieldStart;
                }
                State::HeadersAlmostDone => {
                    if c != b'\n' {
                        return Err(invalid());
                    }
                    self.on_headers_finished()?;
                    state = State::PartDataStart;
                }
                State::PartDataStart => {
                    self.marks.part_data = Some(i);
                    state = State::PartData;
                    i -= 1;
                }
                State::PartData => {
                    let prev_index = index;
                    if index == 0 {
                        // The whole delimiter is usually present, and `find` beats a
                        // byte loop.
                        match find_from(data, &self.boundary, i as usize) {
                            Some(at) => {
                                index = boundary_length - 1;
                                i = at as isize + index as isize;
                                // The reference reloads the character it is now on.
                                c = data[i as usize];
                            }
                            None => {
                                // The tail may hold a delimiter prefix. The delimiter
                                // starts with CR, which an RFC boundary cannot
                                // contain, so the last CR in the candidate window is
                                // the only possible start.
                                let window = (length - boundary_length as isize + 1).max(0);
                                let start = i.max(window) as usize;
                                if let Some(k) = rfind_from(data, self.boundary[0], start)
                                    && self.boundary.starts_with(&data[k..length as usize])
                                {
                                    index = length as usize - k;
                                }
                                i = length;
                                continue;
                            }
                        }
                    }

                    if index < boundary_length {
                        if self.boundary[index] == c {
                            index += 1;
                        } else {
                            index = 0;
                        }
                    } else if index == boundary_length {
                        index += 1;
                        if c == b'\r' {
                            flags |= FLAG_PART_BOUNDARY;
                        } else if c == b'-' {
                            flags |= FLAG_LAST_BOUNDARY;
                        } else {
                            index = 0;
                        }
                    } else if index == boundary_length + 1 {
                        if flags & FLAG_PART_BOUNDARY != 0 {
                            // The next byte must be LF for this to be a delimiter.
                            if c == b'\n' {
                                flags &= !FLAG_PART_BOUNDARY;
                                self.data_callback(
                                    Mark::PartData,
                                    i - index as isize,
                                    false,
                                    data,
                                    flags_at_start,
                                )?;
                                self.on_part_end();
                                self.on_part_begin();
                                index = 0;
                                state = State::HeaderFieldStart;
                                i += 1;
                                continue;
                            }
                            index = 0;
                            flags &= !FLAG_PART_BOUNDARY;
                        } else if flags & FLAG_LAST_BOUNDARY != 0 {
                            if c == b'-' {
                                self.data_callback(
                                    Mark::PartData,
                                    i - index as isize,
                                    false,
                                    data,
                                    flags_at_start,
                                )?;
                                self.on_part_end();
                                state = State::End;
                            } else {
                                index = 0;
                            }
                        }
                    }

                    if index == 0 && prev_index > 0 {
                        // What looked like a delimiter was data after all; this
                        // character may begin a real one, so look at it again.
                        i -= 1;
                    }
                }
                State::EndBoundary => {
                    if index == boundary_length - 1 {
                        if c != b'-' {
                            return Err(invalid());
                        }
                        index += 1;
                        state = State::End;
                    }
                }
                State::End => {
                    // RFC 2046 allows a CRLF and an epilogue, and the reference
                    // discards both by leaving the loop, as Django and Werkzeug do.
                    break;
                }
            }
            i += 1;
        }

        // Flush whatever the marks still hold. A negative mark is a partial
        // delimiter match: those bytes are dropped, not emitted.
        self.data_callback(Mark::HeaderField, length, true, data, flags_at_start)?;
        self.data_callback(Mark::HeaderValue, length, true, data, flags_at_start)?;
        self.data_callback(
            Mark::PartData,
            length - index as isize,
            true,
            data,
            flags_at_start,
        )?;

        self.state = state;
        self.index = index;
        self.flags = flags;
        Ok(())
    }

    /// `BaseParser.callback(name, data, start, end)` for the three data callbacks.
    fn data_callback(
        &mut self,
        mark: Mark,
        end_i: isize,
        remaining: bool,
        data: &[u8],
        flags_at_start: u8,
    ) -> Result<(), FormError> {
        if let Some(marked) = self.marks.get(mark) {
            if end_i > marked {
                if marked >= 0 {
                    self.emit(mark, &data[marked as usize..end_i as usize])?;
                } else {
                    // Part of the data is a delimiter prefix seen in look-behind.
                    let lookbehind = (-marked) as usize;
                    if lookbehind <= self.boundary.len() {
                        let look = self.boundary.clone();
                        self.emit(mark, &look[..lookbehind])?;
                    } else if flags_at_start & FLAG_PART_BOUNDARY != 0 {
                        let mut look = self.boundary.clone();
                        look.extend_from_slice(b"\r\n");
                        self.emit(mark, &look[..lookbehind.min(look.len())])?;
                    } else if flags_at_start & FLAG_LAST_BOUNDARY != 0 {
                        let mut look = self.boundary.clone();
                        look.extend_from_slice(b"--\r\n");
                        self.emit(mark, &look[..lookbehind.min(look.len())])?;
                    }
                    if end_i > 0 {
                        self.emit(mark, &data[..end_i as usize])?;
                    }
                }
            }
            if remaining {
                self.marks.set(mark, Some(end_i - data.len() as isize));
            } else {
                self.marks.set(mark, None);
            }
        }
        Ok(())
    }

    fn emit(&mut self, mark: Mark, bytes: &[u8]) -> Result<(), FormError> {
        match mark {
            Mark::HeaderField => self.header_name.extend_from_slice(bytes),
            Mark::HeaderValue => self.header_value.extend_from_slice(bytes),
            Mark::PartData => {
                let Some(part) = self.part.as_mut() else {
                    return Ok(());
                };
                // `on_part_data` caps a *field*; a file part streams to a temp file
                // and has no limit in the parser.
                if part.is_field && part.data.len() + bytes.len() > MAX_PART_SIZE {
                    return Err(FormError(format!(
                        "Part exceeded maximum size of {}KB.",
                        MAX_PART_SIZE / 1024
                    )));
                }
                part.data.extend_from_slice(bytes);
            }
        }
        Ok(())
    }

    /// `on_part_begin`.
    fn on_part_begin(&mut self) {
        self.part = Some(Building::default());
        self.header_count = 0;
        self.header_size = 0;
        self.header_name.clear();
        self.header_value.clear();
    }

    /// `on_header_end`.
    fn on_header_end(&mut self) {
        let field = self.header_name.to_ascii_lowercase();
        if let Some(part) = self.part.as_mut() {
            if field == b"content-disposition" {
                part.content_disposition = Some(self.header_value.clone());
            }
            part.headers.push((field, self.header_value.clone()));
        }
        self.header_name.clear();
        self.header_value.clear();
    }

    /// `on_headers_finished`: read the name and filename, and pick field or file.
    ///
    /// The reference raises the missing-name error *here*, so a part with a bad
    /// `Content-Disposition` fails even when its body is truncated afterwards.
    fn on_headers_finished(&mut self) -> Result<(), FormError> {
        let Some(part) = self.part.as_ref() else {
            return Ok(());
        };
        let (_, options) =
            parse_options_header(part.content_disposition.as_deref().unwrap_or_default());
        let Some(name) = options.iter().find(|(key, _)| key == "name") else {
            return Err(FormError(MISSING_NAME.to_string()));
        };
        let name = decode_value(&name.1, &self.charset);
        let filename = options
            .iter()
            .find(|(key, _)| key == "filename")
            .map(|(_, value)| decode_value(value, &self.charset));
        if filename.is_some() {
            self.files += 1;
            if self.files > MAX_FILES {
                return Err(FormError(format!(
                    "Too many files. Maximum number of files is {MAX_FILES}."
                )));
            }
        } else {
            self.fields += 1;
            if self.fields > MAX_FIELDS {
                return Err(FormError(format!(
                    "Too many fields. Maximum number of fields is {MAX_FIELDS}."
                )));
            }
        }
        if let Some(part) = self.part.as_mut() {
            part.name = name;
            part.filename = filename;
            part.is_field = self.fields > 0 && part.filename.is_none();
        }
        Ok(())
    }

    /// `on_part_end`: publish the finished part.
    fn on_part_end(&mut self) {
        let Some(part) = self.part.take() else {
            return;
        };
        let content_type = part
            .headers
            .iter()
            .find(|(key, _)| key == b"content-type")
            .map(|(_, value)| latin1(value));
        self.form.parts.push(Part {
            name: part.name,
            filename: part.filename,
            content_type,
            data: part.data,
            charset: self.charset.clone(),
        });
    }
}

fn invalid() -> FormError {
    FormError(INVALID.to_string())
}

/// `_user_safe_decode`: the form's codec, and `latin-1` whenever that fails.
fn decode_value(bytes: &[u8], charset: &str) -> String {
    match charset {
        "utf-8" => std::str::from_utf8(bytes)
            .map(str::to_string)
            .unwrap_or_else(|_| latin1(bytes)),
        _ => latin1(bytes),
    }
}

/// `parse_options_header`, reduced to what a part's `Content-Disposition` needs.
///
/// The reference splits on `;` outside quotes (`_parseparam`), lowercases each key,
/// skips the RFC 2231 `key*` forms, strips one pair of quotes with `\\`/`\"`
/// unescaping, and drops a Windows path from `filename`. All of it happens in
/// latin-1 bytes, which is why the name and filename are decoded again with the
/// form's charset.
fn parse_options_header(value: &[u8]) -> (String, Vec<(String, Vec<u8>)>) {
    let text = latin1(value);
    if text.trim().is_empty() {
        return (String::new(), Vec::new());
    }
    if !text.contains(';') {
        return (text.trim().to_ascii_lowercase(), Vec::new());
    }
    let mut segments = split_params(&text);
    let kind = if segments.is_empty() {
        String::new()
    } else {
        segments.remove(0)
    };
    let mut options: Vec<(String, Vec<u8>)> = Vec::new();
    for segment in segments {
        // `_parseparam` already rstrips the key and lstrips the value, and then
        // strips the whole segment.
        let (key, value) = match segment.split_once('=') {
            Some((key, value)) => (
                key.trim_end().to_ascii_lowercase(),
                value.trim_start().to_string(),
            ),
            None => (String::new(), segment.clone()),
        };
        if key.is_empty() {
            continue;
        }
        if key.contains('*') {
            continue;
        }
        let mut val = value;
        if val.len() >= 2 && val.starts_with('"') && val.ends_with('"') {
            let inner = &val[1..val.len() - 1];
            val = inner.replace("\\\\", "\\").replace("\\\"", "\"");
        }
        if key == "filename" {
            // IE6 sends the full path; keep the last component.
            let bytes: Vec<char> = val.chars().collect();
            let is_path =
                bytes.get(1..3) == Some(&[':', '\\']) || bytes.get(0..2) == Some(&['\\', '\\']);
            if is_path && let Some(last) = val.rsplit('\\').next() {
                val = last.to_string();
            }
        }
        options.push((key, latin1_bytes(&val)));
    }
    (kind, options)
}

/// `email.message._parseparam`: split a header on `;` outside double quotes.
///
/// The function is vendored into python-multipart because `email`'s own version
/// would apply RFC 2231 decoding on top; this copies the vendored one, including
/// its quote counting (`"` minus `\"` in the candidate span).
fn split_params(value: &str) -> Vec<String> {
    let chars: Vec<char> = format!(";{value}").chars().collect();
    let find = |needle: char, from: usize| -> isize {
        if from > chars.len() {
            return -1;
        }
        match chars[from..].iter().position(|ch| *ch == needle) {
            Some(at) => (from + at) as isize,
            None => -1,
        }
    };
    let count = |needle: &[char], from: usize, to: usize| -> usize {
        if to <= from || from >= chars.len() {
            return 0;
        }
        let to = to.min(chars.len());
        let mut total = 0;
        let mut at = from;
        while at + needle.len() <= to {
            if chars[at..at + needle.len()] == *needle {
                total += 1;
                at += needle.len();
            } else {
                at += 1;
            }
        }
        total
    };

    let mut plist = Vec::new();
    let mut start = 0usize;
    while find(';', start) == start as isize {
        start += 1;
        let mut end = find(';', start);
        let mut ind = start;
        let mut diff: isize = 0;
        while end > 0 {
            let end_i = end as usize;
            diff += count(&['"'], ind, end_i) as isize - count(&['\\', '"'], ind, end_i) as isize;
            if diff % 2 == 0 {
                break;
            }
            ind = end_i;
            end = find(';', end_i + 1);
        }
        if end < 0 {
            end = chars.len() as isize;
        }
        let end_i = end as usize;
        let equals = {
            let mut at = start;
            let mut found: isize = -1;
            while at < end_i {
                if chars[at] == '=' {
                    found = at as isize;
                    break;
                }
                at += 1;
            }
            found
        };
        let f = if equals == -1 {
            chars[start..end_i].iter().collect::<String>()
        } else {
            let key: String = chars[start..equals as usize].iter().collect();
            let value: String = chars[equals as usize + 1..end_i].iter().collect();
            format!(
                "{}={}",
                key.trim_end().to_ascii_lowercase(),
                value.trim_start()
            )
        };
        plist.push(f.trim().to_string());
        start = end_i;
    }
    plist
}

/// `TOKEN_CHARS`: the ASCII bytes an HTTP header field name may contain.
fn is_token_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// `bytes.find(needle, from)`.
fn find_from(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(from.min(haystack.len()));
    }
    if from >= haystack.len() || needle.len() > haystack.len() - from {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|at| at + from)
}

/// `bytes.rfind(needle, from)` for a one-byte needle.
fn rfind_from(haystack: &[u8], needle: u8, from: usize) -> Option<usize> {
    if from >= haystack.len() {
        return None;
    }
    haystack[from..]
        .iter()
        .rposition(|byte| *byte == needle)
        .map(|at| at + from)
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: &str = "----stt2lrcHttpBoundary";

    fn parse_body(body: &[u8]) -> Result<Form, FormError> {
        parse(body, B)
    }

    fn part(name: &str, data: &str, filename: Option<&str>, content_type: Option<&str>) -> String {
        let mut out = format!("--{B}\r\nContent-Disposition: form-data; name=\"{name}\"");
        if let Some(filename) = filename {
            out += &format!("; filename=\"{filename}\"");
        }
        out += "\r\n";
        if let Some(content_type) = content_type {
            out += &format!("Content-Type: {content_type}\r\n");
        }
        out += &format!("\r\n{data}\r\n");
        out
    }

    fn close() -> String {
        format!("--{B}--\r\n")
    }

    /// The five classifications the recording pins, each with its own message.
    #[test]
    fn the_recorded_failures_are_told_apart() {
        // Valid empty forms: the endpoint's own "no file was sent".
        assert_eq!(
            parse_body(b"")
                .expect("an empty body is a form")
                .parts
                .len(),
            0
        );
        assert_eq!(
            parse_body(close().as_bytes())
                .expect("a closing boundary alone")
                .parts
                .len(),
            0
        );
        // Raw text under a multipart Content-Type is a parse error.
        assert_eq!(
            parse_body("naïve café 👍🏽\nsecond line\n".as_bytes())
                .expect_err("preamble")
                .0,
            "Invalid multipart data."
        );
        assert_eq!(
            parse_body(b"  spaced   out  \n\n").expect_err("preamble").0,
            "Invalid multipart data."
        );
        assert_eq!(
            parse_body(b"--\r\n").expect_err("single dash").0,
            "Invalid multipart data."
        );
        // A part with no Content-Disposition.
        assert_eq!(
            parse_body(format!("--{B}\r\nX-Foo: 1\r\n\r\nx\r\n{}", close()).as_bytes())
                .expect_err("no disposition")
                .0,
            "The Content-Disposition header field \"name\" must be provided."
        );
    }

    /// A part needs the boundary line that follows it; a truncated tail has none,
    /// so the reference emits nothing at all.
    #[test]
    fn a_truncated_tail_emits_no_part() {
        for body in [
            // data, then end of body: the trailing CRLF is held as a prefix.
            part("language", "fr", None, None),
            // data, then a delimiter with no CRLF after it.
            format!("{}--{B}", part("language", "fr", None, None)),
            // headers but no data, then nothing.
            format!("--{B}\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\n"),
            // headers only, no blank line.
            format!("--{B}\r\nContent-Disposition: form-data; name=\"a\"\r\n"),
        ] {
            assert!(
                parse_body(body.as_bytes())
                    .expect("no error")
                    .parts
                    .is_empty(),
                "{body:?}"
            );
        }
        // With CRLF after the delimiter, the part is complete.
        let body = format!("{}--{B}\r\n", part("language", "fr", None, None));
        assert_eq!(
            parse_body(body.as_bytes()).expect("valid").text("language"),
            Some("fr".to_string())
        );
    }

    /// One dash after the boundary line is data, not a failed close.
    #[test]
    fn one_dash_after_the_boundary_is_data() {
        let body = format!("{}-{B}--\r\n{}", part("a", "PAYLOAD", None, None), close());
        // `-B--` is not `--B`, so it stays in the field's data.
        let form = parse_body(body.as_bytes()).expect("valid");
        assert_eq!(form.text("a"), Some(format!("PAYLOAD\r\n-{B}--")));
    }

    /// `--boundaryjunk` is not a delimiter either, so it stays in the data.
    #[test]
    fn boundary_text_without_its_crlf_is_data() {
        let body = format!(
            "{}--{B}junk\r\n{}",
            part("a", "PAYLOAD", None, None),
            close()
        );
        let form = parse_body(body.as_bytes()).expect("valid");
        assert_eq!(form.text("a"), Some(format!("PAYLOAD\r\n--{B}junk")));
    }

    /// `--boundary--junk` closes the body: the epilogue is discarded.
    #[test]
    fn junk_after_the_closing_boundary_is_discarded() {
        let body = format!("{}--{B}--junk\r\n", part("a", "PAYLOAD", None, None));
        assert_eq!(
            parse_body(body.as_bytes()).expect("valid").text("a"),
            Some("PAYLOAD".to_string())
        );
    }

    /// A preamble must be newlines only.
    #[test]
    fn leading_newlines_are_a_preamble_and_a_text_preamble_is_an_error() {
        let body = format!("\r\n\r\n{}{}", part("a", "1", None, None), close());
        assert_eq!(
            parse_body(body.as_bytes()).expect("valid").text("a"),
            Some("1".to_string())
        );
        let body = format!("junk\r\n{}{}", part("a", "1", None, None), close());
        assert_eq!(
            parse_body(body.as_bytes()).expect_err("text preamble").0,
            "Invalid multipart data."
        );
    }

    #[test]
    fn files_and_fields_are_kept_in_order_with_their_names() {
        let body = format!(
            "{}{}{}",
            part(
                "lyrics",
                "[00:01.00]a\n",
                Some("song.lrc"),
                Some("text/plain")
            ),
            part("mode", "romaji", None, None),
            close(),
        );
        let form = parse_body(body.as_bytes()).expect("valid");
        assert_eq!(form.parts.len(), 2);
        let file = form.file("lyrics").expect("the file part");
        assert_eq!(file.filename.as_deref(), Some("song.lrc"));
        assert_eq!(file.data, b"[00:01.00]a\n");
        assert_eq!(file.content_type.as_deref(), Some("text/plain"));
        assert_eq!(form.text("mode").as_deref(), Some("romaji"));
        // A file part is not a text field, and a text part is not a file.
        assert_eq!(form.text("lyrics"), None);
        assert!(form.file("mode").is_none());
    }

    #[test]
    fn an_empty_filename_is_a_file_part_that_reads_as_absent() {
        let body = part("audio", "", Some(""), None) + &close();
        let form = parse_body(body.as_bytes()).expect("valid");
        // The part is parsed, but `_is_empty_file_input` drops it, so `api.py` sees
        // no file and reports `no file was sent`.
        assert!(form.part("audio").is_some());
        assert!(form.file("audio").is_none());
        // A filename-less file with data is not empty: it is a real upload whose
        // suffix is `""`, which the audio check turns into a 400.
        let data = part("audio", "xyz", Some(""), None) + &close();
        let form = parse_body(data.as_bytes()).expect("valid");
        assert!(form.file("audio").is_some());
    }

    /// The last part under a name wins even when the two are different kinds.
    #[test]
    fn the_last_part_wins_across_kinds() {
        let audio_after_text = format!(
            "{}{}{}",
            part("audio", "xyz", Some("song.mp3"), None),
            part("audio", "text", None, None),
            close(),
        );
        let form = parse_body(audio_after_text.as_bytes()).expect("valid");
        assert!(form.file("audio").is_none(), "the field is last");
        assert_eq!(form.text("audio").as_deref(), Some("text"));

        let text_before_file = format!(
            "{}{}{}",
            part("audio", "text", None, None),
            part("audio", "xyz", Some("song.mp3"), None),
            close(),
        );
        let form = parse_body(text_before_file.as_bytes()).expect("valid");
        assert_eq!(form.text("audio"), None, "the file is last");
        let file = form.file("audio").expect("the file");
        assert_eq!(file.filename.as_deref(), Some("song.mp3"));
    }

    #[test]
    fn a_repeated_field_takes_the_last_value() {
        let body = format!(
            "{}{}{}",
            part("language", "fr", None, None),
            part("language", "ja", None, None),
            close(),
        );
        let form = parse_body(body.as_bytes()).expect("valid");
        assert_eq!(form.text("language").as_deref(), Some("ja"));
    }

    #[test]
    fn the_boundary_parameter_is_unquoted_and_required() {
        assert_eq!(
            boundary_of("multipart/form-data; boundary=----stt2lrcHttpBoundary").unwrap(),
            "----stt2lrcHttpBoundary"
        );
        assert_eq!(
            boundary_of("multipart/form-data; boundary=\"----stt2lrcHttpBoundary\"").unwrap(),
            "----stt2lrcHttpBoundary"
        );
        assert_eq!(
            boundary_of("multipart/form-data").unwrap_err().0,
            "Missing boundary in multipart."
        );
        assert_eq!(
            boundary_of("application/x-www-form-urlencoded")
                .unwrap_err()
                .0,
            "Missing boundary in multipart."
        );
    }

    /// A boundary-like run inside the data is data, not a delimiter: only
    /// `CRLF--boundary` ends a part.
    #[test]
    fn a_boundary_prefix_inside_the_data_is_kept() {
        let body = part("a", "x----stt", None, None) + &close();
        let form = parse_body(body.as_bytes()).expect("valid");
        assert_eq!(form.text("a").as_deref(), Some("x----stt"));
    }

    /// Field text is decoded with the *form's* charset, not the part's, and an
    /// unknown charset falls back to latin-1.
    #[test]
    fn a_fields_charset_comes_from_the_form() {
        let body = format!(
            "--{B}\r\nContent-Disposition: form-data; name=\"a\"\r\nContent-Type: text/plain; charset=latin-1\r\n\r\né\r\n{}",
            close()
        );
        assert_eq!(
            parse(body.as_bytes(), B).expect("valid").text("a"),
            Some("é".to_string()),
            "the part's own charset is ignored; the default utf-8 decodes it"
        );

        let body = format!(
            "--{B}\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\né\r\n{}",
            close()
        );
        assert_eq!(
            parse_with_charset(body.as_bytes(), B, "latin-1")
                .expect("valid")
                .text("a"),
            Some("Ã©".to_string()),
            "a latin-1 form reads UTF-8 bytes as two characters"
        );
        assert_eq!(
            parse_with_charset(body.as_bytes(), B, "not-a-charset")
                .expect("valid")
                .text("a"),
            Some("Ã©".to_string()),
            "an unknown charset is latin-1"
        );
    }

    /// A header name has to be an HTTP token; anything else is a parse failure.
    #[test]
    fn a_header_name_with_a_space_is_a_failure() {
        let body = format!("--{B}\r\nX Foo: 1\r\n\r\nx\r\n{}", close());
        assert_eq!(
            parse_body(body.as_bytes()).expect_err("bad name").0,
            "Invalid multipart data."
        );
    }

    /// A truncated header block is not an error: the reference ends the parse with
    /// fewer parts, and the endpoint's own "no file was sent" is what follows.
    #[test]
    fn a_truncated_header_block_ends_the_parse_quietly() {
        for body in [
            format!("--{B}\r\nContent-Disposition: form-data; name=\"a\"\r\n"),
            format!("--{B}\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\n"),
            format!("--{B}"),
            format!("--{B}-"),
        ] {
            assert!(
                parse_body(body.as_bytes())
                    .expect("no error")
                    .parts
                    .is_empty(),
                "{body:?}"
            );
        }
    }

    /// An empty form and a closing boundary alone are valid; a bare `--` preamble
    /// is the one short shape that is an error.
    #[test]
    fn an_empty_form_is_valid_and_a_bare_dash_is_not() {
        assert_eq!(parse_body(b"").expect("empty").parts.len(), 0);
        assert_eq!(
            parse_body(close().as_bytes()).expect("close").parts.len(),
            0
        );
        assert_eq!(
            parse_body(b"--\r\n").expect_err("bare --").0,
            "Invalid multipart data."
        );
    }

    /// The 413's two halves: a file part over the cap is named, and the refusal
    /// arrives before the body has all been handed over.
    #[test]
    fn a_file_over_the_cap_is_refused_by_name_as_it_arrives() {
        let body = format!(
            "{}{}{}",
            part("audio", "0123456789", Some("song.mp3"), None),
            part("language", "ja", None, None),
            close()
        );
        let mut decoder = Decoder::new(B, "utf-8", 5, 1 << 20).expect("decoder");
        // One byte at a time: the refusal must come from the frame that crosses
        // the cap, not from the finished form.
        let mut refused = None;
        for (at, byte) in body.as_bytes().iter().enumerate() {
            if let Err(error) = decoder.write(&[*byte]) {
                refused = Some((at, error));
                break;
            }
        }
        let (at, error) = refused.expect("the cap trips");
        assert_eq!(
            error,
            Error::TooLarge(TooLarge("song.mp3 is over 0 MB".to_string()))
        );
        assert!(at < body.len() - 1, "refused only at the very end");
    }

    /// A body of many small parts trips the total cap, and names the largest part
    /// seen rather than nothing.
    #[test]
    fn a_body_over_the_total_cap_names_the_largest_part() {
        let body = format!(
            "{}{}{}",
            part("audio", "abc", Some("song.mp3"), None),
            part("language", "ja", None, None),
            close()
        );
        let mut decoder = Decoder::new(B, "utf-8", 1 << 20, body.len() as u64 - 1).expect("ok");
        // Fed whole, the cap is measured before the parse, so the closing boundary
        // has not been seen and the part is still open: still named.
        let error = decoder.write(body.as_bytes()).expect_err("over total");
        assert!(
            matches!(&error, Error::TooLarge(TooLarge(message)) if message.contains("song.mp3")),
            "{error:?}"
        );
    }
}
