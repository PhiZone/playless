//! Strict RFC 8259 JSON parser that rejects duplicate object keys, non-finite numbers,
//! and preserves exact integer vs floating-point distinction with JSON Pointer diagnostics.

use std::collections::HashMap;
use std::fmt;

/// Maximum exact safe integer magnitude: 2^53 - 1.
pub const SAFE_INT_MAX: i64 = (1_i64 << 53) - 1;
pub const SAFE_INT_MIN: i64 = -SAFE_INT_MAX;

/// Strict JSON value preserving key order and exact integer vs float distinction.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(JsonObject),
}

/// Ordered JSON object with O(1) lookup and guaranteed unique keys.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JsonObject {
    entries: Vec<(String, JsonValue)>,
    index: HashMap<String, usize>,
}

impl JsonObject {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_unique(&mut self, key: String, value: JsonValue) -> Result<(), String> {
        if self.index.contains_key(&key) {
            return Err(key);
        }
        let idx = self.entries.len();
        self.index.insert(key.clone(), idx);
        self.entries.push((key, value));
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.index.get(key).map(|&idx| &self.entries[idx].1)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &JsonValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(obj) => Some(obj),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_exact_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    pub fn to_serde_value(&self) -> serde_json::Value {
        match self {
            Self::Null => serde_json::Value::Null,
            Self::Bool(b) => serde_json::Value::Bool(*b),
            Self::Int(n) => serde_json::Value::Number((*n).into()),
            Self::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            Self::String(s) => serde_json::Value::String(s.clone()),
            Self::Array(arr) => {
                serde_json::Value::Array(arr.iter().map(Self::to_serde_value).collect())
            }
            Self::Object(obj) => {
                let mut map = serde_json::Map::with_capacity(obj.len());
                for (k, v) in obj.iter() {
                    map.insert(k.to_string(), v.to_serde_value());
                }
                serde_json::Value::Object(map)
            }
        }
    }

    pub fn from_serde_value(value: &serde_json::Value) -> Result<Self, String> {
        match value {
            serde_json::Value::Null => Ok(Self::Null),
            serde_json::Value::Bool(b) => Ok(Self::Bool(*b)),
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Ok(Self::Int(i))
                } else if let Some(u) = n.as_u64() {
                    if let Ok(i) = i64::try_from(u) {
                        Ok(Self::Int(i))
                    } else {
                        Ok(Self::Float(u as f64))
                    }
                } else if let Some(f) = n.as_f64() {
                    if f.is_finite() {
                        Ok(Self::Float(f))
                    } else {
                        Err("non-finite number".to_string())
                    }
                } else {
                    Err("unsupported JSON number".to_string())
                }
            }
            serde_json::Value::String(s) => Ok(Self::String(s.clone())),
            serde_json::Value::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(Self::from_serde_value(item)?);
                }
                Ok(Self::Array(out))
            }
            serde_json::Value::Object(map) => {
                let mut obj = JsonObject::new();
                for (k, v) in map {
                    obj.insert_unique(k.clone(), Self::from_serde_value(v)?)
                        .map_err(|dup| format!("duplicate key `{dup}`"))?;
                }
                Ok(Self::Object(obj))
            }
        }
    }

    pub fn as_safe_i64(&self) -> Option<i64> {
        self.as_exact_i64()
            .filter(|&n| (SAFE_INT_MIN..=SAFE_INT_MAX).contains(&n))
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Int(n) => Some(n as f64),
            Self::Float(f) if f.is_finite() => Some(f),
            _ => None,
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "boolean",
            Self::Int(_) => "integer",
            Self::Float(_) => "number",
            Self::String(_) => "string",
            Self::Array(_) => "array",
            Self::Object(_) => "object",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonParseError {
    pub pointer: String,
    pub byte_offset: usize,
    pub message: String,
}

impl fmt::Display for JsonParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.pointer.is_empty() {
            write!(
                f,
                "JSON error at byte {}: {}",
                self.byte_offset, self.message
            )
        } else {
            write!(
                f,
                "JSON error at `{}` (byte {}): {}",
                self.pointer, self.byte_offset, self.message
            )
        }
    }
}

impl std::error::Error for JsonParseError {}

pub fn escape_pointer_token(token: &str) -> String {
    if !token.contains('~') && !token.contains('/') {
        return token.to_string();
    }
    let mut out = String::with_capacity(token.len() + 4);
    for ch in token.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            c => out.push(c),
        }
    }
    out
}

pub fn join_pointer(base: &str, token: &str) -> String {
    let escaped = escape_pointer_token(token);
    if base.is_empty() {
        format!("/{escaped}")
    } else {
        format!("{base}/{escaped}")
    }
}

pub fn join_pointer_index(base: &str, index: usize) -> String {
    if base.is_empty() {
        format!("/{index}")
    } else {
        format!("{base}/{index}")
    }
}

const MAX_DEPTH: usize = 128;

pub fn parse_strict_json(src: &str) -> Result<JsonValue, JsonParseError> {
    let stripped = src.strip_prefix('\u{FEFF}').unwrap_or(src);
    let mut parser = Parser {
        bytes: stripped.as_bytes(),
        src: stripped,
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value("", 0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("", "unexpected trailing characters after JSON document"));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, pointer: &str, message: impl Into<String>) -> JsonParseError {
        JsonParseError {
            pointer: pointer.to_string(),
            byte_offset: self.pos,
            message: message.into(),
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, pointer: &str, depth: usize) -> Result<JsonValue, JsonParseError> {
        if depth > MAX_DEPTH {
            return Err(self.err(pointer, "JSON nesting exceeds maximum allowed depth"));
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.err(pointer, "unexpected end of JSON input"));
        };
        match b {
            b'{' => self.parse_object(pointer, depth + 1),
            b'[' => self.parse_array(pointer, depth + 1),
            b'"' => self.parse_string(pointer).map(JsonValue::String),
            b't' => self.parse_literal(pointer, b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(pointer, b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(pointer, b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(pointer),
            _ => Err(self.err(pointer, format!("unexpected byte 0x{b:02X}"))),
        }
    }

    fn parse_literal(
        &mut self,
        pointer: &str,
        lit: &[u8],
        val: JsonValue,
    ) -> Result<JsonValue, JsonParseError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err(
                pointer,
                format!("expected literal `{}`", String::from_utf8_lossy(lit)),
            ))
        }
    }

    fn parse_object(&mut self, pointer: &str, depth: usize) -> Result<JsonValue, JsonParseError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut obj = JsonObject::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(obj));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err(pointer, "expected string key in object"));
            }
            let key_pos = self.pos;
            let key = self.parse_string(pointer)?;
            let child_ptr = join_pointer(pointer, &key);
            if obj.contains_key(&key) {
                return Err(JsonParseError {
                    pointer: child_ptr,
                    byte_offset: key_pos,
                    message: format!("duplicate object key `{key}`"),
                });
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err(&child_ptr, "expected `:` after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(&child_ptr, depth)?;
            let _ = obj.insert_unique(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err(pointer, "expected `,` or `}` in object")),
            }
        }
        Ok(JsonValue::Object(obj))
    }

    fn parse_array(&mut self, pointer: &str, depth: usize) -> Result<JsonValue, JsonParseError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            let child_ptr = join_pointer_index(pointer, arr.len());
            let val = self.parse_value(&child_ptr, depth)?;
            arr.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err(pointer, "expected `,` or `]` in array")),
            }
        }
        Ok(JsonValue::Array(arr))
    }

    fn parse_string(&mut self, pointer: &str) -> Result<String, JsonParseError> {
        self.pos += 1; // '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(self.err(pointer, "unterminated string escape"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4(pointer)?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate must be followed by \uXXXX low surrogate.
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(self.err(pointer, "unpaired high UTF-16 surrogate"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4(pointer)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err(pointer, "invalid low UTF-16 surrogate"));
                            }
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.err(pointer, "invalid Unicode scalar value"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err(pointer, "unpaired low UTF-16 surrogate"));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| self.err(pointer, "invalid Unicode escape"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err(pointer, "invalid string escape sequence")),
                }
                chunk_start = self.pos;
                continue;
            }
            if b < 0x20 {
                return Err(self.err(pointer, "unescaped control character in JSON string"));
            }
            self.pos += 1;
        }
        Err(self.err(pointer, "unterminated JSON string"))
    }

    fn parse_hex4(&mut self, pointer: &str) -> Result<u16, JsonParseError> {
        let Some(slice) = self.src.get(self.pos..self.pos + 4) else {
            return Err(self.err(pointer, "incomplete \\uXXXX escape"));
        };
        let val = u16::from_str_radix(slice, 16)
            .map_err(|_| self.err(pointer, "invalid hex digits in \\uXXXX escape"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self, pointer: &str) -> Result<JsonValue, JsonParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err(pointer, "leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err(pointer, "invalid number syntax")),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err(pointer, "expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err(pointer, "expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let token = &self.src[start..self.pos];
        if !is_float {
            if let Ok(n) = token.parse::<i64>() {
                return Ok(JsonValue::Int(n));
            }
            // Fall back to float only if out of i64 range, checking finiteness.
            let f = token
                .parse::<f64>()
                .map_err(|_| self.err(pointer, "invalid number"))?;
            if !f.is_finite() {
                return Err(self.err(pointer, "non-finite number overflow"));
            }
            return Ok(JsonValue::Float(f));
        }

        let f = token
            .parse::<f64>()
            .map_err(|_| self.err(pointer, "invalid floating-point number"))?;
        if !f.is_finite() {
            return Err(self.err(pointer, "non-finite number overflow"));
        }
        Ok(JsonValue::Float(f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_duplicate_keys_with_pointer() {
        let err = parse_strict_json(r#"{"a": 1, "b": {"x": 2, "x": 3}}"#).unwrap_err();
        assert_eq!(err.pointer, "/b/x");
        assert!(err.message.contains("duplicate"));
    }

    #[test]
    fn distinguishes_int_and_float_and_rejects_overflow() {
        let v = parse_strict_json(r#"[4, 4.0, -0, 1e2]"#).unwrap();
        let arr = v.as_array().unwrap();
        assert_eq!(arr[0], JsonValue::Int(4));
        assert_eq!(arr[1], JsonValue::Float(4.0));
        assert_eq!(arr[2], JsonValue::Int(0));
        assert_eq!(arr[3], JsonValue::Float(100.0));
        assert!(parse_strict_json("1e400").is_err());
    }
}
