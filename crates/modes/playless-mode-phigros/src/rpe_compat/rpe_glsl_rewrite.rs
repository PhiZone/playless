use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Piece {
    Ident(String),
    Punct(char),
    Trivia(String),
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn tokenize(src: &str) -> Vec<Piece> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            let start = i;
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            out.push(Piece::Trivia(chars[start..i].iter().collect()));
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            let start = i;
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
            out.push(Piece::Trivia(chars[start..i].iter().collect()));
            continue;
        }
        if c.is_whitespace() {
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            out.push(Piece::Trivia(chars[start..i].iter().collect()));
            continue;
        }
        // Preserve preprocessor directives verbatim.
        if c == '#' && (i == 0 || chars[i - 1] == '\n') {
            let start = i;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            out.push(Piece::Trivia(chars[start..i].iter().collect()));
            continue;
        }
        if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_cont(chars[i]) {
                i += 1;
            }
            out.push(Piece::Ident(chars[start..i].iter().collect()));
            continue;
        }
        if "(){}[];,=+-*/%<>!&|^~.:?".contains(c) {
            out.push(Piece::Punct(c));
            i += 1;
            continue;
        }
        // Numbers and other literal characters: keep as opaque trivia.
        let start = i;
        i += 1;
        while i < chars.len()
            && !chars[i].is_whitespace()
            && !is_ident_start(chars[i])
            && !"(){}[];,=+-*/%<>!&|^~.:?".contains(chars[i])
            && !(chars[i] == '/'
                && i + 1 < chars.len()
                && (chars[i + 1] == '/' || chars[i + 1] == '*'))
        {
            i += 1;
        }
        out.push(Piece::Trivia(chars[start..i].iter().collect()));
    }
    out
}

fn next_code(tokens: &[Piece], mut i: usize) -> Option<usize> {
    while i < tokens.len() {
        if !matches!(tokens[i], Piece::Trivia(_)) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn is_type_ident(s: &str) -> bool {
    matches!(
        s,
        "void"
            | "bool"
            | "int"
            | "uint"
            | "float"
            | "double"
            | "vec2"
            | "vec3"
            | "vec4"
            | "ivec2"
            | "ivec3"
            | "ivec4"
            | "uvec2"
            | "uvec3"
            | "uvec4"
            | "bvec2"
            | "bvec3"
            | "bvec4"
            | "mat2"
            | "mat3"
            | "mat4"
            | "mat2x2"
            | "mat2x3"
            | "mat2x4"
            | "mat3x2"
            | "mat3x3"
            | "mat3x4"
            | "mat4x2"
            | "mat4x3"
            | "mat4x4"
            | "sampler2D"
            | "sampler3D"
            | "samplerCube"
    )
}

fn is_qualifier(s: &str) -> bool {
    matches!(
        s,
        "const"
            | "in"
            | "out"
            | "inout"
            | "highp"
            | "mediump"
            | "lowp"
            | "flat"
            | "smooth"
            | "centroid"
    )
}

fn is_glsl450_reserved_ident(s: &str) -> bool {
    matches!(
        s,
        "sample"
            | "filter"
            | "common"
            | "partition"
            | "active"
            | "asm"
            | "class"
            | "union"
            | "enum"
            | "typedef"
            | "template"
            | "this"
            | "resource"
            | "goto"
            | "inline"
            | "noinline"
            | "public"
            | "static"
            | "extern"
            | "external"
            | "interface"
            | "long"
            | "short"
            | "half"
            | "fixed"
            | "unsigned"
            | "superp"
            | "input"
            | "output"
            | "hvec2"
            | "hvec3"
            | "hvec4"
            | "dvec2"
            | "dvec3"
            | "dvec4"
            | "fvec2"
            | "fvec3"
            | "fvec4"
            | "sampler3DRect"
            | "cast"
            | "namespace"
            | "using"
    )
}

fn is_control_keyword(s: &str) -> bool {
    matches!(
        s,
        "if" | "else"
            | "for"
            | "while"
            | "do"
            | "switch"
            | "case"
            | "return"
            | "discard"
            | "break"
            | "continue"
    )
}

/// Parses a function parameter list starting just after `(`.
/// Returns `Some((close_paren_index, params))` when the contents look like a
/// declaration parameter list (including empty/`void`), otherwise `None`.
fn parse_param_list(
    tokens: &mut [Piece],
    open: usize,
    uniform_names: &HashSet<String>,
    counter: &mut usize,
) -> Option<(usize, Vec<(String, String)>)> {
    // Collect tokens until matching ')' at depth 0.
    let mut depth = 0i32;
    let mut close = None;
    let mut i = open + 1;
    while i < tokens.len() {
        if let Piece::Punct(c) = tokens[i] {
            match c {
                '(' => depth += 1,
                ')' => {
                    if depth == 0 {
                        close = Some(i);
                        break;
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    let close = close?;
    if !tokens[open + 1..close]
        .iter()
        .any(|t| !matches!(t, Piece::Trivia(_)))
    {
        return Some((close, Vec::new()));
    }

    // Split into top-level comma-separated segments.
    let mut segments: Vec<Vec<usize>> = vec![Vec::new()];
    let mut paren_depth = 0i32;
    for (idx, piece) in tokens.iter().enumerate().take(close).skip(open + 1) {
        match piece {
            Piece::Trivia(_) => {}
            Piece::Punct('(') => {
                paren_depth += 1;
                segments.last_mut().unwrap().push(idx);
            }
            Piece::Punct(')') => {
                paren_depth -= 1;
                segments.last_mut().unwrap().push(idx);
            }
            Piece::Punct(',') if paren_depth == 0 => segments.push(Vec::new()),
            _ => segments.last_mut().unwrap().push(idx),
        }
    }

    let mut parsed: Vec<(usize, String)> = Vec::new();
    let mut saw_void_only = false;
    for seg in &segments {
        let code: Vec<usize> = seg
            .iter()
            .copied()
            .filter(|&idx| !matches!(tokens[idx], Piece::Trivia(_)))
            .collect();
        if code.len() == 1
            && let Piece::Ident(name) = &tokens[code[0]]
            && name == "void"
        {
            saw_void_only = true;
            continue;
        }
        // Parameter form: optional qualifiers + type + name (+ optional array suffix).
        let mut pos = 0usize;
        while pos < code.len()
            && let Piece::Ident(name) = &tokens[code[pos]]
            && is_qualifier(name)
        {
            pos += 1;
        }
        if pos + 2 > code.len() {
            return None;
        }
        if !matches!(&tokens[code[pos]], Piece::Ident(_)) {
            return None;
        }
        let name = match &tokens[code[pos + 1]] {
            Piece::Ident(name) => name.clone(),
            _ => return None,
        };
        // Reject expression-like leftovers (e.g. function call / initializer).
        let rest = &code[pos + 2..];
        let rest_ok = rest.is_empty()
            || (rest.len() == 2
                && matches!(&tokens[rest[0]], Piece::Punct('['))
                && matches!(&tokens[rest[1]], Piece::Punct(']')))
            || matches!(&tokens[rest[0]], Piece::Punct('['));
        if !rest_ok {
            // Allow trailing array brackets with a size expression.
            let starts_bracket = matches!(&tokens[rest[0]], Piece::Punct('['));
            if !starts_bracket {
                return None;
            }
        }
        parsed.push((code[pos + 1], name));
    }
    if saw_void_only && parsed.is_empty() {
        return Some((close, Vec::new()));
    }

    let mut renames = Vec::new();
    for (tok_idx, name) in parsed {
        if is_glsl450_reserved_ident(&name) {
            // Reserved words are renamed globally, no scope entry needed.
            tokens[tok_idx] = Piece::Ident(format!("_playless_kw_{name}"));
            continue;
        }
        if uniform_names.contains(&name) {
            *counter += 1;
            let new_name = format!("_playless_arg_{counter}_{name}");
            tokens[tok_idx] = Piece::Ident(new_name.clone());
            renames.push((name, new_name));
        }
    }
    Some((close, renames))
}

/// Rewrites identifiers that would collide with the uniform macros (`#define name ...`)
/// inside shadowing declarations (function parameters / local variables), and renames
/// identifiers that are reserved keywords in GLSL 450 even if legal in GLSL ES 100.
pub(crate) fn rewrite_glsl_identifiers(src: &str, uniform_names: &HashSet<String>) -> String {
    let mut tokens = tokenize(src);
    let mut scopes: Vec<HashMap<String, String>> = vec![HashMap::new()];
    let mut pending_params: Vec<(String, String)> = Vec::new();
    let mut counter = 0usize;

    let mut i = 0usize;
    while i < tokens.len() {
        match tokens[i].clone() {
            Piece::Punct('{') => {
                let mut scope = HashMap::new();
                for (orig, renamed) in pending_params.drain(..) {
                    scope.insert(orig, renamed);
                }
                scopes.push(scope);
                i += 1;
            }
            Piece::Punct('}') => {
                if scopes.len() > 1 {
                    scopes.pop();
                }
                pending_params.clear();
                i += 1;
            }
            Piece::Punct(';') => {
                pending_params.clear();
                i += 1;
            }
            Piece::Punct('(') => {
                // Try parsing as a function parameter list.
                if let Some((close, params)) =
                    parse_param_list(&mut tokens, i, uniform_names, &mut counter)
                {
                    pending_params = params;
                    i = close + 1;
                } else {
                    i += 1;
                }
            }
            Piece::Ident(name) => {
                // Local variable declaration: `<type> <ident>` (not a function definition/call).
                if is_type_ident(&name)
                    && let Some(next_idx) = next_code(&tokens, i + 1)
                    && let Piece::Ident(var_name) = tokens[next_idx].clone()
                    && !is_control_keyword(&var_name)
                {
                    let after = next_code(&tokens, next_idx + 1);
                    let is_function_name =
                        after.is_some_and(|idx| matches!(tokens[idx], Piece::Punct('(')));
                    if !is_function_name && uniform_names.contains(&var_name) {
                        counter += 1;
                        let renamed = format!("_playless_local_{counter}_{var_name}");
                        tokens[next_idx] = Piece::Ident(renamed.clone());
                        if let Some(scope) = scopes.last_mut() {
                            scope.insert(var_name, renamed);
                        }
                    }
                }
                // Resolve identifier through scopes; rename GLSL 450 reserved keywords.
                let resolved = scopes
                    .iter()
                    .rev()
                    .find_map(|scope| scope.get(&name).cloned())
                    .unwrap_or_else(|| {
                        if is_glsl450_reserved_ident(&name) {
                            format!("_playless_kw_{name}")
                        } else {
                            name.clone()
                        }
                    });
                if resolved != name {
                    tokens[i] = Piece::Ident(resolved);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }

    let mut out = String::with_capacity(src.len() + 64);
    for piece in tokens {
        match piece {
            Piece::Ident(s) | Piece::Trivia(s) => out.push_str(&s),
            Piece::Punct(c) => out.push(c),
        }
    }
    out
}
