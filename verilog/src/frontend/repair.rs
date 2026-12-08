//! Repairs of the source text where `sv-parser` cannot parse it: insertions
//! that make the text parse with the meaning it has for the tools that
//! accept it, each recorded so that positions can be given in the text as
//! written.
//!
//! - `sv-parser` reads `output logic [3:0] q = 4'b0;` in the body of a
//!   non-ANSI module as a net port (`output` with a net port type), which
//!   cannot have a value, and fails at `=`: the grammar of IEEE 1800 is
//!   ambiguous here, and such a port is a variable (§23.2.2.3). Inserting
//!   `var` (`output var logic [3:0] q = 4'b0;`) says so; the meaning does
//!   not change, so no warning is given.
//! - An instance without a name, `m (…);`, is outside IEEE 1800 (only gate
//!   primitives may be unnamed), but Quartus accepts it. It is given the
//!   name of its module (`m m (…);`; `m_2`, `m_3`, … for further unnamed
//!   instances of `m` in the design), with a warning.

use crate::ast::Span;

/// An insertion into the source text: `len` bytes at the position `at` of
/// the repaired text (they lie on one line).
#[derive(Clone, Copy, Debug)]
pub(super) struct Insertion {
    pub(super) at: Span,
    pub(super) len: usize,
}

/// A repair of the text: the byte offset and the text to insert there,
/// and the warning to give, if any (at the position in the repaired text).
pub(super) struct Repair {
    pub(super) offset: usize,
    pub(super) text: String,
    pub(super) warning: Option<(usize, String)>,
}

/// The position of `span` of the repaired text in the text as written,
/// with the `insertions` in the order they were made. A position inside an
/// inserted text is that of the insertion.
pub(super) fn unshift(insertions: &[Insertion], span: Span) -> Span {
    let mut span = span;
    for i in insertions.iter().rev() {
        if span.line != i.at.line || span.col < i.at.col {
            continue;
        }
        span.col = if span.col < i.at.col + i.len {
            i.at.col
        } else {
            span.col - i.len
        };
    }
    span
}

/// Whether `c` may occur in a simple identifier.
fn ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'$'
}

/// The offset of the start of the module item containing `offset`: after
/// the last `;` before it, after white space and comments.
fn item_start(text: &str, offset: usize) -> usize {
    let bytes = text.as_bytes();
    let mut k = text[..offset.min(text.len())]
        .rfind(';')
        .map_or(0, |k| k + 1);
    loop {
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if text[k..].starts_with("//") {
            k = text[k..].find('\n').map_or(text.len(), |n| k + n);
        } else if text[k..].starts_with("/*") {
            k = text[k + 2..]
                .find("*/")
                .map_or(text.len(), |n| k + 2 + n + 2);
        } else {
            return k;
        }
    }
}

/// The identifier starting at `k`, if one does.
fn identifier_at(text: &str, k: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if k >= bytes.len() || !(bytes[k].is_ascii_alphabetic() || bytes[k] == b'_') {
        return None;
    }
    let end = (k..bytes.len())
        .find(|&j| !ident_char(bytes[j]))
        .unwrap_or(bytes.len());
    Some(&text[k..end])
}

/// Whether the text declares a module `name`.
pub(super) fn declares_module(text: &str, name: &str) -> bool {
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(k) = text[from..].find("module") {
        let k = from + k;
        from = k + 6;
        if k > 0 && ident_char(bytes[k - 1]) {
            continue;
        }
        let rest = &text[k + 6..];
        let trimmed = rest.trim_start();
        if trimmed.len() == rest.len() {
            continue;
        }
        if identifier_at(trimmed, 0) == Some(name) {
            return true;
        }
    }
    false
}

/// The repair of the text for a syntax error at `offset`, if one applies;
/// `named` counts the unnamed instances named so far, by module.
pub(super) fn repair(
    text: &str,
    offset: usize,
    named: &mut std::collections::BTreeMap<String, usize>,
) -> Option<Repair> {
    let start = item_start(text, offset);
    let word = identifier_at(text, start)?;
    let after = start + word.len();
    if word == "output" && text.as_bytes().get(offset) == Some(&b'=') {
        let rest = text[after..].trim_start();
        if identifier_at(rest, 0) == Some("var") {
            return None;
        }
        return Some(Repair {
            offset: after,
            text: " var".to_string(),
            warning: None,
        });
    }
    if !declares_module(text, word) {
        return None;
    }
    // `m (`, or `m #(…) (`: the instance name belongs before the `(` of
    // the connections
    let mut k = after;
    let bytes = text.as_bytes();
    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
        k += 1;
    }
    if bytes.get(k) == Some(&b'#') {
        k += 1;
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if bytes.get(k) != Some(&b'(') {
            return None;
        }
        let mut depth = 0usize;
        while k < bytes.len() {
            match bytes[k] {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        k += 1;
                        break;
                    }
                }
                _ => {}
            }
            k += 1;
        }
        let end = k;
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if bytes.get(k) != Some(&b'(') || offset < k {
            return None;
        }
        return Some(name_instance(text, word, start, end, named));
    }
    if bytes.get(k) != Some(&b'(') || offset < k {
        return None;
    }
    Some(name_instance(text, word, start, after, named))
}

/// Whether `word` occurs in `text` as an identifier (not as a part of
/// one).
fn occurs(text: &str, word: &str) -> bool {
    let bytes = text.as_bytes();
    text.match_indices(word).any(|(k, _)| {
        let end = k + word.len();
        (k == 0 || !ident_char(bytes[k - 1])) && (end == bytes.len() || !ident_char(bytes[end]))
    })
}

/// The insertion of a name for an unnamed instance of `module` (written
/// at `start`) at `at`: the first of `module_1`, `module_2`, … that is no
/// identifier of the text (`named` counts the names given, by module).
pub(super) fn name_instance(
    text: &str,
    module: &str,
    start: usize,
    at: usize,
    named: &mut std::collections::BTreeMap<String, usize>,
) -> Repair {
    let n = named.entry(module.to_string()).or_insert(0);
    let name = loop {
        *n += 1;
        let name = format!("{module}_{n}");
        if !occurs(text, &name) {
            break name;
        }
    };
    let msg = format!(
        "this instance of `{module}` has no name, which IEEE 1800 requires (Quartus accepts \
         it): it is named `{name}` here"
    );
    Repair {
        offset: at,
        text: format!(" {name}"),
        warning: Some((start, msg)),
    }
}

/// Applies `r` to `text`, recording the insertion (at its position, with
/// `lines` the offsets at which the lines of `text` start before the
/// insertion) and the warning.
pub(super) fn apply(
    text: &mut String,
    r: Repair,
    lines: &[usize],
    insertions: &mut Vec<Insertion>,
    warnings: &mut Vec<(Span, String)>,
) {
    let at = super::design::at(lines, r.offset);
    text.insert_str(r.offset, &r.text);
    insertions.push(Insertion {
        at,
        len: r.text.len(),
    });
    if let Some((offset, msg)) = r.warning {
        // before the insertion, so at the same position in the text as
        // written
        warnings.push((super::design::at(lines, offset), msg));
    }
}
