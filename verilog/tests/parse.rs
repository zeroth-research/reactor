use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Every example parses.
#[test]
fn examples_parse() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples");
    let includes: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "sv") {
            let parsed = sv_parser::parse_sv(&path, &HashMap::new(), &includes, false, false);
            assert!(parsed.is_ok(), "{:?}: {:?}", path, parsed.err());
        }
    }
}
