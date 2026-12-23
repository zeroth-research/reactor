use std::path::Path;
use verilog::scope::Global;

/// The examples, each parsed.
fn examples() -> Vec<sv_parser::SyntaxTree> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples");
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "sv"))
        .collect();
    paths.sort();
    verilog::parse(&paths).unwrap()
}

/// The global scope of the examples has each of their modules, by name.
#[test]
fn examples_populate_the_global_scope() {
    let trees = examples();
    let global = Global::new(&trees).unwrap();
    let mut names: Vec<_> = global.modules.keys().cloned().collect();
    names.sort();
    assert_eq!(names, ["counter", "header", "mux"]);
}

/// A module declared twice, across files, is rejected.
#[test]
fn duplicate_modules_are_rejected() {
    let mut trees = examples();
    trees.extend(examples());
    let err = Global::new(&trees).err().unwrap();
    assert!(err.contains("duplicate module"), "{err}");
}

/// Elaborating from a top module that no file declares is rejected.
#[test]
fn missing_top_is_rejected() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples/mux.sv");
    let err = verilog::module(&[path], "nowhere").err().unwrap();
    assert!(err.contains("no module"), "{err}");
}

/// A module importing a package is not supported yet.
#[test]
#[should_panic(expected = "not yet implemented")]
fn package_imports_are_unsupported() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples/header.sv");
    let _ = verilog::module(&[path], "header");
}

/// The error of elaborating the invalid example `name`, from its own module.
fn invalid(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/invalid")
        .join(name)
        .with_extension("sv");
    verilog::module(&[path], name).err().unwrap()
}

/// A top module with a parameter without a default value is rejected.
#[test]
fn parameters_without_default_are_rejected() {
    let err = invalid("no_default");
    assert!(err.contains("no value for parameter \"N\""), "{err}");
}

/// A parameter declared twice is rejected.
#[test]
fn duplicate_parameters_are_rejected() {
    let err = invalid("duplicate_parameter");
    assert!(err.contains("duplicate declaration \"N\""), "{err}");
}

/// A type parameter is not supported yet.
#[test]
#[should_panic(expected = "not yet implemented")]
fn type_parameters_are_unsupported() {
    invalid("type_parameter");
}

/// Constant expressions are evaluated recursively, failing on a division by zero.
#[test]
fn division_by_zero_is_rejected() {
    let err = invalid("division_by_zero");
    assert!(
        err.contains("division by zero in constant expression \"8 / (A - 3)\""),
        "{err}"
    );
}

/// A name used before its declaration is rejected.
#[test]
fn forward_references_are_rejected() {
    let err = invalid("forward_reference");
    assert!(err.contains("undeclared name \"A\""), "{err}");
}

/// An inout port is not supported yet.
#[test]
#[should_panic(expected = "not yet implemented")]
fn inout_ports_are_unsupported() {
    invalid("inout_port");
}

/// A signed port is not supported yet.
#[test]
#[should_panic(expected = "not yet implemented")]
fn signed_ports_are_unsupported() {
    invalid("signed_port");
}

/// A range other than `[n:0]` is not supported yet, after evaluating its bounds.
#[test]
#[should_panic(expected = "not yet implemented")]
fn offset_ranges_are_unsupported() {
    invalid("offset_range");
}

/// A port, a variable, in the range of another is rejected.
#[test]
fn ports_in_ranges_are_rejected() {
    let err = invalid("port_in_range");
    assert!(err.contains("\"a\" is not a constant"), "{err}");
}

/// A port without a header, inheriting from the one before it, declared twice is
/// rejected.
#[test]
fn inherited_duplicate_ports_are_rejected() {
    let err = invalid("inherited_duplicate");
    assert!(err.contains("duplicate declaration \"a\""), "{err}");
}

/// A plain always under a delay is not RTL.
#[test]
fn always_under_delays_are_rejected() {
    let err = invalid("always_delay");
    assert!(err.contains("not RTL \"#5 clk = ~clk;\""), "{err}");
}

/// A plain always without an event control at its head is rejected.
#[test]
fn always_without_event_controls_are_rejected() {
    let err = invalid("always_without_event");
    assert!(
        err.contains("no event control for always \"y = a;\""),
        "{err}"
    );
}

/// An always_ff under `@*` has no clock edge, and is rejected.
#[test]
fn always_ff_under_stars_are_rejected() {
    let err = invalid("always_ff_star");
    assert!(err.contains("no clock edge in \"@*\""), "{err}");
}

/// An always_ff under a level has no clock edge, and is rejected.
#[test]
fn always_ff_under_levels_are_rejected() {
    let err = invalid("always_ff_level");
    assert!(err.contains("no clock edge in \"@a\""), "{err}");
}

/// An always_ff under a level in parentheses has no clock edge, and is rejected.
#[test]
fn always_ff_under_parenthesised_levels_are_rejected() {
    let err = invalid("always_ff_paren_level");
    assert!(err.contains("no clock edge in \"a\""), "{err}");
}

/// An always_ff under a list of levels has no clock edge, and is rejected.
#[test]
fn always_ff_under_lists_of_levels_are_rejected() {
    let err = invalid("always_ff_levels");
    assert!(err.contains("no clock edge in \"a\""), "{err}");
}

/// An always_ff under a list mixing an edge with a level is rejected, at the level.
#[test]
fn always_ff_under_mixed_lists_are_rejected() {
    let err = invalid("always_ff_mixed");
    assert!(err.contains("no clock edge in \"rst\""), "{err}");
}
