//! Tests for enumerations: finite sets of members, each of its own identity.

use base::fin::Fin;
use base::mono;
use base::ops::Boundary;
use theory::Enums;
use theory::bool::Bool;
use theory::r#enum::{Enum, Eq, Ite, Ne, Select};

#[test]
fn an_enumeration_is_built_from_any_iterable_of_strings() {
    assert!(Enum::new(["idle", "busy", "done"]).is_ok());
    let names = vec![String::from("on"), String::from("off")];
    assert!(Enum::new(names.iter().map(String::as_str)).is_ok());
    assert!(Enum::new(names).is_ok());
    // of ASCII identifiers
    assert!(Enum::new(["my_state", "state2", "State_2"]).is_ok());
}

#[test]
fn the_members_are_identifiers() {
    for name in ["my-state", "two words", "", "2nd", "a.b", "x!", "état"] {
        assert!(Enum::new(["idle", name]).is_err(), "{name:?}");
    }
}

#[test]
fn an_enumeration_declares_at_least_one_member() {
    assert!(Enum::new(Vec::<String>::new()).is_err());
    assert!(Enum::new(["idle"]).is_ok());
}

#[test]
fn the_members_are_distinct() {
    assert!(Enum::new(["idle", "busy", "idle"]).is_err());
}

#[test]
fn the_names_starting_and_ending_with_underscores_are_reserved() {
    for name in ["__len__", "_len_", "_", "__", "___x___", "__x_", "_x__"] {
        assert!(Enum::new(["idle", name]).is_err(), "{name:?}");
    }
    // but not the names starting or ending with them only
    for name in ["_x", "x_", "__x", "x__"] {
        assert!(Enum::new([name]).is_ok(), "{name:?}");
    }
}

#[test]
fn each_enumeration_is_its_own_sort() {
    let e = Enum::new(["on", "off"]).unwrap();
    // the same names declare another enumeration
    let f = Enum::new(["on", "off"]).unwrap();
    assert!(e != f);
    assert!(e == e);
    // a copy is the same enumeration
    let g = e.clone();
    assert!(g == e);
    assert!(g != f);
}

#[test]
fn an_enumeration_gives_the_members_it_declares() {
    let e = Enum::new(["idle", "busy"]).unwrap();
    assert!(e.get("idle").is_some());
    assert!(e.get("busy").is_some());
    assert!(e.get("done").is_none());
    // another enumeration declares its own
    let f = Enum::new(["done"]).unwrap();
    assert!(f.get("done").is_some());
    assert!(f.get("idle").is_none());
}

#[test]
fn an_enumeration_iterates_over_its_members_in_the_order_of_their_declaration() {
    let e = Enum::new(["idle", "busy", "done"]).unwrap();
    let names: Vec<String> = e.members().map(|m| m.name().to_string()).collect();
    assert_eq!(names, ["idle", "busy", "done"]);
    assert!(
        e.members()
            .eq(["idle", "busy", "done"].map(|n| e.get(n).unwrap()))
    );
}

#[test]
fn a_member_reads_nothing_and_writes_its_enumeration() {
    let e = Enum::new(["idle", "busy"]).unwrap();
    let m = e.get("busy").unwrap();
    assert!(m.dom().is_unit());
    assert!(m.cod().as_slice() == [e]);
}

#[test]
fn the_comparisons_read_two_values_of_one_enumeration() {
    let e = Enum::new(["idle", "busy"]).unwrap();
    assert!(Eq::with_dom([e.clone(), e.clone()]).is_ok());
    assert!(Ne::with_dom([e.clone(), e.clone()]).is_ok());
    // not of two enumerations, even of the same names
    let f = Enum::new(["idle", "busy"]).unwrap();
    assert!(Eq::with_dom([e.clone(), f.clone()]).is_err());
    assert!(Ne::with_dom([f, e]).is_err());
}

#[test]
fn the_comparisons_write_a_boolean() {
    let e = Enum::new(["idle", "busy"]).unwrap();
    let b = Enums::Bool(Bool::new_unchecked([1, 1]));
    let eq = Eq::with_dom([e.clone(), e.clone()]).unwrap();
    assert_eq!(eq.dom(), mono![Enums::from(e.clone()); 2]);
    assert_eq!(eq.cod(), mono![b.clone()]);
    let ne = Ne::with_dom([e.clone(), e.clone()]).unwrap();
    assert_eq!(ne.dom(), mono![Enums::from(e); 2]);
    assert_eq!(ne.cod(), mono![b]);
}

#[test]
fn the_choice_reads_a_scalar_boolean_and_two_values_of_one_enumeration() {
    let e = Enum::new(["idle", "busy"]).unwrap();
    let (x, b) = (
        Enums::from(e.clone()),
        Enums::Bool(Bool::new_unchecked([1, 1])),
    );
    let ite = Ite::with_dom([b.clone(), x.clone(), x.clone()]).unwrap();
    assert_eq!(ite.dom(), mono![b.clone(), x.clone(), x.clone()]);
    assert_eq!(ite.cod(), mono![x.clone()]);
    // not of two enumerations, even of the same names
    let y = Enums::from(Enum::new(["idle", "busy"]).unwrap());
    assert!(Ite::with_dom([b.clone(), x.clone(), y]).is_err());
    // not by a condition of another shape, nor by a value of the enumeration
    let wide = Enums::Bool(Bool::new_unchecked([2, 2]));
    assert!(Ite::with_dom([wide, x.clone(), x.clone()]).is_err());
    assert!(Ite::with_dom([x.clone(), x.clone(), x.clone()]).is_err());
    // nor between booleans
    assert!(Ite::with_dom([b.clone(), b.clone(), b]).is_err());
}

/// A select reads a value of an enumeration, and is a choice among its members.
#[test]
fn a_select_reads_a_value_and_chooses_its_member() {
    let e = Enum::new(["idle", "busy", "done"]).unwrap();
    let op = Select::with_dom([e.clone()]).unwrap();
    assert_eq!(op.dom(), mono![e.clone()]);
    assert_eq!(op.cod(), Fin(3));
    assert_eq!(op.sort(), &e);
    // a choice, by its codomain into a finite type
    fn arity<O: Boundary<Cod: Into<Fin>>>(op: &O) -> Fin {
        op.cod().into()
    }
    assert_eq!(arity(&op), Fin(3));
}
