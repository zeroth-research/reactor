//! Tests for monomials: words of base types under `⊗`.

use base::mono;
use base::mono::Mono;

/// A monomial over single-character objects: `mono("xy")` is `x ⊗ y`.
fn mono(word: &str) -> Mono<char> {
    word.chars().collect()
}

#[test]
fn monomials() {
    // ⊗ of monomials is concatenation, with the unit I
    let xy = Mono::from_iter(['x']) * Mono::from_iter(['y']);
    assert_eq!(xy, Mono::from_iter(['x', 'y']));
    assert_eq!(xy.clone() * Mono::unit(), xy);
}

#[test]
fn mono_macro_works_like_vec() {
    // the empty form is the unit I
    assert_eq!(mono![], Mono::<char>::unit());
    // a list of base types is their product, in order, trailing comma allowed
    assert_eq!(mono!['x', 'y', 'z'], mono("xyz"));
    assert_eq!(mono!['x', 'y',], mono("xy"));
    // the repeat form is the product of n copies
    assert_eq!(mono!['x'; 3], mono("xxx"));
    assert_eq!(mono!['x'; 0], Mono::unit());
}

#[test]
fn map_applies_to_each_base_type_in_order() {
    assert_eq!(mono("xyz").map(|c| c.to_ascii_uppercase()), mono("XYZ"));
    assert_eq!(Mono::<char>::unit().map(|c| c as u32), Mono::unit());

    // with `From`, it converts the base types
    let m: Mono<u32> = mono("ab").map(u32::from);
    assert_eq!(m, mono!['a' as u32, 'b' as u32]);
}

#[test]
fn concatenation_of_monomials() {
    // ⊗ of two monomials is a monomial: its word is the first word followed
    // by the second
    let (m, n) = (mono("xy"), mono("zwv"));
    let mn = m.clone() * n.clone();
    assert_eq!(mn, mono("xyzwv"));
    assert_eq!(
        mn.iter().collect::<Vec<_>>(),
        m.iter().chain(n.iter()).collect::<Vec<_>>()
    );
}

#[test]
fn unit_on_both_sides() {
    // I is the unit of ⊗ on both sides
    let m = mono("xy");
    assert_eq!(Mono::unit() * m.clone(), m);
    assert_eq!(m.clone() * Mono::unit(), m);

    // the empty word is I, and I ⊗ I = I
    assert_eq!(mono(""), Mono::unit());
    assert_eq!(Mono::unit() * mono(""), Mono::unit());
}

#[test]
fn associativity() {
    let (x, y, z) = (mono("ab"), mono("c"), mono("de"));
    assert_eq!((x.clone() * y.clone()) * z.clone(), x * (y * z));
}

#[test]
fn equality_is_structural() {
    // ⊗ does not commute: words are ordered
    assert_ne!(mono("x") * mono("y"), mono("y") * mono("x"));
}

#[test]
fn iteration_preserves_order() {
    // a monomial iterates over its word in order, by reference or by value
    let m = mono("xyz");
    assert_eq!(m.iter().collect::<String>(), "xyz");
    let mut word = String::new();
    for g in &m {
        word.push(*g);
    }
    assert_eq!(word, "xyz");
    assert_eq!(m.clone().into_iter().collect::<Mono<char>>(), m);
}

#[test]
fn products_fold_with_tensor() {
    // a product of base types is their tuple, in order
    assert_eq!("xyz".chars().product::<Mono<char>>(), mono("xyz"));

    // a product of monomials is their ⊗, in order
    let (x, y, z) = (mono("x"), mono("yw"), mono("z"));
    assert_eq!(
        [x.clone(), y.clone(), z.clone()]
            .into_iter()
            .product::<Mono<char>>(),
        x.clone() * y.clone() * z.clone()
    );
    assert_ne!(
        [y.clone(), x.clone()].into_iter().product::<Mono<char>>(),
        [x, y].into_iter().product::<Mono<char>>()
    );

    // the empty product is I, from base types and from monomials alike
    assert_eq!(
        std::iter::empty::<char>().product::<Mono<char>>(),
        Mono::unit()
    );
    assert_eq!(
        std::iter::empty::<Mono<char>>().product::<Mono<char>>(),
        Mono::unit()
    );
}

#[test]
fn display() {
    // the unit is printed as I
    assert_eq!(Mono::<char>::unit().to_string(), "I");

    // a single base type is printed alone, without ⊗
    assert_eq!(mono("x").to_string(), "x");

    // a monomial prints its whole word, in order, repeats included, and
    // without parentheses
    assert_eq!(mono("xy").to_string(), "x ⊗ y");
    assert_eq!(mono("xyz").to_string(), "x ⊗ y ⊗ z");
    assert_eq!(mono("zyx").to_string(), "z ⊗ y ⊗ x");
    assert_eq!(mono("xxyx").to_string(), "x ⊗ x ⊗ y ⊗ x");

    // ⊗ prints as joining the words, with no parentheses
    assert_eq!((mono("xy") * mono("zw")).to_string(), "x ⊗ y ⊗ z ⊗ w");
}

#[test]
fn display_uses_display_of_base_types() {
    // base types print with their own Display, here multi-letter names
    let pair: Mono<&str> = Mono::from_iter(["Real", "Real"]);
    assert_eq!(pair.to_string(), "Real ⊗ Real");
}

#[test]
fn the_unit_is_told_apart() {
    assert!(Mono::<char>::unit().is_unit() && mono("").is_unit());
    assert!(!mono("x").is_unit());
}

#[test]
fn len_counts_the_base_types() {
    assert_eq!(mono("xyz").len(), 3);
    assert_eq!(mono("xx").len(), 2);
    assert_eq!(Mono::<char>::unit().len(), 0);
    // the product adds them
    assert_eq!((mono("xy") * mono("z")).len(), 3);
}

#[test]
fn as_slice_borrows_in_order() {
    assert_eq!(mono("xyz").as_slice(), ['x', 'y', 'z']);
    assert_eq!(Mono::<char>::unit().as_slice(), [] as [char; 0]);
    let m = mono("xy");
    let [x, y] = m.as_slice() else {
        panic!("two base types")
    };
    assert_eq!((*x, *y), ('x', 'y'));
}

#[test]
fn index_reads_the_base_type_at_a_position() {
    let m = mono("xyz");
    assert_eq!((m[0], m[1], m[2]), ('x', 'y', 'z'));
}

#[test]
#[should_panic]
fn index_out_of_range_panics() {
    let _ = mono("xy")[2];
}
