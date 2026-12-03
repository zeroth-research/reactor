//! Tests for polynomials: sums of `⊗`-monomials under `⊕`.

use base::mono;
use base::mono::Mono;
use base::poly::Poly;

/// A monomial over single-character objects: `mono("xy")` is `x ⊗ y`.
fn mono(word: &str) -> Mono<char> {
    word.chars().collect()
}

/// A polynomial from its summands, in order: `poly(&["xy", "z"])` is
/// `xy ⊕ z`. The empty word `""` is the unit monomial `I`.
fn poly(words: &[&str]) -> Poly<char> {
    words.iter().map(|w| mono(w)).collect()
}

#[test]
fn a_product_is_a_sum_of_one_variant() {
    let xy = Mono::from_iter(['x']) * Mono::from_iter(['y']);
    assert_eq!(
        Poly::from(xy),
        Poly::from_iter([Mono::from_iter(['x', 'y'])])
    );
}

#[test]
fn map_applies_to_each_base_type_in_order() {
    // each variant is mapped, keeping the sum's shape
    assert_eq!(
        poly(&["xy", "", "z"]).map(|c| c.to_ascii_uppercase()),
        poly(&["XY", "", "Z"])
    );
    assert_eq!(Poly::<char>::zero().map(|c| c as u32), Poly::zero());

    // with `From`, it converts the base types
    let p: Poly<u32> = poly(&["ab"]).map(u32::from);
    assert_eq!(p, Poly::from(mono!['a' as u32, 'b' as u32]));
}

#[test]
fn addition_of_polynomials() {
    // ⊕ of two polynomials is a polynomial: its summands are those of the
    // first followed by those of the second, unit monomials included
    let (p, q) = (poly(&["xy", ""]), poly(&["z", "wv", "u"]));
    let pq = p.clone() + q.clone();
    assert_eq!(pq, poly(&["xy", "", "z", "wv", "u"]));
    assert_eq!(
        pq.iter().collect::<Vec<_>>(),
        p.iter().chain(q.iter()).collect::<Vec<_>>()
    );

    // likewise for monomials: two summands, in order
    assert_eq!(mono("xy") + mono("z"), poly(&["xy", "z"]));
}

#[test]
fn unit() {
    // the sum of the empty word alone is I
    assert_eq!(poly(&[""]), Poly::unit());
}

#[test]
fn zero_on_both_sides() {
    // the empty sum is 0, and 0 ⊕ 0 = 0
    assert_eq!(poly(&[]), Poly::zero());
    assert_eq!(Poly::zero() + poly(&[]), Poly::zero());

    let p = poly(&["xy", "z"]);

    // 0 is the unit of ⊕ on both sides
    assert_eq!(Poly::zero() + p.clone(), p);
    assert_eq!(p.clone() + Poly::zero(), p);
}

#[test]
fn associativity() {
    let (p, q, r) = (poly(&["a", "b"]), poly(&["c", "d"]), poly(&["e", "f"]));
    assert_eq!((p.clone() + q.clone()) + r.clone(), p + (q + r));
}

#[test]
fn equality_is_structural() {
    // sums are lists, not sets: Bool = I ⊕ I is not I
    assert_ne!(Poly::<char>::unit() + Poly::unit(), Poly::unit());

    // ⊕ does not commute: the order of the alternatives is tracked
    assert_ne!(poly(&["x"]) + poly(&["y"]), poly(&["y"]) + poly(&["x"]));

    // the impossible boundary 0 is not the empty boundary I
    assert_ne!(Poly::<char>::zero(), Poly::unit());
}

#[test]
fn collecting_nothing() {
    // an empty sum collects into 0: no summands at all
    assert_eq!(
        Poly::<char>::from_iter(std::iter::empty::<Mono<char>>()),
        Poly::zero()
    );

    // the unit monomial, injected, is the unit polynomial
    assert_eq!(Poly::from(Mono::<char>::unit()), Poly::unit());
}

#[test]
fn iteration_preserves_order() {
    // a polynomial iterates over its summands in order, unit monomials
    // included
    let p = poly(&["xy", "", "z"]);
    let words: Vec<String> = p.iter().map(|m| m.iter().collect()).collect();
    assert_eq!(words, ["xy", "", "z"]);
    let mut words = Vec::new();
    for m in &p {
        words.push(m.iter().collect::<String>());
    }
    assert_eq!(words, ["xy", "", "z"]);
    assert_eq!(p.clone().into_iter().collect::<Poly<char>>(), p);

    // 0 has no summands, I has one
    assert_eq!(Poly::<char>::zero().iter().count(), 0);
    assert_eq!(Poly::<char>::unit().iter().count(), 1);
}

#[test]
fn sums_fold_with_plus() {
    // a sum of base types has one single-component summand for each, in
    // order
    assert_eq!("xyz".chars().sum::<Poly<char>>(), poly(&["x", "y", "z"]));

    // a sum of monomials is their ⊕, in order
    let (x, y, z) = (mono("x"), mono("yw"), mono(""));
    assert_eq!(
        [x.clone(), y.clone(), z.clone()]
            .into_iter()
            .sum::<Poly<char>>(),
        x.clone() + y.clone() + Poly::from(z)
    );
    assert_ne!(
        [y.clone(), x.clone()].into_iter().sum::<Poly<char>>(),
        [x, y].into_iter().sum::<Poly<char>>()
    );

    // a sum of polynomials concatenates their summands, in order
    let (p, q) = (poly(&["xy", ""]), poly(&["z"]));
    assert_eq!(
        [p.clone(), Poly::zero(), q.clone()]
            .into_iter()
            .sum::<Poly<char>>(),
        p + q
    );

    // the empty sum is 0, from base types, monomials and polynomials alike
    assert_eq!(std::iter::empty::<char>().sum::<Poly<char>>(), Poly::zero());
    assert_eq!(
        std::iter::empty::<Mono<char>>().sum::<Poly<char>>(),
        Poly::zero()
    );
    assert_eq!(
        std::iter::empty::<Poly<char>>().sum::<Poly<char>>(),
        Poly::zero()
    );
}

#[test]
fn display() {
    assert_eq!(Poly::<char>::zero().to_string(), "0");
    assert_eq!(Poly::<char>::unit().to_string(), "I");
    assert_eq!(Poly::from(mono("xy")).to_string(), "x ⊗ y");
    assert_eq!(poly(&["xz", "yz"]).to_string(), "(x ⊗ z) ⊕ (y ⊗ z)");
    // the unit monomial is printed also as a summand
    assert_eq!(poly(&["", "x"]).to_string(), "I ⊕ x");
}

#[test]
fn display_of_a_single_product() {
    // a monomial and its injection into polynomials print the same: the only
    // summand is not put in parentheses
    let m = mono("uvw");
    assert_eq!(Poly::from(m.clone()).to_string(), m.to_string());
    assert_eq!(poly(&["uvw"]).to_string(), "u ⊗ v ⊗ w");
    assert_eq!(poly(&["u"]).to_string(), "u");
}

#[test]
fn display_of_sums_of_products() {
    // among two or more summands, every summand of two or more base types
    // prints its whole word, in order, in parentheses, and the summands are
    // joined by ⊕ in order
    let p = poly(&["xyz", "uv", "wvut"]);
    assert_eq!(p.to_string(), "(x ⊗ y ⊗ z) ⊕ (u ⊗ v) ⊕ (w ⊗ v ⊗ u ⊗ t)");
    assert_eq!(
        p.to_string(),
        p.iter()
            .map(|m| format!("({m})"))
            .collect::<Vec<_>>()
            .join(" ⊕ ")
    );

    // summands of a single base type, or of none, are not in parentheses
    assert_eq!(poly(&["x", "yz", "w"]).to_string(), "x ⊕ (y ⊗ z) ⊕ w");
    assert_eq!(poly(&["x", "y", "z"]).to_string(), "x ⊕ y ⊕ z");
    assert_eq!(poly(&["xy", ""]).to_string(), "(x ⊗ y) ⊕ I");

    // summands are neither reordered nor deduplicated, and neither are the
    // base types within them
    assert_eq!(
        poly(&["yx", "xy", "yx"]).to_string(),
        "(y ⊗ x) ⊕ (x ⊗ y) ⊕ (y ⊗ x)"
    );
    assert_eq!(poly(&["xx", "xx"]).to_string(), "(x ⊗ x) ⊕ (x ⊗ x)");

    // unit summands print as I among the products, at either end and in
    // between
    assert_eq!(
        poly(&["", "xy", "", "zwv", ""]).to_string(),
        "I ⊕ (x ⊗ y) ⊕ I ⊕ (z ⊗ w ⊗ v) ⊕ I"
    );

    // ⊕ of polynomials of two or more summands each prints as joining their
    // prints with ⊕
    let (p, q) = (poly(&["xy", "z"]), poly(&["uvw", "st"]));
    assert_eq!((p.clone() + q.clone()).to_string(), format!("{p} ⊕ {q}"));

    // but a product alone in its polynomial gains parentheses once it is
    // summed with another
    let (r, s) = (poly(&["xy"]), poly(&["zw"]));
    assert_eq!(r.to_string(), "x ⊗ y");
    assert_eq!(s.to_string(), "z ⊗ w");
    assert_eq!((r + s).to_string(), "(x ⊗ y) ⊕ (z ⊗ w)");
    assert_eq!((mono("xy") + mono("zw")).to_string(), "(x ⊗ y) ⊕ (z ⊗ w)");

    // 0 summands vanish from a sum of polynomials, and from its print
    assert_eq!(
        [p.clone(), Poly::zero(), q.clone()]
            .into_iter()
            .sum::<Poly<char>>()
            .to_string(),
        "(x ⊗ y) ⊕ z ⊕ (u ⊗ v ⊗ w) ⊕ (s ⊗ t)"
    );

    // and a product left alone with 0 loses its parentheses
    assert_eq!((poly(&["xy"]) + Poly::zero()).to_string(), "x ⊗ y");
}

#[test]
fn display_uses_display_of_base_types() {
    // base types print with their own Display, here multi-letter names
    let pair: Mono<&str> = Mono::from_iter(["Real", "Real"]);
    assert_eq!(Poly::from(pair.clone()).to_string(), "Real ⊗ Real");

    let p: Poly<&str> = [
        pair,
        Mono::from_iter(["Int", "Bool", "Real"]),
        Mono::unit(),
        Mono::from_iter(["String"]),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        p.to_string(),
        "(Real ⊗ Real) ⊕ (Int ⊗ Bool ⊗ Real) ⊕ I ⊕ String"
    );
}

#[test]
fn the_units_and_zero_are_told_apart() {
    let (unit, zero) = (Poly::<char>::unit(), Poly::<char>::zero());
    assert!(unit.is_unit() && !unit.is_zero());
    assert!(zero.is_zero() && !zero.is_unit());
    // neither a product of base types, nor a sum of more than one unit
    assert!(!poly(&["x"]).is_unit() && !poly(&["x"]).is_zero());
    assert!(!poly(&["", ""]).is_unit());
}

#[test]
fn len_counts_the_variants() {
    assert_eq!(poly(&["xy", "", "z"]).len(), 3);
    assert_eq!(Poly::<char>::zero().len(), 0);
    // a product type, the unit among them, is a single variant
    assert_eq!(Poly::<char>::unit().len(), 1);
    assert_eq!(Poly::from(mono("xyz")).len(), 1);
    // the sum adds them
    assert_eq!((poly(&["x"]) + poly(&["y", "z"])).len(), 3);
}

#[test]
fn as_slice_borrows_in_order() {
    let p = poly(&["xy", "z"]);
    assert_eq!(p.as_slice(), [mono("xy"), mono("z")]);
    assert!(Poly::<char>::zero().as_slice().is_empty());
    // a sum of one product of one base type, matched level by level
    let p = poly(&["x"]);
    let [m] = p.as_slice() else {
        panic!("one variant")
    };
    let [g] = m.as_slice() else {
        panic!("one base type")
    };
    assert_eq!(*g, 'x');
}

#[test]
fn a_sum_of_one_variant_is_that_product() {
    assert_eq!(Mono::try_from(poly(&["xy"])), Ok(mono("xy")));
    // the unit is the sum of the empty product
    assert_eq!(Mono::try_from(Poly::<char>::unit()), Ok(Mono::unit()));
    // any other sum is given back
    assert_eq!(Mono::try_from(poly(&["x", "y"])), Err(poly(&["x", "y"])));
    assert_eq!(Mono::try_from(Poly::<char>::zero()), Err(Poly::zero()));
    // and the conversions round-trip
    assert_eq!(Mono::try_from(Poly::from(mono("xyz"))), Ok(mono("xyz")));
}

/// An operation of a monomial boundary: it reads `n` copies of `x` and writes
/// one `y`.
struct Fold(usize);

impl base::mono::Boundary for Fold {
    type Gen = char;

    fn dom(&self) -> Mono<char> {
        mono!['x'; self.0]
    }

    fn cod(&self) -> Mono<char> {
        mono!['y']
    }
}

/// An operation of a polynomial boundary of two variants, implemented
/// directly next to the blanket implementation: it writes `x` or nothing.
struct Guard;

impl base::poly::Boundary for Guard {
    type Gen = char;

    fn dom(&self) -> Poly<char> {
        poly(&["x"])
    }

    fn cod(&self) -> Poly<char> {
        poly(&["x", ""])
    }
}

#[test]
fn a_monomial_boundary_is_a_polynomial_boundary_of_one_variant() {
    use base::poly::Boundary;
    let f = Fold(2);
    assert_eq!(f.dom(), poly(&["xx"]));
    assert_eq!(f.cod(), poly(&["y"]));
    assert_eq!(Fold(0).dom(), Poly::unit());
    // and it agrees with the monomial boundary, injected
    assert_eq!(f.dom(), Poly::from(base::mono::Boundary::dom(&f)));
    assert_eq!(f.cod(), Poly::from(base::mono::Boundary::cod(&f)));
}

#[test]
fn a_polynomial_boundary_is_implemented_directly() {
    use base::poly::Boundary;
    assert_eq!(Guard.dom(), poly(&["x"]));
    assert_eq!(Guard.cod().to_string(), "x ⊕ I");
}

#[test]
fn boundaries_are_dyn_compatible() {
    let ops: [&dyn base::poly::Boundary<Gen = char>; 2] = [&Fold(1), &Guard];
    let cods: Vec<String> = ops.iter().map(|op| op.cod().to_string()).collect();
    assert_eq!(cods, ["y", "x ⊕ I"]);
}
