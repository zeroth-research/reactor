//! Tests for the torch backing of the matrix theories.

#![cfg(feature = "torch")]

use base::poly::Boundary;
use pyo3::prelude::*;
use pyo3_tch::PyTensor;
use theory::torch::*;
use theory::{bool::Bool, int::Int, real::Real, word::Word};

/// Starts Python and imports `torch` once for all tests, before any of
/// them holds the GIL: tests run in parallel threads, and importing
/// `torch` from several of them at once deadlocks the import.
fn prepare_python_with_torch() {
    static TORCH: std::sync::Once = std::sync::Once::new();
    TORCH.call_once(|| {
        Python::initialize();
        Python::attach(|py| {
            py.import("torch").unwrap();
        });
    });
}

/// A tensor of `value`s of shape `[rows, cols]` and element `kind`.
fn full(rows: i64, cols: i64, value: f64, kind: tch::Kind) -> tch::Tensor {
    tch::Tensor::full([rows, cols], value, (kind, tch::Device::Cpu))
}

/// The Python object of the sort `s`.
fn sort<'py>(py: Python<'py>, s: impl Into<theory::Any>) -> Bound<'py, PyAny> {
    s.into().into_pyobject(py).unwrap()
}

/// The Python `torch.Tensor` of `tensor`, sharing it.
fn python<'py>(py: Python<'py>, tensor: tch::Tensor) -> Bound<'py, PyAny> {
    PyTensor(tensor).into_pyobject(py).unwrap()
}

#[test]
fn torch_tensors_back_the_operations() {
    assert_eq!(
        theory::Matrix::shape(&Tensor(full(2, 3, 0.0, tch::Kind::Float))),
        [2, 3]
    );

    // `A` of shape `[4, 2]` and `B` of shape `[4, 3]` map `[2, 3]` to `[4, 3]`
    let a = Tensor(full(4, 2, 0.0, tch::Kind::Float));
    let b = Tensor(full(4, 3, 0.0, tch::Kind::Float));
    let affine = theory::real::Affine::with_dom(a, b, [Real::new_unchecked([2, 3])]).unwrap();
    assert_eq!(
        affine.dom(),
        theory::real::ReLU::with_dom([Real::new_unchecked([2, 3]); 1])
            .unwrap()
            .dom()
    );
    assert_eq!(
        affine.cod(),
        theory::real::ReLU::with_dom([Real::new_unchecked([4, 3]); 1])
            .unwrap()
            .cod()
    );
}

#[test]
fn constants_are_built_from_tensors_of_their_theory_only() {
    prepare_python_with_torch();
    Python::attach(|py| {
        let floats = python(py, full(2, 3, 0.0, tch::Kind::Float));
        let ints = python(py, full(2, 3, 0.0, tch::Kind::Int64));
        let bools = python(py, full(2, 3, 0.0, tch::Kind::Bool));

        let real = py.get_type::<real::Num>();
        let int = py.get_type::<int::Num>();
        let boolean = py.get_type::<bool::Truth>();
        let word = py.get_type::<word::Num>();

        let reals = sort(py, Real::new_unchecked([2, 3]));
        let integers = sort(py, Int::new_unchecked([2, 3]));
        let booleans = sort(py, Bool::new([2, 3]).unwrap());
        let words = sort(py, Word::new_unchecked(8, [2, 3]));

        assert!(real.call1((&floats, &reals)).is_ok());
        // reals are of floating-point elements only, as for the other operations of real
        // arithmetic carrying tensors
        assert!(real.call1((&ints, &reals)).is_err());
        assert!(real.call1((&bools, &reals)).is_err());
        assert!(int.call1((&ints, &integers)).is_ok());
        assert!(int.call1((&bools, &integers)).is_err());
        assert!(boolean.call1((&bools, &booleans)).is_ok());
        assert!(boolean.call1((&floats, &booleans)).is_err());
        assert!(word.call1((&ints, &words)).is_ok());
        assert!(word.call1((&floats, &words)).is_err());
        assert!(real.call1((42, &reals)).is_err());

        // a constant writes its codomain, which is of the shape of its tensor, and of
        // degree 0 for reals unless given; words need it, for their width
        let plain = real.call1((&floats,)).unwrap();
        assert_eq!(
            plain.getattr("cod").unwrap().extract::<(Real,)>().unwrap(),
            (Real::new_unchecked([2, 3]),)
        );
        assert!(int.call1((&ints,)).is_ok());
        assert!(boolean.call1((&bools,)).is_ok());
        assert!(word.call1((&ints,)).is_err());
        assert!(
            real.call1((&floats, sort(py, Real::new_unchecked([3, 2]))))
                .is_err()
        );
        assert!(
            word.call1((&ints, sort(py, Word::new_unchecked(8, [3, 2]))))
                .is_err()
        );
    });
}

#[test]
fn single_words_are_built_from_values_that_fit_their_width() {
    for (value, width, element) in [(5, 3, 5), (u64::MAX, 64, -1)] {
        let op = theory::word::Num::<Tensor>::scalar(value, width).unwrap();
        assert_eq!(
            base::mono::Boundary::cod(&op),
            base::mono![Word::scalar(width).unwrap().into()]
        );
        assert_eq!(op.tensor().int64_value(&[0, 0]), element);
    }
    assert!(theory::word::Num::<Tensor>::scalar(8, 3).is_err());
    assert!(theory::word::Num::<Tensor>::scalar(0, 65).is_err());
    assert!(theory::word::Num::<Tensor>::scalar(0, 0).is_err());
}

#[test]
fn constants_extract_from_the_class_of_their_theory() {
    prepare_python_with_torch();
    Python::attach(|py| {
        let floats = python(py, full(2, 3, 0.0, tch::Kind::Float));
        let constant = py
            .get_type::<real::Num>()
            .call1((&floats, sort(py, Real::new_unchecked([2, 3]))))
            .unwrap();
        let op = constant.extract::<theory::real::Num<Tensor>>().unwrap();
        assert_eq!(
            op.cod(),
            theory::real::ReLU::with_dom([Real::new_unchecked([2, 3]); 1])
                .unwrap()
                .cod()
        );

        // the tensor is that of the constant
        let t = floats.extract::<PyTensor>().unwrap();
        assert_eq!(op.tensor().data_ptr(), t.data_ptr());

        // the class decides the theory, not the tensor
        assert!(constant.extract::<theory::int::Num<Tensor>>().is_err());
        assert!(floats.extract::<theory::real::Num<Tensor>>().is_err());

        let ints = python(py, full(2, 3, 0.0, tch::Kind::Int64));
        let constant = py
            .get_type::<word::Num>()
            .call1((&ints, sort(py, Word::new_unchecked(8, [2, 3]))))
            .unwrap();
        let op = constant.extract::<theory::word::Num<Tensor>>().unwrap();
        let cod: base::poly::Poly<theory::Words> =
            base::mono![Word::new_unchecked(8, [2, 3]).into()].into();
        assert_eq!(op.cod(), cod);
    });
}

#[test]
fn linear_maps_are_built_from_tensors_of_their_theory_and_shapes() {
    prepare_python_with_torch();
    Python::attach(|py| {
        let a = python(py, full(4, 2, 1.0, tch::Kind::Float));
        let b = python(py, full(4, 1, 1.0, tch::Kind::Float));
        let real = py.get_type::<real::Affine>();
        let reals = sort(py, Real::new_unchecked([2, 1]));
        assert!(real.call1((&a, &b, &reals)).is_ok());

        // `B` must have the rows of `A`
        let wrong_rows = python(py, full(3, 1, 1.0, tch::Kind::Float));
        assert!(real.call1((&a, &wrong_rows, &reals)).is_err());

        // and both must be matrices of the theory
        let ints = python(py, full(4, 1, 1.0, tch::Kind::Int64));
        assert!(real.call1((&a, &ints, &reals)).is_err());
        let int = py.get_type::<int::Affine>();
        let integers = sort(py, Int::new_unchecked([2, 1]));
        let ia = python(py, full(4, 2, 1.0, tch::Kind::Int64));
        assert!(int.call1((&ia, &ints, &integers)).is_ok());
        assert!(int.call1((&a, &b, &integers)).is_err());

        // a map reads its domain, of the columns of `A` and of `B`, plain reals unless
        // given, and writes the codomain, if given, of the rows of `A`
        let plain = real.call1((&a, &b)).unwrap();
        assert_eq!(
            plain.getattr("dom").unwrap().extract::<(Real,)>().unwrap(),
            (Real::new_unchecked([2, 1]),)
        );
        assert!(
            real.call1((&a, &b, sort(py, Real::new_unchecked([2, 3]))))
                .is_err()
        );
        assert!(
            real.call1((&a, &b, &reals, sort(py, Real::new_unchecked([4, 1]))))
                .is_ok()
        );
        assert!(
            real.call1((&a, &b, &reals, sort(py, Real::new_unchecked([1, 4]))))
                .is_err()
        );
    });
}

#[test]
fn linear_maps_extract_from_the_class_of_their_theory() {
    prepare_python_with_torch();
    Python::attach(|py| {
        let a = python(py, full(4, 2, 1.0, tch::Kind::Float));
        let b = python(py, full(4, 3, 1.0, tch::Kind::Float));
        let class = py
            .get_type::<real::Affine>()
            .call1((&a, &b, sort(py, Real::new_unchecked([2, 3]))))
            .unwrap();
        let linear = class.extract::<theory::real::Affine<Tensor>>().unwrap();
        assert_eq!(
            linear.dom(),
            theory::real::ReLU::with_dom([Real::new_unchecked([2, 3]); 1])
                .unwrap()
                .dom()
        );
        assert_eq!(
            linear.cod(),
            theory::real::ReLU::with_dom([Real::new_unchecked([4, 3]); 1])
                .unwrap()
                .cod()
        );

        // the tensors are those of the class
        let ta = a.extract::<PyTensor>().unwrap();
        assert_eq!(linear.a().data_ptr(), ta.data_ptr());

        // the class decides the theory
        assert!(class.extract::<theory::int::Affine<Tensor>>().is_err());
        let any = class.extract::<theory::Op<Tensor>>().unwrap();
        assert!(matches!(
            any,
            theory::Op::Real(theory::real::NRA::Affine(_))
        ));
    });
}

#[test]
fn any_extracts_constants_and_linear_maps_with_torch_tensors() {
    prepare_python_with_torch();
    Python::attach(|py| {
        let ints = python(py, full(2, 3, 0.0, tch::Kind::Int64));
        let integers = sort(py, Int::new_unchecked([2, 3]));
        let constant = py.get_type::<int::Num>().call1((&ints, &integers)).unwrap();
        let any = constant.extract::<theory::Op<Tensor>>().unwrap();
        assert!(matches!(any, theory::Op::Int(theory::int::NIA::Num(_))));

        let scale = py
            .get_type::<int::Scale>()
            .call1((&ints, &integers))
            .unwrap();
        let any = scale.extract::<theory::Op<Tensor>>().unwrap();
        assert!(matches!(any, theory::Op::Int(theory::int::NIA::Scale(_))));
        // the class decides the operation and the theory
        assert!(scale.extract::<theory::int::Num<Tensor>>().is_err());
        let floats = python(py, full(2, 3, 0.0, tch::Kind::Float));
        let reals = sort(py, Real::new_unchecked([2, 3]));
        assert!(
            py.get_type::<int::Scale>()
                .call1((&floats, &integers))
                .is_err()
        );
        assert!(
            py.get_type::<real::Scale>()
                .call1((&floats, &reals))
                .is_ok()
        );

        let bools = python(py, full(2, 3, 0.0, tch::Kind::Bool));
        let constant = py
            .get_type::<bool::Truth>()
            .call1((&bools, sort(py, Bool::new([2, 3]).unwrap())))
            .unwrap();
        let any = constant.extract::<theory::Op<Tensor>>().unwrap();
        assert!(matches!(
            any,
            theory::Op::Bool(theory::bool::Prop::Truth(_))
        ));

        let a = python(py, full(4, 2, 1.0, tch::Kind::Int64));
        let b = python(py, full(4, 1, 1.0, tch::Kind::Int64));
        let linear = py
            .get_type::<int::Affine>()
            .call1((&a, &b, sort(py, Int::new_unchecked([2, 1]))))
            .unwrap();
        let any = linear.extract::<theory::Op<Tensor>>().unwrap();
        assert!(matches!(any, theory::Op::Int(theory::int::NIA::Affine(_))));
    });
}

#[test]
fn any_extracts_the_operations_of_each_theory() {
    use theory::{Op, bool, int, real, word};

    prepare_python_with_torch();
    Python::attach(|py| {
        let real_add = Bound::new(
            py,
            real::Add::with_dom([Real::new_unchecked([2, 3]); 2]).unwrap(),
        )
        .unwrap();
        let op = real_add.extract::<Op<Tensor>>().unwrap();
        assert!(matches!(
            op,
            Op::Real(real::NRA::Add(op)) if op == real::Add::with_dom([Real::new_unchecked([2, 3]); 2]).unwrap()
        ));

        let int_add = Bound::new(
            py,
            int::Add::with_dom([Int::new_unchecked([2, 3]); 2]).unwrap(),
        )
        .unwrap();
        let op = int_add.extract::<Op<Tensor>>().unwrap();
        assert!(matches!(
            op,
            Op::Int(int::NIA::Add(op)) if op == int::Add::with_dom([Int::new_unchecked([2, 3]); 2]).unwrap()
        ));

        let and = Bound::new(
            py,
            bool::And::with_dom([Bool::new([2, 3]).unwrap(); 2]).unwrap(),
        )
        .unwrap();
        let op = and.extract::<Op<Tensor>>().unwrap();
        assert!(matches!(
            op,
            Op::Bool(bool::Prop::And(op)) if op == bool::And::with_dom([Bool::new([2, 3]).unwrap(); 2]).unwrap()
        ));

        let sdiv = Bound::new(
            py,
            word::signed::Div::with_dom([Word::new(8, [2, 3]).unwrap(); 2]).unwrap(),
        )
        .unwrap();
        let op = sdiv.extract::<Op<Tensor>>().unwrap();
        assert!(matches!(
            op,
            Op::Word(word::BV::SDiv(op)) if op == word::signed::Div::with_dom([Word::new(8, [2, 3]).unwrap(); 2]).unwrap()
        ));

        let not_an_operation = 42i64.into_pyobject(py).unwrap();
        assert!(not_an_operation.extract::<Op<Tensor>>().is_err());
    });
}

#[test]
fn each_theory_extracts_its_own_operations_only() {
    use theory::{bool, int, real, word};

    prepare_python_with_torch();
    Python::attach(|py| {
        let real_mul = Bound::new(
            py,
            real::Mul::with_dom([Real::new_unchecked([2, 3]); 2]).unwrap(),
        )
        .unwrap();
        assert!(real_mul.extract::<real::NRA<Tensor>>().is_ok());
        assert!(real_mul.extract::<int::NIA<Tensor>>().is_err());

        let int_mod = Bound::new(
            py,
            int::Mod::with_dom([Int::new_unchecked([2, 3]); 2]).unwrap(),
        )
        .unwrap();
        assert!(int_mod.extract::<int::NIA<Tensor>>().is_ok());

        // `Not` is a different class in propositional logic and in QF_BV
        let not = Bound::new(
            py,
            bool::Not::with_dom([Bool::new([2, 3]).unwrap(); 1]).unwrap(),
        )
        .unwrap();
        assert!(not.extract::<bool::Prop<Tensor>>().is_ok());
        assert!(not.extract::<word::BV<Tensor>>().is_err());
    });
}

#[test]
fn constants_are_built_from_matrices_only() {
    prepare_python_with_torch();
    Python::attach(|py| {
        let tensor =
            |size: &[i64], kind| python(py, tch::Tensor::zeros(size, (kind, tch::Device::Cpu)));
        let real = py.get_type::<real::Num>();
        let int = py.get_type::<int::Num>();
        let boolean = py.get_type::<bool::Truth>();
        let word = py.get_type::<word::Num>();

        // a codomain of a matrix, so that only the tensor is wrong
        let reals = sort(py, Real::new_unchecked([1, 1]));
        let integers = sort(py, Int::new_unchecked([1, 1]));
        let booleans = sort(py, Bool::new([1, 1]).unwrap());
        let words = sort(py, Word::new_unchecked(8, [1, 1]));
        for size in [&[][..], &[3], &[2, 2, 2]] {
            assert!(
                real.call1((tensor(size, tch::Kind::Float), &reals))
                    .is_err()
            );
            assert!(
                int.call1((tensor(size, tch::Kind::Int64), &integers))
                    .is_err()
            );
            assert!(
                boolean
                    .call1((tensor(size, tch::Kind::Bool), &booleans))
                    .is_err()
            );
            assert!(
                word.call1((tensor(size, tch::Kind::Int64), &words))
                    .is_err()
            );
        }

        // matrices are never empty: neither the tensor, when it determines the
        // sort, nor the sort, when given
        assert!(real.call1((tensor(&[0, 3], tch::Kind::Float),)).is_err());
        assert!(int.call1((tensor(&[2, 0], tch::Kind::Int64),)).is_err());
        assert!(boolean.call1((tensor(&[0, 0], tch::Kind::Bool),)).is_err());
        assert!(py.get_type::<Real>().call1(([0, 3],)).is_err());
        assert!(py.get_type::<Word>().call1((8, [2, 0])).is_err());
    });
}

#[test]
fn boundaries_convert_to_python_tuples_of_tuples() {
    use base::mono::Mono;
    use base::poly::Poly;
    use pyo3::types::PyTuple;
    prepare_python_with_torch();
    Python::attach(|py| {
        let (x, b) = (Real::new_unchecked([2, 3]), Bool::new([1, 1]).unwrap());
        // `(x ⊗ b) ⊕ I`: the tuple of the tuples of its variants, in order
        let p: Poly<theory::Any> = base::mono![x.into(), b.into()] + Mono::unit();
        let o = p.into_pyobject(py).unwrap();
        assert!(o.get_item(0).unwrap().is_instance_of::<PyTuple>());
        let sorts: Vec<Vec<theory::Any>> = o.extract().unwrap();
        let expected: Vec<Vec<theory::Any>> = vec![vec![x.into(), b.into()], vec![]];
        assert_eq!(sorts, expected);
        // a product alone is a tuple
        let m: Mono<theory::Any> = base::mono![x.into()];
        let t = m.into_pyobject(py).unwrap();
        assert_eq!(t.len(), 1);
        // the empty type is the empty tuple, and the unit the tuple of the empty tuple
        let zero = Poly::<theory::Any>::zero().into_pyobject(py).unwrap();
        assert!(zero.is_empty());
        let unit: Vec<Vec<theory::Any>> = Poly::<theory::Any>::unit()
            .into_pyobject(py)
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(unit, vec![Vec::<theory::Any>::new()]);
    });
}
