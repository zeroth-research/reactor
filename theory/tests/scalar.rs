//! Tests for the scalar theory `event`: its sort, its operations, and those
//! operations in `Op`.

/// Tests for the sort of the scalar theory.
mod sort {
    use base::differentiable::T;
    use theory::Sort;
    use theory::event::Event;
    use theory::zero::Real0;

    #[test]
    fn display() {
        // an event by its identity, as a wire
        let ev = Event::new();
        let name = ev.to_string();
        assert!(name.starts_with("Event#"), "{name}");
        assert_ne!(name, Event::new().to_string());
        assert_eq!(Sort::from(ev).to_string(), name);
    }

    #[test]
    fn the_scalar_sort_is_discrete() {
        assert_eq!(T(Event::new()), Real0);
    }

    #[test]
    fn each_event_is_its_own_sort() {
        let (e, f) = (Event::new(), Event::new());
        assert_ne!(e, f);
        // a copy is the same event
        let g = e;
        assert_eq!(g, e);
        assert_ne!(Sort::from(e), Sort::from(f));
    }
}

/// Tests for `event`.
mod event {
    use base::mono;
    use base::poly::Boundary;
    use theory::Bools;
    use theory::bool::Bool;
    use theory::event::Event;
    use theory::event::*;

    #[test]
    fn the_difference_of_two_values_of_an_event_is_a_bool() {
        let e = Event::new();
        let c: Bools = Bool::new_unchecked([1, 1]).into();
        let op = Xor::with_dom([e.into(), e.into()]).unwrap();
        assert_eq!(op.dom(), mono![e.into(), e.into()].into());
        assert_eq!(op.cod(), mono![c].into());
    }

    #[test]
    fn the_shift_of_an_event_by_a_bool_is_a_value_of_it() {
        let e = Event::new();
        let c: Bools = Bool::new_unchecked([1, 1]).into();
        let shift = Xor::with_dom([e.into(), c]).unwrap();
        assert_eq!(shift.dom(), mono![e.into(), c].into());
        assert_eq!(shift.cod(), mono![e.into()].into());
        // in either order
        let op = Xor::with_dom([c, e.into()]).unwrap();
        assert_eq!(op.dom(), mono![c, e.into()].into());
        assert_eq!(op.cod(), mono![e.into()].into());
        // each typing is its own operation
        let diff = Xor::with_dom([e.into(), e.into()]).unwrap();
        assert_ne!(op, shift);
        assert_ne!(shift, diff);
    }

    #[test]
    fn the_values_of_two_events_never_meet() {
        let (e, f) = (Event::new(), Event::new());
        let c: Bools = Bool::new_unchecked([1, 1]).into();
        assert!(Xor::with_dom([e.into(), f.into()]).is_err());
        assert_ne!(
            Xor::with_dom([e.into(), e.into()]).unwrap(),
            Xor::with_dom([f.into(), f.into()]).unwrap()
        );
        assert_ne!(
            Xor::with_dom([e.into(), c]).unwrap(),
            Xor::with_dom([f.into(), c]).unwrap()
        );
        // no event is made of booleans, nor shifted by a wider boolean
        assert!(Xor::with_dom([c, c]).is_err());
        let wide: Bools = Bool::new_unchecked([2, 2]).into();
        assert!(Xor::with_dom([e.into(), wide]).is_err());
        assert!(Xor::with_dom([wide, e.into()]).is_err());
    }

    #[test]
    fn display() {
        let e = Event::new();
        let c: Bools = Bool::new_unchecked([1, 1]).into();
        for dom in [[e.into(), e.into()], [e.into(), c], [c, e.into()]] {
            assert_eq!(Xor::with_dom(dom).unwrap().to_string(), "Xor");
        }
        assert_eq!(Even::with_cod([e]).to_string(), "Even");
    }

    #[test]
    fn the_initial_value_of_an_event_reads_nothing() {
        let e = Event::new();
        let op = Even::with_cod([e]);
        assert_eq!(op.dom(), mono![].into());
        assert_eq!(op.cod(), mono![e.into()].into());
        // each event has its own
        assert_ne!(op, Even::with_cod([Event::new()]));
        assert_eq!(op, Even::with_cod([e]));
    }
}

/// Tests for the operations of the scalar theory in `Op`, the operations of
/// all theories.
mod op {
    use base::mono;
    use base::poly::Boundary;
    use theory::bool::Bool;
    use theory::{Matrix, Sort};
    use theory::{event, event::Event};

    /// No matrix: the scalar operations carry none.
    #[derive(Debug)]
    struct Mat;

    impl Matrix for Mat {
        fn shape(&self) -> [usize; 2] {
            [1, 1]
        }
    }

    impl std::fmt::Display for Mat {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Mat")
        }
    }

    type Op = theory::Op<Mat>;

    #[test]
    fn the_operations_keep_their_boundary_and_display() {
        let b = Bool::new_unchecked([1, 1]);
        let ev = Event::new();
        let op = Op::Event(event::Xor::with_dom([ev.into(), b.into()]).unwrap().into());
        assert_eq!(op.dom(), mono![Sort::from(ev), Sort::from(b)].into());
        assert_eq!(op.cod(), mono![Sort::from(ev)].into());
        assert_eq!(op.to_string(), "Xor");

        let op = Op::Event(event::Even::with_cod([ev]).into());
        assert_eq!(op.dom(), mono![].into());
        assert_eq!(op.cod(), mono![Sort::from(ev)].into());
        assert_eq!(op.to_string(), "Even");
    }

    #[test]
    fn the_differences_write_the_booleans_of_the_matrix_theories() {
        let ev = Event::new();
        let op = Op::Event(event::Xor::with_dom([ev.into(), ev.into()]).unwrap().into());
        assert_eq!(
            op.cod(),
            mono![Sort::Bool(Bool::new_unchecked([1, 1]))].into()
        );
    }
}
