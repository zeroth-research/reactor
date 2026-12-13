use crate::Module;
use dataflow::diagram::{Block, Term};
use std::borrow::Cow;
use std::fmt;

use crate::var::Var;
use base::differentiable::{Differentiable, T};
use base::mono::{Boundary, Drop, Init, Mono, Rest, Skip};
use std::fmt::Debug;
use std::iter::Product;

//============================================================
// Interface
//============================================================

/// An interface of an atom: a list of variables kept in **declaration
/// order**, repetitions included.
///
/// Iteration and [`Interface::get`] follow the order in which the variables
/// were declared; membership is looked up linearly.
#[derive(Clone)]
pub struct Interface<S> {
    /// The variables, in declaration order.
    vars: Vec<Var<S>>,
}

impl<S> Interface<S> {
    /// Constructs the interface with no variables.
    pub fn empty() -> Self {
        Self { vars: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.vars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }

    /// Iterates over the variables in declaration order.
    pub fn iter(&self) -> std::slice::Iter<'_, Var<S>> {
        self.vars.iter()
    }

    /// Returns the `index`-th declared variable.
    pub fn get(&self, index: usize) -> Option<&Var<S>> {
        self.vars.get(index)
    }

    pub fn contains(&self, var: &Var<S>) -> bool {
        self.vars.contains(var)
    }

    /// Returns the tuple of the dtypes of the variables in the interface, in
    /// declaration order.
    //
    // It is named after `Var`'s `dtype`, which it collects, so keep the two
    // names in sync.
    pub fn dtype(&self) -> Mono<S>
    where
        S: Clone,
    {
        self.vars.iter().map(|v| v.dtype().clone()).collect()
    }

    /// Returns true if no variable belongs to both interfaces, in
    /// O(self.len() * other.len()) time.
    pub fn is_disjoint(&self, other: &Interface<S>) -> bool {
        self.vars.iter().all(|v| !other.contains(v))
    }
}

impl<S> Interface<S> {
    /// Collects the variables in the order they come, repetitions included.
    pub(crate) fn from_iter<V: IntoIterator<Item = Var<S>>>(iter: V) -> Self {
        Self {
            vars: iter.into_iter().collect(),
        }
    }
}

impl<S> IntoIterator for Interface<S> {
    type Item = Var<S>;
    type IntoIter = std::vec::IntoIter<Var<S>>;

    fn into_iter(self) -> Self::IntoIter {
        self.vars.into_iter()
    }
}

impl<'a, S> IntoIterator for &'a Interface<S> {
    type Item = &'a Var<S>;
    type IntoIter = std::slice::Iter<'a, Var<S>>;

    fn into_iter(self) -> Self::IntoIter {
        self.vars.iter()
    }
}

impl<S: Debug> Debug for Interface<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Interface {{ vars: {:?} }}", self.vars)
    }
}

//============================================================
// Atom
//============================================================

/// This data structure corresponds to the atom of reactive modules.
///
/// An atom has three interfaces of variables, in declaration order: the
/// controlled variables `ctrl`, the outputs of every block; the read
/// variables `read`, whose latched values are the first inputs of `next`
/// and `flow`; and the awaited variables `wait`, whose next values (or
/// derivatives) are the inputs of `init` and the last inputs of `next`
/// (resp. `flow`). The blocks match the interfaces through their
/// boundaries only, port by port:
///
/// ```text
///     init   : wait             -> ctrl
///     next   : read * wait      -> ctrl
///     flow   : read * T(wait)   -> T(ctrl)
/// ```
///
/// where each variable stands for its sort and `T` for the tangent sort.
#[derive(Debug, Clone)]
pub struct Atom<I, X, F, S> {
    /// Corresponds to ctr wires.
    ctrl: Interface<S>,
    /// Corresponds to read wires.
    read: Interface<S>,
    /// Corresponds to wait wires.
    wait: Interface<S>,
    /// Corresponds to the initial condition.
    init: Block<I, S>,
    /// Corresponds to the update action.
    next: Block<X, S>,
    /// Corresponds to the flow activity.
    flow: Block<F, S>,
}

impl<I, X, F, S> Atom<I, X, F, S> {
    /// Returns a reference to the initial action.
    pub fn init(&self) -> &Block<I, S> {
        &self.init
    }
    /// Returns a reference to the update action.
    pub fn next(&self) -> &Block<X, S> {
        &self.next
    }

    /// Returns a reference to the flow activity.
    pub fn flow(&self) -> &Block<F, S> {
        &self.flow
    }

    /// Returns a reference to the controlled variables.
    pub fn ctrl(&self) -> &Interface<S> {
        &self.ctrl
    }

    /// Returns a reference to the read variables.
    pub fn read(&self) -> &Interface<S> {
        &self.read
    }

    /// Returns a reference to the awaited variables.
    pub fn wait(&self) -> &Interface<S> {
        &self.wait
    }

    /// Returns true if this atom awaits the other atom.
    pub fn awaits(&self, other: &Atom<I, X, F, S>) -> bool {
        !self.wait.is_disjoint(&other.ctrl)
    }

    /// Constructs an atom with no variables and empty blocks.
    pub fn empty() -> Self {
        Self {
            ctrl: Interface::empty(),
            read: Interface::empty(),
            wait: Interface::empty(),
            init: Block::empty(),
            next: Block::empty(),
            flow: Block::empty(),
        }
    }
}

impl<I, X, F, S> Default for Atom<I, X, F, S> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<I, X, F, S> Atom<I, X, F, S>
where
    S: Clone + Debug + Eq + Differentiable<Tangent = S>,
{
    //============================================================
    // Private constructors
    //============================================================

    /// Constructs an atom **without performing any consistency checks**.
    ///
    /// It takes every component as given: [`Atom::new`] checks the blocks'
    /// boundaries against the interfaces before calling it, and the public
    /// constructors go through [`Atom::new`].
    ///
    /// # Parameters
    /// - `ctrl`: The controlled variables, whose next and derivative wires the blocks write.
    /// - `read`: The read variables, whose latched wires the blocks read.
    /// - `wait`: The awaited variables, whose next or derivative wires the blocks read.
    /// - `init`, `next`, `flow`: The blocks of the atom.
    ///
    /// # Returns
    /// The constructed atom.
    ///
    /// # Correctness
    /// This function performs **no validation** (beyond debug-only
    /// assertions). It is the caller’s responsibility to ensure that the
    /// interfaces and blocks are well-formed and consistent.
    fn new_unchecked(
        ctrl: Interface<S>,
        read: Interface<S>,
        wait: Interface<S>,
        init: Block<I, S>,
        next: Block<X, S>,
        flow: Block<F, S>,
    ) -> Self {
        #[cfg(debug_assertions)]
        {
            //================================================================================
            // Check declared variables
            //================================================================================
            debug_assert!(ctrl.is_disjoint(&wait));

            //================================================================================
            // Check the boundaries of the blocks:
            //   init   : wait             -> ctrl
            //   next   : read * wait      -> ctrl
            //   flow   : read * T(wait)   -> T(ctrl)
            //================================================================================
            debug_assert_eq!(init.dom(), wait.dtype());
            debug_assert_eq!(init.cod(), ctrl.dtype());
            debug_assert_eq!(next.dom(), read.dtype() * wait.dtype());
            debug_assert_eq!(next.cod(), ctrl.dtype());
            debug_assert_eq!(flow.dom(), read.dtype() * wait.dtype().map(T));
            debug_assert_eq!(flow.cod(), ctrl.dtype().map(T));
        }

        Self {
            ctrl,
            read,
            wait,
            init,
            next,
            flow,
        }
    }

    /// Constructs an atom from **declared** interfaces and blocks.
    ///
    /// The controlled, read, and awaited variables are taken as given, in
    /// declaration order, and the blocks are checked against them through
    /// their boundaries only, port by port, as in [`Atom`].
    ///
    /// # Parameters
    /// - `ctrl`: The controlled variables, the outputs of every block.
    /// - `read`: The read variables, the first inputs of `next` and `flow`.
    /// - `wait`: The awaited variables, the inputs of `init` and the last
    ///   inputs of `next` and `flow`.
    /// - `init`, `next`, `flow`: The blocks of the atom.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom if successful, or an error
    /// string if a controlled variable is declared twice, if a variable is
    /// both awaited and controlled, or if the domain or codomain of a block
    /// does not match the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], [`Atom::hybrid`] and the other public
    ///   constructors, which synthesise the blocks they are not given.
    fn new(
        ctrl: Interface<S>,
        read: Interface<S>,
        wait: Interface<S>,
        init: Block<I, S>,
        next: Block<X, S>,
        flow: Block<F, S>,
    ) -> Result<Self, String> {
        for (n, var) in ctrl.iter().enumerate() {
            if ctrl.iter().take(n).any(|v| v == var) {
                return Err(format!("Controlled variable {:?} is declared twice", var));
            }
            if wait.contains(var) {
                return Err(format!("Variable {:?} is both awaited and controlled", var));
            }
        }

        //================================================================================
        // Check the boundaries of the blocks, port by port in declaration order:
        //   init   : wait            -> ctrl
        //   next   : read * wait     -> ctrl
        //   flow   : read * T(wait)  -> T(ctrl)
        //================================================================================
        if init.dom() != wait.dtype() {
            return Err("Init domain mismatch".to_string());
        }
        if init.cod() != ctrl.dtype() {
            return Err("Init codomain mismatch".to_string());
        }
        if next.dom() != read.dtype() * wait.dtype() {
            return Err("Next domain mismatch".to_string());
        }
        if next.cod() != ctrl.dtype() {
            return Err("Next codomain mismatch".to_string());
        }
        if flow.dom() != read.dtype() * wait.dtype().map(T) {
            return Err("Flow domain mismatch".to_string());
        }
        if flow.cod() != ctrl.dtype().map(T) {
            return Err("Flow codomain mismatch".to_string());
        }

        Ok(Self::new_unchecked(ctrl, read, wait, init, next, flow))
    }

    //============================================================
    // Public constructors
    //============================================================

    /// Constructs a **sequential atom**: behaviour that evolves over discrete
    /// time steps.
    ///
    /// A sequential atom specifies an initialisation (`init`) and a discrete
    /// state update (`next`), relating the latched wires to the next wires
    /// across time steps. The flow is synthesised as the product of the
    /// dropping of each input and the rate at rest of each controlled
    /// variable, so the atom has no continuous dynamics.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed sequential atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::differential`], the continuous dual: only a flow, implicit skip update.
    /// - [`Atom::hybrid`], when both discrete and continuous dynamics are explicit.
    /// - [`Atom::combinatorial`], for time-independent, purely reactive behaviour.
    pub fn sequential<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        next: Block<X, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);

        // flow : read * T(wait) -> T(ctrl)
        let drop_read = read.iter().map(Var::dtype).cloned().map(Block::drop);
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(T).map(Block::drop);
        let rest_ctrl = ctrl.iter().map(Var::dtype).cloned().map(Block::rest);
        let flow = drop_read
            .chain(drop_wait)
            .chain(rest_ctrl)
            .product::<Result<Block<F, S>, String>>()?;

        Self::new(ctrl, read, wait, init, next, flow)
    }

    /// Constructs a **differential atom**: behaviour that evolves continuously.
    ///
    /// A differential atom specifies an initialisation (`init`) and a
    /// continuous evolution (`flow`) driving the derivative wires. The
    /// discrete update is synthesised as the product of the identity of
    /// each controlled variable, from its first latched port in `read`, and
    /// the dropping of every other input, so all change comes from the
    /// continuous dynamics; the controlled variables must therefore be in
    /// `read`, in the order of `ctrl`.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed differential atom if successful,
    /// or an error string if the controlled variables are not read in their
    /// order, or if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], the discrete dual: only an update, zero flow.
    /// - [`Atom::hybrid`], when both discrete and continuous dynamics are explicit.
    pub fn differential<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        flow: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);
        // next : read * wait -> ctrl, keeping the controlled variables, in order, from
        // the ports of `read`, and dropping every other port
        let mut due = ctrl.iter().peekable();
        let skip_or_drop_read: Vec<_> = read
            .iter()
            .map(|v| match due.next_if_eq(&v) {
                Some(_) => Skip::skip(v.dtype().clone()),
                None => Drop::drop(v.dtype().clone()),
            })
            .collect();
        if due.peek().is_some() {
            return Err(format!(
                "Controlled variables {:?} are not read in order",
                ctrl
            ));
        }
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(Drop::drop);
        let next = skip_or_drop_read
            .into_iter()
            .chain(drop_wait)
            .product::<Result<Block<X, S>, String>>()?;

        Self::new(ctrl, read, wait, init, next, flow)
    }

    /// Constructs a **hybrid atom**, combining discrete and continuous dynamics.
    ///
    /// A hybrid atom specifies all three blocks explicitly: an initialisation
    /// (`init`), a discrete state update (`next`), and a continuous
    /// evolution (`flow`) driving the derivative wires. It is the most
    /// general constructor from terms; [`Atom::sequential`] and
    /// [`Atom::differential`] are the special cases where the flow (resp.
    /// the update) is synthesised automatically.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed hybrid atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], for purely discrete behaviour (flow is zero).
    /// - [`Atom::differential`], for purely continuous behaviour (update is skip).
    pub fn hybrid<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        next: Block<X, S>,
        flow: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);

        Self::new(ctrl, read, wait, init, next, flow)
    }

    /// Constructs a **constant atom**: variables that are set once at
    /// initialisation and then hold their value forever.
    ///
    /// Only the initialisation is given, which reads the awaited variables.
    /// The update is synthesised as the product of the identity of each
    /// controlled variable and the dropping of each awaited one, keeping the
    /// latched value at every step, so the controlled variables are the read
    /// ones; the flow is synthesised as
    /// the product of the dropping of each input and the rate at rest of
    /// each controlled variable, so the values never drift.
    ///
    /// # Parameters
    /// - `ctrl`, `wait`: The controlled and awaited variables, as in [`Atom`].
    /// - `init`: The block of the (only) assignment of the variables, `wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], when the variables also evolve over time.
    pub fn constant<C, W>(ctrl: C, wait: W, init: Block<I, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);
        let wait = Interface::from_iter(wait);
        // the synthesised update reads the controlled latched wires
        let read: Interface<S> = ctrl.clone();

        // next : read * wait -> ctrl
        let skip_read = read.iter().map(Var::dtype).cloned().map(Skip::skip);
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(Drop::drop);
        let next = skip_read
            .chain(drop_wait)
            .product::<Result<Block<X, S>, String>>()?;
        // flow : read * T(wait) -> T(ctrl)
        let drop_read = read.iter().map(Var::dtype).cloned().map(Block::drop);
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(T).map(Block::drop);
        let rest_ctrl = ctrl.iter().map(Var::dtype).cloned().map(Block::rest);
        let flow = drop_read
            .chain(drop_wait)
            .chain(rest_ctrl)
            .product::<Result<Block<F, S>, String>>()?;

        Self::new(ctrl, read, wait, init, next, flow)
    }

    /// Constructs a **combinatorial atom**: purely reactive behaviour without
    /// temporal state.
    ///
    /// A combinatorial atom specifies a single block of assignments (`assign`)
    /// relating next wires *within the same time step*: it reads the awaited
    /// variables only, and reads no latched wire. The same block serves as
    /// both initialisation and update, and the flow is synthesised as the
    /// product of the dropping of each input and the rate at rest of each
    /// controlled variable, so the atom is time-independent.
    ///
    /// # Parameters
    /// - `ctrl`, `wait`: The controlled and awaited variables, as in [`Atom`].
    /// - `assign`: The block of the assignments, `wait -> ctrl`, serving as both
    ///   init and update.
    ///
    /// # Returns
    /// A `Result` containing the constructed combinatorial atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], the stateful dual with explicit time evolution.
    /// - [`Module::combinatorial`], for combinatorial modules.
    pub fn combinatorial<T, C, W>(ctrl: C, wait: W, assign: Block<T, S>) -> Result<Self, String>
    where
        T: Into<I> + Into<X> + Clone,
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);
        let wait = Interface::from_iter(wait);

        // assign : wait -> ctrl, as init and as update (no read variables)
        let init: Block<I, S> = Block::convert(assign.clone());
        let next: Block<X, S> = Block::convert(assign);
        // flow : T(wait) -> T(ctrl)
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(T).map(Block::drop);
        let rest_ctrl = ctrl.iter().map(Var::dtype).cloned().map(Block::rest);
        let flow = drop_wait
            .chain(rest_ctrl)
            .product::<Result<Block<F, S>, String>>()?;

        Self::new(ctrl, Interface::empty(), wait, init, next, flow)
    }

    //============================================================
    // Constructors with an implicit init
    //============================================================

    /// Constructs an atom as [`Atom::hybrid`], with the init left **implicit**:
    /// every controlled variable starts at the initial value of its sort, and
    /// the atom then evolves by `next` at each discrete step and by `flow` in
    /// continuous time.
    ///
    /// The init it synthesises, `wait -> ctrl`, is the product of the dropping
    /// of each awaited variable and of the initial value of each controlled
    /// variable: the initial state depends on no input. The initial value of a
    /// sort is its [`Init`]; a sort may have none.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom::hybrid`].
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom, or an error string if a
    /// controlled variable has a sort with no initial value, or if [`Atom::hybrid`]
    /// rejects the interfaces and blocks.
    ///
    /// # See Also
    /// - [`Atom::hybrid`], with an explicit init.
    /// - [`Atom::reset`] and [`Atom::relaxed`], the purely discrete and the
    ///   purely continuous cases, which synthesise `flow` (resp. `next`) too.
    pub fn implicit<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        next: Block<X, S>,
        flow: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);
        let wait = Interface::from_iter(wait);

        // init : wait -> ctrl, implicit
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(Drop::drop);
        let init_ctrl = ctrl.iter().map(Var::dtype).cloned().map(Init::init);
        let init = drop_wait
            .chain(init_ctrl)
            .product::<Result<Block<I, S>, String>>()?;

        Self::hybrid(ctrl, read, wait, init, next, flow)
    }

    /// Constructs a **reset** atom: a sequential atom as [`Atom::sequential`]
    /// whose controlled variables start at the initial value of their sort, as
    /// in [`Atom::implicit`].
    ///
    /// It behaves as a register: each controlled variable holds its value in
    /// continuous time (the flow is synthesised at rest, as in
    /// [`Atom::sequential`]), latches the value `next` gives it at each discrete
    /// step, and starts from its reset value, the initial value of its sort.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom::hybrid`].
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom, or an error string if a
    /// controlled variable has a sort with no initial value, or if the blocks
    /// do not conform to the interfaces.
    ///
    /// # Naming
    /// In electrical engineering, a circuit is *reset* when each of its
    /// registers is put at its reset value, as here at the initial value of
    /// its sort.
    ///
    /// # See Also
    /// - [`Atom::sequential`], with an explicit init.
    /// - [`Atom::relaxed`], its continuous counterpart.
    pub fn reset<C, R, W>(ctrl: C, read: R, wait: W, next: Block<X, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Drop<Error = String> + Product,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);
        let wait = Interface::from_iter(wait);

        // init : wait -> ctrl, implicit
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(Drop::drop);
        let init_ctrl = ctrl.iter().map(Var::dtype).cloned().map(Init::init);
        let init = drop_wait
            .chain(init_ctrl)
            .product::<Result<Block<I, S>, String>>()?;

        Self::sequential(ctrl, read, wait, init, next)
    }

    /// Constructs a **relaxed** atom: a differential atom as
    /// [`Atom::differential`] whose controlled variables start at the initial
    /// value of their sort, as in [`Atom::implicit`].
    ///
    /// It behaves as an integrator started at rest: each controlled variable
    /// starts at the initial value of its sort, evolves by `flow` in continuous
    /// time, and keeps its value at each discrete step (the update is
    /// synthesised as skip, as in [`Atom::differential`]).
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom::hybrid`].
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom, or an error string if a
    /// controlled variable has a sort with no initial value, or if the blocks
    /// do not conform to the interfaces.
    ///
    /// # Naming
    /// In systems theory, a system is *relaxed*, or *initially at rest*, when
    /// it starts in its zero state, as here at the initial value of each sort.
    ///
    /// # See Also
    /// - [`Atom::differential`], with an explicit init.
    /// - [`Atom::reset`], its discrete counterpart.
    pub fn relaxed<C, R, W>(ctrl: C, read: R, wait: W, flow: Block<F, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Drop<Error = String> + Product,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);
        let wait = Interface::from_iter(wait);

        // init : wait -> ctrl, implicit
        let drop_wait = wait.iter().map(Var::dtype).cloned().map(Drop::drop);
        let init_ctrl = ctrl.iter().map(Var::dtype).cloned().map(Init::init);
        let init = drop_wait
            .chain(init_ctrl)
            .product::<Result<Block<I, S>, String>>()?;

        Self::differential(ctrl, read, wait, init, flow)
    }

    /// Constructs an **initial** atom: a constant atom as [`Atom::constant`],
    /// awaiting nothing, whose controlled variables hold the initial value of
    /// their sort forever.
    ///
    /// Its init sets each controlled variable to its initial value, as in
    /// [`Atom::implicit`]; its update keeps it at each discrete step and its
    /// flow rests it in continuous time, as in [`Atom::constant`].
    ///
    /// # Parameters
    /// - `ctrl`: The controlled variables.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom, or an error string if a
    /// controlled variable has a sort with no initial value.
    ///
    /// # Naming
    /// The atom is its initial state, held: the name is that of the values
    /// it takes, the initial values of the sorts, which it never leaves.
    ///
    /// # See Also
    /// - [`Atom::constant`], with an explicit init and awaited variables.
    pub fn initial<C>(ctrl: C) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Product,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let ctrl = Interface::from_iter(ctrl);

        // init : I -> ctrl, implicit
        let init_ctrl = ctrl.iter().map(Var::dtype).cloned().map(Init::init);
        let init = init_ctrl.product::<Result<Block<I, S>, String>>()?;

        Self::constant(ctrl, [], init)
    }
}

//============================================================
// Display routines
//============================================================

pub struct Display<'a, I, X, F, S, N>
where
    N: Fn(&Var<S>) -> Cow<'a, str>,
{
    atom: &'a Atom<I, X, F, S>,
    name: N,
    typed: bool,
}

impl<'a, I, X, F, S, N> Display<'a, I, X, F, S, N>
where
    I: fmt::Display,
    X: fmt::Display,
    F: fmt::Display,
    S: fmt::Display,
    N: Fn(&Var<S>) -> Cow<'a, str>,
{
    fn fmt_vars<V: Iterator<Item = &'a Var<S>>>(
        &self,
        f: &mut fmt::Formatter<'_>,
        iter: V,
    ) -> fmt::Result {
        for (i, var) in iter.enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            if self.typed {
                write!(f, "{}", var.with_name((self.name)(var)))?;
            } else {
                write!(f, "{}", (self.name)(var))?;
            }
        }
        Ok(())
    }

    fn fmt_terms<T: 'a + fmt::Display, U: Iterator<Item = &'a Term<T, S>>>(
        &self,
        f: &mut fmt::Formatter<'_>,
        iter: U,
        pad: &str,
    ) -> fmt::Result {
        // the argument annotation makes the closure higher-ranked over the
        // wire's lifetime, as `with_wirenames`'s `Fn` bound requires
        let name = |w: &dataflow::diagram::Wire<S>| w.untyped().to_string();

        for term in iter {
            let display = term.with_wirenames(name);
            writeln!(f, "{pad}{}", display)?;
        }
        Ok(())
    }

    pub fn fmt_indent(&self, f: &mut fmt::Formatter<'_>, pad: &str) -> fmt::Result {
        const BOLD: &str = "\x1b[1m";
        const RESET: &str = "\x1b[0m";
        const INDENT: &str = "  ";

        let a = self.atom;
        write!(f, "{pad}{BOLD}atom{RESET}")?;
        write!(f, " {BOLD}controls{RESET} ")?;
        self.fmt_vars(f, a.ctrl.iter())?;
        if !a.read.is_empty() {
            write!(f, " {BOLD}reads{RESET} ")?;
            self.fmt_vars(f, a.read.iter())?;
        }
        if !a.wait.is_empty() {
            write!(f, " {BOLD}awaits{RESET} ")?;
            self.fmt_vars(f, a.wait.iter())?;
        }
        let tpad = format!("{pad}{INDENT}");
        writeln!(f, "\n{pad}{BOLD}init{RESET}")?;
        self.fmt_terms(f, a.init.iter(), tpad.as_str())?;
        writeln!(f, "{pad}{BOLD}flow{RESET}")?;
        self.fmt_terms(f, a.flow.iter(), tpad.as_str())?;
        writeln!(f, "{pad}{BOLD}next{RESET}")?;
        self.fmt_terms(f, a.next.iter(), tpad.as_str())?;

        Ok(())
    }
}

impl<'a, I, X, F, S, N> fmt::Display for Display<'a, I, X, F, S, N>
where
    I: fmt::Display,
    X: fmt::Display,
    F: fmt::Display,
    S: fmt::Display,
    N: Fn(&Var<S>) -> Cow<'a, str>,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.fmt_indent(f, "")
    }
}

impl<I, X, D, S> Atom<I, X, D, S>
where
    I: fmt::Display,
    X: fmt::Display,
    D: fmt::Display,
    S: fmt::Display,
{
    pub fn with_varnames<'a, N, R>(
        &'a self,
        name: N,
    ) -> Display<'a, I, X, D, S, impl Fn(&Var<S>) -> Cow<'a, str>>
    where
        N: Fn(&Var<S>) -> R,
        R: Into<Cow<'a, str>>,
    {
        Display {
            atom: self,
            name: move |v: &Var<S>| name(v).into(),
            typed: true,
        }
    }

    pub fn with_varnames_untyped<'a, N, R>(
        &'a self,
        name: N,
    ) -> Display<'a, I, X, D, S, impl Fn(&Var<S>) -> Cow<'a, str>>
    where
        N: Fn(&Var<S>) -> R,
        R: Into<Cow<'a, str>>,
    {
        Display {
            atom: self,
            name: move |v: &Var<S>| name(v).into(),
            typed: false,
        }
    }
}

//============================================================
// Atomic modules
//============================================================

impl<I, X, F, S> Module<I, X, F, S>
where
    S: Clone + Debug + Eq + Differentiable<Tangent = S>,
{
    /// Constructs a **sequential module**: behaviour that evolves over
    /// discrete time steps.
    ///
    /// A sequential module specifies an initialisation and a discrete state
    /// update; it has no continuous dynamics. It is composed of a single
    /// [`Atom::sequential`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::sequential`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed sequential module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::differential`] and [`Module::hybrid`], when continuous
    ///   dynamics are involved.
    /// - [`Module::combinatorial`], for stateless, time-independent modules.
    /// - [`Atom::sequential`], for creating individual sequential atoms.
    pub fn sequential<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        next: Block<X, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::sequential(ctrl, read, wait, init, next)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **differential module**: behaviour that evolves
    /// continuously.
    ///
    /// A differential module specifies an initialisation and a continuous
    /// evolution of the derivatives; the discrete update is an implicit skip.
    /// It is composed of a single [`Atom::differential`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::differential`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed differential module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::sequential`], the discrete dual: only an update, no continuous dynamics.
    /// - [`Module::hybrid`], when both discrete and continuous dynamics are explicit.
    /// - [`Atom::differential`], for creating individual differential atoms.
    pub fn differential<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        flow: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::differential(ctrl, read, wait, init, flow)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **hybrid module**, combining discrete updates with
    /// continuous dynamics.
    ///
    /// A hybrid module specifies all three blocks explicitly — initialisation,
    /// discrete update, and continuous flow. It is composed of a single
    /// [`Atom::hybrid`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::hybrid`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed hybrid module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::sequential`] and [`Module::differential`], the purely
    ///   discrete and purely continuous special cases.
    /// - [`Atom::hybrid`], for creating individual hybrid atoms.
    pub fn hybrid<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        next: Block<X, S>,
        flow: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::hybrid(ctrl, read, wait, init, next, flow)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **constant module**: variables that are set once at
    /// initialisation and then hold their value forever.
    ///
    /// Only the initialisation is given; the variables are held by an implicit
    /// skip update and have no continuous dynamics. It is composed of a single
    /// [`Atom::constant`] atom, and is **fully observable**: use
    /// [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `wait`: The controlled and awaited variables of the module's
    ///   atom, as in [`Atom::constant`].
    /// - `init`: The block of the (only) assignment of the variables, `wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::constant`], for creating individual constant atoms.
    pub fn constant<C, W>(ctrl: C, wait: W, init: Block<I, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::constant(ctrl, wait, init)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **combinatorial module**: a stateless, time-independent
    /// relationship between observable wires.
    ///
    /// A combinatorial module specifies a single block of assignments
    /// computing the outputs from the inputs within the same time step. It is
    /// composed of a single [`Atom::combinatorial`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `wait`: The controlled and awaited variables of the module's
    ///   atom, as in [`Atom::combinatorial`].
    /// - `assign`: The block of the assignments, `wait -> ctrl`, serving as both
    ///   init and update.
    ///
    /// # Returns
    /// A `Result` containing the constructed combinatorial module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::sequential`], the stateful dual with explicit time evolution.
    /// - [`Atom::combinatorial`], for creating individual combinatorial atoms.
    pub fn combinatorial<T, C, W>(ctrl: C, wait: W, assign: Block<T, S>) -> Result<Self, String>
    where
        T: Into<I> + Into<X> + Clone,
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::combinatorial(ctrl, wait, assign)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a module as [`Module::hybrid`], with the init left
    /// **implicit**: every controlled variable starts at the initial value of
    /// its sort, and the module then evolves by `next` at each discrete step
    /// and by `flow` in continuous time.
    ///
    /// It is composed of a single [`Atom::implicit`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::hybrid`].
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed module, or an error string if a
    /// controlled variable has a sort with no initial value, or if the blocks
    /// do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::hybrid`], with an explicit init.
    /// - [`Module::reset`] and [`Module::relaxed`], the purely discrete and the
    ///   purely continuous cases.
    /// - [`Atom::implicit`], for creating individual atoms.
    pub fn implicit<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        next: Block<X, S>,
        flow: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::implicit(ctrl, read, wait, next, flow)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **reset** module: a sequential module as
    /// [`Module::sequential`] whose controlled variables start at the initial
    /// value of their sort.
    ///
    /// It behaves as a register: each controlled variable holds its value in
    /// continuous time, latches the value `next` gives it at each discrete
    /// step, and starts from its reset value, the initial value of its sort.
    /// It is composed of a single [`Atom::reset`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::hybrid`].
    /// - `next`: The block of the discrete state update, `read * wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed module, or an error string if a
    /// controlled variable has a sort with no initial value, or if the blocks
    /// do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::sequential`], with an explicit init.
    /// - [`Module::relaxed`], its continuous counterpart.
    /// - [`Atom::reset`], for creating individual atoms.
    pub fn reset<C, R, W>(ctrl: C, read: R, wait: W, next: Block<X, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Drop<Error = String> + Product,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::reset(ctrl, read, wait, next)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **relaxed** module: a differential module as
    /// [`Module::differential`] whose controlled variables start at the
    /// initial value of their sort.
    ///
    /// It behaves as an integrator started at rest: each controlled variable
    /// starts at the initial value of its sort, evolves by `flow` in continuous
    /// time, and keeps its value at each discrete step. It is composed of a
    /// single [`Atom::relaxed`] atom, and is **fully observable**: use
    /// [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::hybrid`].
    /// - `flow`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed module, or an error string if a
    /// controlled variable has a sort with no initial value, or if the blocks
    /// do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::differential`], with an explicit init.
    /// - [`Module::reset`], its discrete counterpart.
    /// - [`Atom::relaxed`], for creating individual atoms.
    pub fn relaxed<C, R, W>(ctrl: C, read: R, wait: W, flow: Block<F, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Drop<Error = String> + Product,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::relaxed(ctrl, read, wait, flow)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs an **initial** module: a constant module as
    /// [`Module::constant`], awaiting nothing, whose controlled variables hold
    /// the initial value of their sort forever.
    ///
    /// It is composed of a single [`Atom::initial`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`: The controlled variables.
    ///
    /// # Returns
    /// A `Result` containing the constructed module, or an error string if a
    /// controlled variable has a sort with no initial value.
    ///
    /// # See Also
    /// - [`Module::constant`], with an explicit init and awaited variables.
    /// - [`Atom::initial`], for creating individual atoms.
    pub fn initial<C>(ctrl: C) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        Block<I, S>: Boundary<Gen = S> + Init<Error = String> + Product,
        Block<X, S>: Boundary<Gen = S> + Skip<Error = String> + Drop<Error = String> + Product,
        Block<F, S>: Boundary<Gen = S> + Rest<Error = String> + Drop<Error = String> + Product,
    {
        let atom = Atom::initial(ctrl)?;
        Self::observable(std::iter::once(atom))
    }
}

#[cfg(test)]
mod tests {
    use super::Interface;
    use crate::var::Var;
    use base::differentiable::Differentiable;
    use base::mono::Mono;

    /// The sorts of the tests, named by strings: each its own tangent sort.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
    struct Sort(&'static str);

    impl Differentiable for Sort {
        type Tangent = Self;

        fn tangent(self) -> Self {
            self
        }
    }

    /// An atom interface keeps the declaration order, not the creation order of
    /// its variables, and still answers membership.
    #[test]
    fn interface_keeps_declaration_order() {
        let x = Var::new(Sort("real"));
        let y = Var::new(Sort("real"));
        let z = Var::new(Sort("real"));

        let i = Interface::from_iter([z, x, y]);

        assert_eq!(i.iter().copied().collect::<Vec<_>>(), vec![z, x, y]);
        assert_eq!(i.get(0), Some(&z));
        assert_eq!(i.get(1), Some(&x));
        assert_eq!(i.get(3), None);
        assert!(i.contains(&z));
        assert_eq!(i.into_iter().collect::<Vec<_>>(), vec![z, x, y]);
    }

    /// An atom interface keeps repeated variables, each at its declared
    /// position.
    #[test]
    fn interface_keeps_duplicates() {
        let x = Var::new(Sort("real"));
        let y = Var::new(Sort("real"));

        let i = Interface::from_iter([y, x, y, x]);
        assert_eq!(i.len(), 4);
        assert_eq!(i.iter().copied().collect::<Vec<_>>(), vec![y, x, y, x]);
        assert_eq!(i.get(2), Some(&y));
        assert!(i.contains(&x));
    }

    /// Membership and disjointness do not depend on the declaration order.
    #[test]
    fn interface_membership_and_disjointness() {
        let x = Var::new(Sort("real"));
        let y = Var::new(Sort("real"));
        let z = Var::new(Sort("real"));

        let xy = Interface::from_iter([y, x]);
        let zy = Interface::from_iter([z, y]);
        let z_ = Interface::from_iter([z]);
        let empty = Interface::<Sort>::empty();

        assert!(!xy.contains(&z) & zy.contains(&y));
        assert!(!xy.is_disjoint(&zy) & !zy.is_disjoint(&xy));
        assert!(xy.is_disjoint(&z_) & z_.is_disjoint(&xy));
        assert!(empty.is_empty() & empty.is_disjoint(&xy) & xy.is_disjoint(&empty));
        assert!(!empty.contains(&x));
    }

    /// The tuple type of an interface is the sorts of its variables, in
    /// declaration order.
    #[test]
    fn interface_dtype() {
        let b = Var::new(Sort("bool"));
        let r = Var::new(Sort("real"));

        let i = Interface::from_iter([r, b, r]);
        let expected: Mono<_> = Mono::from_iter([Sort("real"), Sort("bool"), Sort("real")]);
        assert_eq!(i.dtype(), expected);
        assert_eq!(Interface::<Sort>::empty().dtype(), Mono::from_iter([]));
    }
}
