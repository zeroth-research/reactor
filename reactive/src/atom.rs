use crate::Module;
use dataflow::diagram::{Block, Term};
use std::borrow::Cow;
use std::fmt;
use theory::{Combinatorial, Differential, Sequential};

use crate::var::Var;
use base::differentiable::{Differentiable, T};
use base::mono::{Boundary, Mono};
use std::fmt::Debug;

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
/// variables `read`, whose latched values are the first inputs of `update`
/// and `delay`; and the awaited variables `wait`, whose next values (or
/// derivatives) are the inputs of `init` and the last inputs of `update`
/// (resp. `delay`). The blocks match the interfaces through their
/// boundaries only, port by port:
///
/// ```text
///     init   : wait             -> ctrl
///     update : read * wait      -> ctrl
///     delay  : read * T(wait)   -> T(ctrl)
/// ```
///
/// where each variable stands for its sort and `T` for the tangent sort.
#[derive(Debug, Clone)]
pub struct Atom<I, J, F, S>
where
    I: Combinatorial<S>,
    J: Sequential<S>,
    F: Differential<S>,
{
    /// Corresponds to ctr wires.
    ctrl: Interface<S>,
    /// Corresponds to read wires.
    read: Interface<S>,
    /// Corresponds to wait wires.
    wait: Interface<S>,
    /// Corresponds to the initial condition.
    init: Block<I, S>,
    /// Corresponds to the update action.
    update: Block<J, S>,
    /// Corresponds to the delay activity.
    delay: Block<F, S>,
}

impl<I, J, F, S> Atom<I, J, F, S>
where
    I: Combinatorial<S>,
    J: Sequential<S>,
    F: Differential<S>,
{
    /// Returns a reference to the initial action.
    pub fn init(&self) -> &Block<I, S> {
        &self.init
    }
    /// Returns a reference to the update action.
    pub fn update(&self) -> &Block<J, S> {
        &self.update
    }

    /// Returns a reference to the delay activity.
    pub fn delay(&self) -> &Block<F, S> {
        &self.delay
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
    pub fn awaits(&self, other: &Atom<I, J, F, S>) -> bool {
        !self.wait.is_disjoint(&other.ctrl)
    }

    /// Constructs an atom with no variables and empty blocks.
    pub fn empty() -> Self {
        Self {
            ctrl: Interface::empty(),
            read: Interface::empty(),
            wait: Interface::empty(),
            init: Block::empty(),
            update: Block::empty(),
            delay: Block::empty(),
        }
    }
}

impl<I, J, F, S> Default for Atom<I, J, F, S>
where
    I: Combinatorial<S>,
    J: Sequential<S>,
    F: Differential<S>,
{
    fn default() -> Self {
        Self::empty()
    }
}

impl<I, J, F, S> Atom<I, J, F, S>
where
    I: Combinatorial<S>,
    J: Sequential<S>,
    F: Differential<S>,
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
    /// - `init`, `update`, `delay`: The blocks of the atom.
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
        update: Block<J, S>,
        delay: Block<F, S>,
    ) -> Self {
        #[cfg(debug_assertions)]
        {
            //================================================================================
            // Check declared wires
            //================================================================================
            debug_assert!(ctrl.is_disjoint(&wait));

            //================================================================================
            // Check init block
            //================================================================================
            // all control X wires are written
            debug_assert!(ctrl.iter().map(Var::nxt).all(|w| init.write().contains(w)));

            //================================================================================
            // Check update block
            //================================================================================
            let citer = ctrl.iter();
            debug_assert!(citer.map(Var::nxt).all(|w| update.write().contains(w)));

            //================================================================================
            // Check delay block
            //================================================================================
            // all control d wires are written
            debug_assert!(ctrl.iter().map(Var::der).all(|w| delay.write().contains(w)));
        }

        Self {
            ctrl,
            read,
            wait,
            init,
            update,
            delay,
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
    /// - `read`: The read variables, the first inputs of `update` and `delay`.
    /// - `wait`: The awaited variables, the inputs of `init` and the last
    ///   inputs of `update` and `delay`.
    /// - `init`, `update`, `delay`: The blocks of the atom.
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
        update: Block<J, S>,
        delay: Block<F, S>,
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
        //   update : read * wait     -> ctrl
        //   delay  : read * T(wait)  -> T(ctrl)
        //================================================================================
        if init.dom() != wait.dtype() {
            return Err("Init domain mismatch".to_string());
        }
        if init.cod() != ctrl.dtype() {
            return Err("Init codomain mismatch".to_string());
        }
        if update.dom() != read.dtype() * wait.dtype() {
            return Err("Update domain mismatch".to_string());
        }
        if update.cod() != ctrl.dtype() {
            return Err("Update codomain mismatch".to_string());
        }
        if delay.dom() != read.dtype() * wait.dtype().map(T) {
            return Err("Delay domain mismatch".to_string());
        }
        if delay.cod() != ctrl.dtype().map(T) {
            return Err("Delay codomain mismatch".to_string());
        }

        Ok(Self::new_unchecked(ctrl, read, wait, init, update, delay))
    }

    //============================================================
    // Public constructors
    //============================================================

    /// Constructs a **sequential atom**: behaviour that evolves over discrete
    /// time steps.
    ///
    /// A sequential atom specifies an initialisation (`init`) and a discrete
    /// state update (`update`), relating the latched wires to the next wires
    /// across time steps. The delay is synthesised as `ZERO`, so the atom has
    /// no continuous dynamics.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed sequential atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::differential`], the continuous dual: only a delay, implicit skip update.
    /// - [`Atom::hybrid`], when both discrete and continuous dynamics are explicit.
    /// - [`Atom::combinatorial`], for time-independent, purely reactive behaviour.
    pub fn sequential<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        update: Block<J, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);

        let read_ltc = read.iter().map(Var::ltc).cloned();
        let wait_der = wait.iter().map(Var::der).cloned();
        let ctrl_der = ctrl.iter().map(Var::der).cloned();

        // delay : read * T(wait) -> T(ctrl), synthesised
        let delay_in = read_ltc.chain(wait_der);
        let delay = Block::zero(delay_in, ctrl_der)?;

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs a **differential atom**: behaviour that evolves continuously.
    ///
    /// A differential atom specifies an initialisation (`init`) and a
    /// continuous evolution (`delay`) driving the derivative wires. The
    /// discrete update is synthesised as one `SKIP` term per controlled
    /// variable, copying the latched value to the next wire, so all change
    /// comes from the continuous dynamics; it reads the controlled
    /// variables, which must therefore be in `read`.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed differential atom if successful,
    /// or an error string if a controlled variable is not read, or if the
    /// blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], the discrete dual: only an update, zero delay.
    /// - [`Atom::hybrid`], when both discrete and continuous dynamics are explicit.
    pub fn differential<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        delay: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);
        // the synthesised SKIP reads the controlled latched wires
        for var in ctrl.iter() {
            if !read.contains(var) {
                return Err(format!("Controlled variable {:?} is not read", var));
            }
        }

        let read_ltc = read.iter().map(Var::ltc).cloned();
        let wait_nxt = wait.iter().map(Var::nxt).cloned();
        let ctrl_ltc = ctrl.iter().map(Var::ltc).cloned();
        let ctrl_nxt = ctrl.iter().map(Var::nxt).cloned();

        // update : read * wait -> ctrl, synthesised
        let update_in = read_ltc.chain(wait_nxt);
        let update = Block::skip(update_in, ctrl_nxt, ctrl_ltc)?;

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs a **hybrid atom**, combining discrete and continuous dynamics.
    ///
    /// A hybrid atom specifies all three blocks explicitly: an initialisation
    /// (`init`), a discrete state update (`update`), and a continuous
    /// evolution (`delay`) driving the derivative wires. It is the most
    /// general constructor from terms; [`Atom::sequential`] and
    /// [`Atom::differential`] are the special cases where the delay (resp.
    /// the update) is synthesised automatically.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed hybrid atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], for purely discrete behaviour (delay is zero).
    /// - [`Atom::differential`], for purely continuous behaviour (update is skip).
    pub fn hybrid<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        init: Block<I, S>,
        update: Block<J, S>,
        delay: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs a **jump atom**: sequential behaviour whose
    /// initial state is left unconstrained.
    ///
    /// Only the update is given. The initialisation is synthesised as one
    /// `HAVOC` term per controlled variable, so their initial values are
    /// arbitrary, and the delay is synthesised as `ZERO`, so the atom has no
    /// continuous dynamics.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::sequential`], when the initial state is constrained explicitly.
    /// - [`Atom::constant`], the dual: only the initial state, no update.
    pub fn jump<C, R, W>(ctrl: C, read: R, wait: W, update: Block<J, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);

        let read_ltc = read.iter().map(Var::ltc).cloned();
        let wait_nxt = wait.iter().map(Var::nxt).cloned();
        let wait_der = wait.iter().map(Var::der).cloned();
        let ctrl_nxt = ctrl.iter().map(Var::nxt).cloned();
        let ctrl_der = ctrl.iter().map(Var::der).cloned();

        // init : wait -> ctrl, synthesised
        let init = Block::havoc(wait_nxt, ctrl_nxt)?;
        // delay : read * T(wait) -> T(ctrl), synthesised
        let delay_in = read_ltc.chain(wait_der);
        let delay = Block::zero(delay_in, ctrl_der)?;

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs an **uninitialized atom**: discrete and continuous
    /// dynamics with an unconstrained initial state.
    ///
    /// The discrete update and the continuous delay are given; the
    /// initialisation is synthesised as one `HAVOC` term per controlled
    /// variable, so the initial values are arbitrary.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed atom if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::hybrid`], when the initial state is constrained explicitly.
    /// - [`Atom::jump`] and [`Atom::flow`], the purely discrete and purely
    ///   continuous special cases.
    pub fn uninitialized<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        update: Block<J, S>,
        delay: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);

        let wait_nxt = wait.iter().map(Var::nxt).cloned();
        let ctrl_nxt = ctrl.iter().map(Var::nxt).cloned();

        // init : wait -> ctrl, synthesised
        let init = Block::havoc(wait_nxt, ctrl_nxt)?;

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs a **constant atom**: variables that are set once at
    /// initialisation and then hold their value forever.
    ///
    /// Only the initialisation is given, which reads the awaited variables.
    /// The update is synthesised as one `SKIP` term per controlled variable,
    /// copying the latched value to the next wire at every step, so the
    /// controlled variables are the read ones; the delay is synthesised as
    /// `ZERO`, so the values never drift.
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
    /// - [`Atom::jump`], the dual: only an update, arbitrary initial state.
    /// - [`Atom::sequential`], when the variables also evolve over time.
    pub fn constant<C, W>(ctrl: C, wait: W, init: Block<I, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let wait = Interface::from_iter(wait);
        // the synthesised SKIP reads the controlled latched wires
        let read: Interface<S> = ctrl.clone();

        let read_ltc = read.iter().map(Var::ltc).cloned();
        let wait_nxt = wait.iter().map(Var::nxt).cloned();
        let wait_der = wait.iter().map(Var::der).cloned();
        let ctrl_ltc = ctrl.iter().map(Var::ltc).cloned();
        let ctrl_nxt = ctrl.iter().map(Var::nxt).cloned();
        let ctrl_der = ctrl.iter().map(Var::der).cloned();

        // update : read * wait -> ctrl, synthesised
        let update_in = read_ltc.clone().chain(wait_nxt);
        let update = Block::skip(update_in, ctrl_nxt, ctrl_ltc)?;
        // delay : read * T(wait) -> T(ctrl), synthesised
        let delay_in = read_ltc.chain(wait_der);
        let delay = Block::zero(delay_in, ctrl_der)?;

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs a **hold atom**: variables that hold an arbitrary but
    /// fixed value — an adversarial constant.
    ///
    /// The atom takes no blocks: it controls every variable in `ctrl`, with
    /// all three blocks synthesised per variable — `HAVOC` init, `SKIP`
    /// update, `ZERO` delay — so the controlled variables are the read ones.
    /// Each value is chosen nondeterministically at initialisation and never
    /// changes: this models free parameters, i.e., quantities a system
    /// depends on but does not compute.
    ///
    /// # Parameters
    /// - `ctrl`: The controlled variables, as in [`Atom`].
    ///
    /// # Returns
    /// A `Result` containing the constructed hold atom if successful,
    /// or an error string if consistency checks fail.
    ///
    /// # See Also
    /// - [`Atom::constant`], when the held value is set explicitly at initialisation.
    /// - [`Atom::jump`], when the variables also evolve over time.
    /// - [`Module::hold`], for the module-level shorthand.
    pub fn hold<C>(ctrl: C) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        // the synthesised SKIP reads the controlled latched wires
        let read: Interface<S> = ctrl.clone();
        let wait: Interface<S> = Interface::empty();

        let read_ltc = read.iter().map(Var::ltc).cloned();
        let wait_nxt = wait.iter().map(Var::nxt).cloned();
        let wait_der = wait.iter().map(Var::der).cloned();
        let ctrl_ltc = ctrl.iter().map(Var::ltc).cloned();
        let ctrl_nxt = ctrl.iter().map(Var::nxt).cloned();
        let ctrl_der = ctrl.iter().map(Var::der).cloned();

        // init : wait -> ctrl, synthesised
        let init = Block::havoc(wait_nxt.clone(), ctrl_nxt.clone())?;
        // update : read * wait -> ctrl, synthesised
        let update_in = read_ltc.clone().chain(wait_nxt);
        let update = Block::skip(update_in, ctrl_nxt, ctrl_ltc)?;
        // delay : read * T(wait) -> T(ctrl), synthesised
        let delay_in = read_ltc.chain(wait_der);
        let delay = Block::zero(delay_in, ctrl_der)?;

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs a **flow atom**: purely continuous behaviour with an
    /// unconstrained initial state.
    ///
    /// Only the continuous evolution (`delay`) is given. The initialisation
    /// is synthesised as one `HAVOC` term per controlled variable, so the
    /// initial values are arbitrary, and the update as `SKIP`, so all change
    /// comes from the continuous dynamics; it reads the controlled
    /// variables, which must therefore be in `read`.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables,
    ///   as in [`Atom`].
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed flow atom if successful,
    /// or an error string if a controlled variable is not read, or if the
    /// blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Atom::differential`], when the initial state is constrained explicitly.
    /// - [`Atom::hybrid`], when discrete dynamics are involved as well.
    pub fn flow<C, R, W>(ctrl: C, read: R, wait: W, delay: Block<F, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let read = Interface::from_iter(read);
        let wait = Interface::from_iter(wait);
        // the synthesised SKIP reads the controlled latched wires
        for var in ctrl.iter() {
            if !read.contains(var) {
                return Err(format!("Controlled variable {:?} is not read", var));
            }
        }

        let read_ltc = read.iter().map(Var::ltc).cloned();
        let wait_nxt = wait.iter().map(Var::nxt).cloned();
        let ctrl_ltc = ctrl.iter().map(Var::ltc).cloned();
        let ctrl_nxt = ctrl.iter().map(Var::nxt).cloned();

        // init : wait -> ctrl, synthesised
        let init = Block::havoc(wait_nxt.clone(), ctrl_nxt.clone())?;
        // update : read * wait -> ctrl, synthesised
        let update_in = read_ltc.chain(wait_nxt);
        let update = Block::skip(update_in, ctrl_nxt, ctrl_ltc)?;

        Self::new(ctrl, read, wait, init, update, delay)
    }

    /// Constructs a **combinatorial atom**: purely reactive behaviour without
    /// temporal state.
    ///
    /// A combinatorial atom specifies a single block of assignments (`assign`)
    /// relating next wires *within the same time step*: it reads the awaited
    /// variables only, and reads no latched wire. The same block serves as
    /// both initialisation and update, and the delay is synthesised as
    /// `ZERO`, so the atom is time-independent.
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
        T: Into<I> + Into<J> + Clone,
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let ctrl = Interface::from_iter(ctrl);
        let wait = Interface::from_iter(wait);
        let wait_der = wait.iter().map(Var::der).cloned();
        let ctrl_der = ctrl.iter().map(Var::der).cloned();

        // assign : wait -> ctrl, as init and as update (no read variables)
        let init: Block<I, S> = Block::convert(assign.clone());
        let update: Block<J, S> = Block::convert(assign);
        // delay : T(wait) -> T(ctrl), synthesised
        let delay: Block<F, S> = Block::zero(wait_der, ctrl_der)?;

        Self::new(ctrl, Interface::empty(), wait, init, update, delay)
    }
}

//============================================================
// Display routines
//============================================================

pub struct Display<'a, I, J, F, S, N>
where
    I: Combinatorial<S>,
    J: Sequential<S>,
    F: Differential<S>,
    N: Fn(&Var<S>) -> Cow<'a, str>,
{
    atom: &'a Atom<I, J, F, S>,
    name: N,
    typed: bool,
}

impl<'a, I, J, F, S, N> Display<'a, I, J, F, S, N>
where
    I: Combinatorial<S> + fmt::Display,
    J: Sequential<S> + fmt::Display,
    F: Differential<S> + fmt::Display,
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
        writeln!(f, "{pad}{BOLD}delay{RESET}")?;
        self.fmt_terms(f, a.delay.iter(), tpad.as_str())?;
        writeln!(f, "{pad}{BOLD}update{RESET}")?;
        self.fmt_terms(f, a.update.iter(), tpad.as_str())?;

        Ok(())
    }
}

impl<'a, I, J, F, S, N> fmt::Display for Display<'a, I, J, F, S, N>
where
    I: Combinatorial<S> + fmt::Display,
    J: Sequential<S> + fmt::Display,
    F: Differential<S> + fmt::Display,
    S: fmt::Display,
    N: Fn(&Var<S>) -> Cow<'a, str>,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.fmt_indent(f, "")
    }
}

impl<I, J, D, S> Atom<I, J, D, S>
where
    I: Combinatorial<S> + fmt::Display,
    J: Sequential<S> + fmt::Display,
    D: Differential<S> + fmt::Display,
    S: fmt::Display,
{
    pub fn with_varnames<'a, N, R>(
        &'a self,
        name: N,
    ) -> Display<'a, I, J, D, S, impl Fn(&Var<S>) -> Cow<'a, str>>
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
    ) -> Display<'a, I, J, D, S, impl Fn(&Var<S>) -> Cow<'a, str>>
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

impl<I, J, F, S> Module<I, J, F, S>
where
    I: Combinatorial<S>,
    J: Sequential<S>,
    F: Differential<S>,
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
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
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
        update: Block<J, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::sequential(ctrl, read, wait, init, update)?;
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
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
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
        delay: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::differential(ctrl, read, wait, init, delay)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **hybrid module**, combining discrete updates with
    /// continuous dynamics.
    ///
    /// A hybrid module specifies all three blocks explicitly — initialisation,
    /// discrete update, and continuous delay. It is composed of a single
    /// [`Atom::hybrid`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::hybrid`].
    /// - `init`: The block of the initial action, `wait -> ctrl`.
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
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
        update: Block<J, S>,
        delay: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::hybrid(ctrl, read, wait, init, update, delay)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **jump module**: sequential behaviour whose
    /// initial state is left unconstrained.
    ///
    /// Only the update is given; the initial values of the controlled
    /// variables are havoced. It is composed of a single
    /// [`Atom::jump`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::jump`].
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
    ///
    /// # Returns
    /// A `Result` containing the constructed module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::sequential`], when the initial state is constrained explicitly.
    /// - [`Module::constant`], the dual: only the initial state, no update.
    pub fn jump<C, R, W>(ctrl: C, read: R, wait: W, update: Block<J, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::jump(ctrl, read, wait, update)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs an **uninitialized module**: discrete and continuous
    /// dynamics with an unconstrained initial state.
    ///
    /// The discrete update and the continuous delay are given; the initial
    /// values of the controlled variables are havoced. It is composed of a
    /// single [`Atom::uninitialized`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::uninitialized`].
    /// - `update`: The block of the discrete state update, `read * wait -> ctrl`.
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::hybrid`], when the initial state is constrained explicitly.
    /// - [`Module::jump`] and [`Module::flow`], the purely discrete and
    ///   purely continuous special cases.
    pub fn uninitialized<C, R, W>(
        ctrl: C,
        read: R,
        wait: W,
        update: Block<J, S>,
        delay: Block<F, S>,
    ) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::uninitialized(ctrl, read, wait, update, delay)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **hold module**: variables that hold an arbitrary but
    /// fixed value — symbolic constants.
    ///
    /// The module takes no blocks: each value is chosen nondeterministically
    /// at initialisation and never changes, modelling free parameters of a
    /// composition. It is composed of a single [`Atom::hold`] atom, and is
    /// **fully observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`: The controlled variables, all the variables of the module,
    ///   as in [`Atom::hold`].
    ///
    /// # Returns
    /// A `Result` containing the constructed hold module if successful,
    /// or an error string if consistency checks fail.
    ///
    /// # See Also
    /// - [`Module::constant`], when the held value is set explicitly at initialisation.
    /// - [`Module::jump`], when the variables also evolve over time.
    /// - [`Atom::hold`], for creating individual hold atoms.
    pub fn hold<C>(ctrl: C) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::hold(ctrl)?;
        Self::observable(std::iter::once(atom))
    }

    /// Constructs a **flow module**: purely continuous behaviour with an
    /// unconstrained initial state.
    ///
    /// Only the continuous evolution of the derivatives is given; the initial
    /// values are havoced and the discrete update is an implicit skip. It is
    /// composed of a single [`Atom::flow`] atom, and is **fully
    /// observable**: use [`Module::hide`] to make variables private.
    ///
    /// # Parameters
    /// - `ctrl`, `read`, `wait`: The controlled, read, and awaited variables
    ///   of the module's atom, as in [`Atom::flow`].
    /// - `delay`: The block of the continuous evolution, `read * T(wait) -> T(ctrl)`.
    ///
    /// # Returns
    /// A `Result` containing the constructed flow module if successful,
    /// or an error string if the blocks do not conform to the interfaces.
    ///
    /// # See Also
    /// - [`Module::differential`], when the initial state is constrained explicitly.
    /// - [`Atom::flow`], for creating individual flow atoms.
    pub fn flow<C, R, W>(ctrl: C, read: R, wait: W, delay: Block<F, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        R: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::flow(ctrl, read, wait, delay)?;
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
    /// - [`Module::jump`], the dual: only an update, arbitrary initial state.
    /// - [`Atom::constant`], for creating individual constant atoms.
    pub fn constant<C, W>(ctrl: C, wait: W, init: Block<I, S>) -> Result<Self, String>
    where
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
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
        T: Into<I> + Into<J> + Clone,
        C: IntoIterator<Item = Var<S>>,
        W: IntoIterator<Item = Var<S>>,
    {
        let atom = Atom::combinatorial(ctrl, wait, assign)?;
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
