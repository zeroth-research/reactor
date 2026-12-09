/*!
# The abstract syntax of the accepted SystemVerilog subset

The surface syntax after parsing, before typing. Operators are kept as
written (`>`, `!`, `&&`, `~^`, …); lowering rewrites them into [`SvOp`]s.
The shapes are plain trees without sharing, so that they map one-to-one to
Lean inductive types.

[`SvOp`]: crate::SvOp
*/

use crate::value::BitVec;
use std::collections::BTreeSet;
use std::fmt;

/// A source position, 1-based.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// What an [`Error`] says about the design.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ErrorKind {
    /// The design is wrong: it breaks a rule of IEEE 1800, or a rule the
    /// translation imposes on purpose because simulation and synthesis
    /// (or hardware) would disagree on it (a latch, a stale read, a race).
    /// Also a wrong use of the tool (a missing file, a bad `-G`).
    User,
    /// The design uses a construct of SystemVerilog outside the accepted
    /// subset, which the translation does not handle (yet).
    Unsupported,
    /// A bug of the translation: a check that should have held did not.
    Internal,
}

/// An error, from any phase of the translation, located in the design if
/// it concerns a place in it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Error {
    pub kind: ErrorKind,
    /// The position in the design (in `file` if it is set), if the error
    /// concerns one place.
    pub span: Option<Span>,
    pub msg: String,
    /// The source file, for a design of several files once the error is
    /// located (see [`Design::located`](crate::frontend::Design::located));
    /// `span` is then the position in this file.
    pub file: Option<std::path::PathBuf>,
}

impl Error {
    /// An error of the design ([`ErrorKind::User`]) at `span`.
    pub fn new(span: Span, msg: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::User,
            span: Some(span),
            msg: msg.into(),
            file: None,
        }
    }

    /// A construct outside the accepted subset, at `span`.
    pub fn unsupported(span: Span, msg: impl Into<String>) -> Self {
        Self::new(span, msg).of_kind(ErrorKind::Unsupported)
    }

    /// A bug of the translation, noticed at `span`.
    pub fn internal(span: Span, msg: impl Into<String>) -> Self {
        Self::new(span, msg).of_kind(ErrorKind::Internal)
    }

    /// An error of the design at `span`, or that concerns no one place of
    /// it.
    pub fn at(span: Option<Span>, msg: impl Into<String>) -> Self {
        Self {
            span,
            ..Self::unlocated(ErrorKind::User, msg)
        }
    }

    /// An error of the kind `kind` that concerns no one place of the
    /// design.
    pub fn unlocated(kind: ErrorKind, msg: impl Into<String>) -> Self {
        Self {
            kind,
            span: None,
            msg: msg.into(),
            file: None,
        }
    }

    /// The error, of the kind `kind`.
    pub fn of_kind(self, kind: ErrorKind) -> Self {
        Self { kind, ..self }
    }

    /// The error with the message `f(msg)`, at the same place.
    pub fn map_msg(self, f: impl FnOnce(String) -> String) -> Self {
        Self {
            msg: f(self.msg),
            ..self
        }
    }

    /// The error, in the file `path`.
    pub fn in_file(self, path: impl AsRef<std::path::Path>) -> Self {
        Self {
            file: Some(path.as_ref().to_path_buf()),
            ..self
        }
    }
}

/// `FILE:L:C: message`, without the parts that are not known.
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_place(f, self.file.as_deref(), self.span)?;
        write!(f, "{}", self.msg)
    }
}

/// `FILE:L:C: `, `FILE: `, `L:C: ` or nothing, as far as known.
fn write_place(
    f: &mut fmt::Formatter<'_>,
    file: Option<&std::path::Path>,
    span: Option<Span>,
) -> fmt::Result {
    match (file, span) {
        (Some(file), Some(span)) => write!(f, "{}:{span}: ", file.display()),
        (Some(file), None) => write!(f, "{}: ", file.display()),
        (None, Some(span)) => write!(f, "{span}: "),
        (None, None) => Ok(()),
    }
}

/// A warning: the design is translated, but the translation abstracts
/// from something or differs from some tools there.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Warning {
    pub span: Span,
    pub msg: String,
    /// The source file, as for [`Error::file`].
    pub file: Option<std::path::PathBuf>,
}

impl Warning {
    pub fn new(span: Span, msg: impl Into<String>) -> Self {
        Self {
            span,
            msg: msg.into(),
            file: None,
        }
    }

    /// The warning with the message `f(msg)`, at the same place.
    pub fn map_msg(self, f: impl FnOnce(String) -> String) -> Self {
        Self {
            msg: f(self.msg),
            ..self
        }
    }
}

/// What [`Error`] and [`Warning`] share: a message that can be extended.
pub(crate) trait Message {
    fn map_msg(self, f: impl FnOnce(String) -> String) -> Self;
}

impl Message for Error {
    fn map_msg(self, f: impl FnOnce(String) -> String) -> Self {
        Error::map_msg(self, f)
    }
}

impl Message for Warning {
    fn map_msg(self, f: impl FnOnce(String) -> String) -> Self {
        Warning::map_msg(self, f)
    }
}

/// `FILE:L:C: message`, without the file if it is not known (like
/// [`Error`]; the command-line tool puts `warning: ` before the message).
impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_place(f, self.file.as_deref(), Some(self.span))?;
        write!(f, "{}", self.msg)
    }
}

impl std::error::Error for Error {}

pub type Name = String;

/// The type of a signal or expression: a 2-state vector `[width-1:0]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Ty {
    pub width: usize,
    pub signed: bool,
}

impl Ty {
    pub fn unsigned(width: usize) -> Self {
        Self {
            width,
            signed: false,
        }
    }

    /// The type of conditions and of comparison results.
    pub const BIT: Ty = Ty {
        width: 1,
        signed: false,
    };

    /// `int`, the type of unsized decimal literals and integer parameters:
    /// with 2-state values, the same as `logic signed [31:0]`.
    pub const INT: Ty = Ty {
        width: 32,
        signed: true,
    };
}

/// The value of a constant expression, with its type.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Const {
    pub ty: Ty,
    pub value: BitVec,
}

/// SystemVerilog syntax: `logic signed [7:0]`.
impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "logic")?;
        if self.signed {
            write!(f, " signed")?;
        }
        if self.width > 1 {
            write!(f, " [{}:0]", self.width - 1)?;
        }
        Ok(())
    }
}

/// A module with the values of its parameters substituted: the frontend
/// elaborates a module once for each set of parameter values.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Module {
    pub name: Name,
    /// The parameters and local parameters, in order, with their values.
    pub params: Vec<Param>,
    /// The input and output ports of the ANSI header, in order.
    pub ports: Vec<Port>,
    /// The `inout` ports (pins), in order. They are no signals: a pin may
    /// only be connected to an `inout` port of a blackbox, so it lies
    /// outside the translated design (see [`Module::blackbox`]).
    pub pins: Vec<Decl>,
    /// The internal signals; the elements of an array are signals `m[0]`,
    /// `m[1]`, … of their own (see [`Array`]).
    pub decls: Vec<Decl>,
    /// The unpacked arrays, in source order.
    pub arrays: Vec<Array>,
    pub items: Vec<Item>,
    /// The initial values of registers, in source order (see [`Init`]).
    pub inits: Vec<Init>,
    /// Whether the module is a blackbox, marked `(* blackbox *)`: it has
    /// ports and parameters but no body. Its behaviour is outside the
    /// design: every output may take any value in every time step, as an
    /// input of the top module does, and nothing reads its inputs.
    pub blackbox: bool,
    /// What reading the module noticed: constructs translated as some
    /// tools read them, outside IEEE 1800 or where tools differ.
    pub warnings: Vec<Warning>,
    /// The `inout` ports driven by a tristate `assign` (`assign P = c ?
    /// 'z : v;`), with the position of that `assign`: each is no pin but
    /// the input `P` (the value on the wire, which the environment gives)
    /// and the outputs `P@oe` (whether the module drives the wire) and
    /// `P@out` (the value it drives). Only the top module may have them.
    pub tristates: Vec<(Name, Span)>,
    /// What an element read or written with an index beyond the addresses
    /// of its array is; [`OutOfRange::Wrap`] unless changed by
    /// [`Inst::set_out_of_range`](crate::elab::Inst::set_out_of_range).
    pub out_of_range: OutOfRange,
}

/// What `m[i]`, an element of an array of `N` elements with a variable
/// index, is when the value of `i` is no address of the array, `N` or more.
/// The standard reads x (0 for a 2-state array) and writes nothing; tools
/// differ. Under both choices, an address that is still beyond the last
/// element reads 0 and writes nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OutOfRange {
    /// Only the low ⌈log2 N⌉ bits of `i` (its address bits,
    /// [`Elem::address_bits`]) pick the element, both in reads and in
    /// writes: with 8 elements, `m[9]` is `m[1]`. Verilator and Yosys read
    /// and write so, and so does the address decoder of synthesized
    /// hardware, which looks at those bits only. An address beyond the last
    /// element remains only when `N` is no power of two (`m[13]` of 10
    /// elements is the address 5); Verilator reads it as 0, Yosys as x.
    #[default]
    Wrap,
    /// All bits of `i` form the address, so every value of `i` that is no
    /// address reads 0 and writes nothing: the standard, with its x
    /// resolved to 0 as for a select outside its signal.
    Zero,
}

impl OutOfRange {
    /// The address that the value `i` of an index picks in an array of
    /// `size` elements, if any.
    pub fn address(self, i: &num_bigint::BigUint, size: usize) -> Option<usize> {
        use num_traits::ToPrimitive;
        let k = match self {
            OutOfRange::Wrap => i % (num_bigint::BigUint::from(1u8) << address_bits(size)),
            OutOfRange::Zero => i.clone(),
        };
        k.to_usize().filter(|k| *k < size)
    }
}

/// The number of bits that address `size` elements, ⌈log2 size⌉ (0 for
/// one element).
pub fn address_bits(size: usize) -> usize {
    (usize::BITS - size.saturating_sub(1).leading_zeros()) as usize
}

impl Array {
    /// The address of the element at `position` from the left (0 is the
    /// leftmost).
    pub fn address(&self, position: usize) -> usize {
        if self.descending {
            self.size - 1 - position
        } else {
            position
        }
    }
}

impl Module {
    /// The clocks: the signals whose edges clock an `always_ff` block, and
    /// those connected to the clock ports of instances.
    pub fn clocks(&self) -> BTreeSet<&Name> {
        self.items
            .iter()
            .flat_map(|item| match item {
                Item::AlwaysFf { clock, .. } => vec![clock],
                Item::Instance(i) => i.clocks().collect(),
                Item::Assign { .. } | Item::AlwaysComb { .. } => Vec::new(),
            })
            .collect()
    }

    /// The instances, in source order.
    pub fn instances(&self) -> impl Iterator<Item = &Instance> {
        self.items.iter().filter_map(|item| match item {
            Item::Instance(i) => Some(i),
            _ => None,
        })
    }

    /// The signals assigned in `always_ff` blocks, in source order.
    pub fn registers(&self) -> Vec<&Name> {
        self.items
            .iter()
            .filter(|item| matches!(item, Item::AlwaysFf { .. }))
            .flat_map(Item::targets)
            .collect()
    }
}

/// The initial value of a register: `logic q = c;`, `initial q = c;`, or a
/// word of `$readmemb` for an element of an array that is also written
/// (`m[3]`). The register starts with the value of `value`, a constant
/// expression, assigned to it (sized like an assignment); at power-on in
/// hardware that keeps initial values (FPGAs).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Init {
    /// The register, as a signal or an element of an array.
    pub id: SignalId,
    /// The name of the register (`id` as text).
    pub target: Name,
    pub value: Expr,
    /// The position of the target.
    pub span: Span,
}

impl Init {
    pub fn new(id: SignalId, value: Expr, span: Span) -> Self {
        let target = id.name();
        Self {
            id,
            target,
            value,
            span,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dir {
    Input,
    Output,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Port {
    pub dir: Dir,
    pub decl: Decl,
}

/// A declared signal, or an element of an array (see [`Array`]).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Decl {
    pub id: SignalId,
    /// The name of the signal (`id` as text), which the other parts of a
    /// module refer to it by.
    pub name: Name,
    pub ty: Ty,
    pub span: Span,
}

impl Decl {
    pub fn new(id: SignalId, ty: Ty, span: Span) -> Self {
        let name = id.name();
        Self { id, name, ty, span }
    }

    /// Whether the signal is an element of an array.
    pub fn is_element(&self) -> bool {
        self.id.index.is_some()
    }
}

/// What a signal is: a declared signal `x` (`index` is `None`) or the
/// element `m[3]` of the array `m` (`base` is `m`, `index` the address).
///
/// Its name ([`SignalId::name`], also its `Display`) is `x` or `m[3]`.
/// Element names never collide with declared names, since `[` cannot occur
/// in a SystemVerilog identifier (escaped identifiers, which could contain
/// it, are rejected by the frontend).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SignalId {
    pub base: Name,
    pub index: Option<usize>,
}

impl SignalId {
    /// The declared signal `x`.
    pub fn signal(x: impl Into<Name>) -> Self {
        Self {
            base: x.into(),
            index: None,
        }
    }

    /// The element at `address` of the array `m`.
    pub fn element(m: impl Into<Name>, address: usize) -> Self {
        Self {
            base: m.into(),
            index: Some(address),
        }
    }

    /// The name of the signal: `x` or `m[3]`.
    pub fn name(&self) -> Name {
        self.to_string()
    }
}

impl fmt::Display for SignalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.index {
            None => write!(f, "{}", self.base),
            Some(k) => write!(f, "{}[{k}]", self.base),
        }
    }
}

/// An unpacked array `logic [7:0] m [0:N-1]` (also `[N-1:0]` or `[N]`):
/// `size` elements of type `ty`, at the addresses 0 to `size - 1`. Each
/// element is a signal of its own, named by its address: `m[0]`, … (`[`
/// cannot occur in a SystemVerilog identifier, so these names are new),
/// declared among the internal signals, unless the array is a ROM.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Array {
    pub name: Name,
    pub ty: Ty,
    pub size: usize,
    /// Whether the range is written from the highest address down
    /// (`[N-1:0]`): the leftmost element is then `m[N-1]`. Assignments of
    /// whole arrays and connections of array ports pair elements by
    /// position from the left (IEEE 1800-2017 §7.6), not by address.
    pub descending: bool,
    pub span: Span,
    /// The contents, if an `initial $readmemb`/`$readmemh` loads it; such
    /// an array is never written, so its elements are constants and no
    /// signals.
    pub rom: Option<Rom>,
}

/// The contents of a ROM, loaded by `initial $readmemb(file, m)` (`binary`)
/// or `$readmemh`; `file` as written, `span` the position of the task.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Rom {
    pub binary: bool,
    pub file: String,
    pub values: Vec<BitVec>,
    pub span: Span,
}

/// `parameter` or `localparam`, with its value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Param {
    pub name: Name,
    pub ty: Ty,
    pub value: BitVec,
    /// Whether instances can override it.
    pub overridable: bool,
    pub span: Span,
}

/// `module #(.N(v), …) name (.port(actual), …);`
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Instance {
    pub module: Name,
    pub name: Name,
    /// The parameter values given, evaluated in the instantiating module.
    pub params: Vec<Override>,
    pub conns: Vec<Conn>,
    /// The connections of `inout` ports of a blackbox, each to a pin of
    /// the instantiating module or to nothing; moved out of `conns` by
    /// [`elab`](crate::elab).
    pub pins: Vec<Conn>,
    /// The position of the instance name.
    pub span: Span,
}

/// `.N(v)` in `#(…)`. The value is a constant expression, evaluated
/// where the parameter is declared, at its type (see
/// [`constant`](crate::constant)).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Override {
    pub name: Name,
    pub value: Expr,
    /// The position of the name in the instance; none for a value given
    /// from outside the design (the command line).
    pub span: Option<Span>,
}

/// `.port(actual)`, `.port` (short for `.port(port)`) or `.port()`
/// (unconnected); or `actual` at a position (empty: unconnected).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Conn {
    /// The port; for a positional connection empty until
    /// [`elab`](crate::elab) fills it in from `position`.
    pub port: Name,
    /// The position of a connection by position (`m u (a, b);`), from 0.
    pub position: Option<usize>,
    /// The expression connected; the bare name of an array for an array
    /// port, until [`elab`](crate::elab) connects it element by element.
    pub actual: Option<Expr>,
    pub span: Span,
    /// The port of the instantiated module; filled in by
    /// [`elab`](crate::elab).
    pub formal: Option<Formal>,
}

/// A port of an instantiated module, as seen from the connection.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Formal {
    pub dir: Dir,
    pub ty: Ty,
    /// Whether it is a clock of the module (see [`Module::clocks`]).
    pub clock: bool,
    /// Whether the actual is the name of a signal of the port's width, so
    /// that the port is that signal. An actual of another width (or any
    /// other expression) is assigned to the port, which is then a signal
    /// of its own.
    pub shared: bool,
    /// Whether the instantiated module is a blackbox (see
    /// [`Module::blackbox`]): an output is then free in every time step,
    /// and an input is read by nothing.
    pub blackbox: bool,
}

impl Conn {
    /// The signal of the instantiating module that the port is (see
    /// [`Formal::shared`]).
    pub fn shared(&self) -> Option<&Name> {
        match (&self.formal, self.actual.as_ref().map(|e| &e.kind)) {
            (Some(f), Some(ExprKind::Var(x))) if f.shared => Some(x),
            _ => None,
        }
    }
}

impl Instance {
    /// The signals connected to clock ports.
    pub fn clocks(&self) -> impl Iterator<Item = &Name> {
        self.conns
            .iter()
            .filter_map(|c| match (&c.formal, &c.actual) {
                (Some(f), Some(_)) if f.clock => c.shared(),
                _ => None,
            })
    }

    /// The connections of ports with direction `dir` (clock ports
    /// included), with the actual if there is one.
    pub fn conns(&self, dir: Dir) -> impl Iterator<Item = (&Conn, &Formal)> {
        self.conns.iter().filter_map(move |c| match &c.formal {
            Some(f) if f.dir == dir => Some((c, f)),
            _ => None,
        })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Item {
    /// `assign lhs = rhs;`, with `span` the position of `lhs`.
    Assign { lhs: Lvalue, rhs: Expr, span: Span },
    /// `always_ff @(posedge clock) body` or `always_ff @(negedge clock)
    /// body`, with `span` the position of `always_ff` and `clock_span` that
    /// of `clock`. With an asynchronous reset, `@(posedge clock or posedge
    /// rst) if (rst) … else …` (or `negedge rst_n` and `if (!rst_n)`): the
    /// body is the `if` as written, see [`Stmt::reset_values`]. A plain
    /// `always` with the same event control (`plain`) means the same.
    AlwaysFf {
        clock: Name,
        edge: Edge,
        clock_span: Span,
        reset: Option<Reset>,
        body: Stmt,
        span: Span,
        plain: bool,
    },
    /// `always_comb body`, with `span` the position of `always_comb`; a
    /// plain `always @* body`, `always @(*) body` or `always @(a or b)
    /// body` means the same (`written`).
    AlwaysComb {
        body: Stmt,
        span: Span,
        written: Written,
    },
    /// A module instance.
    Instance(Instance),
}

/// A kind of block, as written.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BlockKind {
    /// `always_ff`
    AlwaysFf,
    /// `always @(posedge clk)`
    ClockedAlways,
    /// `always_comb`
    AlwaysComb,
    /// `always @*`, `always @(a or b)`
    CombinationalAlways,
}

impl BlockKind {
    /// Whether the kind is a keyword (`always_ff`, `always_comb`), which
    /// messages name without an article.
    pub fn is_keyword(self) -> bool {
        matches!(self, BlockKind::AlwaysFf | BlockKind::AlwaysComb)
    }

    /// The kind with its indefinite article (`` an `always_ff` ``, ``a
    /// clocked `always` ``).
    pub fn with_article(self) -> String {
        let article = if self.is_keyword() { "an" } else { "a" };
        format!("{article} {self}")
    }
}

/// `` `always_ff` ``, `` `always_comb` ``, ``clocked `always` `` or
/// ``combinational `always` ``, for messages.
impl fmt::Display for BlockKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BlockKind::AlwaysFf => "`always_ff`",
            BlockKind::ClockedAlways => "clocked `always`",
            BlockKind::AlwaysComb => "`always_comb`",
            BlockKind::CombinationalAlways => "combinational `always`",
        })
    }
}

/// How a combinational block was written.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Written {
    /// `always_comb`.
    Keyword,
    /// `always @*` or `always @(*)`.
    Star,
    /// `always @(a or b)` or `always @(a, b)`: the names with their
    /// positions. It means `always @*` only if it names every signal the
    /// block reads (checked in [`typing`](crate::typing)).
    List(Vec<(Name, Span)>),
}

impl Item {
    /// The kind of block as written (none for other items).
    pub fn kind(&self) -> Option<BlockKind> {
        match self {
            Item::AlwaysFf { plain: false, .. } => Some(BlockKind::AlwaysFf),
            Item::AlwaysFf { plain: true, .. } => Some(BlockKind::ClockedAlways),
            Item::AlwaysComb {
                written: Written::Keyword,
                ..
            } => Some(BlockKind::AlwaysComb),
            Item::AlwaysComb { .. } => Some(BlockKind::CombinationalAlways),
            Item::Assign { .. } | Item::Instance(_) => None,
        }
    }

    /// The kind of block as written, for messages ([`BlockKind`]; empty
    /// for other items).
    pub fn block(&self) -> String {
        self.kind().map_or(String::new(), |k| k.to_string())
    }

    /// [`Item::block`] with its indefinite article.
    pub fn a_block(&self) -> String {
        self.kind().map_or(String::new(), BlockKind::with_article)
    }

    /// The signals the item drives, in the order of their first
    /// assignment.
    pub fn targets(&self) -> Vec<&Name> {
        match self {
            Item::Assign { lhs, .. } => {
                let mut out = Vec::new();
                lhs.targets(&mut out);
                out
            }
            Item::AlwaysFf { body, .. } | Item::AlwaysComb { body, .. } => {
                let mut out = Vec::new();
                body.targets(&mut out);
                out
            }
            // the signals connected to outputs
            Item::Instance(i) => i
                .conns(Dir::Output)
                .filter_map(|(c, _)| match c.actual.as_ref().map(|e| &e.kind) {
                    Some(ExprKind::Var(y)) => Some(y),
                    _ => None,
                })
                .collect(),
        }
    }

    /// The body of an `always_ff` or `always_comb` block.
    pub fn body(&self) -> Option<&Stmt> {
        match self {
            Item::Assign { .. } | Item::Instance(_) => None,
            Item::AlwaysFf { body, .. } | Item::AlwaysComb { body, .. } => Some(body),
        }
    }

    /// The position of the item: of `lhs` for an `assign`, of the name of
    /// an instance, else of the keyword.
    pub fn span(&self) -> Span {
        match self {
            Item::Assign { span, .. }
            | Item::AlwaysFf { span, .. }
            | Item::AlwaysComb { span, .. } => *span,
            Item::Instance(i) => i.span,
        }
    }

    /// The signals the item reads, with the position of every read.
    pub fn reads(&self) -> Vec<(&Name, Span)> {
        let mut out = Vec::new();
        match self {
            Item::Assign { lhs, rhs, .. } => {
                rhs.reads(&mut out);
                lhs.reads(&mut out);
            }
            Item::AlwaysFf { body, .. } | Item::AlwaysComb { body, .. } => body.reads(&mut out),
            // the actuals of inputs, clocks included
            Item::Instance(i) => {
                for (c, _) in i.conns(Dir::Input) {
                    if let Some(e) = &c.actual {
                        e.reads(&mut out);
                    }
                }
            }
        }
        out
    }
}

/// The edge of a clock that an `always_ff` block runs at.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Edge {
    /// The rising edge: the clock goes from 0 to 1.
    Pos,
    /// The falling edge: from 1 to 0.
    Neg,
}

/// The asynchronous reset of an `always_ff` block: the event `posedge rst`
/// (active high, `edge` is [`Edge::Pos`]) or `negedge rst_n` (active low),
/// with `span` the position of the name in the event list.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Reset {
    pub name: Name,
    pub edge: Edge,
    pub span: Span,
}

/// SystemVerilog syntax: `posedge`, `negedge`.
impl fmt::Display for Edge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Edge::Pos => write!(f, "posedge"),
            Edge::Neg => write!(f, "negedge"),
        }
    }
}

/// A procedural statement.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StmtKind {
    /// `begin … end`; also the null statement `;` (empty).
    Block(Vec<Stmt>),
    /// `if (c) s1 else s2`; a missing `else` is an empty block, and
    /// `else if` is an `if` in the `else` branch.
    If(Expr, Box<Stmt>, Box<Stmt>),
    /// `case (sel) labels: stmt … default: stmt endcase`: the first item
    /// with a label equal to `sel` runs, else `default` (if any). The
    /// `default` can be written anywhere among the items. `parallel` is the
    /// position of a `(* parallel_case *)` attribute: synthesis then builds
    /// a multiplexer without priority, so it is accepted only when the
    /// labels are distinct constants (checked in
    /// [`sizing`](crate::sizing)), where it changes nothing.
    Case {
        sel: Expr,
        items: Vec<CaseItem>,
        default: Option<Box<Stmt>>,
        parallel: Option<Span>,
    },
    /// `lhs <= rhs;`, with `span` the position of `lhs`.
    NonBlocking { lhs: Lvalue, rhs: Expr },
    /// `lhs = rhs;`, with `span` the position of `lhs`.
    Blocking { lhs: Lvalue, rhs: Expr },
    /// `lhs = 'x;` (`blocking`) or `lhs <= 'x;`: an assignment of a literal
    /// that is x in every bit, of `size` bits (`None` if unsized). Values
    /// are 2-state, so it is accepted only as a dead store: every path
    /// assigns the bits again before they are read or the block ends
    /// ([`check`](crate::typing::check)). It has no effect.
    Unknown {
        lhs: Lvalue,
        blocking: bool,
        size: Option<usize>,
    },
}

/// The target of an assignment.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Lvalue {
    pub kind: LvalueKind,
    pub span: Span,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LvalueKind {
    Var(Name),
    /// `y[…]`; a variable index only in a block (not in `assign`).
    Select(Name, Select),
    /// `{l1, l2, …}`: `l1` takes the high bits of the value.
    Concat(Vec<Lvalue>),
    /// `m[i]` or `m[i][…]`, an element of an array with a variable index;
    /// only in a block. (With a constant index, the element is a signal:
    /// [`Var`](Self::Var) or [`Select`](Self::Select) of `m[3]`.)
    Elem(Box<Elem>),
}

impl Lvalue {
    /// Adds the signals assigned to `out`, each once.
    pub fn targets<'l>(&'l self, out: &mut Vec<&'l Name>) {
        match &self.kind {
            LvalueKind::Var(y) | LvalueKind::Select(y, _) => {
                if !out.contains(&y) {
                    out.push(y);
                }
            }
            LvalueKind::Concat(ls) => ls.iter().for_each(|l| l.targets(out)),
            // any element may be written
            LvalueKind::Elem(e) => {
                for y in e.signals() {
                    if !out.contains(&y) {
                        out.push(y);
                    }
                }
            }
        }
    }

    /// Adds the signals read by the indices of selects to `out`.
    pub fn reads<'l>(&'l self, out: &mut Vec<(&'l Name, Span)>) {
        match &self.kind {
            LvalueKind::Var(_) => {}
            LvalueKind::Select(_, sel) => sel.reads(out),
            LvalueKind::Concat(ls) => ls.iter().for_each(|l| l.reads(out)),
            LvalueKind::Elem(e) => e.index_reads(out),
        }
    }
}

/// `l1, l2, …: body` in a `case`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CaseItem {
    pub labels: Vec<Expr>,
    pub body: Stmt,
}

impl Stmt {
    pub fn empty(span: Span) -> Self {
        Stmt {
            kind: StmtKind::Block(Vec::new()),
            span,
        }
    }

    /// The statements directly inside `self`, in source order (`default`
    /// last).
    pub fn children(&self) -> Vec<&Stmt> {
        match &self.kind {
            StmtKind::Block(stmts) => stmts.iter().collect(),
            StmtKind::If(_, a, b) => vec![a, b],
            StmtKind::Case { items, default, .. } => items
                .iter()
                .map(|i| &i.body)
                .chain(default.as_deref())
                .collect(),
            StmtKind::NonBlocking { .. } | StmtKind::Blocking { .. } | StmtKind::Unknown { .. } => {
                Vec::new()
            }
        }
    }

    /// The assignments of the reset branch of the body of an `always_ff`
    /// block with an asynchronous reset: the `then` branch of the `if` the
    /// body consists of (possibly inside `begin … end`), in source order.
    /// Typing makes sure it holds only assignments of constants to whole
    /// registers, so other statements are skipped.
    pub fn reset_values(&self) -> Vec<(&Name, &Expr)> {
        fn walk<'s>(s: &'s Stmt, out: &mut Vec<(&'s Name, &'s Expr)>) {
            match &s.kind {
                StmtKind::Block(stmts) => stmts.iter().for_each(|s| walk(s, out)),
                StmtKind::NonBlocking { lhs, rhs } => {
                    if let LvalueKind::Var(q) = &lhs.kind {
                        out.push((q, rhs));
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        if let Some(branch) = self.reset_branch() {
            walk(branch, &mut out);
        }
        out
    }

    /// The `then` branch of the `if` that the body of a block with an
    /// asynchronous reset consists of.
    pub fn reset_branch(&self) -> Option<&Stmt> {
        match &self.kind {
            StmtKind::If(_, then, _) => Some(then),
            StmtKind::Block(stmts) if stmts.len() == 1 => stmts[0].reset_branch(),
            _ => None,
        }
    }

    /// Adds the signals assigned in the statement to `out`, each once, in
    /// the order of their first assignment.
    pub(crate) fn targets<'s>(&'s self, out: &mut Vec<&'s Name>) {
        match &self.kind {
            StmtKind::NonBlocking { lhs, .. }
            | StmtKind::Blocking { lhs, .. }
            | StmtKind::Unknown { lhs, .. } => lhs.targets(out),
            _ => self.children().into_iter().for_each(|s| s.targets(out)),
        }
    }

    /// Adds the targets of the assignments in the statement to `out`, in
    /// source order.
    pub fn lvalues<'s>(&'s self, out: &mut Vec<&'s Lvalue>) {
        match &self.kind {
            StmtKind::NonBlocking { lhs, .. }
            | StmtKind::Blocking { lhs, .. }
            | StmtKind::Unknown { lhs, .. } => out.push(lhs),
            _ => self.children().into_iter().for_each(|s| s.lvalues(out)),
        }
    }

    /// Adds every occurrence of a signal in an expression of the statement
    /// to `out`, in source order.
    fn reads<'s>(&'s self, out: &mut Vec<(&'s Name, Span)>) {
        match &self.kind {
            StmtKind::Block(stmts) => stmts.iter().for_each(|s| s.reads(out)),
            StmtKind::If(c, a, b) => {
                c.reads(out);
                a.reads(out);
                b.reads(out);
            }
            StmtKind::Case {
                sel,
                items,
                default,
                ..
            } => {
                sel.reads(out);
                for item in items {
                    item.labels.iter().for_each(|l| l.reads(out));
                    item.body.reads(out);
                }
                if let Some(d) = default {
                    d.reads(out);
                }
            }
            StmtKind::NonBlocking { lhs, rhs } | StmtKind::Blocking { lhs, rhs } => {
                rhs.reads(out);
                lhs.reads(out);
            }
            StmtKind::Unknown { lhs, .. } => lhs.reads(out),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ExprKind {
    /// A sized literal (`8'd3`, `4'sb1010`); `ty.width` is the size.
    /// Sizing also makes one for `'0` and `'1` at the width of their
    /// context.
    Lit {
        ty: Ty,
        value: BitVec,
    },
    /// A parameter or an unsized literal (`5` is an `int`, `'hff` 32 bits
    /// unsigned), with its value; `text` is the source text. Sizing folds
    /// an operator expression on constants (`N - 1`) into one constant at
    /// the type of its context, with the expression as its text.
    Const {
        text: String,
        ty: Ty,
        value: BitVec,
        /// An unsized literal (`5`, `'hff`): IEEE 1800 forbids it where its
        /// width would count, as in a concatenation. A parameter has a
        /// type, so it is no unsized constant.
        is_unsized: bool,
    },
    Var(Name),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// `c ? a : b`
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `{a, b, …}`: `a` gives the high bits.
    Concat(Vec<Expr>),
    /// `{n{a, b, …}}`: `n` copies of `{a, b, …}`.
    Repl(usize, Vec<Expr>),
    /// `x[…]`: selects apply to signals only.
    Select(Name, Select),
    /// `m[i]` or `m[i][…]`: an element of an array with a variable index,
    /// or any element of a ROM. (With a constant index, an element of
    /// another array is a signal: [`Var`](Self::Var) or
    /// [`Select`](Self::Select) of `m[3]`.)
    Elem(Box<Elem>),
    /// `N'(e)`, `signed'(e)`, `unsigned'(e)`, `$signed(e)`, `$unsigned(e)`.
    Cast(Cast, Box<Expr>),
    /// `'0` (false) or `'1` (true): every bit 0 or 1, at the width of the
    /// context (1 bit where the width is self-determined). Sizing replaces
    /// it by a literal.
    Fill(bool),
    /// An implicit resize, made by [`sizing`](crate::sizing): the value of
    /// the expression, truncated to the width of the type, or extended to
    /// it with copies of its top bit if the type is signed and with zeros
    /// if not, taking the signedness of the type.
    Resize(Ty, Box<Expr>),
}

/// `m[i]` or `m[i][…]`: the element at address `i` of the array `m`, or
/// some of its bits.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Elem {
    pub array: Name,
    /// The address: a constant only for a ROM.
    pub index: Index,
    /// A select of bits of the element.
    pub sel: Option<Select>,
    pub elems: Elems,
}

/// The elements of an array, by address from 0.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Elems {
    /// The element signals `m[0]`, `m[1]`, …
    Signals(Vec<Name>),
    /// The contents of a ROM, all of the type `Ty`.
    Consts(Ty, Vec<BitVec>),
    /// Not known yet: whether an array is a ROM is known only at the end
    /// of its module, when the frontend resolves every element; no
    /// elements until then.
    Unresolved,
}

impl Elem {
    /// The number of elements.
    pub fn size(&self) -> usize {
        match &self.elems {
            Elems::Signals(ys) => ys.len(),
            Elems::Consts(_, vs) => vs.len(),
            Elems::Unresolved => 0,
        }
    }

    /// The number of bits that address the elements, ⌈log2 N⌉ for `N`
    /// elements (see [`OutOfRange::Wrap`]).
    pub fn address_bits(&self) -> usize {
        address_bits(self.size())
    }

    /// The element signals (none for a ROM).
    pub fn signals(&self) -> Vec<&Name> {
        match &self.elems {
            Elems::Signals(ys) => ys.iter().collect(),
            Elems::Consts(..) | Elems::Unresolved => Vec::new(),
        }
    }

    /// The element without the select, as written: `m[i]`.
    pub fn name(&self) -> String {
        format!("{}[{}]", self.array, self.index)
    }

    /// The variable index expression, if any.
    pub fn index(&self) -> Option<&Expr> {
        match &self.index {
            Index::Expr(e) => Some(e),
            Index::Const(_) => None,
        }
    }

    /// Adds the signals read by the index and by a variable index of the
    /// select to `out`.
    fn index_reads<'s>(&'s self, out: &mut Vec<(&'s Name, Span)>) {
        if let Some(i) = self.index() {
            i.reads(out);
        }
        if let Some(sel) = &self.sel {
            sel.reads(out);
        }
    }
}

/// The bits picked by `x[…]`, as written.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Select {
    /// `x[i]`
    Bit(Index),
    /// `x[hi:lo]`, with constant bounds.
    Part { hi: usize, lo: usize },
    /// `x[base +: width]`: bits `base+width-1` down to `base`.
    Up(Index, usize),
    /// `x[base -: width]`: bits `base` down to `base-width+1`.
    Down(Index, usize),
}

/// A bit position in a select: a decimal constant or any expression.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Index {
    Const(usize),
    Expr(Box<Expr>),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Cast {
    /// `N'(e)`: resize to `N` bits.
    Size(usize),
    /// `signed'(e)`, `$signed(e)`
    Signed,
    /// `unsigned'(e)`, `$unsigned(e)`
    Unsigned,
}

impl Select {
    /// The bits `(hi, lo)` the select picks if they do not depend on a
    /// signal (`None` if `lo` or `hi` would be negative, as for width 0).
    pub fn constant(&self) -> Option<Option<(usize, usize)>> {
        match self {
            Select::Bit(Index::Const(i)) => Some(Some((*i, *i))),
            Select::Part { hi, lo } => Some(Some((*hi, *lo))),
            Select::Up(Index::Const(b), w) => Some((b + w).checked_sub(1).map(|hi| (hi, *b))),
            Select::Down(Index::Const(b), w) => Some((b + 1).checked_sub(*w).map(|lo| (*b, lo))),
            Select::Bit(Index::Expr(_)) | Select::Up(..) | Select::Down(..) => None,
        }
    }

    /// The index expression, if it is not a constant.
    pub fn index(&self) -> Option<&Expr> {
        match self {
            Select::Bit(Index::Expr(e))
            | Select::Up(Index::Expr(e), _)
            | Select::Down(Index::Expr(e), _) => Some(e),
            _ => None,
        }
    }

    /// The number of bits picked.
    pub fn width(&self) -> usize {
        match self {
            Select::Bit(_) => 1,
            Select::Part { hi, lo } => (hi + 1).saturating_sub(*lo),
            Select::Up(_, w) | Select::Down(_, w) => *w,
        }
    }

    fn reads<'s>(&'s self, out: &mut Vec<(&'s Name, Span)>) {
        if let Some(e) = self.index() {
            e.reads(out);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnOp {
    /// `~`
    BitNot,
    /// `!`
    LogNot,
    /// `-`
    Neg,
    /// `+`
    Plus,
    /// `&`
    RedAnd,
    /// `|`
    RedOr,
    /// `^`
    RedXor,
    /// `~&`
    RedNand,
    /// `~|`
    RedNor,
    /// `~^`, `^~`
    RedXnor,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinOp {
    /// `&`
    BitAnd,
    /// `|`
    BitOr,
    /// `^`
    BitXor,
    /// `~^`, `^~`
    BitXnor,
    Add,
    Sub,
    Mul,
    /// `/`: sizing requires a nonzero constant divisor.
    Div,
    /// `%`: sizing requires a nonzero constant divisor.
    Mod,
    Eq,
    Ne,
    /// `===`: equal to `==` in 2-state (there are no x/z values).
    CaseEq,
    /// `!==`
    CaseNe,
    Lt,
    Le,
    Gt,
    Ge,
    /// `&&`
    LogAnd,
    /// `||`
    LogOr,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `<<<`
    AShl,
    /// `>>>`
    AShr,
    /// `**`: the base is context-determined, the exponent self-determined.
    /// Sizing requires constant operands and folds it, at the type of its
    /// context.
    Pow,
}

impl fmt::Display for UnOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use UnOp::*;
        f.write_str(match self {
            BitNot => "~",
            LogNot => "!",
            Neg => "-",
            Plus => "+",
            RedAnd => "&",
            RedOr => "|",
            RedXor => "^",
            RedNand => "~&",
            RedNor => "~|",
            RedXnor => "~^",
        })
    }
}

impl fmt::Display for BinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use BinOp::*;
        f.write_str(match self {
            BitAnd => "&",
            BitOr => "|",
            BitXor => "^",
            BitXnor => "~^",
            Add => "+",
            Sub => "-",
            Mul => "*",
            Div => "/",
            Mod => "%",
            Eq => "==",
            Ne => "!=",
            CaseEq => "===",
            CaseNe => "!==",
            Lt => "<",
            Le => "<=",
            Gt => ">",
            Ge => ">=",
            LogAnd => "&&",
            LogOr => "||",
            Shl => "<<",
            Shr => ">>",
            AShl => "<<<",
            AShr => ">>>",
            Pow => "**",
        })
    }
}

impl Expr {
    /// Whether the expression reads no signal: a constant.
    pub fn is_constant(&self) -> bool {
        let mut reads = Vec::new();
        self.reads(&mut reads);
        reads.is_empty()
    }
}

impl Expr {
    /// Adds every occurrence of a signal in the expression to `out`.
    pub fn reads<'e>(&'e self, out: &mut Vec<(&'e Name, Span)>) {
        match &self.kind {
            ExprKind::Lit { .. } | ExprKind::Const { .. } => {}
            ExprKind::Var(x) => out.push((x, self.span)),
            ExprKind::Unary(_, a) => a.reads(out),
            ExprKind::Binary(_, a, b) => {
                a.reads(out);
                b.reads(out);
            }
            ExprKind::Cond(c, a, b) => {
                c.reads(out);
                a.reads(out);
                b.reads(out);
            }
            ExprKind::Concat(es) | ExprKind::Repl(_, es) => es.iter().for_each(|e| e.reads(out)),
            ExprKind::Select(x, sel) => {
                out.push((x, self.span));
                sel.reads(out);
            }
            // any element may be read
            ExprKind::Elem(e) => {
                out.extend(e.signals().into_iter().map(|y| (y, self.span)));
                e.index_reads(out);
            }
            ExprKind::Cast(_, e) | ExprKind::Resize(_, e) => e.reads(out),
            ExprKind::Fill(_) => {}
        }
    }
}

/// Fully parenthesized SystemVerilog syntax, for tests and messages.
impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ExprKind::Lit { ty, value } => {
                let s = if ty.signed { "s" } else { "" };
                write!(f, "{}'{s}d{}", ty.width, value.unsigned())
            }
            ExprKind::Const { text, .. } => write!(f, "{text}"),
            ExprKind::Var(x) => write!(f, "{x}"),
            ExprKind::Unary(op, e) => write!(f, "({op}{e})"),
            ExprKind::Binary(op, a, b) => write!(f, "({a} {op} {b})"),
            ExprKind::Cond(c, a, b) => write!(f, "({c} ? {a} : {b})"),
            ExprKind::Concat(es) => write!(f, "{{{}}}", list(es)),
            ExprKind::Repl(n, es) => write!(f, "{{{n}{{{}}}}}", list(es)),
            ExprKind::Select(x, sel) => write!(f, "{x}{sel}"),
            ExprKind::Elem(e) => write!(f, "{e}"),
            ExprKind::Cast(Cast::Size(n), e) => write!(f, "{n}'({e})"),
            ExprKind::Cast(Cast::Signed, e) => write!(f, "signed'({e})"),
            ExprKind::Cast(Cast::Unsigned, e) => write!(f, "unsigned'({e})"),
            ExprKind::Fill(b) => write!(f, "'{}", u8::from(*b)),
            // the expression as written: messages show source text
            ExprKind::Resize(_, e) => write!(f, "{e}"),
        }
    }
}

fn list(items: &[impl fmt::Display]) -> String {
    items
        .iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

impl fmt::Display for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Index::Const(i) => write!(f, "{i}"),
            Index::Expr(e) => write!(f, "{e}"),
        }
    }
}

/// `m[i]`, `m[i][3:0]`
impl fmt::Display for Elem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}[{}]", self.array, self.index)?;
        match &self.sel {
            Some(sel) => write!(f, "{sel}"),
            None => Ok(()),
        }
    }
}

impl fmt::Display for Select {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Select::Bit(i) => write!(f, "[{i}]"),
            Select::Part { hi, lo } => write!(f, "[{hi}:{lo}]"),
            Select::Up(b, w) => write!(f, "[{b} +: {w}]"),
            Select::Down(b, w) => write!(f, "[{b} -: {w}]"),
        }
    }
}

impl fmt::Display for Lvalue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            LvalueKind::Var(y) => write!(f, "{y}"),
            LvalueKind::Select(y, sel) => write!(f, "{y}{sel}"),
            LvalueKind::Concat(ls) => write!(f, "{{{}}}", list(ls)),
            LvalueKind::Elem(e) => write!(f, "{e}"),
        }
    }
}

/// SystemVerilog syntax on one line, with every `else` written out, for
/// tests and messages.
impl fmt::Display for Stmt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            StmtKind::Block(stmts) => {
                write!(f, "begin")?;
                for s in stmts {
                    write!(f, " {s}")?;
                }
                write!(f, " end")
            }
            StmtKind::If(c, a, b) => write!(f, "if ({c}) {a} else {b}"),
            StmtKind::Case {
                sel,
                items,
                default,
                ..
            } => {
                write!(f, "case ({sel})")?;
                for item in items {
                    let labels: Vec<String> = item.labels.iter().map(|l| l.to_string()).collect();
                    write!(f, " {}: {}", labels.join(", "), item.body)?;
                }
                if let Some(d) = default {
                    write!(f, " default: {d}")?;
                }
                write!(f, " endcase")
            }
            StmtKind::NonBlocking { lhs, rhs } => write!(f, "{lhs} <= {rhs};"),
            StmtKind::Blocking { lhs, rhs } => write!(f, "{lhs} = {rhs};"),
            StmtKind::Unknown {
                lhs,
                blocking,
                size,
            } => {
                let op = if *blocking { "=" } else { "<=" };
                let x = size.map_or("'x".to_string(), |n| format!("{n}'bx"));
                write!(f, "{lhs} {op} {x};")
            }
        }
    }
}
