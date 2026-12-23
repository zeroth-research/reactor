//! Modules of the crate `reactive`, each the Lean definitions of its atoms and
//! of its rounds.

use crate::{Declare, FunctionType, Lean, Sorts, definition};
use base::differentiable::Differentiable;
use reactive::{Atom, Module, Var};
use std::collections::HashSet;
use std::fmt;
use std::fmt::Write;

/// The Lean declarations of the enumerations it uses, its atoms, each in the
/// namespace `atom{i}` of its position, and the definitions `init`, `next` and
/// `flow` of its rounds, which run its atoms in order, all in a
/// `noncomputable section`:
///
/// ```lean
/// noncomputable section
///
/// namespace atom0
/// …
/// end atom0
///
/// /-- The initial action of the module, from the external `v1'` to the controlled `v2'`. -/
/// def init : Matrix (Fin 1) (Fin 1) ℝ → Matrix (Fin 1) (Fin 1) ℝ :=
///   fun (v1' : Matrix (Fin 1) (Fin 1) ℝ) =>
///     let v2' := atom0.init v1'
///     v2'
/// …
///
/// end
/// ```
///
/// A variable is named by its id, as in its atoms: `v3` is its latched value,
/// `v3'` its next one, and `dv3` its derivative. The external variables, and
/// the controlled ones, private included, are each in the order of their ids,
/// so that the types are:
///
/// ```text
///     init : extl' → ctrl'
///     next : extl → ctrl → extl' → ctrl'
///     flow : extl → ctrl → T(extl) → T(ctrl)
/// ```
///
/// where a tuple of variables stands for the arguments of their types, as an
/// argument, and for the product of their types, as the result (`Unit` for
/// none), and `T` for the tangents, as in the atoms. Each definition binds
/// the values each atom writes, in turn, to the atom's definition applied to
/// the values it reads, and gives those of the controlled variables; a value
/// that no atom reads is bound as `_`, so that Lean warns of nothing.
///
/// The code uses the operations of [`theory_file`], which must precede it,
/// and declares each enumeration that a variable has or that a part of its
/// atoms uses, as [`Sorts`] gives them: a block, on any of its wires. The
/// parts may be of any type that is [`Lean`] and [`Sorts`]. A round of
/// hundreds of atoms, or of variables, raises Lean's `maxRecDepth` for itself,
/// which it would exceed, by `set_option maxRecDepth N in` before it, as an
/// atom's definition of a long block does. It writes lines, each ended, and
/// fails where an atom does.
///
/// It has no semantics of its own: its code declares the enumerations it
/// uses, as their types are its own, and is otherwise made of the code of its
/// atoms, whose semantics give it its meaning.
///
/// [`theory_file`]: crate::theory_file
impl<I, X, F, S> Lean for Module<I, X, F, S>
where
    I: Lean + Sorts<Gen = S>,
    X: Lean + Sorts<Gen = S>,
    F: Lean + Sorts<Gen = S>,
    S: Lean + Declare + Clone + Differentiable<Tangent = S>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Value::{Latched, Next, Rate};

        f.write_str("noncomputable section\n")?;
        declare(f, self)?;
        for (i, atom) in self.atoms().iter().enumerate() {
            write!(f, "\nnamespace atom{i}\n\n{}\nend atom{i}\n", atom.lean())?;
        }
        let rounds = [
            Round {
                name: "init",
                what: "The initial action",
                args: &[(Extl, Next)],
                read: None,
                wait: Next,
            },
            Round {
                name: "next",
                what: "The update",
                args: &[(Extl, Latched), (Ctrl, Latched), (Extl, Next)],
                read: Some(Latched),
                wait: Next,
            },
            Round {
                name: "flow",
                what: "The flow",
                args: &[(Extl, Latched), (Ctrl, Latched), (Extl, Rate)],
                read: Some(Latched),
                wait: Rate,
            },
        ];
        for round in &rounds {
            round.write(f, self)?;
        }
        f.write_str("\nend\n")
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// The value of a variable that a definition reads or writes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    /// Its latched value, `v3`.
    Latched,
    /// Its next value, `v3'`.
    Next,
    /// Its derivative, `dv3`, of its tangent sort.
    Rate,
}

impl Value {
    /// The Lean name of this value of `v`.
    fn name<S>(self, v: &Var<S>) -> String {
        match self {
            Value::Latched => format!("v{}", v.id()),
            Value::Next => format!("v{}'", v.id()),
            Value::Rate => format!("dv{}", v.id()),
        }
    }

    /// The sort of this value of `v`.
    fn sort<S: Clone + Differentiable<Tangent = S>>(self, v: &Var<S>) -> S {
        match self {
            Value::Rate => v.dtype().clone().tangent(),
            Value::Latched | Value::Next => v.dtype().clone(),
        }
    }
}

/// The variables of a module of a role.
#[derive(Clone, Copy)]
enum Role {
    /// The external variables, which the module reads and does not control.
    Extl,
    /// The controlled variables, private included.
    Ctrl,
}
use Role::{Ctrl, Extl};

impl Role {
    /// The variables of `module` of this role, in the order of their ids.
    fn vars<I, X, F, S>(self, module: &Module<I, X, F, S>) -> Vec<&Var<S>> {
        match self {
            Role::Extl => module.extl().iter().collect(),
            Role::Ctrl => module.ctrl().iter().collect(),
        }
    }

    /// Its name in the documentation.
    fn name(self) -> &'static str {
        match self {
            Role::Extl => "external",
            Role::Ctrl => "controlled",
        }
    }
}

/// A definition of the rounds of a module, `name`: the function of the values
/// `args` of the variables of their roles, in order, which applies the
/// definition `atom{i}.{name}` of each atom in turn to the values `read` of its
/// read variables (none if `None`) and `wait` of its awaited ones, binding the
/// values of its controlled variables, and gives those of the module's. The
/// values it writes are next values, or derivatives if `wait` is.
struct Round {
    name: &'static str,
    what: &'static str,
    args: &'static [(Role, Value)],
    read: Option<Value>,
    wait: Value,
}

impl Round {
    /// The value of the controlled variables that it writes.
    fn write_value(&self) -> Value {
        if self.wait == Value::Rate {
            Value::Rate
        } else {
            Value::Next
        }
    }

    /// Writes the definition of `module`, documented, after a blank line.
    fn write<I, X, F, S>(
        &self,
        f: &mut fmt::Formatter<'_>,
        module: &Module<I, X, F, S>,
    ) -> fmt::Result
    where
        S: Lean + Clone + Differentiable<Tangent = S>,
    {
        let out = self.write_value();
        let args: Vec<(String, S)> = self
            .args
            .iter()
            .flat_map(|&(role, value)| {
                let vars = role.vars(module);
                vars.into_iter()
                    .map(move |v| (value.name(v), value.sort(v)))
            })
            .collect();
        let ctrl = Ctrl.vars(module);
        let calls: Vec<(Vec<String>, Vec<String>)> = module
            .atoms()
            .iter()
            .map(|atom: &Atom<_, _, _, S>| {
                let read = self
                    .read
                    .into_iter()
                    .flat_map(|value| atom.read().iter().map(move |v| value.name(v)));
                let wait = atom.wait().iter().map(|v| self.wait.name(v));
                let write = atom.ctrl().iter().map(|v| out.name(v)).collect();
                (read.chain(wait).collect(), write)
            })
            .collect();

        let ty = FunctionType {
            dom: args.iter().map(|(_, sort)| sort.clone()).collect(),
            cod: ctrl.iter().map(|v| out.sort(v)).collect(),
        };
        let read: HashSet<&String> = calls.iter().flat_map(|(read, _)| read).collect();
        let mut body = String::new();
        let indent = if args.is_empty() {
            ""
        } else {
            body.push_str("fun");
            for (name, sort) in &args {
                let name = if read.contains(name) { name } else { "_" };
                write!(body, " ({name} : {})", sort.lean())?;
            }
            body.push_str(" =>\n");
            "  "
        };
        for (i, (read, write)) in calls.iter().enumerate() {
            write!(
                body,
                "{indent}let {} := atom{i}.{}",
                pattern(write),
                self.name
            )?;
            for name in read {
                write!(body, " {name}")?;
            }
            body.push('\n');
        }
        let results: Vec<String> = ctrl.iter().map(|v| out.name(v)).collect();
        match results.as_slice() {
            [] => write!(body, "{indent}()")?,
            [one] => write!(body, "{indent}{one}")?,
            many => write!(body, "{indent}({})", many.join(", "))?,
        }
        f.write_char('\n')?;
        definition(f, &self.documentation(module), self.name, &ty, &body)
    }

    /// `The update of the module, from the external `v1`, … to the controlled
    /// `v2'`, of which `v2'` is private.`
    fn documentation<I, X, F, S>(&self, module: &Module<I, X, F, S>) -> String {
        let names = |vars: &[&Var<S>], value: Value| -> Vec<String> {
            vars.iter()
                .map(|v| format!("`{}`", value.name(v)))
                .collect()
        };
        let from: Vec<String> = self
            .args
            .iter()
            .filter_map(|&(role, value)| {
                let vars = names(&role.vars(module), value);
                (!vars.is_empty()).then(|| format!("the {} {}", role.name(), vars.join(", ")))
            })
            .collect();
        let from = match from.as_slice() {
            [] => "no variable".to_string(),
            [one] => one.clone(),
            [init @ .., last] => format!("{} and {last}", init.join(", ")),
        };
        let out = self.write_value();
        let ctrl = names(&Ctrl.vars(module), out);
        let prvt = names(&module.prvt().iter().collect::<Vec<_>>(), out);
        let to = match (ctrl.as_slice(), prvt.as_slice()) {
            ([], _) => "no variable".to_string(),
            (ctrl, []) => format!("the controlled {}", ctrl.join(", ")),
            (ctrl, [one]) => format!(
                "the controlled {}, of which {one} is private",
                ctrl.join(", ")
            ),
            (ctrl, prvt) => format!(
                "the controlled {}, of which {} are private",
                ctrl.join(", "),
                prvt.join(", ")
            ),
        };
        format!("{} of the module, from {from} to {to}.", self.what)
    }
}

/// The pattern that binds the values named `names`: `_` for none, the name for
/// one, and their tuple for several.
fn pattern(names: &[String]) -> String {
    match names {
        [] => "_".to_string(),
        [one] => one.clone(),
        many => format!("({})", many.join(", ")),
    }
}

/// Writes, each after a blank line, the declarations of the types of the
/// sorts of the module's variables, and of those its atoms' parts use, each
/// once, in the order they first appear.
fn declare<I, X, F, S>(f: &mut fmt::Formatter<'_>, module: &Module<I, X, F, S>) -> fmt::Result
where
    I: Sorts<Gen = S>,
    X: Sorts<Gen = S>,
    F: Sorts<Gen = S>,
    S: Declare + Clone,
{
    let vars = (module.extl().iter())
        .chain(module.ctrl().iter())
        .map(|v| v.dtype().clone());
    let parts = (module.atoms().iter())
        .flat_map(|a| [a.init().sorts(), a.next().sorts(), a.flow().sorts()])
        .flatten();
    let mut declared = HashSet::new();
    for sort in vars.chain(parts) {
        let mut declaration = String::new();
        write!(declaration, "{}", sort.declaration())?;
        if !declaration.is_empty() && declared.insert(declaration.clone()) {
            write!(f, "\n{declaration}")?;
        }
    }
    Ok(())
}
