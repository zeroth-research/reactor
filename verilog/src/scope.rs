//! Scopes: the global tables of declarations, and the local scopes of an instance.

use crate::{BV, Var, Words, rejected};
use dataflow::string::String;
use std::collections::HashMap;
use sv_parser::{Description, ModuleDeclaration, RefNode, SyntaxTree};

/// The global scope: the module declarations of all files, by name, each with the
/// syntax tree it belongs to. Modules are looked up only where an instantiation names
/// them, never in expressions.
pub struct Global<'a> {
    pub modules: HashMap<std::string::String, (&'a SyntaxTree, &'a ModuleDeclaration)>,
}

impl<'a> Global<'a> {
    /// The global scope of the syntax trees `trees`, one per file: each module
    /// declaration, by its name. Fails on a duplicate name, and on any other
    /// description.
    pub fn new(trees: &'a [SyntaxTree]) -> Result<Self, std::string::String> {
        let mut modules = HashMap::new();
        for tree in trees {
            // the root, the first node of the tree
            let Some(RefNode::SourceText(source)) = tree.into_iter().next() else {
                return Err("no source text".to_string());
            };
            let (_, _, descriptions) = &source.nodes;
            for description in descriptions {
                let declaration = match description {
                    Description::ModuleDeclaration(declaration) => declaration,
                    // `` `resetall``, interfaces, packages, and package items
                    Description::ResetallCompilerDirective(_)
                    | Description::InterfaceDeclaration(_)
                    | Description::PackageDeclaration(_)
                    | Description::PackageItem(_) => todo!(),
                    _ => return Err(rejected(tree, description)),
                };
                let name = match declaration.as_ref() {
                    ModuleDeclaration::Ansi(declaration) => &declaration.nodes.0.nodes.3,
                    ModuleDeclaration::Nonansi(declaration) => &declaration.nodes.0.nodes.3,
                    _ => todo!(),
                };
                let Some(name) = tree.get_str_trim(name) else {
                    return Err(format!("no text for the module name {:?}", name));
                };
                if modules
                    .insert(name.to_string(), (tree, declaration.as_ref()))
                    .is_some()
                {
                    return Err(format!("duplicate module {:?}", name));
                }
            }
        }
        Ok(Global { modules })
    }
}

/// A signal of a design, a net or a variable as Verilog declares it in a module: the
/// variable of the reactive module, whether Verilog reads its value as signed, which the
/// sort of the variable, a word, does not say, and its role in the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Signal {
    /// The variable of the reactive module.
    pub var: Var,
    /// Whether it is declared signed.
    pub signed: bool,
    /// Its role in the module: who writes it, and who reads it.
    pub visibility: Visibility,
}

impl Signal {
    /// The number of bits of its value: the width of the sort of its variable.
    pub fn width(&self) -> usize {
        crate::width(*self.var.dtype())
    }

    /// Whether the module controls it, as an interface or private signal, rather than its
    /// environment.
    pub fn is_ctrl(&self) -> bool {
        matches!(self.visibility, Visibility::Intf | Visibility::Prvt)
    }

    /// Whether the environment of the module observes it, as an external or interface
    /// signal, rather than only the module.
    pub fn is_obs(&self) -> bool {
        matches!(self.visibility, Visibility::Extl | Visibility::Intf)
    }
}

/// What a name in an expression stands for: a constant, or a signal of the reactive module
/// of the instance, a variable or a net. A variable is written by
/// procedural assignments, or by a single continuous one, and a net by continuous
/// assignments only, as `assign`, a port, or the initializer of its declaration.
pub enum Entry {
    /// A parameter or local parameter, an integer constant.
    Const(i64),
    /// A variable, as `logic r`, `reg r`, or `output logic q`, and its initial value, a
    /// constant, when declared with one, until the register that controls it takes its
    /// own.
    Var(Signal, Option<String<Words, BV>>),
    /// A net, as `wire w`, `input a`, or `output [3:0] y`. It has no initial value: the
    /// initializer of its declaration, as `wire w = a & b`, drives it at all times.
    Net(Signal),
}

/// The role of a variable in the reactive module of the instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Visibility {
    /// An external variable, as an input port: read by the module, and written by its
    /// environment.
    Extl,
    /// An interface variable, as an output port: written by the module, and observable
    /// by its environment.
    Intf,
    /// A private variable, as an internal `wire` or `var`: written by the module, and
    /// hidden from its environment.
    Prvt,
}

/// One local scope: the names it declares.
pub struct Frame {
    pub names: HashMap<std::string::String, Entry>,
}

/// The local scopes of one instance: the module's scope at the bottom, and a scope for
/// each nested block above it. Each instance has its own, as scoping is lexical.
pub struct Local {
    pub frames: Vec<Frame>,
}

impl Local {
    /// Enters a new scope, nested in the current one: an empty frame on top.
    pub fn push(&mut self) {
        self.frames.push(Frame {
            names: HashMap::new(),
        });
    }
}

impl Local {
    /// Leaves the current scope: its frame, taken off the top. Fails if there is none.
    pub fn pop(&mut self) -> Result<Frame, std::string::String> {
        self.frames
            .pop()
            .ok_or_else(|| "no scope to leave".to_string())
    }
}

impl Local {
    /// Declares `name` as `entry` in the current scope. Fails if the current scope
    /// declares it already; an outer scope may, as the new declaration shadows it.
    pub fn insert(&mut self, name: &str, entry: Entry) -> Result<(), std::string::String> {
        let Some(frame) = self.frames.last_mut() else {
            return Err(format!("no scope to declare {:?}", name));
        };
        if frame.names.insert(name.to_string(), entry).is_some() {
            return Err(format!("duplicate declaration {:?}", name));
        }
        Ok(())
    }
}

impl Local {
    /// What `name` stands for: its declaration in the innermost scope declaring it.
    pub fn get(&self, name: &str) -> Option<&Entry> {
        self.frames
            .iter()
            .rev()
            .find_map(|frame| frame.names.get(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The examples, each parsed.
    fn examples() -> Vec<sv_parser::SyntaxTree> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "sv"))
            .collect();
        paths.sort();
        crate::parse(&paths).unwrap()
    }

    /// The global scope of the examples has each of their modules, by name.
    #[test]
    fn examples_populate_the_global_scope() {
        let trees = examples();
        let global = Global::new(&trees).unwrap();
        let mut names: Vec<_> = global.modules.keys().cloned().collect();
        names.sort();
        assert_eq!(names, ["counter", "header", "mux", "signed_port"]);
    }

    /// A module declared twice, across files, is rejected.
    #[test]
    fn duplicate_modules_are_rejected() {
        let mut trees = examples();
        trees.extend(examples());
        let err = Global::new(&trees).err().unwrap();
        assert!(err.contains("duplicate module"), "{err}");
    }
}
