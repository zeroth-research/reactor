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

/// What a name in an expression stands for: a constant, or a variable of the reactive
/// module of the instance, by its role in the module.
pub enum Entry {
    /// A parameter or local parameter, an integer constant.
    Const(i64),
    /// An external variable, as an input port: read by the module, and written by its
    /// environment; signed when declared so.
    Extl { var: Var, signed: bool },
    /// An interface variable, as an output port: written by the module, and observable
    /// by its environment; signed when declared so.
    Intf { var: Var, signed: bool },
    /// A private variable, as an internal `wire` or `var`: written by the module, and
    /// hidden from its environment; signed when declared so.
    Prvt { var: Var, signed: bool },
}

/// One local scope: the names it declares, and the initial values of the variables it
/// declares, until the register that controls each takes its own.
pub struct Frame {
    pub names: HashMap<std::string::String, Entry>,
    pub inits: HashMap<Var, String<Words, BV>>,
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
            inits: HashMap::new(),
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
    /// Declares `name` as `entry` in the current scope, with `init` as the initial value
    /// of its variable. Fails as [`Local::insert`] does, and if `entry` is not of a
    /// variable the module controls.
    pub fn insert_with_init(
        &mut self,
        name: &str,
        entry: Entry,
        init: String<Words, BV>,
    ) -> Result<(), std::string::String> {
        let (Entry::Intf { var, .. } | Entry::Prvt { var, .. }) = entry else {
            return Err(format!(
                "{:?} is not a variable of the module to initialise",
                name
            ));
        };
        self.insert(name, entry)?;
        // `insert` has found the current scope
        if let Some(frame) = self.frames.last_mut() {
            frame.inits.insert(var, init);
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
