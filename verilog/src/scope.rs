//! Scopes: the global tables of declarations, and the local scopes of an instance.

use crate::{Var, not_rtl, unsupported};
use std::collections::HashMap;
use sv_parser::{Description, ModuleDeclaration, RefNode, SyntaxTree};

/// The global scope: the module declarations of all files, by name, each with the
/// syntax tree it belongs to. Modules are looked up only where an instantiation names
/// them, never in expressions.
pub struct Global<'a> {
    pub modules: HashMap<String, (&'a SyntaxTree, &'a ModuleDeclaration)>,
}

impl<'a> Global<'a> {
    /// The global scope of the syntax trees `trees`, one per file: each module
    /// declaration, by its name. Fails on a duplicate name, and on any other
    /// description.
    pub fn new(trees: &'a [SyntaxTree]) -> Result<Self, String> {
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
                    // programs, classes, configurations, binds, and user-defined
                    // primitives, of cell libraries
                    Description::ProgramDeclaration(_)
                    | Description::InterfaceClassDeclaration(_)
                    | Description::ConfigDeclaration(_)
                    | Description::BindDirective(_)
                    | Description::UdpDeclaration(_) => return Err(not_rtl(tree, description)),
                    // `` `resetall``, interfaces, packages, and package items
                    Description::ResetallCompilerDirective(_)
                    | Description::InterfaceDeclaration(_)
                    | Description::PackageDeclaration(_)
                    | Description::PackageItem(_) => {
                        return Err(unsupported(tree, description));
                    }
                };
                let name = match declaration.as_ref() {
                    ModuleDeclaration::Ansi(declaration) => &declaration.nodes.0.nodes.3,
                    ModuleDeclaration::Nonansi(declaration) => &declaration.nodes.0.nodes.3,
                    other => return Err(unsupported(tree, other)),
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
    /// environment.
    Extl(Var),
    /// An interface variable, as an output port: written by the module, and observable
    /// by its environment.
    Intf(Var),
    /// A private controlled variable, as an internal `wire` or `var`: written by the
    /// module, and hidden from its environment.
    Ctrl(Var),
}

/// The local scopes of one instance: the module's scope at the bottom, and a scope for
/// each nested block above it. Each instance has its own, as scoping is lexical.
pub struct Local {
    pub frames: Vec<HashMap<String, Entry>>,
}

impl Local {
    /// Enters a new scope, nested in the current one: an empty frame on top.
    pub fn push(&mut self) {
        self.frames.push(HashMap::new());
    }
}

impl Local {
    /// Declares `name` as `entry` in the current scope. Fails if the current scope
    /// declares it already; an outer scope may, as the new declaration shadows it.
    pub fn insert(&mut self, name: &str, entry: Entry) -> Result<(), String> {
        let Some(frame) = self.frames.last_mut() else {
            return Err(format!("no scope to declare {:?}", name));
        };
        if frame.insert(name.to_string(), entry).is_some() {
            return Err(format!("duplicate declaration {:?}", name));
        }
        Ok(())
    }
}

impl Local {
    /// What `name` stands for: its declaration in the innermost scope declaring it.
    pub fn get(&self, name: &str) -> Option<&Entry> {
        self.frames.iter().rev().find_map(|frame| frame.get(name))
    }
}
