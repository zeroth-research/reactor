//! Constant expressions: the integers of parameters, dimensions, and indices, evaluated
//! while elaborating, from the syntax tree.

use crate::rejected;
use crate::scope::{Entry, Global, Local};
use sv_parser::{
    ConstantExpression, ConstantFunctionCall, ConstantMintypmaxExpression, ConstantPrimary,
    ConstantPrimaryMintypmaxExpression, ConstantPrimaryPsParameter, DecimalNumber, IntegralNumber,
    Number, PrimaryLiteral, PsOrHierarchicalTfIdentifier, PsParameterIdentifier, RefNodes,
    SubroutineCall, SyntaxTree,
};

/// The value of the constant expression `expression`, in the syntax tree `tree` it
/// belongs to, evaluated in the global scope `global` and the local scope `local`.
///
/// Every value is an integer, and the arithmetic is on `i64`, failing on overflow
/// rather than wrapping. Supported are the primaries of [`constant_primary`], the
/// unary operators of their own, the binary operators `+ - * / % ** << >>`, the
/// comparisons `== != < <= > >=`, the logical `&& ||`, and the conditional `?:`, of
/// which only the chosen branch is evaluated.
///
/// ```text
/// ConstantExpression
/// ├── ConstantPrimary                          → constant_primary
/// ├── Unary       (op, attributes, ConstantPrimary)
/// │               + - !                        → constant_primary
/// │               ~ & | ^ ~& ~| ~^ ...         ✗
/// ├── Binary      (ConstantExpression, op, attributes, ConstantExpression)
/// │               + - * / % ** << >>
/// │               == != < <= > >= && ||
/// │               & | ^ <<< >>> === ...        ✗
/// ├── Ternary     (ConstantExpression, ?, attributes, ConstantExpression, :, ConstantExpression)
/// └── Inside                                   a inside {...}  ✗
/// ```
pub(crate) fn constant_expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &ConstantExpression,
) -> Result<i64, String> {
    match expression {
        ConstantExpression::ConstantPrimary(primary) => {
            constant_primary(global, local, tree, primary)
        }
        ConstantExpression::Unary(unary) => {
            let (operator, _, primary) = &unary.nodes;
            let x = constant_primary(global, local, tree, primary)?;
            match tree.get_str_trim(operator) {
                Some("+") => Ok(x),
                Some("-") => x.checked_neg().ok_or_else(|| overflow(tree, expression)),
                Some("!") => Ok((x == 0) as i64),
                _ => todo!(),
            }
        }
        ConstantExpression::Binary(binary) => {
            let (left, operator, _, right) = &binary.nodes;
            let x = constant_expression(global, local, tree, left)?;
            let y = constant_expression(global, local, tree, right)?;
            match tree.get_str_trim(operator) {
                Some("+") => x.checked_add(y).ok_or_else(|| overflow(tree, expression)),
                Some("-") => x.checked_sub(y).ok_or_else(|| overflow(tree, expression)),
                Some("*") => x.checked_mul(y).ok_or_else(|| overflow(tree, expression)),
                Some("/") if y == 0 => Err(format!(
                    "division by zero in constant expression {:?}",
                    tree.get_str_trim(expression).unwrap_or_default()
                )),
                Some("/") => x.checked_div(y).ok_or_else(|| overflow(tree, expression)),
                Some("%") if y == 0 => Err(format!(
                    "division by zero in constant expression {:?}",
                    tree.get_str_trim(expression).unwrap_or_default()
                )),
                Some("%") => x.checked_rem(y).ok_or_else(|| overflow(tree, expression)),
                Some("**") => match u32::try_from(y) {
                    Ok(y) => x.checked_pow(y).ok_or_else(|| overflow(tree, expression)),
                    Err(_) => todo!(),
                },
                // shifts of negative values depend on width and signedness
                Some("<<") if x >= 0 && y >= 0 => {
                    let y = u32::try_from(y).map_err(|_| overflow(tree, expression))?;
                    let shifted = 1i64.checked_shl(y).and_then(|p| x.checked_mul(p));
                    shifted.ok_or_else(|| overflow(tree, expression))
                }
                Some(">>") if x >= 0 && y >= 0 => Ok(x >> y.min(63)),
                Some("==") => Ok((x == y) as i64),
                Some("!=") => Ok((x != y) as i64),
                Some("<") => Ok((x < y) as i64),
                Some("<=") => Ok((x <= y) as i64),
                Some(">") => Ok((x > y) as i64),
                Some(">=") => Ok((x >= y) as i64),
                Some("&&") => Ok((x != 0 && y != 0) as i64),
                Some("||") => Ok((x != 0 || y != 0) as i64),
                _ => todo!(),
            }
        }
        ConstantExpression::Ternary(ternary) => {
            let (condition, _, _, then, _, otherwise) = &ternary.nodes;
            if constant_expression(global, local, tree, condition)? != 0 {
                constant_expression(global, local, tree, then)
            } else {
                constant_expression(global, local, tree, otherwise)
            }
        }
        ConstantExpression::Inside(_) => todo!(),
    }
}

/// The value of the constant primary `primary`, in the syntax tree `tree` it belongs
/// to, evaluated in the global scope `global` and the local scope `local`. Supported
/// are the literals of [`primary_literal`], the names of constants of
/// [`constant_primary_ps_parameter`] and [`constant_function_call`], and the
/// parenthesised expressions of [`constant_primary_mintypmax_expression`].
///
/// ```text
/// ConstantPrimary
/// ├── PrimaryLiteral                           → primary_literal
/// ├── PsParameter                              → constant_primary_ps_parameter
/// ├── ConstantFunctionCall                     → constant_function_call
/// ├── MintypmaxExpression                      → constant_primary_mintypmax_expression
/// ├── Specparam                                specify block      ✗
/// ├── GenvarIdentifier                         generate loop      ✗
/// ├── FormalPort                               let, sequence      ✗
/// ├── Enum                                     pkg::RED           ✗
/// ├── Concatenation                            {a, b}             ✗
/// ├── MultipleConcatenation                    {4{a}}             ✗
/// ├── ConstantLetExpression                    let                ✗
/// ├── ConstantCast                             int'(a), 8'(a)     ✗
/// ├── ConstantAssignmentPatternExpression      '{1, 2}            ✗
/// ├── TypeReference                            type(a)            ✗
/// ├── Null                                     null               not RTL
/// └── Dollar                                   $                  not RTL
/// ```
fn constant_primary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    primary: &ConstantPrimary,
) -> Result<i64, String> {
    match primary {
        ConstantPrimary::PrimaryLiteral(literal) => primary_literal(tree, literal),
        ConstantPrimary::PsParameter(parameter) => {
            constant_primary_ps_parameter(global, local, tree, parameter)
        }
        // A plain name parses as a call of a function without arguments, which may
        // omit its parentheses: until names are resolved, the two are the same.
        ConstantPrimary::ConstantFunctionCall(call) => {
            constant_function_call(global, local, tree, call)
        }
        ConstantPrimary::MintypmaxExpression(expression) => {
            constant_primary_mintypmax_expression(global, local, tree, expression)
        }
        // `null`, of classes, and `$`, of queues and assertions
        ConstantPrimary::Null(_) | ConstantPrimary::Dollar(_) => Err(rejected(tree, primary)),
        _ => todo!(),
    }
}

/// The value of the literal `literal`, in the syntax tree `tree` it belongs to.
/// Supported are unsigned decimal numbers, without size or base, as in `8` or `1_000`.
///
/// ```text
/// PrimaryLiteral
/// ├── Number
/// │   ├── IntegralNumber
/// │   │   ├── DecimalNumber
/// │   │   │   ├── UnsignedNumber               8, 1_000
/// │   │   │   ├── BaseUnsigned                 8'd5               ✗
/// │   │   │   ├── BaseXNumber                  8'dx               ✗
/// │   │   │   └── BaseZNumber                  8'dz               ✗
/// │   │   ├── OctalNumber                      8'o17              ✗
/// │   │   ├── BinaryNumber                     4'b1010            ✗
/// │   │   └── HexNumber                        8'hff              ✗
/// │   └── RealNumber                           1.5, 1e3           ✗
/// ├── TimeLiteral                              10ns               not RTL
/// ├── UnbasedUnsizedLiteral                    '0 '1 'x 'z        ✗
/// └── StringLiteral                            "abc"              ✗
/// ```
fn primary_literal(tree: &SyntaxTree, literal: &PrimaryLiteral) -> Result<i64, String> {
    let number = match literal {
        PrimaryLiteral::Number(number) => number,
        // `10ns`
        PrimaryLiteral::TimeLiteral(_) => return Err(rejected(tree, literal)),
        _ => todo!(),
    };
    let Number::IntegralNumber(number) = number.as_ref() else {
        todo!()
    };
    let IntegralNumber::DecimalNumber(number) = number.as_ref() else {
        todo!()
    };
    let DecimalNumber::UnsignedNumber(number) = number.as_ref() else {
        todo!()
    };
    let Some(text) = tree.get_str_trim(number.as_ref()) else {
        return Err(format!("no text for the number {:?}", number));
    };
    // digits may be separated by underscores, as in `1_000`
    text.replace('_', "")
        .parse()
        .map_err(|e| format!("{:?}: {:?}", text, e))
}

/// The value of the parameter primary `parameter`, in the syntax tree `tree` it belongs
/// to, evaluated in the global scope `global` and the local scope `local`. Supported
/// are plain names of constants in `local`: neither scoped by a package or class, nor
/// within a generate block, nor selected from.
///
/// ```text
/// ConstantPrimaryPsParameter
/// ├── PsParameterIdentifier
/// │   ├── Scope       (Option<PackageScopeOrClassScope>, ParameterIdentifier)
/// │   │               None                     N   → local
/// │   │               Some                     pkg::N, cls::N     ✗
/// │   └── Generate                             blk[0].N           ✗
/// └── ConstantSelect
///     ├── Option<members>                      N.a.b              ✗ if Some
///     ├── ConstantBitSelect                    N[0]               ✗ if any
///     └── Option<ConstantPartSelectRange>      N[3:0]             ✗ if Some
/// ```
fn constant_primary_ps_parameter(
    _global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    parameter: &ConstantPrimaryPsParameter,
) -> Result<i64, String> {
    let (identifier, select) = &parameter.nodes;
    let identifier = match identifier {
        PsParameterIdentifier::Scope(identifier) => match &identifier.nodes {
            (None, identifier) => identifier,
            // `pkg::N`, `cls::N`
            (Some(_), _) => todo!(),
        },
        // `blk[0].N`
        PsParameterIdentifier::Generate(_) => todo!(),
    };
    // the members, as in `N.a.b`, the bits, as in `N[0]`, and the part, as in `N[3:0]`
    let (members, bits, part) = &select.nodes;
    let (bits,) = &bits.nodes;
    if members.is_some() || !bits.is_empty() || part.is_some() {
        todo!()
    }
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the name {:?}", identifier));
    };
    match local.get(name) {
        Some(Entry::Const(value)) => Ok(*value),
        Some(Entry::Extl { .. } | Entry::Intf { .. } | Entry::Prvt { .. }) => {
            Err(format!("{:?} is not a constant", name))
        }
        None => Err(format!("undeclared name {:?}", name)),
    }
}

/// The value of the function call `call`, in the syntax tree `tree` it belongs to,
/// evaluated in the global scope `global` and the local scope `local`. Supported are
/// plain names of constants in `local`: calls of a function neither scoped nor
/// hierarchical, without attributes, and without parentheses, hence without arguments.
///
/// ```text
/// ConstantFunctionCall
/// └── FunctionSubroutineCall
///     └── SubroutineCall
///         ├── TfCall  (PsOrHierarchicalTfIdentifier, attributes, Option<arguments>)
///         │   │                                attributes         ✗ if any
///         │   │                                f()                ✗ if Some
///         │   └── PsOrHierarchicalTfIdentifier
///         │       ├── PackageScope  (Option<scope>, TfIdentifier)
///         │       │                 None       f   → local
///         │       │                 Some       pkg::f, this.f     ✗
///         │       └── HierarchicalTfIdentifier a.b.f              ✗
///         ├── SystemTfCall                     $clog2(N)          ✗
///         ├── MethodCall                       a.f()              ✗
///         └── Randomize                        std::randomize(a)  not RTL
/// ```
fn constant_function_call(
    _global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    call: &ConstantFunctionCall,
) -> Result<i64, String> {
    let (function,) = &call.nodes;
    let (subroutine,) = &function.nodes;
    let (identifier, attributes, arguments) = match subroutine {
        SubroutineCall::TfCall(tf) => &tf.nodes,
        // `std::randomize(a)`
        SubroutineCall::Randomize(_) => return Err(rejected(tree, call)),
        // `$clog2(N)`, `a.f()`
        _ => todo!(),
    };
    let identifier = match identifier {
        PsOrHierarchicalTfIdentifier::PackageScope(identifier) => match &identifier.nodes {
            (None, identifier) => identifier,
            // `pkg::f`, `cls::f`, `this.f`
            (Some(_), _) => todo!(),
        },
        // `a.b.f`
        PsOrHierarchicalTfIdentifier::HierarchicalTfIdentifier(_) => todo!(),
    };
    // the attributes, as in `f (* keep *)`, and the arguments, as in `f()`
    if !attributes.is_empty() || arguments.is_some() {
        todo!()
    }
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the name {:?}", identifier));
    };
    match local.get(name) {
        Some(Entry::Const(value)) => Ok(*value),
        Some(Entry::Extl { .. } | Entry::Intf { .. } | Entry::Prvt { .. }) => {
            Err(format!("{:?} is not a constant", name))
        }
        None => Err(format!("undeclared name {:?}", name)),
    }
}

/// The value of the parenthesised expression `expression`, in the syntax tree `tree` it
/// belongs to, evaluated in the global scope `global` and the local scope `local`.
/// Supported are constant expressions, not min:typ:max triples.
///
/// ```text
/// ConstantPrimaryMintypmaxExpression
/// └── Paren   ( ConstantMintypmaxExpression )
///     ├── Unary(ConstantExpression)            (a)   → constant_expression
///     └── Ternary                              (1:2:3)            not RTL
/// ```
fn constant_primary_mintypmax_expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &ConstantPrimaryMintypmaxExpression,
) -> Result<i64, String> {
    let (parenthesised,) = &expression.nodes;
    let (_, inner, _) = &parenthesised.nodes;
    match inner {
        ConstantMintypmaxExpression::Unary(inner) => {
            constant_expression(global, local, tree, inner)
        }
        // `(1:2:3)`, of delays
        ConstantMintypmaxExpression::Ternary(_) => Err(rejected(tree, expression)),
    }
}

/// The error of an overflow in the constant expression `node`, in the syntax tree
/// `tree` it belongs to.
fn overflow<'a>(tree: &SyntaxTree, node: impl Into<RefNodes<'a>>) -> String {
    format!(
        "overflow in constant expression {:?}",
        tree.get_str_trim(node).unwrap_or_default()
    )
}
