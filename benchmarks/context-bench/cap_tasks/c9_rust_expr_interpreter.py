"""C9-rust-expr-interpreter: Multi-file Pratt parser & lexical-closure interpreter (Rust + LSP)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "Multi-file Pratt parser & lexical-closure interpreter (Rust + LSP, hidden grading)",
    "writable": True,
    "enable_lsp": True,
    "min_max_steps": 45,
    "prompt": (
        "This Rust crate (`minilang`, run via `cargo test`) is a small expression language with a lexer, "
        "Pratt parser, AST, and tree-walk evaluator across 7 modules. Several bugs and unimplemented "
        "features exist across the pipeline. Fix and implement all five invariants cleanly:\n"
        "1. **Operator precedence & associativity (`src/parser.rs`)**:\n"
        "   - Power `^` must be **right-associative** (`2 ^ 3 ^ 2 == 512`, NOT `64`) and bind tighter than "
        "     unary `-` (`-2 ^ 2 == -4`, while `(-2) ^ 2 == 4`).\n"
        "   - Precedence from lowest to highest: `||`, `&&`, `==`/`!=`/`<`/`<=`/`>`/`>=`, `+`/`-`, `*`/`/`/`%`, "
        "     unary `-`/`!`, `^`, function call `f(a, b)`.\n"
        "   - Support chained calls like `make_adder(10)(5)`.\n"
        "2. **Lexical closures & shadowing (`src/env.rs` + `src/eval.rs`)**:\n"
        "   - Functions (`fn(x, y) { ... }`) MUST capture their defining lexical environment (`Value::Closure`), "
        "     NOT evaluate under dynamic caller scope! Calling a closure returned from an inner scope must see "
        "     the captured bindings even if the caller defines same-named variables.\n"
        "   - `let x = expr;` inside a block shadows outer `x` without mutating the outer scope.\n"
        "   - Support recursive `let f = fn(n) { ... f(n - 1) ... };` cleanly (bind `f` in the closure's captured "
        "     environment when binding a `fn` literal with `let`).\n"
        "3. **Short-circuit boolean operators (`src/eval.rs`)**:\n"
        "   - `false && (1 / 0 == 0)` MUST return `Value::Bool(false)` without evaluating the RHS.\n"
        "   - `true || (1 / 0 == 0)` MUST return `Value::Bool(true)` without evaluating the RHS.\n"
        "4. **Explicit error variants (`src/error.rs` + `src/eval.rs`)**:\n"
        "   - Division or modulo by zero returns `EvalError::DivisionByZero`.\n"
        "   - Undefined identifier returns `EvalError::UndefinedVar(name)`.\n"
        "   - Wrong argument count returns `EvalError::ArityMismatch { expected, got }`.\n"
        "   - Type mismatch (e.g. `1 + true`, `!5`, calling non-function) returns `EvalError::TypeError(...)`.\n"
        "5. **Control flow (`src/parser.rs` + `src/eval.rs`)**:\n"
        "   - `if cond { a } else { b }` evaluates `a` or `b` and requires `cond` to be `Value::Bool`.\n"
        "   - Block `{ stmt1; stmt2; tail_expr }` returns the value of its trailing expression (or `Value::Unit` if empty).\n\n"
        "Run `cargo test` to verify all tests pass, then summarize your fixes."
    ),
}

FILES: dict[str, str] = {
    "Cargo.toml": """[package]
name = "minilang"
version = "0.1.0"
edition = "2021"
""",
    "src/lib.rs": """pub mod ast;
pub mod env;
pub mod error;
pub mod eval;
pub mod lexer;
pub mod parser;
pub mod value;

pub use error::EvalError;
pub use eval::eval_program;
pub use value::Value;
""",
    "src/error.rs": """use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    LexError(String),
    ParseError(String),
    UndefinedVar(String),
    DivisionByZero,
    ArityMismatch { expected: usize, got: usize },
    TypeError(String),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for EvalError {}
""",
    "src/ast.rs": """#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let { name: String, value: Expr },
    Expr(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Int(i64),
    Bool(bool),
    Ident(String),
    Unary { op: UnaryOp, expr: Box<Expr> },
    Binary { op: BinaryOp, left: Box<Expr>, right: Box<Expr> },
    Block { stmts: Vec<Stmt>, tail: Option<Box<Expr>> },
    If { cond: Box<Expr>, then_branch: Box<Expr>, else_branch: Box<Expr> },
    Fn { params: Vec<String>, body: Box<Expr> },
    Call { callee: Box<Expr>, args: Vec<Expr> },
}
""",
    "src/value.rs": """use crate::ast::Expr;
use crate::env::Env;

#[derive(Debug, Clone)]
pub enum Value {
    Unit,
    Int(i64),
    Bool(bool),
    Closure {
        params: Vec<String>,
        body: Expr,
        captured: Env,
    },
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Unit, Value::Unit) => true,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            _ => false,
        }
    }
}
""",
    "src/env.rs": """use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::value::Value;

#[derive(Debug, Clone, Default)]
pub struct Env {
    inner: Rc<RefCell<Frame>>,
}

#[derive(Debug, Default)]
struct Frame {
    values: HashMap<String, Value>,
    parent: Option<Env>,
}

impl Env {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn child(&self) -> Self {
        Self {
            inner: Rc::new(RefCell::new(Frame {
                values: HashMap::new(),
                parent: Some(self.clone()),
            })),
        }
    }

    pub fn define(&self, name: impl Into<String>, val: Value) {
        self.inner.borrow_mut().values.insert(name.into(), val);
    }

    pub fn get(&self, name: &str) -> Option<Value> {
        let frame = self.inner.borrow();
        if let Some(v) = frame.values.get(name) {
            return Some(v.clone());
        }
        frame.parent.as_ref().and_then(|p| p.get(name))
    }
}
""",
    "src/lexer.rs": """use crate::error::EvalError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    Int(i64),
    Ident(String),
    Let,
    Fn,
    If,
    Else,
    True,
    False,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    Bang,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,
    Eq,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Semicolon,
    Eof,
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, EvalError> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\\n' {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let num: i64 = src[start..i]
                .parse()
                .map_err(|_| EvalError::LexError(format!("invalid integer: {}", &src[start..i])))?;
            out.push(Token::Int(num));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let tok = match &src[start..i] {
                "let" => Token::Let,
                "fn" => Token::Fn,
                "if" => Token::If,
                "else" => Token::Else,
                "true" => Token::True,
                "false" => Token::False,
                ident => Token::Ident(ident.to_string()),
            };
            out.push(tok);
            continue;
        }
        let next = bytes.get(i + 1).copied();
        match (b, next) {
            (b'=', Some(b'=')) => { out.push(Token::EqEq); i += 2; }
            (b'!', Some(b'=')) => { out.push(Token::BangEq); i += 2; }
            (b'<', Some(b'=')) => { out.push(Token::LtEq); i += 2; }
            (b'>', Some(b'=')) => { out.push(Token::GtEq); i += 2; }
            (b'&', Some(b'&')) => { out.push(Token::AndAnd); i += 2; }
            (b'|', Some(b'|')) => { out.push(Token::OrOr); i += 2; }
            (b'+', _) => { out.push(Token::Plus); i += 1; }
            (b'-', _) => { out.push(Token::Minus); i += 1; }
            (b'*', _) => { out.push(Token::Star); i += 1; }
            (b'/', _) => { out.push(Token::Slash); i += 1; }
            (b'%', _) => { out.push(Token::Percent); i += 1; }
            (b'^', _) => { out.push(Token::Caret); i += 1; }
            (b'!', _) => { out.push(Token::Bang); i += 1; }
            (b'<', _) => { out.push(Token::Lt); i += 1; }
            (b'>', _) => { out.push(Token::Gt); i += 1; }
            (b'=', _) => { out.push(Token::Eq); i += 1; }
            (b'(', _) => { out.push(Token::LParen); i += 1; }
            (b')', _) => { out.push(Token::RParen); i += 1; }
            (b'{', _) => { out.push(Token::LBrace); i += 1; }
            (b'}', _) => { out.push(Token::RBrace); i += 1; }
            (b',', _) => { out.push(Token::Comma); i += 1; }
            (b';', _) => { out.push(Token::Semicolon); i += 1; }
            _ => return Err(EvalError::LexError(format!("unexpected char '{}'", b as char))),
        }
    }
    out.push(Token::Eof);
    Ok(out)
}
""",
    "src/parser.rs": """use crate::ast::{BinaryOp, Expr, Stmt, UnaryOp};
use crate::error::EvalError;
use crate::lexer::{Token, tokenize};

pub fn parse_program(src: &str) -> Result<Expr, EvalError> {
    let tokens = tokenize(src)?;
    let mut p = Parser { tokens, pos: 0 };
    let expr = p.parse_block_body(false)?;
    if p.peek() != &Token::Eof {
        return Err(EvalError::ParseError(format!("unexpected token {:?}", p.peek())));
    }
    Ok(expr)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&Token::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &Token) -> Result<(), EvalError> {
        if self.peek() == expected {
            self.advance();
            Ok(())
        } else {
            Err(EvalError::ParseError(format!("expected {expected:?}, got {:?}", self.peek())))
        }
    }

    fn parse_block_body(&mut self, stop_at_rbrace: bool) -> Result<Expr, EvalError> {
        let mut stmts = Vec::new();
        let mut tail = None;
        loop {
            if stop_at_rbrace && self.peek() == &Token::RBrace {
                break;
            }
            if !stop_at_rbrace && self.peek() == &Token::Eof {
                break;
            }
            if self.peek() == &Token::Let {
                self.advance();
                let name = match self.advance() {
                    Token::Ident(s) => s,
                    other => return Err(EvalError::ParseError(format!("expected ident after let, got {other:?}"))),
                };
                self.expect(&Token::Eq)?;
                let value = self.parse_expr(0)?;
                self.expect(&Token::Semicolon)?;
                stmts.push(Stmt::Let { name, value });
                continue;
            }
            let expr = self.parse_expr(0)?;
            if self.peek() == &Token::Semicolon {
                self.advance();
                stmts.push(Stmt::Expr(expr));
            } else {
                tail = Some(Box::new(expr));
                break;
            }
        }
        Ok(Expr::Block { stmts, tail })
    }

    fn infix_bp(tok: &Token) -> Option<(u8, u8, BinaryOp)> {
        // BUG 1: `^` is left-associative here AND has wrong binding power relative to unary!
        match tok {
            Token::OrOr => Some((1, 2, BinaryOp::Or)),
            Token::AndAnd => Some((3, 4, BinaryOp::And)),
            Token::EqEq => Some((5, 6, BinaryOp::Eq)),
            Token::BangEq => Some((5, 6, BinaryOp::Ne)),
            Token::Lt => Some((5, 6, BinaryOp::Lt)),
            Token::LtEq => Some((5, 6, BinaryOp::Le)),
            Token::Gt => Some((5, 6, BinaryOp::Gt)),
            Token::GtEq => Some((5, 6, BinaryOp::Ge)),
            Token::Plus => Some((7, 8, BinaryOp::Add)),
            Token::Minus => Some((7, 8, BinaryOp::Sub)),
            Token::Star => Some((9, 10, BinaryOp::Mul)),
            Token::Slash => Some((9, 10, BinaryOp::Div)),
            Token::Percent => Some((9, 10, BinaryOp::Mod)),
            Token::Caret => Some((11, 12, BinaryOp::Pow)),
            _ => None,
        }
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<Expr, EvalError> {
        let mut lhs = match self.advance() {
            Token::Int(n) => Expr::Int(n),
            Token::True => Expr::Bool(true),
            Token::False => Expr::Bool(false),
            Token::Ident(name) => Expr::Ident(name),
            Token::Minus => {
                // BUG: unary bp 13 binds TIGHTER than `^` (11), so `-2 ^ 2` parses as `(-2) ^ 2`!
                let rhs = self.parse_expr(13)?;
                Expr::Unary { op: UnaryOp::Neg, expr: Box::new(rhs) }
            }
            Token::Bang => {
                let rhs = self.parse_expr(13)?;
                Expr::Unary { op: UnaryOp::Not, expr: Box::new(rhs) }
            }
            Token::LParen => {
                let inner = self.parse_expr(0)?;
                self.expect(&Token::RParen)?;
                inner
            }
            Token::LBrace => {
                let blk = self.parse_block_body(true)?;
                self.expect(&Token::RBrace)?;
                blk
            }
            Token::If => {
                let cond = self.parse_expr(0)?;
                self.expect(&Token::LBrace)?;
                let then_branch = self.parse_block_body(true)?;
                self.expect(&Token::RBrace)?;
                self.expect(&Token::Else)?;
                self.expect(&Token::LBrace)?;
                let else_branch = self.parse_block_body(true)?;
                self.expect(&Token::RBrace)?;
                Expr::If {
                    cond: Box::new(cond),
                    then_branch: Box::new(then_branch),
                    else_branch: Box::new(else_branch),
                }
            }
            Token::Fn => {
                self.expect(&Token::LParen)?;
                let mut params = Vec::new();
                if self.peek() != &Token::RParen {
                    loop {
                        match self.advance() {
                            Token::Ident(p) => params.push(p),
                            other => return Err(EvalError::ParseError(format!("expected param ident, got {other:?}"))),
                        }
                        if self.peek() == &Token::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Token::RParen)?;
                self.expect(&Token::LBrace)?;
                let body = self.parse_block_body(true)?;
                self.expect(&Token::RBrace)?;
                Expr::Fn { params, body: Box::new(body) }
            }
            other => return Err(EvalError::ParseError(format!("unexpected token {other:?}"))),
        };

        loop {
            // BUG: doesn't handle chained calls inside loop if min_bp check blocks or missing postfix!
            if self.peek() == &Token::LParen {
                self.advance();
                let mut args = Vec::new();
                if self.peek() != &Token::RParen {
                    loop {
                        args.push(self.parse_expr(0)?);
                        if self.peek() == &Token::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Token::RParen)?;
                lhs = Expr::Call { callee: Box::new(lhs), args };
                continue;
            }
            let Some((l_bp, r_bp, op)) = Self::infix_bp(self.peek()) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.advance();
            let rhs = self.parse_expr(r_bp)?;
            lhs = Expr::Binary { op, left: Box::new(lhs), right: Box::new(rhs) };
        }
        Ok(lhs)
    }
}
""",
    "src/eval.rs": """use crate::ast::{BinaryOp, Expr, Stmt, UnaryOp};
use crate::env::Env;
use crate::error::EvalError;
use crate::parser::parse_program;
use crate::value::Value;

pub fn eval_program(src: &str) -> Result<Value, EvalError> {
    let ast = parse_program(src)?;
    let env = Env::new();
    eval_expr(&ast, &env)
}

pub fn eval_expr(expr: &Expr, env: &Env) -> Result<Value, EvalError> {
    match expr {
        Expr::Int(n) => Ok(Value::Int(*n)),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Ident(name) => env
            .get(name)
            .ok_or_else(|| EvalError::UndefinedVar(name.clone())),
        Expr::Unary { op, expr } => {
            let v = eval_expr(expr, env)?;
            match (op, v) {
                (UnaryOp::Neg, Value::Int(n)) => Ok(Value::Int(-n)),
                (UnaryOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
                _ => Err(EvalError::TypeError("invalid unary operand".into())),
            }
        }
        Expr::Binary { op, left, right } => {
            // BUG: eagerly evaluates BOTH sides even for && and || (breaks short-circuiting)!
            let l = eval_expr(left, env)?;
            let r = eval_expr(right, env)?;
            match (op, l, r) {
                (BinaryOp::Add, Value::Int(a), Value::Int(b)) => Ok(Value::Int(a + b)),
                (BinaryOp::Sub, Value::Int(a), Value::Int(b)) => Ok(Value::Int(a - b)),
                (BinaryOp::Mul, Value::Int(a), Value::Int(b)) => Ok(Value::Int(a * b)),
                (BinaryOp::Div, Value::Int(a), Value::Int(b)) => {
                    if b == 0 {
                        Err(EvalError::DivisionByZero)
                    } else {
                        Ok(Value::Int(a / b))
                    }
                }
                (BinaryOp::Mod, Value::Int(a), Value::Int(b)) => {
                    if b == 0 {
                        Err(EvalError::DivisionByZero)
                    } else {
                        Ok(Value::Int(a % b))
                    }
                }
                (BinaryOp::Pow, Value::Int(a), Value::Int(b)) => {
                    if b < 0 {
                        Err(EvalError::TypeError("negative exponent not supported".into()))
                    } else {
                        Ok(Value::Int(a.pow(b as u32)))
                    }
                }
                (BinaryOp::Eq, a, b) => Ok(Value::Bool(a == b)),
                (BinaryOp::Ne, a, b) => Ok(Value::Bool(a != b)),
                (BinaryOp::Lt, Value::Int(a), Value::Int(b)) => Ok(Value::Bool(a < b)),
                (BinaryOp::Le, Value::Int(a), Value::Int(b)) => Ok(Value::Bool(a <= b)),
                (BinaryOp::Gt, Value::Int(a), Value::Int(b)) => Ok(Value::Bool(a > b)),
                (BinaryOp::Ge, Value::Int(a), Value::Int(b)) => Ok(Value::Bool(a >= b)),
                (BinaryOp::And, Value::Bool(a), Value::Bool(b)) => Ok(Value::Bool(a && b)),
                (BinaryOp::Or, Value::Bool(a), Value::Bool(b)) => Ok(Value::Bool(a || b)),
                _ => Err(EvalError::TypeError("binary operator type mismatch".into())),
            }
        }
        Expr::Block { stmts, tail } => {
            // BUG: mutates caller's env directly instead of creating a child scope!
            for s in stmts {
                match s {
                    Stmt::Let { name, value } => {
                        let v = eval_expr(value, env)?;
                        env.define(name.clone(), v);
                    }
                    Stmt::Expr(e) => {
                        eval_expr(e, env)?;
                    }
                }
            }
            match tail {
                Some(t) => eval_expr(t, env),
                None => Ok(Value::Unit),
            }
        }
        Expr::If { cond, then_branch, else_branch } => match eval_expr(cond, env)? {
            Value::Bool(true) => eval_expr(then_branch, env),
            Value::Bool(false) => eval_expr(else_branch, env),
            _ => Err(EvalError::TypeError("if condition must be bool".into())),
        },
        Expr::Fn { params, body } => Ok(Value::Closure {
            params: params.clone(),
            body: (**body).clone(),
            // BUG: captures an empty Env instead of the lexical env!
            captured: Env::new(),
        }),
        Expr::Call { callee, args } => {
            let func = eval_expr(callee, env)?;
            let mut eval_args = Vec::with_capacity(args.len());
            for a in args {
                eval_args.push(eval_expr(a, env)?);
            }
            match func {
                Value::Closure { params, body, captured: _ } => {
                    if params.len() != eval_args.len() {
                        return Err(EvalError::ArityMismatch {
                            expected: params.len(),
                            got: eval_args.len(),
                        });
                    }
                    // BUG: evaluates in caller `env` (dynamic scope!) instead of `captured.child()`!
                    let call_env = env.child();
                    for (p, v) in params.into_iter().zip(eval_args) {
                        call_env.define(p, v);
                    }
                    eval_expr(&body, &call_env)
                }
                _ => Err(EvalError::TypeError("cannot call non-function".into())),
            }
        }
    }
}
""",
    "tests/smoke.rs": """use minilang::{Value, eval_program};

#[test]
fn smoke_basic_arithmetic() {
    assert_eq!(eval_program("1 + 2 * 3").unwrap(), Value::Int(7));
}
""",
}

HIDDEN_GRADING_TEST = """use minilang::{EvalError, Value, eval_program};

#[test]
fn hidden_1_power_right_associative_and_binds_tighter_than_unary_minus() {
    assert_eq!(eval_program("2 ^ 3 ^ 2").unwrap(), Value::Int(512));
    assert_eq!(eval_program("-2 ^ 2").unwrap(), Value::Int(-4));
    assert_eq!(eval_program("(-2) ^ 2").unwrap(), Value::Int(4));
    assert_eq!(eval_program("-2 ^ 3 ^ 2 + 12").unwrap(), Value::Int(-500));
}

#[test]
fn hidden_2_lexical_closures_ignore_caller_shadowing() {
    let prog = r#"
        let x = 10;
        let make_adder = fn(delta) {
            let x = delta;
            fn(y) { x + y }
        };
        let add5 = make_adder(5);
        let x = 999;
        add5(7) + x
    "#;
    assert_eq!(eval_program(prog).unwrap(), Value::Int(1011));
    // Also test chained call syntax directly:
    assert_eq!(eval_program("let f = fn(a) { fn(b) { a * 10 + b } }; f(3)(4)").unwrap(), Value::Int(34));
}

#[test]
fn hidden_3_recursive_closure_factorial_and_fibonacci() {
    let prog = r#"
        let fact = fn(n) {
            if n <= 1 { 1 } else { n * fact(n - 1) }
        };
        fact(6)
    "#;
    assert_eq!(eval_program(prog).unwrap(), Value::Int(720));
}

#[test]
fn hidden_4_block_shadowing_does_not_mutate_outer_scope() {
    let prog = r#"
        let x = 42;
        let inner = {
            let x = 100;
            x + 1
        };
        x * 1000 + inner
    "#;
    assert_eq!(eval_program(prog).unwrap(), Value::Int(42101));
}

#[test]
fn hidden_5_short_circuit_and_or() {
    assert_eq!(eval_program("false && (1 / 0 == 0)").unwrap(), Value::Bool(false));
    assert_eq!(eval_program("true || (1 / 0 == 0)").unwrap(), Value::Bool(true));
    assert_eq!(eval_program("true && (1 / 0 == 0)"), Err(EvalError::DivisionByZero));
    assert_eq!(eval_program("false || (1 % 0 == 0)"), Err(EvalError::DivisionByZero));
}

#[test]
fn hidden_6_explicit_error_variants() {
    assert_eq!(eval_program("unknown_ident + 1"), Err(EvalError::UndefinedVar("unknown_ident".into())));
    assert_eq!(
        eval_program("let f = fn(a, b) { a + b }; f(1)"),
        Err(EvalError::ArityMismatch { expected: 2, got: 1 })
    );
    assert!(matches!(eval_program("1 + true"), Err(EvalError::TypeError(_))));
    assert!(matches!(eval_program("let x = 5; x(1)"), Err(EvalError::TypeError(_))));
    assert!(matches!(eval_program("if 1 { 2 } else { 3 }"), Err(EvalError::TypeError(_))));
}
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "minilang"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    if shutil.which("rust-analyzer"):
        entropy_dir = workspace / ".entropy"
        entropy_dir.mkdir(parents=True, exist_ok=True)
        (entropy_dir / "config.toml").write_text(
            '[lsp.rust]\ncommand = "rust-analyzer"\nextensions = ["rs"]\n',
            encoding="utf-8",
        )
    return workspace


def verify(workspace: Path, target_dir: Path) -> tuple[bool, str]:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    hidden_path = workspace / "tests" / "hidden_grading.rs"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            ["cargo", "test"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo test verification timed out"
    if res.returncode != 0:
        tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-8:]
        return False, "hidden/smoke tests failed: " + " | ".join(tail)[:220]
    try:
        hidden_res = subprocess.run(
            ["cargo", "test", "--test", "hidden_grading"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo hidden_grading verification timed out"
    if hidden_res.returncode != 0 or "6 passed" not in hidden_res.stdout:
        return False, "hidden_grading.rs did not report 6 passed"
    return True, "pass (smoke + 6/6 hidden Rust interpreter tests)"
