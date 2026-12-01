// Copyright 2018-2024 argmin developers
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// http://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! Faer-specific L-BFGS/OWL-QN and More–Thuente implementation for polars-ds.
//! Derived from argmin; see VENDORED.md for provenance and local changes.
#[cfg(feature = "legacy")]
#[macro_use]
pub mod legacy;

pub use anyhow::Error;
pub mod solver;
