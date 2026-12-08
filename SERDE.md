# Plugin argument decoding

## Finding

The retained regression plugins use Serde only to deserialize three keyword
structures: `LRKwargs`, `MultiLRKwargs`, and `SWWLRKwargs`, defined in
`src/num_ext/linear_regression.rs`. Their fields are booleans, numbers, strings,
and an optional floating-point value. No application-level serialization or
persistent Python models remain.

The core plugin ABI passes an opaque byte buffer and length. It does not require
Serde. However, the current Python registration function and Rust derive macro
choose pickle plus Serde as their protocol. The existing macro provides no
raw-byte decoder override.

## Source trace

These findings were verified against the installed Python Polars 2.0.0 source
and the exact Rust dependency sources resolved by `Cargo.lock`:

1. `polars/plugins.py`, `_serialize_kwargs`: Python calls
   `pickle.dumps(kwargs, protocol=5)` before registering a plugin expression.
2. `pyo3-polars-derive` 0.22.0, `src/lib.rs`, `quote_get_kwargs`: generated code
   reads `kwargs_ptr`/`kwargs_len` as a byte slice, then calls
   `pyo3_polars::derive::_parse_kwargs`. All current regression plugin functions
   accept a `kwargs` argument and therefore use this path.
3. `pyo3-polars` 0.28.0, `src/derive.rs`: the parser explicitly requires Serde:

   ```rust
   pub fn _parse_kwargs<'a, T>(kwargs: &'a [u8]) -> PolarsResult<T>
   where
       T: Deserialize<'a>,
   {
       serde_pickle::from_slice(kwargs, Default::default()).map_err(to_compute_err)
   }
   ```

4. The same crate's `derive` Cargo feature enables both `serde` and
   `serde-pickle`. Polars crates also depend on Serde independently.

The transitive dependency paths can be inspected with
`cargo tree --locked -i serde --depth 2`.

## Decision

Retain the direct Serde dependency and the three derives for the current plugin
interface. Deleting the dependency breaks these derives; deleting the derives
breaks the generated parser's trait bound. Hiding Serde behind a re-export would
not remove it from the dependency graph or eliminate the decoder.

A Serde-free argument path is technically possible by replacing the generated
keyword entry points with a custom ABI implementation/decoder, or passing
parameters as literal Series inputs to no-keyword plugin functions. The latter
changes input layout and requires careful handling of scalar broadcasting,
grouping, empty inputs, output schema, and execution modes. Neither approach
makes the entire Polars dependency graph Serde-free. A custom pickle decoder
would also take responsibility for the pickle protocol and error handling.

Those changes are a separate experiment. No unmeasured binary saving is claimed
for them. The current build preserves the tested plugin protocol and its default
field handling.
