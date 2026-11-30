//! Buffer-reusing Faer line search.
mod morethuente;
pub use morethuente::more_thuente_faer;
#[cfg(feature = "legacy")]
pub(crate) use morethuente::{MoreThuenteState, Step};
