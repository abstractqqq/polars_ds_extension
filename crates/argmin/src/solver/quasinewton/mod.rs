//! Limited-memory quasi-Newton optimization.

mod lbfgs_faer;
pub(crate) use lbfgs_faer::faer_pseudo_gradient;
pub use lbfgs_faer::{
    lbfgs_faer, FaerObjective, LbfgsFaerOptions, LbfgsFaerResult, LbfgsFaerTermination,
    LbfgsFaerWorkspace,
};
