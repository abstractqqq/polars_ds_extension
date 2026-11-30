//! Reference line-search trait and solver.
mod morethuente;
pub use morethuente::MoreThuenteLineSearch;
pub trait LineSearch<D, F> {
    /// Set the search direction
    ///
    /// This is the direction in which the line search will be performed.
    fn search_direction(&mut self, direction: D);

    /// Set the initial step length
    ///
    /// This indicates the first step length which will be tried.
    fn initial_step_length(&mut self, step_length: F) -> Result<(), crate::legacy::core::Error>;
}
