//! Tree ensembles, ported from `aberrant/model/forest`.

pub mod asd;
pub mod halfspace;
pub mod mondrian;
pub mod online;
pub mod rand_hist;
pub mod random_cut;
pub mod xstream;

// Python float ** float uses the platform pow function. LLVM otherwise
// rewrites the constant base to exp2, whose last bit can differ from pow.
fn isolation_score(exponent: f64) -> f64 {
    std::hint::black_box(2.0_f64).powf(exponent)
}
