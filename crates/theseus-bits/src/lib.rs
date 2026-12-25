//! Pure, deterministic numeric core of Theseus (SPEC sections 4 and 5).
//!
//! Everything that determines a bit of a committed state lives here. No I/O, no
//! clock, no environment, no libm, no hash maps. Kernel variant and thread count
//! are physical choices passed as arguments; they never change a result.

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
compile_error!("theseus-bits needs x86-64 with AVX2 and FMA (-C target-cpu=x86-64-v3)");

mod avx2;
pub mod data;
pub mod gpt;
pub mod kernels;
pub mod math;
pub mod model;
pub mod optim;

pub use avx2::mxcsr;
#[cfg(feature = "inject-ftz")]
pub use avx2::set_ftz;

/// Which implementation computes a primitive. All three give identical bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The SPEC text written out as plain loops.
    Ref,
    Scalar,
    Avx2,
}

/// SPEC section 4: round to nearest, all exceptions masked, no FTZ, no DAZ.
pub fn mxcsr_ok(csr: u32) -> bool {
    csr & 0xFFC0 == 0x1F80
}

/// Panics unless this thread's float environment is the one SPEC requires.
pub fn assert_mxcsr() {
    let csr = mxcsr();
    assert!(mxcsr_ok(csr), "MXCSR {csr:#06x} is not the SPEC float environment");
}

#[cfg(test)]
mod tests {
    #[test]
    fn mxcsr_predicate() {
        super::assert_mxcsr();
        assert!(super::mxcsr_ok(0x1FBF)); // status flags are ignored
        for bad in [0x9F80, 0x1FC0, 0x3F80, 0x1F00] {
            assert!(!super::mxcsr_ok(bad), "{bad:#x}"); // FTZ, DAZ, rounding, unmasked
        }
    }
}
