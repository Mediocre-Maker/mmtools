//! Clean-room MIT drop-in replacement for `gemm-f16` `0.19.0`.
//!
//! Upstream `gemm-common 0.19.0` omits `#[target_feature(enable = "fp16")]` on
//! several aarch64 NEON `f16` helpers, causing compilation failures on newer
//! Rust toolchains without a global `+fp16` target feature. This crate exposes
//! the exact `f16` API surface used by `gemm 0.19.0` and delegates matrix
//! multiplication to `gemm-f32` in `f32` precision.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub use half::f16;

pub mod gemm {
    pub mod f16 {
        use alloc::vec;
        use gemm_common::Parallelism;
        use half::f16;

        pub type GemmTy = unsafe fn(
            usize,
            usize,
            usize,
            *mut f16,
            isize,
            isize,
            bool,
            *const f16,
            isize,
            isize,
            *const f16,
            isize,
            isize,
            f16,
            f16,
            bool,
            bool,
            bool,
            Parallelism,
        );

        /// Return the `f16` GEMM kernel backed by `gemm_f32`.
        #[inline]
        pub fn get_gemm_fn() -> GemmTy {
            gemm_f16_via_f32
        }

        /// Compute `dst := alpha * dst + beta * lhs * rhs` using `f32` accumulation.
        ///
        /// # Safety
        ///
        /// Caller must uphold the pointer validity, stride, and aliasing contracts
        /// required by `gemm::gemm`.
        #[allow(clippy::too_many_arguments)]
        unsafe fn gemm_f16_via_f32(
            m: usize,
            n: usize,
            k: usize,
            dst: *mut f16,
            dst_cs: isize,
            dst_rs: isize,
            read_dst: bool,
            lhs: *const f16,
            lhs_cs: isize,
            lhs_rs: isize,
            rhs: *const f16,
            rhs_cs: isize,
            rhs_rs: isize,
            alpha: f16,
            beta: f16,
            _conj_dst: bool,
            _conj_lhs: bool,
            _conj_rhs: bool,
            parallelism: Parallelism,
        ) {
            if m == 0 || n == 0 {
                return;
            }

            let alpha_f32 = if read_dst { alpha.to_f32() } else { 0.0 };
            let beta_f32 = beta.to_f32();

            if k == 0 || beta_f32 == 0.0 {
                for i in 0..m {
                    for j in 0..n {
                        let ptr = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                        let val = if read_dst && alpha_f32 != 0.0 {
                            alpha_f32 * (*ptr).to_f32()
                        } else {
                            0.0
                        };
                        *ptr = f16::from_f32(val);
                    }
                }
                return;
            }

            let mut lhs_f32 = vec![0.0f32; m * k];
            for i in 0..m {
                let row = &mut lhs_f32[i * k..(i + 1) * k];
                let row_off = i as isize * lhs_rs;
                for (p, slot) in row.iter_mut().enumerate() {
                    *slot = (*lhs.offset(row_off + p as isize * lhs_cs)).to_f32();
                }
            }

            let mut rhs_f32 = vec![0.0f32; k * n];
            for p in 0..k {
                let row = &mut rhs_f32[p * n..(p + 1) * n];
                let row_off = p as isize * rhs_rs;
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = (*rhs.offset(row_off + j as isize * rhs_cs)).to_f32();
                }
            }

            let mut dst_f32 = vec![0.0f32; m * n];
            gemm_f32::gemm::f32::get_gemm_fn()(
                m,
                n,
                k,
                dst_f32.as_mut_ptr(),
                1,
                n as isize,
                false,
                lhs_f32.as_ptr(),
                1,
                k as isize,
                rhs_f32.as_ptr(),
                1,
                n as isize,
                0.0f32,
                beta_f32,
                false,
                false,
                false,
                parallelism,
            );

            for i in 0..m {
                let row = &dst_f32[i * n..(i + 1) * n];
                let row_off = i as isize * dst_rs;
                for (j, &prod) in row.iter().enumerate() {
                    let ptr = dst.offset(row_off + j as isize * dst_cs);
                    let base = if read_dst && alpha_f32 != 0.0 {
                        alpha_f32 * (*ptr).to_f32()
                    } else {
                        0.0
                    };
                    *ptr = f16::from_f32(base + prod);
                }
            }
        }
    }
}
