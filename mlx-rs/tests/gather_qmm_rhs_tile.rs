//! The 32-row `gather_qmm_rhs` tile must produce the stock 16-row tile's bits.
//!
//! The fork runs the transposed rhs gather (the experts of a prefill block, rows sorted by
//! expert) with a 32-row tile that skips its empty 8-row blocks. After an upstream refactor of the
//! kernel instantiations the host has to name the `_bm_32` kernels itself; a host that built the
//! 16-row name while launching the 32-row grid would skip rows without any error. So compare
//! against `MLX_GATHER_QMM_STOCK_TILE` (the 16-row tile) over widths and depths that are not
//! multiples of 32, block sizes from 32 to 512 rows and skewed routing, bit for bit, and require
//! every row of the output to hold something (a skipped row stays zero).

use mlx_rs::{ops, Array, Dtype, Stream};
use std::ffi::CStr;

const STOCK: &str = "MLX_GATHER_QMM_STOCK_TILE";

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn unit(&mut self) -> f32 {
        (self.next() % 20_001) as f32 / 10_000.0 - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

/// `rows` sorted expert indices over `experts` experts, most rows on a few of them.
fn skewed_indices(rng: &mut Lcg, rows: usize, experts: usize) -> Vec<u32> {
    let weights: Vec<u64> = (0..experts)
        .map(|_| {
            let w = rng.next() % 50 + 1;
            w * w
        })
        .collect();
    let total: u64 = weights.iter().sum();
    let mut idx = Vec::with_capacity(rows);
    for (e, w) in weights.iter().enumerate() {
        let n = (rows as u64 * w / total) as usize;
        idx.extend(std::iter::repeat_n(e as u32, n));
    }
    while idx.len() < rows {
        idx.push((experts - 1) as u32);
    }
    idx.truncate(rows);
    idx
}

fn bits(a: &Array) -> Vec<u32> {
    let f = a.as_dtype(Dtype::Float32).unwrap();
    f.eval().unwrap();
    f.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
}

fn opt(v: i32) -> mlx_sys::mlx_optional_int {
    mlx_sys::mlx_optional_int {
        value: v,
        has_value: true,
    }
}

/// `(packed, scales, biases)` through the C API, in any mode.
fn quantize_mode(w: &Array, gs: i32, nbits: i32, mode: &CStr) -> (Array, Array, Option<Array>) {
    let stream = Stream::gpu();
    unsafe {
        let mut v = mlx_sys::mlx_vector_array_new();
        let st = mlx_sys::mlx_quantize(
            &mut v,
            w.as_ptr(),
            opt(gs),
            opt(nbits),
            mode.as_ptr(),
            mlx_sys::mlx_array_new(),
            stream.as_ptr(),
        );
        assert_eq!(st, 0, "mlx_quantize");
        let n = mlx_sys::mlx_vector_array_size(v);
        let mut out = Vec::new();
        for i in 0..n {
            let mut a = mlx_sys::mlx_array_new();
            assert_eq!(mlx_sys::mlx_vector_array_get(&mut a, v, i), 0);
            out.push(Array::from_ptr(a));
        }
        mlx_sys::mlx_vector_array_free(v);
        let mut it = out.into_iter();
        let (p, s) = (it.next().unwrap(), it.next().unwrap());
        (p, s, it.next())
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_mode(
    x: &Array,
    w: &Array,
    scales: &Array,
    biases: Option<&Array>,
    rhs: &Array,
    gs: i32,
    nbits: i32,
    mode: &CStr,
) -> Array {
    let stream = Stream::gpu();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let none = mlx_sys::mlx_array_new();
        let st = mlx_sys::mlx_gather_qmm(
            &mut res,
            x.as_ptr(),
            w.as_ptr(),
            scales.as_ptr(),
            biases.map_or(none, |b| b.as_ptr()),
            none,
            rhs.as_ptr(),
            true,
            opt(gs),
            opt(nbits),
            mode.as_ptr(),
            none,
            true,
            stream.as_ptr(),
        );
        assert_eq!(st, 0, "mlx_gather_qmm");
        Array::from_ptr(res)
    }
}

#[test]
fn the_32_row_tile_matches_the_stock_tile_bit_for_bit() {
    const EXPERTS: usize = 8;
    let mut rng = Lcg(0x5eed);
    let mut compared = 0usize;
    let mut checked = Vec::new();

    // (mode, group size, bits): the affine and the fp instantiations of the new tile.
    let modes: [(&CStr, i32, i32); 4] = [
        (c"affine", 32, 4),
        (c"affine", 64, 8),
        (c"mxfp4", 32, 4),
        (c"mxfp8", 32, 8),
    ];
    // N: not a multiple of the 32-wide column tile for 40 and 100; K: a multiple of the group.
    let widths = [40usize, 96, 100];
    let depths = [64usize, 192, 320];
    let blocks = [32usize, 100, 257, 512];
    let dtypes = [Dtype::Bfloat16, Dtype::Float16];

    for &(mode, gs, nbits) in &modes {
        for &n in &widths {
            for &k in &depths {
                if k % gs as usize != 0 {
                    continue;
                }
                let w = Array::from_slice(
                    &rng.vec(EXPERTS * n * k),
                    &[EXPERTS as i32, n as i32, k as i32],
                );
                let (wq, scales, biases) = quantize_mode(&w, gs, nbits, mode);
                for &rows in &blocks {
                    let idx = skewed_indices(&mut rng, rows, EXPERTS);
                    let rhs = Array::from_slice(&idx, &[rows as i32]);
                    for &dt in &dtypes {
                        let x = Array::from_slice(&rng.vec(rows * k), &[rows as i32, 1, k as i32])
                            .as_dtype(dt)
                            .unwrap();

                        // SAFETY: single test in this binary, no other thread reads the environment.
                        unsafe { std::env::set_var(STOCK, "1") };
                        let stock =
                            gather_mode(&x, &wq, &scales, biases.as_ref(), &rhs, gs, nbits, mode);
                        let stock_bits = bits(&stock);
                        unsafe { std::env::remove_var(STOCK) };
                        let tile32 =
                            gather_mode(&x, &wq, &scales, biases.as_ref(), &rhs, gs, nbits, mode);
                        let tile32_bits = bits(&tile32);

                        assert_eq!(stock_bits.len(), rows * n);
                        let diff = stock_bits
                            .iter()
                            .zip(&tile32_bits)
                            .filter(|(a, b)| a != b)
                            .count();
                        assert_eq!(
                            diff,
                            0,
                            "{mode:?} gs={gs} bits={nbits} n={n} k={k} rows={rows} {dt:?}: \
                             {diff} of {} values differ",
                            stock_bits.len()
                        );
                        // A skipped row would be zero in both runs only if the stock tile skipped
                        // it too, so also require content in every row of the new tile.
                        for r in 0..rows {
                            let row = &tile32_bits[r * n..(r + 1) * n];
                            assert!(
                                row.iter().any(|b| f32::from_bits(*b) != 0.0),
                                "row {r} is all zeros ({mode:?} n={n} k={k} rows={rows} {dt:?})"
                            );
                        }
                        compared += stock_bits.len();
                    }
                }
                checked.push((mode, gs, nbits, n, k));
            }
        }
    }
    eprintln!(
        "compared {compared} values over {} (mode, n, k) cases",
        checked.len()
    );
    assert!(compared > 1_000_000, "only {compared} values compared");
}

#[allow(dead_code)]
fn _uses_ops() {
    let _ = ops::zeros::<f32>(&[1]);
}
