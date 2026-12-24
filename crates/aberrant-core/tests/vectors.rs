//! Checks the Rust stream against the known answers that the Python reference
//! writes to `tests/data/rng_vectors.json`.

use aberrant_core::rng::{Poisson, Rng, WeightedIndex, stream_state};
use serde_json::Value;

fn vectors() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/rng_vectors.json"
    );
    let text = std::fs::read_to_string(path).expect("read tests/data/rng_vectors.json");
    serde_json::from_str(&text).expect("parse tests/data/rng_vectors.json")
}

fn u64s(value: &Value) -> Vec<u64> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_u64().expect("a 64-bit word"))
        .collect()
}

fn u128_of(value: &Value) -> u128 {
    // arbitrary_precision keeps the digits of numbers beyond 64 bits.
    value.to_string().parse().expect("a 128-bit integer")
}

fn rng(case: &Value) -> Rng {
    let key = u64s(&case["key"]);
    Rng::with_path(key[0], &key[1..])
}

fn ulps(a: &[u64], b: &[u64]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn key_hashing_raw_outputs_and_uniforms() {
    for case in vectors()["streams"].as_array().unwrap() {
        let key = u64s(&case["key"]);
        let (state, increment) = stream_state(&key);
        assert_eq!(state, u128_of(&case["state"]), "key {key:?}");
        assert_eq!(increment, u128_of(&case["increment"]), "key {key:?}");
        let mut rng = rng(case);
        let raw: Vec<u64> = (0..8).map(|_| rng.next_u64()).collect();
        assert_eq!(raw, u64s(&case["raw"]), "key {key:?}");
        let bits: Vec<u64> = (0..8).map(|_| rng.random().to_bits()).collect();
        assert_eq!(bits, u64s(&case["random_bits"]), "key {key:?}");
    }
}

#[test]
fn bounded_integers() {
    for case in vectors()["bounded"].as_array().unwrap() {
        let span = u128_of(&case["span"]);
        let mut rng = rng(case);
        let values: Vec<u64> = (0..16)
            .map(|_| {
                if span == 1 << 64 {
                    rng.next_u64()
                } else {
                    rng.below(span as u64)
                }
            })
            .collect();
        assert_eq!(values, u64s(&case["values"]), "span {span}");
        assert_eq!(rng.state().0, u128_of(&case["state_after"]), "span {span}");
    }
}

#[test]
fn sampling_without_replacement() {
    for case in vectors()["sample_without_replacement"].as_array().unwrap() {
        let n = case["n"].as_u64().unwrap();
        let size = case["size"].as_u64().unwrap() as usize;
        assert_eq!(rng(case).sample(n, size), u64s(&case["values"]), "n {n}");
    }
}

#[test]
fn weighted_choice() {
    let case = &vectors()["weighted"];
    let p: Vec<f64> = case["p"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let weights = WeightedIndex::new(&p).unwrap();
    let mut rng = rng(case);
    let values: Vec<u64> = (0..16).map(|_| weights.sample(&mut rng) as u64).collect();
    assert_eq!(values, u64s(&case["values"]));
}

#[test]
fn poisson_counts() {
    for case in vectors()["poisson"].as_array().unwrap() {
        let lam = case["lam"].as_f64().unwrap();
        let poisson = Poisson::new(lam).unwrap();
        let mut rng = rng(case);
        let values: Vec<u64> = (0..16).map(|_| poisson.sample(&mut rng)).collect();
        assert_eq!(values, u64s(&case["values"]), "lam {lam}");
        assert_eq!(rng.state().0, u128_of(&case["state_after"]), "lam {lam}");
    }
}

#[test]
fn normals_and_exponentials_within_one_ulp() {
    let case = &vectors()["normal"];
    let mut rng = rng(case);
    let normal: Vec<u64> = (0..8).map(|_| rng.standard_normal().to_bits()).collect();
    let exponential: Vec<u64> = (0..8)
        .map(|_| rng.standard_exponential().to_bits())
        .collect();
    // Math libraries may round ln and cos differently in the last place.
    assert!(ulps(&normal, &u64s(&case["normal_bits"])) <= 1);
    assert!(ulps(&exponential, &u64s(&case["exponential_bits"])) <= 1);
}
