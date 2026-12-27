//! RFC 7693 `BLAKE2b` for `XStream` feature names and graph sketch buckets.

const BLAKE2B_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[allow(clippy::many_single_char_names, reason = "RFC 7693 BLAKE2b notation")]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0u64; 16];
    for (i, chunk) in block.chunks_exact(8).enumerate() {
        m[i] = u64::from_le_bytes(chunk.try_into().expect("8-byte word"));
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..16].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }
    for s in &BLAKE2B_SIGMA {
        blake2b_g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

pub(crate) fn blake2b_u64(data: &[u8]) -> u64 {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0008;
    finish(h, 0, data)
}

/// The graph models draw a u64 salt and zero-extend it to a 16-byte key.
/// Precompute the padded key block once per hash function. Every graph
/// payload contains at least one tagged identifier, so this block isn't final.
#[derive(Clone, Debug)]
pub(crate) struct KeyedHash([u64; 8]);

impl KeyedHash {
    pub(crate) fn new(salt: u64, digest_size: u8) -> Self {
        let mut h = BLAKE2B_IV;
        // The digest size is part of the parameters: a one-byte sign
        // hash is different from the first byte of an eight-byte hash.
        h[0] ^= 0x0101_1000 | u64::from(digest_size);
        let mut block = [0; 128];
        block[..8].copy_from_slice(&salt.to_le_bytes());
        blake2b_compress(&mut h, &block, 128, false);
        Self(h)
    }

    pub(crate) fn hash(&self, data: &[u8]) -> u64 {
        finish(self.0, 128, data)
    }

    pub(crate) fn hash_chunks<'a>(&self, chunks: impl IntoIterator<Item = &'a [u8]>) -> u64 {
        let mut h = self.0;
        let mut count = 128_u128;
        let mut block = [0_u8; 128];
        let mut filled = 0_usize;
        for mut chunk in chunks {
            while !chunk.is_empty() {
                if filled == 128 {
                    count += 128;
                    blake2b_compress(&mut h, &block, count, false);
                    filled = 0;
                }
                let take = (128 - filled).min(chunk.len());
                block[filled..filled + take].copy_from_slice(&chunk[..take]);
                filled += take;
                chunk = &chunk[take..];
            }
        }
        block[filled..].fill(0);
        blake2b_compress(&mut h, &block, count + filled as u128, true);
        h[0]
    }
}

fn finish(mut h: [u64; 8], mut count: u128, mut data: &[u8]) -> u64 {
    while data.len() > 128 {
        let (block, rest) = data.split_at(128);
        count += 128;
        blake2b_compress(
            &mut h,
            block.try_into().expect("128-byte block"),
            count,
            false,
        );
        data = rest;
    }
    let mut block = [0; 128];
    block[..data.len()].copy_from_slice(data);
    blake2b_compress(&mut h, &block, count + data.len() as u128, true);
    h[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake2b_matches_python_hashlib() {
        assert_eq!(blake2b_u64(b""), 0xb4b2_7974_57a0_a6e4);
        assert_eq!(blake2b_u64(b"42|x"), 0x1f8f_363e_fd86_4dd1);
        assert_eq!(blake2b_u64(b"none|feature_0"), 0x34e2_5f75_0631_59b1);
    }

    #[test]
    fn keyed_hashes_match_python_hashlib() {
        let index = KeyedHash::new(42, 8);
        let sign = KeyedHash::new(42, 1);
        assert_eq!(index.hash(&[1; 17]), 17_870_001_208_981_103_573);
        assert_eq!(sign.hash(&[1; 17]) as u8, 151);
        assert_eq!(index.hash(&[1; 128]), 4_322_788_844_154_139_149);
        assert_eq!(sign.hash(&[1; 128]) as u8, 171);
        assert_eq!(index.hash(&[1; 301]), 2_745_002_962_592_603_352);
        assert_eq!(sign.hash(&[1; 301]) as u8, 104);
    }

    #[test]
    fn hash_chunks_matches_hash_across_boundaries() {
        let payload: Vec<u8> = (0..385_usize).map(|i| (i.wrapping_mul(37)) as u8).collect();
        for digest_size in [1_u8, 8] {
            let hasher = KeyedHash::new(99, digest_size);
            assert_eq!(hasher.hash_chunks(std::iter::empty()), hasher.hash(b""));
            assert_eq!(hasher.hash_chunks([&[][..], &[][..]]), hasher.hash(b""));
            for len in [0, 1, 17, 127, 128, 129, 255, 256, 257, 301, 385] {
                let data = &payload[..len];
                let expected = hasher.hash(data);
                assert_eq!(hasher.hash_chunks([data]), expected);
                assert_eq!(hasher.hash_chunks([&[][..], data, &[][..]]), expected);
                for step in [1, 7, 16, 64, 127, 128, 129] {
                    let mut parts: Vec<&[u8]> = Vec::new();
                    parts.push(&[]);
                    for chunk in data.chunks(step) {
                        parts.push(chunk);
                        parts.push(&[]);
                    }
                    assert_eq!(
                        hasher.hash_chunks(parts),
                        expected,
                        "mismatch for digest={digest_size}, len={len}, step={step}"
                    );
                }
            }
        }
    }
}
