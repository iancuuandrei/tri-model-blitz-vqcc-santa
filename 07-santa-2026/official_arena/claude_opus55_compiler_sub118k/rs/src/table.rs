//! Open-addressing u64 -> u32 hash table. Key 0 is reserved as empty (all values are >= 1).
pub struct Table {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    shift: u32,
    pub len: usize,
}

impl Table {
    pub fn new(cap_pow2: u32) -> Self {
        let n = 1usize << cap_pow2;
        Table { keys: vec![0; n], vals: vec![0; n], mask: n - 1, shift: 64 - cap_pow2, len: 0 }
    }
    /// Ensure capacity for n entries at load <= 0.5, clearing contents.
    pub fn reset(&mut self, n: usize) {
        let mut bits = 4u32;
        while (1usize << bits) < 2 * n.max(8) {
            bits += 1;
        }
        if (1usize << bits) != self.keys.len() {
            *self = Table::new(bits);
        } else {
            self.keys.iter_mut().for_each(|k| *k = 0);
            self.len = 0;
        }
    }
    #[inline(always)]
    fn h(&self, k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }
    /// Insert if absent. Returns true when inserted.
    #[inline]
    pub fn insert(&mut self, k: u64, v: u32) -> bool {
        debug_assert!(k != 0);
        let mut i = self.h(k);
        loop {
            let kk = unsafe { *self.keys.get_unchecked(i) };
            if kk == 0 {
                self.keys[i] = k;
                self.vals[i] = v;
                self.len += 1;
                return true;
            }
            if kk == k {
                return false;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    pub fn get(&self, k: u64) -> Option<u32> {
        let mut i = self.h(k);
        loop {
            let kk = unsafe { *self.keys.get_unchecked(i) };
            if kk == k {
                return Some(unsafe { *self.vals.get_unchecked(i) });
            }
            if kk == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    pub fn contains(&self, k: u64) -> bool {
        self.get(k).is_some()
    }
    pub fn capacity(&self) -> usize {
        self.keys.len()
    }
}
