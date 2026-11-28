pub fn build_histogram(codes: &[u8]) -> [u32; 256] {
    let mut counters : [u32; 256] = [0; 256];

    for &code in codes {
        counters[code as usize] += 1;
    }
    return counters;
}