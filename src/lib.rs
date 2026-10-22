pub fn check_neighbours(neighbours: [u8; 8], center: u8) -> u8 {
    let mut sum: u8 = 0;
    let mut pow_two: u8 = 128;

    for neighbor in neighbours {
        if neighbor >= center {
            sum += pow_two;
        }
        pow_two /= 2;
    }
    return sum;
}
