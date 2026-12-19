use crate::image::{get_neighbours, get_pixel};

pub fn check_neighbours(neighbours: [u8; 8], center: u8) -> u8 {
    let mut sum: u8 = 0;
    let mut pow_two: u8 = 128;

    for neighbour in neighbours {
        if neighbour >= center {
            sum += pow_two;
        }
        pow_two /= 2;
    }
    return sum;
}

pub fn make_lbp_map(pixels: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    let area: usize = width.checked_mul(height)?;
    if width < 3 || height < 3 || pixels.len() != area {
        return None;
    }

    let mut lbp_codes = Vec::with_capacity((width - 2) * (height - 2));
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let brightness = get_pixel(pixels, width, height, x, y)?;
            let neighbours = get_neighbours(pixels, width, height, x, y)?;
            let lbp = check_neighbours(neighbours, brightness);
            lbp_codes.push(lbp);
        }
    }
    return Some(lbp_codes);
}
