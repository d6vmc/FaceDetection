pub fn get_pixel(pixels: &[u8], width: usize, height: usize, x: usize, y: usize) -> Option<u8> {
    let area: usize = width.checked_mul(height)?;
    if pixels.len() != area || x >= width || y >= height {
        return None;
    }

    return Some(pixels[y * width + x]);
}

pub fn get_neighbours(
    pixels: &[u8],
    width: usize,
    height: usize,
    center_x: usize,
    center_y: usize,
) -> Option<[u8; 8]> {
    if width < 3 || height < 3 {
        return None;
    }
    if center_x == 0 || center_x >= width - 1 || center_y == 0 || center_y >= height - 1 {
        return None;
    }

    // Обходим соседей по часовой стрелке, начиная с левого верхнего.
    let top_left = get_pixel(pixels, width, height, center_x - 1, center_y - 1)?;
    let top = get_pixel(pixels, width, height, center_x, center_y - 1)?;
    let top_right = get_pixel(pixels, width, height, center_x + 1, center_y - 1)?;
    let right = get_pixel(pixels, width, height, center_x + 1, center_y)?;
    let bottom_right = get_pixel(pixels, width, height, center_x + 1, center_y + 1)?;
    let bottom = get_pixel(pixels, width, height, center_x, center_y + 1)?;
    let bottom_left = get_pixel(pixels, width, height, center_x - 1, center_y + 1)?;
    let left = get_pixel(pixels, width, height, center_x - 1, center_y)?;

    let neighbours = [
        top_left,
        top,
        top_right,
        right,
        bottom_right,
        bottom,
        bottom_left,
        left,
    ];
    return Some(neighbours);
}
