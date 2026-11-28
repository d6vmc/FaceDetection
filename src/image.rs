pub fn get_pixel(pixels: &[u8], width: usize, height: usize, x: usize, y: usize) -> Option<u8> {
    let size = width.checked_mul(height);
    let area = match size {
        Some(size) => {
            size
        }
        None => {
            return None;
        }
    };

    if width == 0 || height == 0 {
        return None;
    } else if !(pixels.len() == area) {
        return None;
    } else if x < width && y < height {
        return Some(pixels[y * width + x]);
    } else {
        return None;
    }
}

pub fn get_neighbours(pixels: &[u8], width: usize, height: usize, center_x: usize, center_y: usize) -> Option<[u8; 8]> {
    if width < 3 || height < 3 {
        return None;
    } else if center_x > 0 && center_x < width - 1 && center_y > 0 && center_y < height - 1  {
        let top_left = get_pixel(pixels, width, height, center_x - 1, center_y - 1)?;
        let top = get_pixel(pixels, width, height, center_x, center_y - 1)?;
        let top_right = get_pixel(pixels, width, height, center_x + 1, center_y - 1)?;
        let right = get_pixel(pixels, width, height, center_x + 1, center_y)?;
        let bottom_right = get_pixel(pixels, width, height, center_x + 1, center_y + 1)?;
        let bottom = get_pixel(pixels, width, height, center_x, center_y + 1)?;
        let bottom_left = get_pixel(pixels, width, height, center_x - 1, center_y + 1)?;
        let left = get_pixel(pixels, width, height, center_x - 1, center_y)?;

        let neighbours: [u8; 8] = [top_left, top, top_right, right, bottom_right, bottom, bottom_left, left];
        return Some(neighbours);

    } else {
        return None;
    }
}