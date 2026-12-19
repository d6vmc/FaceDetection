pub const FACE_SIZE: usize = 128;

// Входные байты идут в порядке R, G, B для каждого пикселя.
pub fn rgb_to_grayscale(pixels: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    if width == 0 || height == 0 {
        return None;
    }

    let area: usize = width.checked_mul(height)?;
    let length: usize = area.checked_mul(3)?;
    if pixels.len() != length {
        return None;
    }

    let mut gray = Vec::with_capacity(area);
    for i in 0..area {
        let index: usize = i * 3;
        let red: u32 = pixels[index] as u32;
        let green: u32 = pixels[index + 1] as u32;
        let blue: u32 = pixels[index + 2] as u32;

        // Добавляем 500 перед делением на 1000 для округления до ближайшего целого.
        let brightness: u32 = (299 * red + 587 * green + 114 * blue + 500) / 1000;
        gray.push(brightness as u8);
    }

    return Some(gray);
}

// Находим положение центра нового пикселя на исходном изображении.
fn source_coordinate(position: usize, old_size: usize, new_size: usize) -> f64 {
    let scale: f64 = old_size as f64 / new_size as f64;
    let coordinate: f64 = (position as f64 + 0.5) * scale - 0.5;

    // У края используем яркость ближайшего крайнего пикселя.
    return coordinate.clamp(0.0, (old_size - 1) as f64);
}

// На входе и на выходе один байт яркости на пиксель.
pub fn resize_bilinear(
    pixels: &[u8],
    width: usize,
    height: usize,
    new_width: usize,
    new_height: usize,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || new_width == 0 || new_height == 0 {
        return None;
    }

    let area: usize = width.checked_mul(height)?;
    if pixels.len() != area {
        return None;
    }

    let new_area: usize = new_width.checked_mul(new_height)?;
    let mut resized: Vec<u8> = vec![];
    if resized.try_reserve_exact(new_area).is_err() {
        return None;
    }

    for y in 0..new_height {
        let source_y: f64 = source_coordinate(y, height, new_height);
        let y0: usize = source_y.floor() as usize;
        let y1: usize = (y0 + 1).min(height - 1);
        let dy: f64 = source_y - y0 as f64;

        for x in 0..new_width {
            let source_x: f64 = source_coordinate(x, width, new_width);
            let x0: usize = source_x.floor() as usize;
            let x1: usize = (x0 + 1).min(width - 1);
            let dx: f64 = source_x - x0 as f64;

            let top_left: f64 = pixels[y0 * width + x0] as f64;
            let top_right: f64 = pixels[y0 * width + x1] as f64;
            let bottom_left: f64 = pixels[y1 * width + x0] as f64;
            let bottom_right: f64 = pixels[y1 * width + x1] as f64;

            // Сначала считаем яркость по горизонтали в каждой строке.
            let top: f64 = top_left * (1.0 - dx) + top_right * dx;
            let bottom: f64 = bottom_left * (1.0 - dx) + bottom_right * dx;

            // Затем по вертикали между строками. Округляем только в конце.
            let brightness: f64 = top * (1.0 - dy) + bottom * dy;
            resized.push(brightness.round() as u8);
        }
    }

    return Some(resized);
}

// Передаём уже вырезанную область лица в формате RGB.
pub fn preprocess_face(pixels: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    let gray = rgb_to_grayscale(pixels, width, height)?;
    return resize_bilinear(&gray, width, height, FACE_SIZE, FACE_SIZE);
}
