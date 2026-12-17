pub fn build_histogram(codes: &[u8]) -> [u32; 256] {
    let mut counters : [u32; 256] = [0; 256];

    for &code in codes {
        counters[code as usize] += 1;
    }
    return counters;
}

/// Строит гистограмму из 256 счётчиков для каждой ячейки LBP-карты.
/// Ячейки идут слева направо, затем сверху вниз. Размеры относятся к карте.
pub fn build_feature_vector(
    map_codes: &[u8],
    width: usize,
    height: usize,
    grid_x: usize,
    grid_y: usize,
) -> Option<Vec<u32>> {
    let area = width.checked_mul(height)?;

    if width == 0 || height == 0 {
        return None;
    }
    if map_codes.len() != area {
        return None;
    }
    if grid_x == 0 || grid_y == 0 {
        return None;
    }
    if grid_x > width || grid_y > height {
        return None;
    }

    let length = grid_x.checked_mul(grid_y)?.checked_mul(256)?;
    let mut features = Vec::new();
    features.try_reserve_exact(length).ok()?;
    features.resize(length, 0u32);

    for (y, row) in map_codes.chunks_exact(width).enumerate() {
        let cell_y = y.checked_mul(grid_y)? / height;
        for (x, &code) in row.iter().enumerate() {
            // Сначала умножаем, чтобы при делении с остатком учесть и крайние пиксели.
            let cell_x = x.checked_mul(grid_x)? / width;
            let cell_index = cell_y * grid_x + cell_x;
            let index = cell_index * 256 + code as usize;
            features[index] = features[index].checked_add(1)?;
        }
    }

    Some(features)
}
