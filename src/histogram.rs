const HISTOGRAM_SIZE: usize = 256;

pub fn build_histogram(codes: &[u8]) -> [u32; HISTOGRAM_SIZE] {
    let mut counters: [u32; HISTOGRAM_SIZE] = [0; HISTOGRAM_SIZE];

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
    let size = width.checked_mul(height);
    let area = match size {
        Some(size) => size,
        None => {
            return None;
        }
    };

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

    let cells: usize = grid_x.checked_mul(grid_y)?;
    let length: usize = cells.checked_mul(HISTOGRAM_SIZE)?;
    let mut features: Vec<u32> = vec![];

    if features.try_reserve_exact(length).is_err() {
        return None;
    }
    features.resize(length, 0);

    for y in 0..height {
        let cell_y: usize = y.checked_mul(grid_y)? / height;

        for x in 0..width {
            let code: u8 = map_codes[y * width + x];
            let cell_x: usize = x.checked_mul(grid_x)? / width;
            let cell_index: usize = cell_y * grid_x + cell_x;

            // У каждой ячейки свой участок из 256 счётчиков.
            let start: usize = cell_index * HISTOGRAM_SIZE;
            let index: usize = start + code as usize;
            features[index] = features[index].checked_add(1)?;
        }
    }

    return Some(features);
}

/// Преобразует счётчики в относительные частоты отдельно для каждой ячейки.
/// Сумма частот каждой ячейки равна 1 с учётом погрешности f32.
/// Возвращает None для пустого вектора, неполной гистограммы или ячейки без пикселей.
pub fn normalize_feature_vector(features: &[u32]) -> Option<Vec<f32>> {
    if features.is_empty() || features.len() % HISTOGRAM_SIZE != 0 {
        return None;
    }

    let mut normalized: Vec<f32> = vec![];

    for histogram in features.chunks_exact(HISTOGRAM_SIZE) {
        // Сумма 256 счётчиков может превышать предел u32.
        let mut total: u64 = 0;
        for &count in histogram {
            total += count as u64;
        }

        if total == 0 {
            return None;
        }

        for &count in histogram {
            let frequency: f32 = count as f32 / total as f32;
            normalized.push(frequency);
        }
    }

    return Some(normalized);
}
