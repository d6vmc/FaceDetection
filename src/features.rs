use crate::histogram::{HISTOGRAM_SIZE, build_feature_vector, normalize_feature_vector};
use crate::lbp::make_lbp_map;
use crate::preprocessing::{FACE_SIZE, preprocess_face};

pub(crate) const GRID_SIZE: usize = 8;
pub(crate) const FEATURE_COUNT: usize = GRID_SIZE * GRID_SIZE * HISTOGRAM_SIZE;

// На входе вырезанная область лица в формате RGB.
// На выходе 64 гистограммы по 256 частот в одном векторе.
pub fn extract_features(pixels: &[u8], width: usize, height: usize) -> Option<Vec<f32>> {
    let face = preprocess_face(pixels, width, height)?;
    let map = make_lbp_map(&face, FACE_SIZE, FACE_SIZE)?;

    // У крайних пикселей нет восьми соседей, поэтому с каждой стороны теряем один пиксель.
    let map_size: usize = FACE_SIZE - 2;
    let counts = build_feature_vector(&map, map_size, map_size, GRID_SIZE, GRID_SIZE)?;

    return normalize_feature_vector(&counts);
}

// Сначала строим гистограммы каждого кадра, затем усредняем частоты кодов.
pub fn average_features(frames: &[(&[u8], usize, usize)]) -> Option<Vec<f32>> {
    if frames.is_empty() {
        return None;
    }

    let mut sums: Vec<f64> = vec![0.0; FEATURE_COUNT];
    for &(pixels, width, height) in frames {
        let features = extract_features(pixels, width, height)?;
        for i in 0..features.len() {
            sums[i] += features[i] as f64;
        }
    }

    let mut average = Vec::with_capacity(sums.len());
    for sum in sums {
        average.push((sum / frames.len() as f64) as f32);
    }
    return Some(average);
}
