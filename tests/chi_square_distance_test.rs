use face_detection::distance::chi_square_distance;
use face_detection::histogram::build_feature_vector;
use face_detection::histogram::normalize_feature_vector;
use face_detection::lbp::make_lbp_map;

#[test]
fn identical_vectors_have_zero_distance() {
    let features = [0.5, 0.3, 0.1, 0.1];

    assert_eq!(chi_square_distance(&features, &features), Some(0.0));
}

#[test]
fn distance_matches_manual_calculation() {
    let first = [0.5, 0.3, 0.1, 0.1];
    let second = [0.4, 0.4, 0.1, 0.1];
    let distance = chi_square_distance(&first, &second).unwrap();

    // Вручную получили (0.01 / 0.9 + 0.01 / 0.7) / 2.
    let expected: f32 = 0.012698413;
    let tolerance: f32 = 0.000001;
    assert!((distance - expected).abs() < tolerance);
}

#[test]
fn swapping_vectors_keeps_the_same_distance() {
    let first = [0.5, 0.3, 0.1, 0.1];
    let second = [0.0, 0.1, 0.2, 0.7];

    let forward = chi_square_distance(&first, &second).unwrap();
    let backward = chi_square_distance(&second, &first).unwrap();

    assert_eq!(forward, backward);
}

#[test]
fn shared_zero_does_not_skip_the_next_code() {
    let first = [0.75, 0.0, 0.25];
    let second = [0.25, 0.0, 0.75];

    assert_eq!(chi_square_distance(&first, &second), Some(0.25));
}

#[test]
fn non_overlapping_histograms_have_distance_one() {
    let first = [1.0, 0.0];
    let second = [0.0, 1.0];

    assert_eq!(chi_square_distance(&first, &second), Some(1.0));
}

#[test]
fn changing_one_cell_only_adds_its_own_distance() {
    let first = build_feature_vector(&[7, 7, 9, 9], 4, 1, 2, 1).unwrap();
    let second = build_feature_vector(&[7, 7, 5, 5], 4, 1, 2, 1).unwrap();
    let a = normalize_feature_vector(&first).unwrap();
    let b = normalize_feature_vector(&second).unwrap();

    // Первая ячейка даёт 0, вторая даёт 1.
    assert_eq!(chi_square_distance(&a, &b), Some(1.0));
}

#[test]
fn all_64_cells_contribute_to_the_distance() {
    let uniform: Vec<u8> = vec![77; 128 * 128];
    let mut gradient: Vec<u8> = vec![];
    for _ in 0..128 {
        for x in 0..128 {
            gradient.push(x as u8);
        }
    }

    // У однотонного изображения все коды равны 255.
    // У градиента соседи слева темнее центра, поэтому код 255 не встречается.
    let first_map = make_lbp_map(&uniform, 128, 128).unwrap();
    let second_map = make_lbp_map(&gradient, 128, 128).unwrap();
    let first = build_feature_vector(&first_map, 126, 126, 8, 8).unwrap();
    let second = build_feature_vector(&second_map, 126, 126, 8, 8).unwrap();
    let a = normalize_feature_vector(&first).unwrap();
    let b = normalize_feature_vector(&second).unwrap();

    assert_eq!(chi_square_distance(&a, &b), Some(64.0));
}

#[test]
fn empty_or_different_lengths_return_none() {
    assert_eq!(chi_square_distance(&[], &[]), None);
    assert_eq!(chi_square_distance(&[1.0], &[0.5, 0.5]), None);
    assert_eq!(chi_square_distance(&[0.5, 0.5], &[1.0]), None);
}

#[test]
fn invalid_frequencies_in_either_vector_return_none() {
    let valid = [0.5, 0.5];
    for value in [-0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let invalid = [0.5, value];
        assert_eq!(chi_square_distance(&invalid, &valid), None);
        assert_eq!(chi_square_distance(&valid, &invalid), None);
    }
}

#[test]
fn distance_too_large_for_f32_returns_none() {
    assert_eq!(chi_square_distance(&[f32::MAX; 3], &[0.0; 3]), None);
}
