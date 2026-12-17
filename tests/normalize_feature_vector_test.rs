use face_detection::histogram::build_feature_vector;
use face_detection::histogram::build_histogram;
use face_detection::histogram::normalize_feature_vector;

#[test]
fn divides_each_count_by_the_number_of_pixels() {
    let histogram = build_histogram(&[0, 7, 7, 255]);
    let normalized = normalize_feature_vector(&histogram).unwrap();

    let mut expected: Vec<f32> = vec![0.0; 256];
    expected[0] = 0.25;
    expected[7] = 0.5;
    expected[255] = 0.25;
    assert_eq!(normalized, expected);
}

#[test]
fn equal_proportions_match_even_when_cell_sizes_differ() {
    // В левой ячейке 6 пикселей, в правой 4.
    let codes = [7, 7, 7, 7, 7, 9, 9, 9, 9, 9];
    let features = build_feature_vector(&codes, 5, 2, 2, 1).unwrap();
    let normalized = normalize_feature_vector(&features).unwrap();

    assert_eq!(normalized.len(), 512);
    assert_eq!(normalized[7], 0.5);
    assert_eq!(normalized[9], 0.5);
    assert_eq!(normalized[..256], normalized[256..]);
}

#[test]
fn each_cell_sums_to_one_and_keeps_its_own_distribution() {
    let features = build_feature_vector(&[7, 7, 9, 9, 9], 5, 1, 2, 1).unwrap();
    let normalized = normalize_feature_vector(&features).unwrap();

    let tolerance: f32 = 0.000001;
    assert!((normalized[7] - 2.0 / 3.0).abs() < tolerance);
    assert!((normalized[9] - 1.0 / 3.0).abs() < tolerance);
    assert_eq!(normalized[256 + 7], 0.0);
    assert_eq!(normalized[256 + 9], 1.0);

    for cell in normalized.chunks_exact(256) {
        let mut total: f32 = 0.0;
        for &frequency in cell {
            total += frequency;
        }
        assert!((total - 1.0).abs() < tolerance);
    }
}

#[test]
fn total_can_exceed_u32_max() {
    let mut histogram = [0; 256];
    histogram[0] = u32::MAX;
    histogram[255] = u32::MAX;

    let normalized = normalize_feature_vector(&histogram).unwrap();
    assert_eq!(normalized[0], 0.5);
    assert_eq!(normalized[255], 0.5);
}

#[test]
fn empty_or_incomplete_vectors_return_none() {
    assert_eq!(normalize_feature_vector(&[]), None);
    assert_eq!(normalize_feature_vector(&[1; 255]), None);
    assert_eq!(normalize_feature_vector(&[1; 257]), None);
}

#[test]
fn an_empty_cell_invalidates_the_entire_vector() {
    let mut features = [0; 512];
    features[7] = 3;

    assert_eq!(normalize_feature_vector(&features), None);
}
