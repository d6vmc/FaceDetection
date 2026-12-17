use face_detection::histogram::build_feature_vector;
use face_detection::histogram::build_histogram;
use face_detection::lbp::make_lbp_map;

#[test]
fn single_cell_matches_the_whole_map_histogram() {
    let codes = [0, 7, 255, 7, 7, 0];
    let features = build_feature_vector(&codes, 3, 2, 1, 1).unwrap();

    assert_eq!(features, build_histogram(&codes));
}

#[test]
fn cells_count_the_same_code_independently() {
    #[rustfmt::skip]
    let codes = [
        7, 7, 7, 0,
        7, 7, 0, 0,
        7, 0, 7, 7,
        0, 7, 7, 0,
    ];
    let features = build_feature_vector(&codes, 4, 4, 2, 2).unwrap();

    assert_eq!(features[0..256], build_histogram(&[7, 7, 7, 7]));
    assert_eq!(features[256..512], build_histogram(&[7, 0, 0, 0]));
    assert_eq!(features[512..768], build_histogram(&[7, 0, 0, 7]));
    assert_eq!(features[768..1024], build_histogram(&[7, 7, 7, 0]));
}

#[test]
fn one_pixel_per_cell_preserves_row_order_on_a_rectangular_grid() {
    let codes = [0, 1, 2, 3, 4, 255];
    let features = build_feature_vector(&codes, 3, 2, 3, 2).unwrap();

    assert_eq!(features.len(), codes.len() * 256);
    for i in 0..codes.len() {
        let start: usize = i * 256;
        let mut expected: [u32; 256] = [0; 256];
        expected[codes[i] as usize] = 1;
        assert_eq!(features[start..start + 256], expected);
    }
}

#[test]
fn uneven_grid_counts_every_pixel_in_its_expected_cell() {
    // В левой части 3 столбца, в правой 2. Сверху 2 строки, снизу 1.
    #[rustfmt::skip]
    let codes = [
        1, 1, 1, 2, 2,
        1, 1, 1, 2, 2,
        3, 3, 3, 4, 4,
    ];
    let features = build_feature_vector(&codes, 5, 3, 2, 2).unwrap();

    let mut expected: Vec<u32> = vec![0; 4 * 256];
    expected[1] = 6;
    expected[256 + 2] = 4;
    expected[512 + 3] = 3;
    expected[768 + 4] = 2;
    assert_eq!(features, expected);
}

#[test]
fn eight_by_eight_grid_covers_the_lbp_map_of_a_128_by_128_image() {
    let pixels = vec![77; 128 * 128];
    let map = make_lbp_map(&pixels, 128, 128).unwrap();
    let features = build_feature_vector(&map, 126, 126, 8, 8).unwrap();

    assert_eq!(features.len(), 16_384);
    let mut total: u32 = 0;
    for cell in features.chunks_exact(256) {
        // На однотонном изображении у всех пикселей код 255.
        // Каждая сторона ячейки занимает 15 или 16 пикселей.
        let count: u32 = cell[255];
        assert!(count == 225 || count == 240 || count == 256);
        assert_eq!(cell[..255], [0; 255]);
        total += count;
    }
    assert_eq!(total, 126 * 126);
}

#[test]
fn zero_map_dimensions_return_none() {
    for (width, height) in [(0, 0), (0, 2), (2, 0)] {
        assert_eq!(build_feature_vector(&[], width, height, 1, 1), None);
    }
}

#[test]
fn incorrect_map_lengths_return_none() {
    assert_eq!(build_feature_vector(&[0; 5], 3, 2, 1, 1), None);
    assert_eq!(build_feature_vector(&[0; 7], 3, 2, 1, 1), None);
}

#[test]
fn zero_grid_dimensions_return_none() {
    for (grid_x, grid_y) in [(0, 0), (0, 1), (1, 0)] {
        assert_eq!(build_feature_vector(&[0; 6], 3, 2, grid_x, grid_y), None);
    }
}

#[test]
fn grids_larger_than_the_map_return_none() {
    assert_eq!(build_feature_vector(&[0; 6], 3, 2, 4, 1), None);
    assert_eq!(build_feature_vector(&[0; 6], 3, 2, 1, 3), None);
}

#[test]
fn overflowing_map_dimensions_return_none() {
    let large = usize::MAX / 2 + 1;
    assert_eq!(build_feature_vector(&[], large, 2, 1, 1), None);
    assert_eq!(build_feature_vector(&[], 2, large, 1, 1), None);
}
