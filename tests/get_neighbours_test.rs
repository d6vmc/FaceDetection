use face_detection::image::get_neighbours;
use face_detection::lbp::check_neighbours;

#[test]
fn returns_clockwise_neighbours_starting_at_top_left() {
    // Every pixel is distinct, so swapped or duplicated neighbours are visible.
    let pixels = [1, 2, 3, 4, 5, 6, 7, 8, 9];

    assert_eq!(
        get_neighbours(&pixels, 3, 3, 1, 1),
        Some([1, 2, 3, 6, 9, 8, 7, 4])
    );
}

#[test]
fn returns_expected_neighbours_for_rectangular_image_centers() {
    // Five columns and four rows; using unequal dimensions catches stride errors.
    let pixels = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    ];
    let cases = [
        (2, 1, [2, 3, 4, 9, 14, 13, 12, 7]),
        (1, 2, [6, 7, 8, 13, 18, 17, 16, 11]),
        (3, 2, [8, 9, 10, 15, 20, 19, 18, 13]),
    ];

    for (x, y, expected) in cases {
        assert_eq!(
            get_neighbours(&pixels, 5, 4, x, y),
            Some(expected),
            "Incorrect neighbours around ({x}, {y})"
        );
    }
}

#[test]
fn every_border_center_returns_none() {
    let pixels = [10; 20];

    for y in 0..4 {
        for x in 0..5 {
            if x == 0 || x == 4 || y == 0 || y == 3 {
                assert_eq!(
                    get_neighbours(&pixels, 5, 4, x, y),
                    None,
                    "Border center ({x}, {y}) should be rejected"
                );
            }
        }
    }
}

#[test]
fn out_of_bounds_centers_return_none() {
    let pixels = [10; 20];
    let cases = [
        (5, 1),
        (1, 4),
        (5, 4),
        (usize::MAX, 1),
        (1, usize::MAX),
        (usize::MAX, usize::MAX),
    ];

    for (x, y) in cases {
        assert_eq!(
            get_neighbours(&pixels, 5, 4, x, y),
            None,
            "Out-of-bounds center ({x}, {y}) should be rejected"
        );
    }
}

#[test]
fn images_smaller_than_three_in_either_dimension_return_none() {
    let cases = [
        (0, 0),
        (0, 3),
        (3, 0),
        (1, 3),
        (3, 1),
        (2, 3),
        (3, 2),
        (2, 2),
    ];

    for (width, height) in cases {
        let pixels = vec![10; width * height];

        assert_eq!(
            get_neighbours(&pixels, width, height, 1, 1),
            None,
            "Image size {width}x{height} should be rejected"
        );
    }
}

#[test]
fn incorrect_buffer_lengths_return_none() {
    assert_eq!(get_neighbours(&[], 3, 3, 1, 1), None);
    assert_eq!(get_neighbours(&[10; 8], 3, 3, 1, 1), None);
    assert_eq!(get_neighbours(&[10; 10], 3, 3, 1, 1), None);
}

#[test]
fn preserves_zero_and_maximum_brightness_values() {
    let pixels = [0, 255, 0, 255, 123, 0, 255, 0, 255];

    assert_eq!(
        get_neighbours(&pixels, 3, 3, 1, 1),
        Some([0, 255, 0, 0, 255, 0, 255, 255])
    );
}

#[test]
fn overflowing_image_dimensions_return_none() {
    let large_dimension = usize::MAX / 3 + 1;

    assert_eq!(get_neighbours(&[], large_dimension, 3, 1, 1), None);
    assert_eq!(get_neighbours(&[], 3, large_dimension, 1, 1), None);
}

#[test]
fn extracted_neighbours_produce_expected_lbp() {
    let pixels = [120, 90, 100, 80, 100, 200, 60, 110, 70];
    let neighbours = get_neighbours(&pixels, 3, 3, 1, 1)
        .expect("A valid 3x3 image should have eight neighbours around its center");

    assert_eq!(check_neighbours(neighbours, 100), 180);
}
