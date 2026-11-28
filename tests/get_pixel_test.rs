use face_detection::image::get_pixel;

#[test]
fn returns_expected_pixels_in_a_rectangular_image() {
    let pixels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let cases = [
        (0, 0, 10),
        (3, 0, 40),
        (0, 1, 50),
        (2, 1, 70),
        (0, 2, 90),
        (3, 2, 120),
    ];

    for (x, y, expected) in cases {
        assert_eq!(
            get_pixel(&pixels, 4, 3, x, y),
            Some(expected),
            "Incorrect pixel at ({x}, {y})"
        );
    }
}

#[test]
fn out_of_bounds_coordinates_return_none() {
    let pixels = [10; 12];
    let cases = [(4, 0), (0, 3), (4, 3), (usize::MAX, 0), (0, usize::MAX)];

    for (x, y) in cases {
        assert_eq!(
            get_pixel(&pixels, 4, 3, x, y),
            None,
            "Coordinates ({x}, {y}) should be rejected"
        );
    }
}

#[test]
fn zero_dimensions_return_none() {
    let cases = [(0, 3), (4, 0), (0, 0)];

    for (width, height) in cases {
        assert_eq!(get_pixel(&[], width, height, 0, 0), None);
    }
}

#[test]
fn incorrect_buffer_length_returns_none() {
    assert_eq!(get_pixel(&[], 4, 3, 0, 0), None);
    assert_eq!(get_pixel(&[10; 11], 4, 3, 0, 0), None);
    assert_eq!(get_pixel(&[10; 13], 4, 3, 0, 0), None);
}

#[test]
fn single_pixel_image_preserves_brightness_extremes() {
    assert_eq!(get_pixel(&[0], 1, 1, 0, 0), Some(0));
    assert_eq!(get_pixel(&[255], 1, 1, 0, 0), Some(255));
    assert_eq!(get_pixel(&[255], 1, 1, 1, 0), None);
    assert_eq!(get_pixel(&[255], 1, 1, 0, 1), None);
}

#[test]
fn supports_single_row_and_single_column_images() {
    let pixels = [10, 20, 30];

    assert_eq!(get_pixel(&pixels, 3, 1, 0, 0), Some(10));
    assert_eq!(get_pixel(&pixels, 3, 1, 2, 0), Some(30));
    assert_eq!(get_pixel(&pixels, 1, 3, 0, 0), Some(10));
    assert_eq!(get_pixel(&pixels, 1, 3, 0, 2), Some(30));
}

#[test]
fn overflowing_dimensions_return_none() {
    // Invalid dimensions must be rejected without allocating a large image.
    let width = usize::MAX / 2 + 1;

    assert_eq!(get_pixel(&[], width, 2, 0, 0), None);
}
