use face_detection::make_lbp_card;

#[test]
fn three_by_three_image_produces_one_expected_code() {
    let pixels = [120, 90, 100, 80, 100, 200, 60, 110, 70];

    assert_eq!(make_lbp_card(&pixels, 3, 3), Some(vec![180]));
}

#[test]
fn rectangular_image_produces_expected_codes_in_row_order() {
    // The six different center positions must be visited from left to right,
    // then from top to bottom.
    let pixels = [
        10, 20, 30, 40, 50, 60, 200, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 210,
    ];

    assert_eq!(
        make_lbp_card(&pixels, 5, 4),
        Some(vec![0, 31, 30, 94, 158, 30])
    );
}

#[test]
fn three_column_image_produces_one_column_of_codes() {
    // Five rows of three pixels, with three valid centers.
    let pixels = [1, 2, 3, 4, 50, 6, 7, 8, 90, 10, 11, 12, 13, 14, 15];

    assert_eq!(make_lbp_card(&pixels, 3, 5), Some(vec![8, 94, 62]));
}

#[test]
fn three_row_image_produces_one_row_of_codes() {
    let pixels = [
        10, 20, 30, 40, 50, 60, 200, 80, 90, 100, 110, 120, 130, 140, 150,
    ];

    assert_eq!(make_lbp_card(&pixels, 5, 3), Some(vec![0, 31, 30]));
}

#[test]
fn uniform_images_produce_all_bits_set() {
    for brightness in [0, 100, 255] {
        let pixels = vec![brightness; 20];

        assert_eq!(
            make_lbp_card(&pixels, 5, 4),
            Some(vec![255; 6]),
            "Equal neighbours must set all bits at brightness {brightness}"
        );
    }
}

#[test]
fn output_length_excludes_the_outer_border() {
    let sizes = [(3, 3), (4, 4), (7, 5), (5, 7), (3, 8), (8, 3)];

    for (width, height) in sizes {
        let pixels = vec![100; width * height];
        let codes = make_lbp_card(&pixels, width, height)
            .expect("A valid image of at least 3x3 should produce an LBP map");

        assert_eq!(
            codes.len(),
            (width - 2) * (height - 2),
            "Incorrect map length for image size {width}x{height}"
        );
    }
}

#[test]
fn images_smaller_than_three_in_either_dimension_return_none() {
    let sizes = [
        (0, 0),
        (0, 3),
        (3, 0),
        (1, 3),
        (3, 1),
        (2, 3),
        (3, 2),
        (2, 2),
    ];

    for (width, height) in sizes {
        let pixels = vec![100; width * height];

        assert_eq!(
            make_lbp_card(&pixels, width, height),
            None,
            "Image size {width}x{height} should be rejected"
        );
    }
}

#[test]
fn incorrect_buffer_lengths_return_none() {
    assert_eq!(make_lbp_card(&[], 5, 4), None);
    assert_eq!(make_lbp_card(&[100; 19], 5, 4), None);
    assert_eq!(make_lbp_card(&[100; 21], 5, 4), None);
}

#[test]
fn overflowing_dimensions_return_none() {
    let large_dimension = usize::MAX / 3 + 1;

    assert_eq!(make_lbp_card(&[], large_dimension, 3), None);
    assert_eq!(make_lbp_card(&[], 3, large_dimension), None);
    assert_eq!(make_lbp_card(&[], usize::MAX, usize::MAX), None);
}
