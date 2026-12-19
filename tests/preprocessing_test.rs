use face_detection::lbp::make_lbp_map;
use face_detection::preprocessing::preprocess_face;
use face_detection::preprocessing::resize_bilinear;
use face_detection::preprocessing::rgb_to_grayscale;

#[test]
fn red_green_and_blue_have_different_brightness() {
    let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255];
    let gray = rgb_to_grayscale(&pixels, 3, 1).unwrap();

    assert_eq!(gray, [76, 150, 29]);
}

#[test]
fn gray_pixels_keep_their_brightness() {
    let pixels = [0, 0, 0, 77, 77, 77, 255, 255, 255];

    assert_eq!(rgb_to_grayscale(&pixels, 1, 3), Some(vec![0, 77, 255]));
}

#[test]
fn invalid_rgb_buffers_return_none() {
    assert_eq!(rgb_to_grayscale(&[], 0, 1), None);
    assert_eq!(rgb_to_grayscale(&[], 1, 0), None);
    assert_eq!(rgb_to_grayscale(&[0; 5], 2, 1), None);
    assert_eq!(rgb_to_grayscale(&[0; 7], 2, 1), None);
    assert_eq!(rgb_to_grayscale(&[], usize::MAX, 2), None);
    assert_eq!(rgb_to_grayscale(&[], usize::MAX / 3 + 1, 1), None);
    assert_eq!(preprocess_face(&[0; 2], 1, 1), None);
}

#[test]
fn enlarging_preserves_corners_and_interpolates_the_center() {
    let pixels = [20, 100, 140, 180];
    let resized = resize_bilinear(&pixels, 2, 2, 3, 3).unwrap();

    assert_eq!(resized, [20, 60, 100, 80, 110, 140, 140, 160, 180]);
}

#[test]
fn horizontal_and_vertical_weights_can_differ() {
    let pixels = [20, 100, 140, 180];
    let resized = resize_bilinear(&pixels, 2, 2, 4, 4).unwrap();

    // В точке (1, 2) получаем dx = 0.25 и dy = 0.75.
    // Сверху 40, снизу 150. Итоговая яркость 122.5 округляется до 123.
    assert_eq!(resized[2 * 4 + 1], 123);
}

#[test]
fn shrinking_a_rectangle_samples_the_centers() {
    let pixels = [0, 20, 40, 60, 80, 100, 120, 140];

    assert_eq!(resize_bilinear(&pixels, 4, 2, 2, 1), Some(vec![50, 90]));
}

#[test]
fn unchanged_size_preserves_all_pixels() {
    let pixels = [0, 255, 31, 75, 4, 102];

    assert_eq!(resize_bilinear(&pixels, 3, 2, 3, 2).unwrap(), pixels);
}

#[test]
fn single_row_column_and_pixel_are_supported() {
    let expected = vec![0, 128, 255];

    assert_eq!(resize_bilinear(&[0, 255], 2, 1, 3, 1).unwrap(), expected);
    assert_eq!(resize_bilinear(&[0, 255], 1, 2, 1, 3).unwrap(), expected);
    assert_eq!(resize_bilinear(&[42], 1, 1, 3, 2), Some(vec![42; 6]));
}

#[test]
fn invalid_resize_dimensions_and_lengths_return_none() {
    assert_eq!(resize_bilinear(&[], 0, 1, 2, 2), None);
    assert_eq!(resize_bilinear(&[], 1, 0, 2, 2), None);
    assert_eq!(resize_bilinear(&[7], 1, 1, 0, 2), None);
    assert_eq!(resize_bilinear(&[7], 1, 1, 2, 0), None);
    assert_eq!(resize_bilinear(&[7; 3], 2, 2, 1, 1), None);
    assert_eq!(resize_bilinear(&[7; 5], 2, 2, 1, 1), None);
    assert_eq!(resize_bilinear(&[], usize::MAX, 2, 1, 1), None);
    assert_eq!(resize_bilinear(&[7], 1, 1, usize::MAX, 2), None);
    assert_eq!(resize_bilinear(&[7], 1, 1, usize::MAX, 1), None);
}

#[test]
fn prepared_rgb_crop_can_be_used_to_build_an_lbp_map() {
    let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let face = preprocess_face(&pixels, 2, 2).unwrap();

    assert_eq!(face.len(), 128 * 128);
    assert_eq!(face[0], 76);
    assert_eq!(face[127], 150);
    assert_eq!(face[127 * 128], 29);
    assert_eq!(face[128 * 128 - 1], 255);

    let map = make_lbp_map(&face, 128, 128).unwrap();
    assert_eq!(map.len(), 126 * 126);
}
