use face_detection::distance::chi_square_distance;
use face_detection::features::{average_features, extract_features};

#[test]
fn series_averages_frequencies_per_cell() {
    let black = [0; 3];
    let mut image = vec![0; 128 * 128 * 3];
    let pixel = (128 + 1) * 3;
    image[pixel..pixel + 3].fill(255);
    let frames = [
        (&black[..], 1, 1),
        (&image[..], 128, 128),
        (&black[..], 1, 1),
    ];
    let features = average_features(&frames).unwrap();
    assert_eq!(features[0], 1.0 / (3.0 * 256.0));
    for cell in features.chunks_exact(256) {
        assert!((cell.iter().sum::<f32>() - 1.0).abs() < 0.000001);
    }
}

#[test]
fn invalid_series_cannot_produce_features() {
    assert_eq!(average_features(&[]), None);
    assert_eq!(average_features(&[(&[0; 3], 1, 1), (&[0; 2], 1, 1)]), None);
}

#[test]
fn uniform_rgb_crop_gives_64_normalized_histograms() {
    let pixels = [255, 0, 0, 255, 0, 0, 255, 0, 0];
    let features = extract_features(&pixels, 3, 1).unwrap();

    assert_eq!(features.len(), 16_384);
    for cell in features.chunks_exact(256) {
        assert_eq!(cell[..255], [0.0; 255]);
        assert_eq!(cell[255], 1.0);
    }
}

#[test]
fn one_bright_pixel_changes_only_the_first_cell() {
    let mut pixels: Vec<u8> = vec![0; 128 * 128 * 3];
    // У белого пикселя (1, 1) все соседи темнее. Его LBP-код равен 0.
    let index: usize = (128 + 1) * 3;
    pixels[index] = 255;
    pixels[index + 1] = 255;
    pixels[index + 2] = 255;

    let features = extract_features(&pixels, 128, 128).unwrap();

    // В первой ячейке карты 16 × 16 кодов. У всех чёрных пикселей код 255.
    assert_eq!(features[0], 1.0 / 256.0);
    assert_eq!(features[255], 255.0 / 256.0);
    for cell in features[256..].chunks_exact(256) {
        assert_eq!(cell[255], 1.0);
    }
}

#[test]
fn extracted_vectors_can_be_compared_with_chi_square() {
    let uniform: Vec<u8> = vec![77; 128 * 128 * 3];
    let mut gradient: Vec<u8> = vec![];
    for _ in 0..128 {
        for x in 0..128 {
            let brightness: u8 = x as u8;
            gradient.push(brightness);
            gradient.push(brightness);
            gradient.push(brightness);
        }
    }

    let first = extract_features(&uniform, 128, 128).unwrap();
    let second = extract_features(&gradient, 128, 128).unwrap();

    assert_eq!(chi_square_distance(&first, &first), Some(0.0));
    assert_eq!(chi_square_distance(&first, &second), Some(64.0));
}

#[test]
fn invalid_rgb_input_returns_none() {
    assert_eq!(extract_features(&[], 0, 1), None);
    assert_eq!(extract_features(&[], 1, 0), None);
    assert_eq!(extract_features(&[0; 11], 2, 2), None);
    assert_eq!(extract_features(&[0; 13], 2, 2), None);
    assert_eq!(extract_features(&[], usize::MAX, 2), None);
}
