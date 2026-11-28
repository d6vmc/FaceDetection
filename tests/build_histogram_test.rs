use face_detection::histogram::build_histogram;
use face_detection::lbp::make_lbp_map;

fn total(histogram: &[u32; 256]) -> u32 {
    histogram.iter().sum()
}

#[test]
fn counts_each_code_occurrence() {
    let histogram = build_histogram(&[75, 0, 75, 255, 75, 0]);

    assert_eq!(histogram[0], 2);
    assert_eq!(histogram[75], 3);
    assert_eq!(histogram[255], 1);
}

#[test]
fn codes_that_do_not_occur_stay_zero() {
    let histogram = build_histogram(&[75, 0, 75, 255, 75, 0]);

    for code in 0..256 {
        if code != 0 && code != 75 && code != 255 {
            assert_eq!(histogram[code], 0, "code {code} must not be counted");
        }
    }
}

#[test]
fn empty_input_gives_all_zero_counters() {
    let histogram = build_histogram(&[]);

    assert_eq!(histogram, [0u32; 256]);
}

#[test]
fn total_count_equals_input_length() {
    let codes = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];

    assert_eq!(total(&build_histogram(&codes)), codes.len() as u32);
}

#[test]
fn counter_does_not_overflow_past_255_repeats() {
    // A u8 counter would overflow here; u32 must hold the full count.
    let codes = vec![42u8; 300];

    let histogram = build_histogram(&codes);

    assert_eq!(histogram[42], 300);
    assert_eq!(total(&histogram), 300);
}

#[test]
fn every_possible_code_lands_in_its_own_bin() {
    let codes: Vec<u8> = (0..=255).collect();

    let histogram = build_histogram(&codes);

    assert_eq!(histogram, [1u32; 256]);
}

#[test]
fn order_of_codes_does_not_matter() {
    let forward = build_histogram(&[10, 20, 20, 30, 30, 30]);
    let shuffled = build_histogram(&[30, 20, 30, 10, 30, 20]);

    assert_eq!(forward, shuffled);
}

#[test]
fn accepts_part_of_a_vector_as_slice() {
    let codes = vec![1, 1, 2, 2, 2, 3];

    let histogram = build_histogram(&codes[2..5]);

    assert_eq!(histogram[1], 0);
    assert_eq!(histogram[2], 3);
    assert_eq!(histogram[3], 0);
    assert_eq!(total(&histogram), 3);
}

#[test]
fn histogram_of_lbp_map_from_rectangular_image() {
    let pixels = [
        10, 20, 30, 40, 50, 60, 200, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 210,
    ];
    let map = make_lbp_map(&pixels, 5, 4).expect("5x4 image must produce a map");

    let histogram = build_histogram(&map);

    assert_eq!(histogram[0], 1);
    assert_eq!(histogram[30], 2);
    assert_eq!(histogram[31], 1);
    assert_eq!(histogram[94], 1);
    assert_eq!(histogram[158], 1);
    assert_eq!(total(&histogram), 6);
}

#[test]
fn uniform_image_puts_all_codes_into_bin_255() {
    let pixels = [77u8; 20];
    let map = make_lbp_map(&pixels, 5, 4).expect("5x4 image must produce a map");

    let histogram = build_histogram(&map);

    assert_eq!(histogram[255], 6);
    assert_eq!(total(&histogram), 6);
}
