use face_detection::lbp::check_neighbours;

#[test]
fn mixed_neighbours_produce_expected_lbp() {
    let neighbours = [120, 90, 100, 200, 70, 110, 60, 80];

    assert_eq!(check_neighbours(neighbours, 100), 0b1011_0100);
}

#[test]
fn all_neighbours_below_center_produce_zero() {
    assert_eq!(check_neighbours([99; 8], 100), 0);
}

#[test]
fn all_neighbours_above_center_set_all_bits() {
    assert_eq!(check_neighbours([101; 8], 100), 255);
}

#[test]
fn neighbours_equal_to_center_set_all_bits() {
    assert_eq!(check_neighbours([100; 8], 100), 255);
}

#[test]
fn each_neighbour_sets_its_corresponding_bit() {
    let cases = [
        ([101, 99, 99, 99, 99, 99, 99, 99], 0b1000_0000),
        ([99, 101, 99, 99, 99, 99, 99, 99], 0b0100_0000),
        ([99, 99, 101, 99, 99, 99, 99, 99], 0b0010_0000),
        ([99, 99, 99, 101, 99, 99, 99, 99], 0b0001_0000),
        ([99, 99, 99, 99, 101, 99, 99, 99], 0b0000_1000),
        ([99, 99, 99, 99, 99, 101, 99, 99], 0b0000_0100),
        ([99, 99, 99, 99, 99, 99, 101, 99], 0b0000_0010),
        ([99, 99, 99, 99, 99, 99, 99, 101], 0b0000_0001),
    ];

    for (index, (neighbours, expected)) in cases.into_iter().enumerate() {
        assert_eq!(
            check_neighbours(neighbours, 100),
            expected,
            "Incorrect bit for neighbour at index {index}"
        );
    }
}

#[test]
fn zero_center_sets_all_bits() {
    assert_eq!(
        check_neighbours([0, 1, 50, 100, 150, 200, 254, 255], 0),
        255
    );
}

#[test]
fn maximum_center_only_accepts_maximum_neighbours() {
    let neighbours = [255, 254, 0, 255, 100, 255, 254, 255];

    assert_eq!(check_neighbours(neighbours, 255), 0b1001_0101);
}
