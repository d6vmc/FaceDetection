use face_detection::database::Database;
use face_detection::features::extract_features;
use face_detection::recognition::{RecognitionResult, recognize};

// В первых n ячейках весь вес у кода 1, в остальных — у кода 0.
// Каждая различающаяся ячейка даёт ровно 1 к расстоянию χ².
fn sample(n: usize) -> Vec<f32> {
    let mut features: Vec<f32> = vec![0.0; 16_384];
    for cell in 0..64 {
        let start: usize = cell * 256;
        if cell < n {
            features[start + 1] = 1.0;
        } else {
            features[start] = 1.0;
        }
    }
    return features;
}

#[test]
fn closest_sample_can_be_in_the_middle_of_the_database() {
    let mut database = Database::new();
    database.add_user("Анна", sample(0)).unwrap();
    let id = database.add_user("Иван", sample(40)).unwrap();
    database.add_sample(id, sample(9)).unwrap();
    database.add_sample(id, sample(50)).unwrap();
    database.add_user("Мария", sample(14)).unwrap();

    let result = recognize(&database, &sample(10), 5.0).unwrap();
    assert_eq!(
        result,
        RecognitionResult::Known {
            id,
            name: String::from("Иван"),
            distance: 1.0,
        }
    );
}

#[test]
fn distance_equal_to_the_threshold_is_accepted() {
    let mut database = Database::new();
    let id = database.add_user("Анна", sample(0)).unwrap();
    let features = sample(4);

    let rejected = recognize(&database, &features, 3.99).unwrap();
    assert_eq!(rejected, RecognitionResult::Unknown { distance: 4.0 });

    let accepted = recognize(&database, &features, 4.0).unwrap();
    assert_eq!(
        accepted,
        RecognitionResult::Known {
            id,
            name: String::from("Анна"),
            distance: 4.0,
        }
    );
}

#[test]
fn equal_distances_for_different_ids_give_unknown_even_with_the_same_name() {
    let mut database = Database::new();
    database.add_user("Саша", sample(2)).unwrap();
    database.add_user("Саша", sample(6)).unwrap();

    let result = recognize(&database, &sample(4), 10.0).unwrap();
    assert_eq!(result, RecognitionResult::Unknown { distance: 2.0 });
}

#[test]
fn a_closer_user_can_resolve_a_tie_and_have_two_equal_samples() {
    let mut database = Database::new();
    database.add_user("Анна", sample(2)).unwrap();
    database.add_user("Иван", sample(6)).unwrap();
    let id = database.add_user("Олег", sample(3)).unwrap();
    database.add_sample(id, sample(5)).unwrap();

    let result = recognize(&database, &sample(4), 2.0).unwrap();
    assert_eq!(
        result,
        RecognitionResult::Known {
            id,
            name: String::from("Олег"),
            distance: 1.0,
        }
    );
}

#[test]
fn empty_database_has_its_own_result() {
    let database = Database::new();
    let result = recognize(&database, &sample(0), 5.0).unwrap();
    assert_eq!(result, RecognitionResult::EmptyDatabase);
}

#[test]
fn invalid_thresholds_and_features_return_none() {
    let mut database = Database::new();
    database.add_user("Анна", sample(0)).unwrap();
    let features = sample(1);
    for threshold in [-1.0, 64.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(recognize(&database, &features, threshold), None);
    }

    assert_eq!(recognize(&database, &[], 4.0), None);
    let mut invalid = sample(1);
    invalid[1] = 0.5;
    assert_eq!(recognize(&database, &invalid, 4.0), None);
    invalid[1] = f32::NAN;
    assert_eq!(recognize(&database, &invalid, 4.0), None);
}

#[test]
fn extracted_rgb_features_can_be_registered_and_matched() {
    let mut database = Database::new();
    let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let registered = extract_features(&pixels, 2, 2).unwrap();
    let id = database.add_user("Мария", registered).unwrap();

    let query = extract_features(&pixels, 2, 2).unwrap();
    let result = recognize(&database, &query, 0.0).unwrap();
    assert_eq!(
        result,
        RecognitionResult::Known {
            id,
            name: String::from("Мария"),
            distance: 0.0,
        }
    );
}

#[test]
fn threshold_changes_false_rejections_and_false_acceptances() {
    let mut database = Database::new();
    let anna = database.add_user("Анна", sample(0)).unwrap();
    let ivan = database.add_user("Иван", sample(64)).unwrap();

    // Условные примеры для подбора порога. Расстояния знакомых — 1, 3, 4.
    let known = [(sample(1), anna), (sample(61), ivan), (sample(4), anna)];
    let unknown = [sample(5), sample(57)];

    for (threshold, expected_rejections, expected_acceptances) in
        [(2.0, 2, 0), (4.0, 0, 0), (6.0, 0, 1)]
    {
        let mut false_rejections = 0;
        let mut false_acceptances = 0;

        for (features, expected_id) in &known {
            match recognize(&database, features, threshold).unwrap() {
                RecognitionResult::Known { id, .. } => assert_eq!(id, *expected_id),
                RecognitionResult::Unknown { .. } => false_rejections += 1,
                RecognitionResult::EmptyDatabase => panic!("База должна содержать двух людей"),
            }
        }
        for features in &unknown {
            let result = recognize(&database, features, threshold).unwrap();
            if let RecognitionResult::Known { .. } = result {
                false_acceptances += 1;
            }
        }

        assert_eq!(false_rejections, expected_rejections);
        assert_eq!(false_acceptances, expected_acceptances);
    }
}
