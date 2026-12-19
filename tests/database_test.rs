use face_detection::database::Database;
use face_detection::features::extract_features;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;

fn sample(code: usize) -> Vec<f32> {
    let mut features: Vec<f32> = vec![0.0; 16_384];
    for cell in 0..64 {
        features[cell * 256 + code] = 1.0;
    }
    return features;
}

fn test_path(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("lbph-{}-{}", std::process::id(), name));
    fs::create_dir(&directory).unwrap();
    return directory.join("users.lbph");
}

#[test]
fn new_database_has_no_users() {
    let database = Database::new();
    assert!(database.users().is_empty());
}

#[test]
fn users_with_the_same_name_get_separate_samples() {
    let mut database = Database::new();
    let first = database.add_user("  Саша  ", sample(7)).unwrap();
    let second = database.add_user("Саша", sample(9)).unwrap();
    database.add_sample(second, sample(15)).unwrap();

    assert_eq!(first, 1);
    assert_eq!(second, 2);
    let users = database.users();
    assert_eq!(users[0].name, "Саша");
    assert_eq!(users[0].samples.len(), 1);
    assert_eq!(users[1].samples.len(), 2);
    assert_eq!(users[1].samples[0], sample(9));
    assert_eq!(users[1].samples[1], sample(15));
}

#[test]
fn invalid_names_and_unknown_ids_do_not_change_the_database() {
    let mut database = Database::new();
    for name in ["", "  ", "А\nБ", "А\tБ", "А\rБ"] {
        assert_eq!(database.add_user(name, sample(1)), None);
    }
    assert_eq!(database.add_user("Иван", sample(1)), Some(1));
    assert_eq!(database.add_sample(0, sample(2)), None);
    assert_eq!(database.add_sample(2, sample(2)), None);
    assert_eq!(database.users()[0].samples.len(), 1);
}

#[test]
fn invalid_samples_are_rejected_on_registration_and_update() {
    let mut database = Database::new();
    assert_eq!(database.add_user("Иван", vec![1.0; 256]), None);
    assert_eq!(database.add_user("Иван", vec![0.0; 16_384]), None);

    let id = database.add_user("Иван", sample(1)).unwrap();
    for value in [f32::NAN, f32::INFINITY, -0.5, 0.5, 1.5] {
        let mut invalid = sample(1);
        invalid[63 * 256 + 1] = value;
        assert_eq!(database.add_sample(id, invalid), None);
    }
    assert_eq!(database.users()[0].samples.len(), 1);
}

#[test]
fn each_histogram_must_be_normalized_separately() {
    let mut database = Database::new();
    let mut invalid = sample(1);
    // Сумма всего вектора осталась 64, но две гистограммы испорчены.
    invalid[1] = 0.5;
    invalid[256 + 2] = 0.5;
    assert_eq!(database.add_user("Иван", invalid), None);
    assert!(database.users().is_empty());
}

#[test]
fn save_and_load_preserve_names_ids_and_extracted_features() {
    let path = test_path("roundtrip");
    let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let features = extract_features(&pixels, 2, 2).unwrap();
    let mut database = Database::new();
    database.save(&path).unwrap();
    assert!(Database::load(&path).unwrap().users().is_empty());

    let id = database.add_user("Анна Иванова", features).unwrap();
    database.add_sample(id, sample(40)).unwrap();
    database.add_user("Илья", sample(255)).unwrap();
    database.save(&path).unwrap();

    let mut loaded = Database::load(&path).unwrap();
    assert_eq!(loaded.users().len(), 2);
    for i in 0..2 {
        assert_eq!(loaded.users()[i].id, database.users()[i].id);
        assert_eq!(loaded.users()[i].name, database.users()[i].name);
        assert_eq!(loaded.users()[i].samples, database.users()[i].samples);
    }
    assert_eq!(loaded.add_user("Никита", sample(3)), Some(3));

    fs::remove_file(&path).unwrap();
    fs::remove_dir(path.parent().unwrap()).unwrap();
}

#[test]
fn missing_corrupt_and_incompatible_files_are_detected() {
    let path = test_path("invalid");
    let error = Database::load(&path).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::NotFound);

    for text in [
        "",
        "LBPH 2 128 8 256\n0\n",
        "LBPH 1 128 4 256\n0\n",
        "LBPH 1 128 8 256\n1\n1\t1\tИван\n",
        "LBPH 1 128 8 256\n1\n1\t1\tИван\n0.1 0.2\n",
        "LBPH 1 128 8 256\n1\n1\t0\tИван\n",
        "LBPH 1 128 8 256\n0\nлишние данные\n",
    ] {
        fs::write(&path, text).unwrap();
        let error = Database::load(&path).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
    }

    fs::remove_file(&path).unwrap();
    fs::remove_dir(path.parent().unwrap()).unwrap();
}

#[test]
fn failed_save_preserves_the_previous_database() {
    let path = test_path("failed-save");
    let mut database = Database::new();
    database.add_user("Анна", sample(1)).unwrap();
    database.save(&path).unwrap();

    let temporary = path.with_added_extension("tmp");
    fs::write(&temporary, "занято").unwrap();
    database.add_user("Иван", sample(2)).unwrap();
    assert!(database.save(&path).is_err());
    assert_eq!(Database::load(&path).unwrap().users().len(), 1);
    assert_eq!(fs::read_to_string(&temporary).unwrap(), "занято");

    fs::remove_file(temporary).unwrap();
    fs::remove_file(&path).unwrap();
    fs::remove_dir(path.parent().unwrap()).unwrap();
}
