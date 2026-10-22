use face_detection::check_neighbours;

fn main() {
    println!("Начинаю проект распознавания лиц!");
    let center: u8 = 100;
    let digits: [u8; 8] = [120, 90, 100, 200, 70, 110, 60, 80];

    let lbp = check_neighbours(digits, center);
    println!("{}", lbp);

}

