use face_detection::lbp::check_neighbours;
use face_detection::image::get_pixel;
fn main() {
    println!("Начинаю проект распознавания лиц!");
    let center: u8 = 100;
    let digits: [u8; 8] = [120, 90, 100, 200, 70, 110, 60, 80];

    let pixels: Vec<u8> = vec![10, 20, 30, 40 ,50 ,60 ,70 ,80, 90, 100, 110 ,120];

    let width: usize = 4;
    let height: usize = 3;
    let pixel: Option<u8> = get_pixel(&pixels, width, height, 4,0);
    println!("{:?}", pixel);

    let lbp = check_neighbours(digits, center);
    println!("{}", lbp);
}