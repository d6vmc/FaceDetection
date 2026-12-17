/// Симметричное расстояние хи-квадрат между двумя гистограммами.
/// Для LBPH передаём нормализованные векторы с одинаковой сеткой ячеек.
/// Чем меньше результат, тем ближе распределения кодов.
pub fn chi_square_distance(first: &[f32], second: &[f32]) -> Option<f32> {
    if first.is_empty() || first.len() != second.len() {
        return None;
    }

    // Считаем в f64, чтобы точнее сложить вклады всех ячеек.
    let mut distance: f64 = 0.0;

    for i in 0..first.len() {
        let a: f64 = first[i] as f64;
        let b: f64 = second[i] as f64;

        if a < 0.0 || b < 0.0 || !a.is_finite() || !b.is_finite() {
            return None;
        }

        let sum: f64 = a + b;
        if sum == 0.0 {
            // Код отсутствует в обеих гистограммах.
            continue;
        }

        let difference: f64 = a - b;
        let square: f64 = difference * difference;
        distance += square / sum;
    }

    distance /= 2.0;
    if distance > f32::MAX as f64 {
        return None;
    }

    return Some(distance as f32);
}
