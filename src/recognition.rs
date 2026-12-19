use crate::database::{Database, User, valid_sample};
use crate::distance::chi_square_distance;
use crate::features::GRID_SIZE;

#[derive(Debug, PartialEq)]
pub enum RecognitionResult {
    Known {
        id: usize,
        name: String,
        distance: f32,
    },
    Unknown {
        distance: f32,
    },
    EmptyDatabase,
}

// Ищем ближайший образец одного человека.
fn nearest_distance(user: &User, features: &[f32]) -> Option<f32> {
    let mut minimum: f32 = f32::INFINITY;

    for sample in &user.samples {
        let distance = chi_square_distance(features, sample)?;
        if distance < minimum {
            minimum = distance;
        }
    }

    return Some(minimum);
}

// Порог задаём в единицах расстояния χ².
pub fn recognize(
    database: &Database,
    features: &[f32],
    threshold: f32,
) -> Option<RecognitionResult> {
    let max_distance: f32 = (GRID_SIZE * GRID_SIZE) as f32;
    if !threshold.is_finite() || threshold < 0.0 || threshold > max_distance {
        return None;
    }
    if !valid_sample(features) {
        return None;
    }
    if database.users().is_empty() {
        return Some(RecognitionResult::EmptyDatabase);
    }

    let mut best_user: Option<&User> = None;
    let mut best_distance: f32 = f32::INFINITY;

    for user in database.users() {
        let distance = nearest_distance(user, features)?;
        if distance < best_distance {
            best_distance = distance;
            best_user = Some(user);
        } else if distance == best_distance {
            // У двух разных людей одинаковый минимум. Однозначного ответа пока нет.
            best_user = None;
        }
    }

    if best_distance <= threshold
        && let Some(user) = best_user
    {
        return Some(RecognitionResult::Known {
            id: user.id,
            name: user.name.clone(),
            distance: best_distance,
        });
    }

    return Some(RecognitionResult::Unknown {
        distance: best_distance,
    });
}
