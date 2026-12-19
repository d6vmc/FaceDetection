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

const SAMPLE_COUNT: usize = 3;
const MAX_RATIO: f32 = 0.8;

struct Distances {
    nearest: f32,
    last: f32,
    average: f32,
}

fn user_distances(user: &User, features: &[f32]) -> Option<Distances> {
    let mut samples = Vec::with_capacity(user.samples.len());
    for sample in &user.samples {
        let distance = chi_square_distance(features, sample)?;
        samples.push((distance, sample));
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    samples.truncate(SAMPLE_COUNT);

    let nearest = samples.first()?.0;
    let last = samples.last()?.0;
    if samples.len() == 1 {
        return Some(Distances {
            nearest,
            last,
            average: nearest,
        });
    }

    // Усредняем частоты кодов, затем сравниваем полученную гистограмму с запросом.
    let mut average = Vec::with_capacity(features.len());
    for i in 0..features.len() {
        let mut sum: f64 = 0.0;
        for (_, sample) in &samples {
            sum += sample[i] as f64;
        }
        average.push((sum / samples.len() as f64) as f32);
    }

    return Some(Distances {
        nearest,
        last,
        average: chi_square_distance(features, &average)?,
    });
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

    let mut matches = Vec::with_capacity(database.users().len());
    for user in database.users() {
        matches.push((user, user_distances(user, features)?));
    }
    matches.sort_by(|a, b| a.1.nearest.total_cmp(&b.1.nearest));
    let (user, best) = &matches[0];
    let mut distance = best.nearest;

    if matches.len() > 1 {
        let second = matches[1].1.nearest;
        if distance == second {
            return Some(RecognitionResult::Unknown { distance });
        }

        // Все три ближайших образца должны принадлежать одному человеку.
        if user.samples.len() >= SAMPLE_COUNT && best.last < second {
            let mut other = second;
            for (_, candidate) in &matches[1..] {
                other = other.min(candidate.average);
            }
            if best.average < other * MAX_RATIO {
                distance = distance.min(best.average);
            }
        }
    }

    if distance <= threshold {
        return Some(RecognitionResult::Known {
            id: user.id,
            name: user.name.clone(),
            distance,
        });
    }

    return Some(RecognitionResult::Unknown { distance });
}
