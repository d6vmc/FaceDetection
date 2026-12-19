use crate::features::{FEATURE_COUNT, GRID_SIZE};
use crate::histogram::HISTOGRAM_SIZE;
use crate::preprocessing::FACE_SIZE;
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub struct User {
    pub id: usize,
    pub name: String,
    pub samples: Vec<Vec<f32>>,
}

pub struct Database {
    users: Vec<User>,
}

impl Database {
    pub fn new() -> Database {
        return Database { users: vec![] };
    }

    pub fn users(&self) -> &[User] {
        return &self.users;
    }

    pub fn add_user(&mut self, name: &str, first_sample: Vec<f32>) -> Option<usize> {
        let name = name.trim();
        if name.is_empty() || name.contains(['\n', '\r', '\t']) {
            return None;
        }
        if !valid_sample(&first_sample) {
            return None;
        }

        // ID начинается с 1, индекс в векторе с 0.
        let id: usize = self.users.len() + 1;
        let user = User {
            id,
            name: name.to_string(),
            samples: vec![first_sample],
        };

        self.users.push(user);
        return Some(id);
    }

    pub fn add_sample(&mut self, id: usize, sample: Vec<f32>) -> Option<()> {
        if id == 0 || id > self.users.len() {
            return None;
        }
        if !valid_sample(&sample) {
            return None;
        }

        self.users[id - 1].samples.push(sample);
        return Some(());
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        // Сначала записываем новый файл целиком, чтобы при ошибке сохранить старую базу.
        let temporary = path.with_added_extension("tmp");
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }

        let file = options.open(&temporary)?;
        let result = match self.write_users(file) {
            Ok(()) => fs::rename(&temporary, path),
            Err(error) => Err(error),
        };
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        return result;
    }

    fn write_users(&self, file: fs::File) -> io::Result<()> {
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{}", header())?;
        writeln!(writer, "{}", self.users.len())?;

        for user in &self.users {
            writeln!(writer, "{}\t{}\t{}", user.id, user.samples.len(), user.name)?;
            for sample in &user.samples {
                // Один образец занимает одну строку.
                for &frequency in sample {
                    write!(writer, "{} ", frequency)?;
                }
                writeln!(writer)?;
            }
        }
        writer.flush()?;
        return writer.get_ref().sync_all();
    }

    pub fn load(path: &Path) -> io::Result<Database> {
        let text = fs::read_to_string(path)?;
        match Database::parse(&text) {
            Some(database) => return Ok(database),
            None => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Файл базы повреждён или параметры LBPH отличаются",
                ));
            }
        }
    }

    fn parse(text: &str) -> Option<Database> {
        let mut lines = text.lines();
        if lines.next()? != header() {
            return None;
        }

        let mut database = Database::new();
        let user_count: usize = lines.next()?.parse().ok()?;
        for _ in 0..user_count {
            let mut fields = lines.next()?.split('\t');
            let id: usize = fields.next()?.parse().ok()?;
            let sample_count: usize = fields.next()?.parse().ok()?;
            let name = fields.next()?;
            if fields.next().is_some() || sample_count == 0 {
                return None;
            }

            let first_sample = read_sample(lines.next()?)?;
            let new_id = database.add_user(name, first_sample)?;
            if id != new_id {
                return None;
            }

            for _ in 1..sample_count {
                let sample = read_sample(lines.next()?)?;
                database.add_sample(id, sample)?;
            }
        }

        if lines.next().is_some() {
            return None;
        }
        return Some(database);
    }
}

// Версия формата, сторона изображения, сторона сетки и длина одной гистограммы.
fn header() -> String {
    return format!("LBPH 1 {} {} {}", FACE_SIZE, GRID_SIZE, HISTOGRAM_SIZE);
}

fn read_sample(line: &str) -> Option<Vec<f32>> {
    let mut sample = Vec::with_capacity(FEATURE_COUNT);
    for number in line.split_whitespace() {
        if sample.len() == FEATURE_COUNT {
            return None;
        }
        let frequency: f32 = number.parse().ok()?;
        sample.push(frequency);
    }
    return Some(sample);
}

pub(crate) fn valid_sample(sample: &[f32]) -> bool {
    if sample.len() != FEATURE_COUNT {
        return false;
    }

    for histogram in sample.chunks_exact(HISTOGRAM_SIZE) {
        let mut total: f64 = 0.0;
        for &frequency in histogram {
            if !frequency.is_finite() || frequency < 0.0 || frequency > 1.0 {
                return false;
            }
            total += frequency as f64;
        }
        if (total - 1.0).abs() > 0.000001 {
            return false;
        }
    }
    return true;
}
