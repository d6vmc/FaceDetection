use crate::database::Database;
use crate::features::{average_features, extract_features};
use crate::recognition::{RecognitionResult, recognize};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::path::PathBuf;

// Каждый объект FaceDatabase в Python хранит свою базу в Rust.
#[pyclass(module = "face_detection")]
struct FaceDatabase {
    database: Database,
}

// Python передаёт bytes в порядке RGB. Пока Rust считает признаки,
// другие потоки Python могут продолжать работу.
fn image_features(
    py: Python<'_>,
    pixels: &[u8],
    width: usize,
    height: usize,
) -> PyResult<Vec<f32>> {
    let result = py.detach(|| extract_features(pixels, width, height));
    match result {
        Some(features) => return Ok(features),
        None => {
            return Err(PyValueError::new_err(
                "Ожидается RGB-изображение с положительными размерами и width * height * 3 байтами",
            ));
        }
    }
}

#[pymethods]
impl FaceDatabase {
    #[new]
    fn new() -> FaceDatabase {
        return FaceDatabase {
            database: Database::new(),
        };
    }

    fn add_user(
        &mut self,
        py: Python<'_>,
        name: &str,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> PyResult<usize> {
        let features = image_features(py, pixels, width, height)?;
        match self.database.add_user(name, features) {
            Some(id) => return Ok(id),
            None => return Err(PyValueError::new_err("Некорректное имя или образец лица")),
        }
    }

    fn add_sample(
        &mut self,
        py: Python<'_>,
        id: usize,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> PyResult<()> {
        let features = image_features(py, pixels, width, height)?;
        match self.database.add_sample(id, features) {
            Some(()) => return Ok(()),
            None => return Err(PyValueError::new_err("Некорректный ID или образец лица")),
        }
    }

    // Интерфейсу достаточно ID, имени и количества образцов.
    fn users(&self) -> Vec<(usize, String, usize)> {
        let mut users = vec![];
        for user in self.database.users() {
            users.push((user.id, user.name.clone(), user.samples.len()));
        }
        return users;
    }

    fn recognize(
        &self,
        py: Python<'_>,
        pixels: &[u8],
        width: usize,
        height: usize,
        threshold: f32,
    ) -> PyResult<Py<PyDict>> {
        let features = image_features(py, pixels, width, height)?;
        return self.compare(py, &features, threshold);
    }

    fn recognize_frames(
        &self,
        py: Python<'_>,
        frames: Vec<(Bound<'_, PyBytes>, usize, usize)>,
        threshold: f32,
    ) -> PyResult<Py<PyDict>> {
        let mut images = Vec::with_capacity(frames.len());
        for (pixels, width, height) in &frames {
            images.push((pixels.as_bytes(), *width, *height));
        }
        let features = py.detach(|| average_features(&images));
        let Some(features) = features else {
            return Err(PyValueError::new_err(
                "Ожидается непустая серия корректных RGB-кадров",
            ));
        };
        return self.compare(py, &features, threshold);
    }

    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.database.save(&path))?;
        return Ok(());
    }

    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<FaceDatabase> {
        let database = py.detach(|| Database::load(&path))?;
        return Ok(FaceDatabase { database });
    }
}

impl FaceDatabase {
    fn compare(&self, py: Python<'_>, features: &[f32], threshold: f32) -> PyResult<Py<PyDict>> {
        let result = py.detach(|| recognize(&self.database, features, threshold));

        // Переводим варианты Rust в обычный словарь Python.
        let answer = PyDict::new(py);
        match result {
            Some(RecognitionResult::Known { id, name, distance }) => {
                answer.set_item("status", "known")?;
                answer.set_item("id", id)?;
                answer.set_item("name", name)?;
                answer.set_item("distance", distance)?;
            }
            Some(RecognitionResult::Unknown { distance }) => {
                answer.set_item("status", "unknown")?;
                answer.set_item("distance", distance)?;
            }
            Some(RecognitionResult::EmptyDatabase) => {
                answer.set_item("status", "empty_database")?;
            }
            None => return Err(PyValueError::new_err("Проверьте порог распознавания")),
        }
        return Ok(answer.unbind());
    }
}

#[pymodule]
fn face_detection(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FaceDatabase>()?;
    return Ok(());
}
