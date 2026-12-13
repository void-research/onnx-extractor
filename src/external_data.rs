use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use crate::file_span::FileSpan;
use crate::onnx_generated::StringStringEntryProto;
use crate::{Error, non_empty};

#[derive(Debug)]
pub(crate) struct ExternalDataInfo {
    pub(crate) location: String,
    pub(crate) offset: u64,
    pub(crate) length: Option<u64>,
    pub(crate) checksum: Option<String>,
    loader: Arc<ExternalDataLoader>,
}

impl ExternalDataInfo {
    pub(crate) fn from_key_value_pairs(
        pairs: Vec<StringStringEntryProto>,
        loader: Arc<ExternalDataLoader>,
    ) -> Result<Self, Error> {
        let mut location: Option<String> = None;
        let mut offset: u64 = 0;
        let mut length: Option<u64> = None;
        let mut checksum: Option<String> = None;

        for pair in pairs {
            if let (Some(k), Some(v)) = (pair.key.as_deref(), pair.value) {
                match k {
                    "location" => location = Some(v),
                    "offset" => offset = v.parse()?,
                    "length" => length = Some(v.parse()?),
                    "checksum" => checksum = Some(v),
                    _ => {}
                }
            }
        }

        let location = non_empty(location).ok_or(Error::MissingField("external data location"))?;

        Ok(ExternalDataInfo {
            location,
            offset,
            length,
            checksum: non_empty(checksum),
            loader,
        })
    }

    /// Return exact byte length without opening the file when `length` was explicitly specified.
    pub(crate) fn byte_len(&self) -> Result<u64, Error> {
        if let Some(len) = self.length {
            return Ok(len);
        }
        Ok(self.resolve_span()?.len)
    }

    /// Open (or reuse cached) external file handle and validate bounds, returning a `FileSpan`.
    pub(crate) fn resolve_span(&self) -> Result<FileSpan, Error> {
        let (file, file_size) = self.loader.get_file(&self.location)?;
        let start = self.offset;
        let end = self
            .length
            .map_or(Some(file_size), |len| start.checked_add(len));
        let Some(end) = end.filter(|&end| start <= end && end <= file_size) else {
            return Err(Error::ExternalDataOutOfBounds {
                start,
                end: self
                    .length
                    .map_or(file_size, |len| start.saturating_add(len)),
                file_size,
            });
        };

        Ok(FileSpan {
            file,
            offset: start,
            len: end - start,
        })
    }
}

/// Lazily opens and caches file handles (`Arc<File>` + file size) for external tensor data files.
///
/// Unlike memory-mapped caches, this holds only one OS file descriptor per referenced external
/// file and zero bytes of mapped memory.
pub(crate) struct ExternalDataLoader {
    model_dir: PathBuf,
    cache: RwLock<HashMap<String, (Arc<File>, u64)>>,
}

impl ExternalDataLoader {
    pub(crate) fn new(model_dir: PathBuf) -> Self {
        ExternalDataLoader {
            model_dir,
            cache: RwLock::new(HashMap::new()),
        }
    }

    fn get_file(&self, location: &str) -> Result<(Arc<File>, u64), Error> {
        {
            let cache = self.cache.read()?;
            if let Some((file, size)) = cache.get(location) {
                return Ok((Arc::clone(file), *size));
            }
        }

        let mut cache = self.cache.write()?;
        if let Some((file, size)) = cache.get(location) {
            return Ok((Arc::clone(file), *size));
        }

        let file_path = self.model_dir.join(location);
        let file = File::open(file_path)?;
        let file_size = file.metadata()?.len();
        let shared = Arc::new(file);
        cache.insert(location.to_owned(), (Arc::clone(&shared), file_size));
        Ok((shared, file_size))
    }
}

impl std::fmt::Debug for ExternalDataLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cached_count = self.cache.read().map_or_default(|c| c.len());
        f.debug_struct("ExternalDataLoader")
            .field("model_dir", &self.model_dir)
            .field("cached_files", &cached_count)
            .finish()
    }
}
