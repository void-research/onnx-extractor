use std::fs::File;
use std::io;
use std::sync::Arc;

use prost::bytes::Bytes;

use crate::Error;

/// Active temporary mmap bounds used during `Model::load_from_file` to translate
/// `prost` `Bytes` slices into offset-only `FileSpan`s before dropping the mmap.
pub(crate) struct FileSource {
    file: Arc<File>,
    base: usize,
    len: usize,
}

impl FileSource {
    pub(crate) fn new(file: File, buf: &[u8]) -> Self {
        FileSource {
            file: Arc::new(file),
            base: buf.as_ptr() as usize,
            len: buf.len(),
        }
    }

    /// Translate a non-empty `Bytes` slice pointing into the temporary mmap into an offset-only
    /// `FileSpan`. Returns `None` for empty slices (which use a dangling sentinel pointer).
    pub(crate) fn span_for(&self, bytes: &Bytes) -> Option<FileSpan> {
        let len = bytes.len();
        if len == 0 {
            return None;
        }
        let offset = (bytes.as_ptr() as usize).checked_sub(self.base)?;
        (offset.checked_add(len)? <= self.len).then(|| FileSpan {
            file: Arc::clone(&self.file),
            offset: offset as u64,
            len: len as u64,
        })
    }
}

/// A byte range `[offset .. offset + len]` within an open file handle.
///
/// Reads use positional I/O (`pread` on Unix, `seek_read` on Windows), allowing concurrent
/// threads to stream different tensors from the same `Arc<File>` without locking or keeping
/// the file memory-mapped.
#[derive(Debug)]
pub(crate) struct FileSpan {
    pub(crate) file: Arc<File>,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

impl FileSpan {
    /// Read `[rel_offset .. rel_offset + dst.len()]` directly into `dst`.
    pub(crate) fn read_exact_at(&self, rel_offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        let req_len = dst.len() as u64;
        if rel_offset
            .checked_add(req_len)
            .is_none_or(|end| end > self.len)
        {
            return Err(Error::ReadOutOfBounds {
                offset: rel_offset,
                len: req_len,
                data_len: self.len,
            });
        }
        if dst.is_empty() {
            return Ok(());
        }

        let abs_offset = self
            .offset
            .checked_add(rel_offset)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow"))?;
        read_file_exact_at(&self.file, abs_offset, dst)?;
        Ok(())
    }

    /// Read the entire span into an owned `Vec<u8>`.
    pub(crate) fn read_all(&self) -> Result<Vec<u8>, Error> {
        let len = usize::try_from(self.len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "tensor byte length exceeds usize::MAX",
            )
        })?;
        let mut buf = vec![0u8; len];
        if !buf.is_empty() {
            read_file_exact_at(&self.file, self.offset, &mut buf)?;
        }
        Ok(buf)
    }
}

/// Cross-platform positional read (`pread` / `seek_read`).
fn read_file_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)
    }

    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let n = file.seek_read(&mut dst[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            done += n;
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, offset, dst);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional file reads are only supported on Unix and Windows",
        ))
    }
}
