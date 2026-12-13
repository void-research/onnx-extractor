pub use crate::onnx_generated::tensor_proto::DataLocation;

use std::collections::HashMap;
use std::sync::Arc;
use std::{fmt, mem, slice};

use crate::external_data::ExternalDataInfo;
use crate::file_span::FileSpan;
use crate::onnx_generated::{
    SparseTensorProto, TensorProto, TensorShapeProto, tensor_shape_proto, type_proto,
};
use crate::{DataType, Error, LoadContext, non_empty, pairs_to_map};

enum TensorDataLocation {
    None,
    External(Box<ExternalDataInfo>),
    /// Embedded `raw_data` in `.onnx` file (offset + len only).
    FileRaw(FileSpan),
    /// In-memory payloads (from `Model::load_from_bytes`, `string_data`, or typed protobuf fields).
    InMemory(TensorData),
}

impl fmt::Debug for TensorDataLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorDataLocation::None => f.write_str("None"),
            TensorDataLocation::External(info) => f.debug_tuple("External").field(info).finish(),
            TensorDataLocation::FileRaw(s) => {
                write!(f, "FileRaw({} bytes, offset {})", s.len, s.offset)
            }
            TensorDataLocation::InMemory(d) => fmt::Debug::fmt(d, f),
        }
    }
}

/// Owned tensor data
#[derive(Clone)]
pub enum TensorData {
    Raw(Vec<u8>),
    Strings(Vec<Vec<u8>>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
}

impl TensorData {
    /// Total byte length across all variants
    ///
    /// For `Strings`, returns the sum of all string element byte lengths.
    /// If all `Strings` are empty, returns 0.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            TensorData::Raw(b) => b.len(),
            TensorData::Strings(parts) => parts.iter().map(Vec::len).sum(),
            TensorData::F32(v) => mem::size_of_val(v.as_slice()),
            TensorData::F64(v) => mem::size_of_val(v.as_slice()),
            TensorData::I32(v) => mem::size_of_val(v.as_slice()),
            TensorData::I64(v) => mem::size_of_val(v.as_slice()),
            TensorData::U64(v) => mem::size_of_val(v.as_slice()),
        }
    }

    /// Returns true if data contains no elements
    ///
    /// For `Raw` and numeric variants, equivalent to `len() == 0`.
    /// For `Strings`, checks if the vector of string elements is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            TensorData::Raw(b) => b.is_empty(),
            TensorData::Strings(s) => s.is_empty(),
            TensorData::F32(v) => v.is_empty(),
            TensorData::F64(v) => v.is_empty(),
            TensorData::I32(v) => v.is_empty(),
            TensorData::I64(v) => v.is_empty(),
            TensorData::U64(v) => v.is_empty(),
        }
    }

    /// Get data as contiguous byte slice
    ///
    /// Raw and numeric variants borrow directly.
    /// Returns `None` for the `Strings` variant as string arrays are not contiguous byte buffers.
    #[must_use]
    pub fn as_slice(&self) -> Option<&[u8]> {
        // SAFETY: f32, f64, i32, i64, and u64 have no padding or uninitialized bytes,
        // and u8 has alignment 1.
        match self {
            TensorData::Raw(b) => Some(b),
            TensorData::F32(v) => Some(slice_as_u8(v)),
            TensorData::F64(v) => Some(slice_as_u8(v)),
            TensorData::I32(v) => Some(slice_as_u8(v)),
            TensorData::I64(v) => Some(slice_as_u8(v)),
            TensorData::U64(v) => Some(slice_as_u8(v)),
            TensorData::Strings(_) => None,
        }
    }
}

impl fmt::Debug for TensorData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorData::Raw(b) => write!(f, "Raw({} bytes)", b.len()),
            TensorData::Strings(s) => write!(f, "Strings({} elements)", s.len()),
            TensorData::F32(v) => write!(f, "F32({} elements)", v.len()),
            TensorData::F64(v) => write!(f, "F64({} elements)", v.len()),
            TensorData::I32(v) => write!(f, "I32({} elements)", v.len()),
            TensorData::I64(v) => write!(f, "I64({} elements)", v.len()),
            TensorData::U64(v) => write!(f, "U64({} elements)", v.len()),
        }
    }
}

/// An ONNX tensor with a name, shape, data type, and optional underlying data
#[derive(Debug)]
pub struct Tensor {
    name: Option<String>,
    shape: Vec<i64>,
    data_type: DataType,
    data: TensorDataLocation,
    doc_string: Option<String>,
    segment: Option<TensorSegment>,
    metadata: HashMap<String, String>,
    dimensions: Option<Vec<TensorDimension>>,
    type_denotation: Option<String>,
}

impl Tensor {
    pub(crate) fn from_proto(tensor: TensorProto, ctx: LoadContext<'_>) -> Result<Self, Error> {
        let data_type = DataType::from_onnx_type(tensor.data_type.unwrap_or(0));

        let data = if !tensor.external_data.is_empty()
            || tensor.data_location == Some(DataLocation::External as i32)
        {
            let loader = ctx.external.ok_or(Error::ExternalDataRequiresPath)?;
            let external_info =
                ExternalDataInfo::from_key_value_pairs(tensor.external_data, Arc::clone(loader))?;
            TensorDataLocation::External(Box::new(external_info))
        } else if let Some(raw) = tensor.raw_data {
            // When loaded from a file, translate the temporary mmap slice into an offset-only
            // `FileSpan` and drop `raw` immediately so the mmap is unmapped on return.
            if let Some(span) = ctx.file.and_then(|fs| fs.span_for(&raw)) {
                TensorDataLocation::FileRaw(span)
            } else {
                TensorDataLocation::InMemory(TensorData::Raw(raw.into()))
            }
        } else {
            match data_type {
                DataType::Undefined => TensorDataLocation::None,
                DataType::String => {
                    TensorDataLocation::InMemory(TensorData::Strings(tensor.string_data))
                }
                DataType::Float | DataType::Complex64 => {
                    TensorDataLocation::InMemory(TensorData::F32(tensor.float_data))
                }
                DataType::Double | DataType::Complex128 => {
                    TensorDataLocation::InMemory(TensorData::F64(tensor.double_data))
                }
                DataType::Int64 => TensorDataLocation::InMemory(TensorData::I64(tensor.int64_data)),
                DataType::Uint32 | DataType::Uint64 => {
                    TensorDataLocation::InMemory(TensorData::U64(tensor.uint64_data))
                }
                DataType::Int32
                | DataType::Int16
                | DataType::Int8
                | DataType::Int4
                | DataType::Int2
                | DataType::Uint16
                | DataType::Uint8
                | DataType::Uint4
                | DataType::Uint2
                | DataType::Bool
                | DataType::Float16
                | DataType::Bfloat16
                | DataType::Float8e4m3fn
                | DataType::Float8e4m3fnuz
                | DataType::Float8e5m2
                | DataType::Float8e5m2fnuz
                | DataType::Float8e8m0
                | DataType::Float6e2m3
                | DataType::Float6e3m2
                | DataType::Float4e2m1 => {
                    TensorDataLocation::InMemory(TensorData::I32(tensor.int32_data))
                }
            }
        };

        Ok(Tensor {
            name: non_empty(tensor.name),
            shape: tensor.dims,
            data_type,
            data,
            doc_string: non_empty(tensor.doc_string),
            segment: tensor.segment.map(|s| TensorSegment {
                begin: s.begin.unwrap_or(0),
                end: s.end.unwrap_or(0),
            }),
            metadata: pairs_to_map(tensor.metadata_props),
            dimensions: None,
            type_denotation: None,
        })
    }

    pub(crate) fn from_value_info(
        name: String,
        tensor_type: type_proto::Tensor,
        type_denotation: Option<String>,
        doc_string: Option<String>,
        metadata: HashMap<String, String>,
    ) -> Self {
        let dimensions = tensor_type.shape.map(TensorDimension::from_shape_proto);
        let shape = dimensions.as_deref().map_or_else(Vec::new, dims_to_shape);

        Tensor {
            name: Some(name),
            shape,
            data_type: DataType::from_onnx_type(tensor_type.elem_type.unwrap_or(0)),
            data: TensorDataLocation::None,
            doc_string,
            segment: None,
            metadata,
            dimensions,
            type_denotation,
        }
    }

    pub(crate) fn merge_value_info(
        &mut self,
        doc_string: Option<String>,
        metadata: HashMap<String, String>,
        dimensions: Option<Vec<TensorDimension>>,
        type_denotation: Option<String>,
    ) {
        if self.doc_string.is_none() {
            self.doc_string = doc_string;
        }
        if self.metadata.is_empty() {
            self.metadata = metadata;
        } else {
            for (k, v) in metadata {
                self.metadata.entry(k).or_insert(v);
            }
        }
        if self.dimensions.is_none() {
            if self.shape.is_empty()
                && let Some(dims) = &dimensions
            {
                self.shape = dims_to_shape(dims);
            }
            self.dimensions = dimensions;
        }
        if self.type_denotation.is_none() {
            self.type_denotation = type_denotation;
        }
    }

    /// Tensor name
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Tensor shape dimensions
    #[must_use]
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Detailed shape dimensions (symbolic names and denotations) from `ValueInfo`.
    ///
    /// `None` indicates unknown rank (or no `ValueInfo` shape); `Some(&[])` indicates a 0-D scalar.
    #[must_use]
    pub fn dimensions(&self) -> Option<&[TensorDimension]> {
        self.dimensions.as_deref()
    }

    /// Tensor data type
    #[must_use]
    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Tensor storage location (`Default` or `External`)
    #[must_use]
    pub fn data_location(&self) -> DataLocation {
        match self.data {
            TensorDataLocation::External(_) => DataLocation::External,
            TensorDataLocation::None
            | TensorDataLocation::FileRaw(_)
            | TensorDataLocation::InMemory(_) => DataLocation::Default,
        }
    }

    /// Documentation string, if present
    #[must_use]
    pub fn doc_string(&self) -> Option<&str> {
        self.doc_string.as_deref()
    }

    /// Segment bounds for chunked tensors, if present
    #[must_use]
    pub fn segment(&self) -> Option<TensorSegment> {
        self.segment
    }

    /// Type denotation, if present
    #[must_use]
    pub fn type_denotation(&self) -> Option<&str> {
        self.type_denotation.as_deref()
    }

    /// Custom metadata properties
    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// External data checksum, if specified
    #[must_use]
    pub fn external_checksum(&self) -> Option<&str> {
        match &self.data {
            TensorDataLocation::External(info) => info.checksum.as_deref(),
            TensorDataLocation::None
            | TensorDataLocation::FileRaw(_)
            | TensorDataLocation::InMemory(_) => None,
        }
    }

    /// Relative external data file path, if this tensor uses external data
    #[must_use]
    pub fn external_location(&self) -> Option<&str> {
        match &self.data {
            TensorDataLocation::External(info) => Some(&info.location),
            TensorDataLocation::None
            | TensorDataLocation::FileRaw(_)
            | TensorDataLocation::InMemory(_) => None,
        }
    }

    /// Byte offset inside the backing file for file-backed tensors
    #[must_use]
    pub fn file_offset(&self) -> Option<u64> {
        match &self.data {
            TensorDataLocation::External(info) => Some(info.offset),
            TensorDataLocation::FileRaw(s) => Some(s.offset),
            TensorDataLocation::None | TensorDataLocation::InMemory(_) => None,
        }
    }

    /// Returns true if this tensor contains data.
    ///
    /// This check does not open external files or read any data from disk.
    #[must_use]
    pub fn has_data(&self) -> bool {
        !matches!(self.data, TensorDataLocation::None)
    }

    /// Byte length of this tensor's contiguous data.
    ///
    /// Does not read tensor payload bytes from disk.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingField`] if the tensor has no data, [`Error::NonContiguousData`]
    /// for string tensors, or [`Error::Io`] / [`Error::ExternalDataOutOfBounds`] /
    /// [`Error::ExternalDataLockPoisoned`] if inspecting an external file fails.
    pub fn byte_len(&self) -> Result<u64, Error> {
        match &self.data {
            TensorDataLocation::None => Err(Error::MissingField("tensor data")),
            TensorDataLocation::External(info) => info.byte_len(),
            TensorDataLocation::FileRaw(s) => Ok(s.len),
            TensorDataLocation::InMemory(TensorData::Strings(_)) => Err(Error::NonContiguousData),
            TensorDataLocation::InMemory(d) => Ok(d.len() as u64),
        }
    }

    /// Read a byte range `[offset .. offset + dst.len()]` directly into `dst`.
    ///
    /// Safe to call concurrently across threads without allocating an intermediate buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingField`] if the tensor has no data, [`Error::NonContiguousData`]
    /// for string tensors, [`Error::ReadOutOfBounds`] if the requested range exceeds the tensor
    /// length, or [`Error::Io`] / [`Error::ExternalDataOutOfBounds`] /
    /// [`Error::ExternalDataLockPoisoned`] if reading fails.
    pub fn read_range(&self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        match &self.data {
            TensorDataLocation::None => Err(Error::MissingField("tensor data")),
            TensorDataLocation::External(info) => info.resolve_span()?.read_exact_at(offset, dst),
            TensorDataLocation::FileRaw(s) => s.read_exact_at(offset, dst),
            TensorDataLocation::InMemory(d) => {
                let src = d.as_slice().ok_or(Error::NonContiguousData)?;
                if let Ok(start) = usize::try_from(offset)
                    && let Some(end) = start.checked_add(dst.len())
                    && let Some(slice) = src.get(start..end)
                {
                    dst.copy_from_slice(slice);
                    return Ok(());
                }
                Err(Error::ReadOutOfBounds {
                    offset,
                    len: dst.len() as u64,
                    data_len: src.len() as u64,
                })
            }
        }
    }

    /// Read the entire tensor directly into `dst`.
    ///
    /// `dst.len()` must match [`Tensor::byte_len`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BufferLengthMismatch`] if `dst.len()` does not match the tensor byte
    /// length, or any error from [`Tensor::byte_len`] / [`Tensor::read_range`].
    pub fn read_into(&self, dst: &mut [u8]) -> Result<(), Error> {
        let actual = dst.len() as u64;
        let expected = match &self.data {
            TensorDataLocation::None => return Err(Error::MissingField("tensor data")),
            TensorDataLocation::External(info) => {
                if let Some(len) = info.length
                    && actual != len
                {
                    len
                } else {
                    let span = info.resolve_span()?;
                    if actual == span.len {
                        return span.read_exact_at(0, dst);
                    }
                    span.len
                }
            }
            TensorDataLocation::FileRaw(s) => {
                if actual == s.len {
                    return s.read_exact_at(0, dst);
                }
                s.len
            }
            TensorDataLocation::InMemory(d) => {
                let src = d.as_slice().ok_or(Error::NonContiguousData)?;
                let len = src.len() as u64;
                if actual == len {
                    dst.copy_from_slice(src);
                    return Ok(());
                }
                len
            }
        };
        Err(Error::BufferLengthMismatch { expected, actual })
    }

    /// Load tensor data into an owned [`TensorData`].
    ///
    /// File-backed tensors are read from disk on demand and freed when the returned value is
    /// dropped. In-memory tensors (from [`crate::Model::load_from_bytes`] or typed protobuf
    /// fields) are cloned; use [`Tensor::into_data`] to move without copying, or
    /// [`Tensor::read_range`] / [`Tensor::read_into`] to read into an existing buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingField`] if the tensor has no data, or [`Error::Io`] /
    /// [`Error::ExternalDataOutOfBounds`] / [`Error::ExternalDataLockPoisoned`] if reading fails.
    pub fn data(&self) -> Result<TensorData, Error> {
        match &self.data {
            TensorDataLocation::None => Err(Error::MissingField("tensor data")),
            TensorDataLocation::External(info) => {
                Ok(TensorData::Raw(info.resolve_span()?.read_all()?))
            }
            TensorDataLocation::FileRaw(s) => Ok(TensorData::Raw(s.read_all()?)),
            TensorDataLocation::InMemory(d) => Ok(d.clone()),
        }
    }

    /// Consume tensor and return owned data.
    ///
    /// Moves in-memory buffers without copying and reads file-backed tensors on demand.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingField`] if the tensor has no data, or [`Error::Io`] /
    /// [`Error::ExternalDataOutOfBounds`] / [`Error::ExternalDataLockPoisoned`] if reading fails.
    pub fn into_data(self) -> Result<TensorData, Error> {
        match self.data {
            TensorDataLocation::InMemory(d) => Ok(d),
            TensorDataLocation::None
            | TensorDataLocation::External(_)
            | TensorDataLocation::FileRaw(_) => self.data(),
        }
    }
}

/// Segment bounds for chunked tensors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSegment {
    pub begin: i64,
    pub end: i64,
}

/// Dimension value in a tensor shape or sharding spec
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DimensionValue {
    /// Static numeric dimension value
    Value(i64),
    /// Symbolic dimension name (e.g., `"batch_size"`)
    Param(String),
}

/// Single dimension entry in a tensor shape
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDimension {
    pub value: Option<DimensionValue>,
    pub denotation: Option<String>,
}

impl TensorDimension {
    pub(crate) fn from_shape_proto(shape: TensorShapeProto) -> Vec<Self> {
        shape.dim.into_iter().map(dimension_from_proto).collect()
    }
}

fn dimension_from_proto(d: tensor_shape_proto::Dimension) -> TensorDimension {
    TensorDimension {
        value: d.value.map(|v| match v {
            tensor_shape_proto::dimension::Value::DimValue(i) => DimensionValue::Value(i),
            tensor_shape_proto::dimension::Value::DimParam(p) => DimensionValue::Param(p),
        }),
        denotation: non_empty(d.denotation),
    }
}

/// Sparse tensor value
#[derive(Debug)]
pub struct SparseTensor {
    pub values: Option<Tensor>,
    pub indices: Option<Tensor>,
    pub dims: Vec<i64>,
}

impl SparseTensor {
    pub(crate) fn from_proto(st: SparseTensorProto, ctx: LoadContext<'_>) -> Result<Self, Error> {
        Ok(SparseTensor {
            values: st.values.map(|t| Tensor::from_proto(t, ctx)).transpose()?,
            indices: st.indices.map(|t| Tensor::from_proto(t, ctx)).transpose()?,
            dims: st.dims,
        })
    }

    /// Sparse tensor name (from `values.name`)
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.values.as_ref().and_then(Tensor::name)
    }
}

fn dims_to_shape(dims: &[TensorDimension]) -> Vec<i64> {
    dims.iter()
        .map(|d| match d.value {
            Some(DimensionValue::Value(v)) => v,
            Some(DimensionValue::Param(_)) | None => -1,
        })
        .collect()
}

fn slice_as_u8<T>(slice: &[T]) -> &[u8] {
    unsafe { slice::from_raw_parts(slice.as_ptr().cast::<u8>(), mem::size_of_val(slice)) }
}
