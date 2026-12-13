//! # onnx-extractor
//!
//! A minimal ONNX model loader for extracting weights, tensors, operations, and graph structure.
//!
//! This crate provides a simple interface to load ONNX models and extract:
//! - Tensor weights and raw data (on-demand loading, chunked streaming, and external files)
//! - Tensor shapes, dimensions, and data types
//! - Operations, attributes, subgraphs, functions, and training info
//! - Graph topology and execution order
//!
//! ## On-Demand & Streaming Loading
//!
//! `Model::load_from_file` loads graph metadata and stores byte offsets for embedded and external
//! tensors without keeping weight data in memory:
//! - `Tensor::data()` and `Tensor::into_data()` load a single tensor into an owned `TensorData`
//! - `Tensor::byte_len()`, `Tensor::read_range()`, and `Tensor::read_into()` read tensor bytes
//!   directly into caller-provided buffers (e.g. GPU staging buffers)
//!
//! Endianness: Raw tensor data uses little-endian byte order as defined in the ONNX specification. Typed fields use native host representation.
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! use onnx_extractor::Model;
//!
//! let model = Model::load_from_file("model.onnx")?;
//! println!("{}", model);
//!
//! // Access tensor shape and data
//! if let Some(tensor) = model.graph().tensors().get("weight_1") {
//!     println!("Weight shape: {:?}", tensor.shape());
//!     let data = tensor.data()?;
//!     if let Some(bytes) = data.as_slice() {
//!         println!("Data size: {} bytes", bytes.len());
//!     }
//! }
//! # Ok::<(), onnx_extractor::Error>(())
//! ```

use std::collections::HashMap;
use std::sync::Arc;

// include generated protobuf code inside a small module so we can silence
// lints and doc warnings originating from the generated file only.
#[allow(clippy::all, clippy::pedantic, rustdoc::all)]
mod onnx_generated {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

mod external_data;
mod file_span;

pub mod attribute_value;
pub mod data_type;
pub mod error;
pub mod graph;
pub mod model;
pub mod operation;
pub mod tensor;

#[derive(Clone, Copy)]
struct LoadContext<'a> {
    external: Option<&'a Arc<external_data::ExternalDataLoader>>,
    file: Option<&'a file_span::FileSource>,
}

fn non_empty(s: Option<String>) -> Option<String> {
    s.filter(|s| !s.is_empty())
}

fn pairs_to_map(pairs: Vec<onnx_generated::StringStringEntryProto>) -> HashMap<String, String> {
    pairs
        .into_iter()
        .filter_map(|p| p.key.map(|k| (k, p.value.unwrap_or_default())))
        .collect()
}

pub use attribute_value::{AttributeType, AttributeValue};
pub use data_type::DataType;
pub use error::Error;
pub use graph::{Graph, TensorAnnotation, TypeInfo, ValueInfo, ValueType};
pub use model::{DeviceConfiguration, Function, Model, TrainingInfo};
pub use operation::{
    NodeDeviceConfiguration, Operation, ShardedDim, ShardingSpec, SimpleShardedDim,
};
pub use tensor::{
    DataLocation, DimensionValue, SparseTensor, Tensor, TensorData, TensorDimension, TensorSegment,
};
