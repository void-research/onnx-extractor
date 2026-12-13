# onnx-extractor

A minimal ONNX model loader for extracting weights, tensor data, operations, and graph structure. Uses file offset-based tensor streaming and lazy external data loading.

## Model Loading

```rust
use onnx_extractor::Model;

// Load from file
let model = Model::load_from_file("model.onnx")?;

// Load from bytes (e.g. &[u8], Vec<u8>, &'static [u8])
let bytes = std::fs::read("model.onnx")?;
let model = Model::load_from_bytes(&bytes)?;

// Load from bytes with a directory path for external data files
let bytes = std::fs::read("path/to/model.onnx")?;
let model = Model::load_from_bytes_with_path(&bytes, "path/to")?;
```

## Model and Graph Functions

Global metadata is accessed from the `Model` container, while graph structure and state is accessed via `model.graph()`.

```rust
// Model summary
println!("{}", model);

// Get individual metadata items
let opset = model.default_opset_version(); // Option<i64>
let metadata = model.metadata(); // &HashMap<String, String>
let ir_ver = model.ir_version(); // i64
let functions = model.functions(); // &[Function]
let training = model.training_info(); // &[TrainingInfo]
let configs = model.configurations(); // &[DeviceConfiguration]

// Graph access
let graph = model.graph(); // &Graph

// Tensor access
let tensor = graph.tensors().get("input_name"); // Option<&Tensor>
let tensor_names = graph.tensors().keys(); // Iterator<Item = &String>
let inputs = graph.get_input_tensors(); // Iterator<Item = &Tensor>
let outputs = graph.get_output_tensors(); // Iterator<Item = &Tensor>
let weights = graph.get_weight_tensors(); // Iterator<Item = &Tensor>

// Operation access
let operation = graph.get_operation("op_name"); // Option<&Operation>
let conv_ops = graph.get_operations_by_type("Conv"); // Iterator<Item = &Operation>
let op_types = graph.operation_types(); // HashSet<&str>
let op_counts = graph.count_operations_by_type(); // HashMap<&str, usize>

// Topological order
let topo_order = graph.topological_order()?; // Vec<&Operation>

// Extracting a tensor (moves out of graph so it can outlive the model)
// (Note: `model` must be declared as `mut model`)
let owned_tensor = model.graph_mut().tensors_mut().remove("weight"); // Option<Tensor>
```

## Tensor Functions

```rust
use onnx_extractor::TensorData;

let tensor = model.graph().tensors().get("weight").unwrap();

// Name, shape and data type
println!("Name: {:?}", tensor.name());
println!("Shape: {:?}", tensor.shape());
println!("Data type: {:?}", tensor.data_type());

// Check if tensor contains data (does not open files or read weight bytes)
let has_data = tensor.has_data(); // bool

// Load tensor data on demand (freed as soon as `data` is dropped)
let data = tensor.data()?; // TensorData
println!("Data size: {} bytes", data.len());

// Get data as contiguous byte slice
// Returns Some(&[u8]) for Raw and Numeric variants; returns None for Strings
if let Some(bytes) = data.as_slice() {
    println!("Byte slice length: {}", bytes.len());
}

// Access string elements for String tensors
if let TensorData::Strings(strings) = &data {
    for s in strings {
        println!("String element: {:?}", s);
    }
}

// Access Raw data
if let TensorData::Raw(bytes) = &data {
    println!("Bytes length: {}", bytes.len());
}

// Consume tensor and get owned data (avoids cloning in-memory tensors)
// (Note: `model` must be declared as `mut model`)
if let Some(owned_tensor) = model.graph_mut().tensors_mut().remove("weight") {
    let owned_data = owned_tensor.into_data()?; // TensorData
}
```

### Streaming Tensor Data

To read directly into a fixed-size buffer (such as a GPU staging buffer) without loading a whole tensor into RAM at once:

```rust
let total = tensor.byte_len()?; // u64, does not read weight bytes
let mut buf = vec![0u8; 16 * 1024 * 1024];
let mut offset = 0;

while offset < total {
    let chunk = (total - offset).min(buf.len() as u64) as usize;
    tensor.read_range(offset, &mut buf[..chunk])?;
    offset += chunk as u64;
}

// Or read the full tensor directly into an exact-sized buffer
let mut full = vec![0u8; total as usize];
tensor.read_into(&mut full)?;
```

### Tensor Data Enum

Both `data()` and `into_data()` return an owned `TensorData`:

```rust
pub enum TensorData {
    /// Contiguous raw bytes
    Raw(Vec<u8>),
    /// String tensor elements
    Strings(Vec<Vec<u8>>),
    /// Typed numeric data
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
}
```

## Operation Functions

```rust
use onnx_extractor::AttributeValue;

let op = model.graph().get_operation("conv1").unwrap();

// Basic info
println!("Type: {}", op.op_type());
println!("Inputs: {:?}", op.inputs());
println!("Outputs: {:?}", op.outputs());

// Attribute access
let attributes = op.attributes();
if let Some(AttributeValue::Ints(kernel_size)) = attributes.get("kernel_shape") {
    println!("Kernel shape: {:?}", kernel_size);
}

if let Some(AttributeValue::Int(stride)) = attributes.get("stride") {
    println!("Stride: {}", stride);
}

// String attributes (raw bytes or validated UTF-8)
if let Some(AttributeValue::String(activation)) = attributes.get("activation") {
    println!("Activation bytes: {:?}", activation);
}
let activation_str = attributes
    .get("activation")
    .and_then(|a| a.as_string_validated().ok()); // Option<&str>

// Subgraph access (Control Flow subgraphs)
if let Some(AttributeValue::Graph(subgraph)) = attributes.get("then_branch") {
    println!("Subgraph name: {:?}", subgraph.name());
}
```

## Data Types

Access the `DataType` enum for type checking:

```rust
use onnx_extractor::DataType;

let tensor = model.graph().tensors().get("input").unwrap();
match tensor.data_type() {
    DataType::Float => println!("32-bit float"),
    DataType::Double => println!("64-bit float"),
    DataType::Int32 => println!("32-bit int"),
    _ => println!("Other type"),
}

// Type properties
let size = tensor.data_type().size_in_bytes(); // Option<usize>
let is_float = tensor.data_type().is_float();
let is_int = tensor.data_type().is_integer();
```

## External Data Support

ONNX models can store large tensor data in external files. External files are resolved relative to the model directory and read on demand using the same offset-based API as embedded weights:

```rust
// Load model with external data files
let model = Model::load_from_file("large_model.onnx")?;

let tensor = model.graph().tensors().get("large_weight").unwrap();

// Read on demand (or stream in chunks with `read_range`)
let data = tensor.data()?;
println!("Loaded {} bytes from external file", data.len());
```

### External Data Features

- **Lazy Loading**: External files are only opened when tensor data is accessed
- **Shared File Handles**: Multiple tensors referencing the same external file reuse a single open handle without keeping the file in memory
- **Offset & Length**: Supports reading specific ranges from large external files

## About the protobuf (`onnx.proto`)

This crate generates Rust types from the ONNX protobuf at build time using `prost-build`.

## Platform Notes

- Endianness: Raw tensor data uses little-endian byte order as defined in the ONNX specification. Typed fields use native host representation.

## License

MIT
