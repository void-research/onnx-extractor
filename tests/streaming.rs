use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use onnx_extractor::{
    AttributeType, AttributeValue, DataLocation, DataType, DimensionValue, Error, Model,
    TensorData, TensorSegment, ValueType,
};
use prost::Message;

/// Minimal protobuf fixture structs matching ONNX IR v14 tag numbers for integration tests.
mod pb {
    use prost::Message;

    #[derive(Clone, PartialEq, Message)]
    pub struct StringEntry {
        #[prost(string, optional, tag = "1")]
        pub key: Option<String>,
        #[prost(string, optional, tag = "2")]
        pub value: Option<String>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct IntListEntry {
        #[prost(int64, optional, tag = "1")]
        pub key: Option<i64>,
        #[prost(int64, repeated, tag = "2")]
        pub value: Vec<i64>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct OpsetId {
        #[prost(string, optional, tag = "1")]
        pub domain: Option<String>,
        #[prost(int64, optional, tag = "2")]
        pub version: Option<i64>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct Segment {
        #[prost(int64, optional, tag = "1")]
        pub begin: Option<i64>,
        #[prost(int64, optional, tag = "2")]
        pub end: Option<i64>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TensorProto {
        #[prost(int64, repeated, tag = "1")]
        pub dims: Vec<i64>,
        #[prost(int32, optional, tag = "2")]
        pub data_type: Option<i32>,
        #[prost(message, optional, tag = "3")]
        pub segment: Option<Segment>,
        #[prost(float, repeated, tag = "4")]
        pub float_data: Vec<f32>,
        #[prost(int32, repeated, tag = "5")]
        pub int32_data: Vec<i32>,
        #[prost(bytes = "vec", repeated, tag = "6")]
        pub string_data: Vec<Vec<u8>>,
        #[prost(int64, repeated, tag = "7")]
        pub int64_data: Vec<i64>,
        #[prost(string, optional, tag = "8")]
        pub name: Option<String>,
        #[prost(bytes = "vec", optional, tag = "9")]
        pub raw_data: Option<Vec<u8>>,
        #[prost(double, repeated, tag = "10")]
        pub double_data: Vec<f64>,
        #[prost(uint64, repeated, tag = "11")]
        pub uint64_data: Vec<u64>,
        #[prost(string, optional, tag = "12")]
        pub doc_string: Option<String>,
        #[prost(message, repeated, tag = "13")]
        pub external_data: Vec<StringEntry>,
        #[prost(int32, optional, tag = "14")]
        pub data_location: Option<i32>,
        #[prost(message, repeated, tag = "16")]
        pub metadata_props: Vec<StringEntry>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct SparseTensorProto {
        #[prost(message, optional, tag = "1")]
        pub values: Option<TensorProto>,
        #[prost(message, optional, tag = "2")]
        pub indices: Option<TensorProto>,
        #[prost(int64, repeated, tag = "3")]
        pub dims: Vec<i64>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct Dimension {
        #[prost(oneof = "DimVal", tags = "1, 2")]
        pub value: Option<DimVal>,
        #[prost(string, optional, tag = "3")]
        pub denotation: Option<String>,
    }

    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum DimVal {
        #[prost(int64, tag = "1")]
        Value(i64),
        #[prost(string, tag = "2")]
        Param(String),
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TensorShape {
        #[prost(message, repeated, tag = "1")]
        pub dim: Vec<Dimension>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TypeTensor {
        #[prost(int32, optional, tag = "1")]
        pub elem_type: Option<i32>,
        #[prost(message, optional, tag = "2")]
        pub shape: Option<TensorShape>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TypeSequence {
        #[prost(message, optional, boxed, tag = "1")]
        pub elem_type: Option<Box<TypeProto>>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TypeMap {
        #[prost(int32, optional, tag = "1")]
        pub key_type: Option<i32>,
        #[prost(message, optional, boxed, tag = "2")]
        pub value_type: Option<Box<TypeProto>>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TypeOptional {
        #[prost(message, optional, boxed, tag = "1")]
        pub elem_type: Option<Box<TypeProto>>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TypeOpaque {
        #[prost(string, optional, tag = "1")]
        pub domain: Option<String>,
        #[prost(string, optional, tag = "2")]
        pub name: Option<String>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TypeProto {
        #[prost(oneof = "TypeVal", tags = "1, 4, 5, 7, 8, 9")]
        pub value: Option<TypeVal>,
        #[prost(string, optional, tag = "6")]
        pub denotation: Option<String>,
    }

    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum TypeVal {
        #[prost(message, tag = "1")]
        Tensor(TypeTensor),
        #[prost(message, tag = "4")]
        Sequence(Box<TypeSequence>),
        #[prost(message, tag = "5")]
        Map(Box<TypeMap>),
        #[prost(message, tag = "7")]
        Opaque(TypeOpaque),
        #[prost(message, tag = "8")]
        SparseTensor(TypeTensor),
        #[prost(message, tag = "9")]
        Optional(Box<TypeOptional>),
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct ValueInfoProto {
        #[prost(string, optional, tag = "1")]
        pub name: Option<String>,
        #[prost(message, optional, tag = "2")]
        pub r#type: Option<TypeProto>,
        #[prost(string, optional, tag = "3")]
        pub doc_string: Option<String>,
        #[prost(message, repeated, tag = "4")]
        pub metadata_props: Vec<StringEntry>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct AttributeProto {
        #[prost(string, optional, tag = "1")]
        pub name: Option<String>,
        #[prost(float, optional, tag = "2")]
        pub f: Option<f32>,
        #[prost(int64, optional, tag = "3")]
        pub i: Option<i64>,
        #[prost(bytes = "vec", optional, tag = "4")]
        pub s: Option<Vec<u8>>,
        #[prost(message, optional, tag = "5")]
        pub t: Option<TensorProto>,
        #[prost(message, optional, tag = "6")]
        pub g: Option<GraphProto>,
        #[prost(float, repeated, tag = "7")]
        pub floats: Vec<f32>,
        #[prost(int64, repeated, tag = "8")]
        pub ints: Vec<i64>,
        #[prost(bytes = "vec", repeated, tag = "9")]
        pub strings: Vec<Vec<u8>>,
        #[prost(message, repeated, tag = "10")]
        pub tensors: Vec<TensorProto>,
        #[prost(message, repeated, tag = "11")]
        pub graphs: Vec<GraphProto>,
        #[prost(string, optional, tag = "13")]
        pub doc_string: Option<String>,
        #[prost(message, optional, tag = "14")]
        pub tp: Option<TypeProto>,
        #[prost(message, repeated, tag = "15")]
        pub type_protos: Vec<TypeProto>,
        #[prost(int32, optional, tag = "20")]
        pub r#type: Option<i32>,
        #[prost(string, optional, tag = "21")]
        pub ref_attr_name: Option<String>,
        #[prost(message, optional, tag = "22")]
        pub sparse_tensor: Option<SparseTensorProto>,
        #[prost(message, repeated, tag = "23")]
        pub sparse_tensors: Vec<SparseTensorProto>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct SimpleShardedDim {
        #[prost(oneof = "DimVal", tags = "1, 2")]
        pub dim: Option<DimVal>,
        #[prost(int64, optional, tag = "3")]
        pub num_shards: Option<i64>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct ShardedDim {
        #[prost(int64, optional, tag = "1")]
        pub axis: Option<i64>,
        #[prost(message, repeated, tag = "2")]
        pub simple_sharding: Vec<SimpleShardedDim>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct ShardingSpec {
        #[prost(string, optional, tag = "1")]
        pub tensor_name: Option<String>,
        #[prost(int64, repeated, tag = "2")]
        pub device: Vec<i64>,
        #[prost(message, repeated, tag = "3")]
        pub index_to_device_group_map: Vec<IntListEntry>,
        #[prost(message, repeated, tag = "4")]
        pub sharded_dim: Vec<ShardedDim>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct NodeDeviceConfig {
        #[prost(string, optional, tag = "1")]
        pub configuration_id: Option<String>,
        #[prost(message, repeated, tag = "2")]
        pub sharding_spec: Vec<ShardingSpec>,
        #[prost(int32, optional, tag = "3")]
        pub pipeline_stage: Option<i32>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct NodeProto {
        #[prost(string, repeated, tag = "1")]
        pub input: Vec<String>,
        #[prost(string, repeated, tag = "2")]
        pub output: Vec<String>,
        #[prost(string, optional, tag = "3")]
        pub name: Option<String>,
        #[prost(string, optional, tag = "4")]
        pub op_type: Option<String>,
        #[prost(message, repeated, tag = "5")]
        pub attribute: Vec<AttributeProto>,
        #[prost(string, optional, tag = "6")]
        pub doc_string: Option<String>,
        #[prost(string, optional, tag = "7")]
        pub domain: Option<String>,
        #[prost(string, optional, tag = "8")]
        pub overload: Option<String>,
        #[prost(message, repeated, tag = "9")]
        pub metadata_props: Vec<StringEntry>,
        #[prost(message, repeated, tag = "10")]
        pub device_configurations: Vec<NodeDeviceConfig>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TensorAnnotation {
        #[prost(string, optional, tag = "1")]
        pub tensor_name: Option<String>,
        #[prost(message, repeated, tag = "2")]
        pub quant_parameter_tensor_names: Vec<StringEntry>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct GraphProto {
        #[prost(message, repeated, tag = "1")]
        pub node: Vec<NodeProto>,
        #[prost(string, optional, tag = "2")]
        pub name: Option<String>,
        #[prost(message, repeated, tag = "5")]
        pub initializer: Vec<TensorProto>,
        #[prost(string, optional, tag = "10")]
        pub doc_string: Option<String>,
        #[prost(message, repeated, tag = "11")]
        pub input: Vec<ValueInfoProto>,
        #[prost(message, repeated, tag = "12")]
        pub output: Vec<ValueInfoProto>,
        #[prost(message, repeated, tag = "13")]
        pub value_info: Vec<ValueInfoProto>,
        #[prost(message, repeated, tag = "14")]
        pub quantization_annotation: Vec<TensorAnnotation>,
        #[prost(message, repeated, tag = "15")]
        pub sparse_initializer: Vec<SparseTensorProto>,
        #[prost(message, repeated, tag = "16")]
        pub metadata_props: Vec<StringEntry>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct TrainingInfoProto {
        #[prost(message, optional, tag = "1")]
        pub initialization: Option<GraphProto>,
        #[prost(message, optional, tag = "2")]
        pub algorithm: Option<GraphProto>,
        #[prost(message, repeated, tag = "3")]
        pub initialization_binding: Vec<StringEntry>,
        #[prost(message, repeated, tag = "4")]
        pub update_binding: Vec<StringEntry>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct FunctionProto {
        #[prost(string, optional, tag = "1")]
        pub name: Option<String>,
        #[prost(string, repeated, tag = "4")]
        pub input: Vec<String>,
        #[prost(string, repeated, tag = "5")]
        pub output: Vec<String>,
        #[prost(string, repeated, tag = "6")]
        pub attribute: Vec<String>,
        #[prost(message, repeated, tag = "7")]
        pub node: Vec<NodeProto>,
        #[prost(string, optional, tag = "8")]
        pub doc_string: Option<String>,
        #[prost(message, repeated, tag = "9")]
        pub opset_import: Vec<OpsetId>,
        #[prost(string, optional, tag = "10")]
        pub domain: Option<String>,
        #[prost(message, repeated, tag = "11")]
        pub attribute_proto: Vec<AttributeProto>,
        #[prost(message, repeated, tag = "12")]
        pub value_info: Vec<ValueInfoProto>,
        #[prost(string, optional, tag = "13")]
        pub overload: Option<String>,
        #[prost(message, repeated, tag = "14")]
        pub metadata_props: Vec<StringEntry>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct DeviceConfigProto {
        #[prost(string, optional, tag = "1")]
        pub name: Option<String>,
        #[prost(int32, optional, tag = "2")]
        pub num_devices: Option<i32>,
        #[prost(string, repeated, tag = "3")]
        pub device: Vec<String>,
    }

    #[derive(Clone, PartialEq, Message)]
    pub struct ModelProto {
        #[prost(int64, optional, tag = "1")]
        pub ir_version: Option<i64>,
        #[prost(string, optional, tag = "2")]
        pub producer_name: Option<String>,
        #[prost(string, optional, tag = "3")]
        pub producer_version: Option<String>,
        #[prost(string, optional, tag = "4")]
        pub domain: Option<String>,
        #[prost(int64, optional, tag = "5")]
        pub model_version: Option<i64>,
        #[prost(string, optional, tag = "6")]
        pub doc_string: Option<String>,
        #[prost(message, optional, tag = "7")]
        pub graph: Option<GraphProto>,
        #[prost(message, repeated, tag = "8")]
        pub opset_import: Vec<OpsetId>,
        #[prost(message, repeated, tag = "14")]
        pub metadata_props: Vec<StringEntry>,
        #[prost(message, repeated, tag = "20")]
        pub training_info: Vec<TrainingInfoProto>,
        #[prost(message, repeated, tag = "25")]
        pub functions: Vec<FunctionProto>,
        #[prost(message, repeated, tag = "26")]
        pub configuration: Vec<DeviceConfigProto>,
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("onnx_extractor_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn kv(k: &str, v: &str) -> pb::StringEntry {
    pb::StringEntry {
        key: Some(k.to_owned()),
        value: Some(v.to_owned()),
    }
}

#[test]
fn mnist_streaming_parity_and_mmap_unmapped() {
    let path = format!("{}/tests/mnist-12.onnx", env!("CARGO_MANIFEST_DIR"));
    let raw_bytes = std::fs::read(&path).expect("read mnist-12.onnx");

    let file_model = Model::load_from_file(&path).expect("load_from_file");
    let mem_model = Model::load_from_bytes(&raw_bytes).expect("load_from_bytes");

    // Verify temporary mmap is unmapped before load_from_file returns.
    #[cfg(target_os = "linux")]
    {
        let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
        assert!(
            !maps.contains("mnist-12.onnx"),
            "temporary mmap should be unmapped after load_from_file returns"
        );
    }

    for (name, file_tensor) in file_model.graph().tensors() {
        let mem_tensor = &mem_model.graph().tensors()[name];
        assert_eq!(file_tensor.shape(), mem_tensor.shape());
        assert_eq!(file_tensor.data_type(), mem_tensor.data_type());
        assert_eq!(file_tensor.has_data(), mem_tensor.has_data());

        if !file_tensor.has_data() {
            continue;
        }

        let expected = mem_tensor.data().unwrap();
        let expected_bytes = expected.as_slice().unwrap();

        assert_eq!(file_tensor.byte_len().unwrap(), expected_bytes.len() as u64);
        assert_eq!(
            file_tensor.data().unwrap().as_slice().unwrap(),
            expected_bytes
        );

        let mut full = vec![0u8; expected_bytes.len()];
        file_tensor.read_into(&mut full).unwrap();
        assert_eq!(full, expected_bytes);

        let mut streamed = Vec::with_capacity(expected_bytes.len());
        let mut chunk = [0u8; 137];
        let mut pos = 0u64;
        while pos < expected_bytes.len() as u64 {
            let n = usize::try_from((expected_bytes.len() as u64 - pos).min(chunk.len() as u64))
                .unwrap();
            file_tensor.read_range(pos, &mut chunk[..n]).unwrap();
            streamed.extend_from_slice(&chunk[..n]);
            pos += n as u64;
        }
        assert_eq!(streamed, expected_bytes);
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::float_cmp, clippy::cast_possible_wrap)]
fn full_spec_round_trip_file_and_bytes() {
    let dir = temp_dir("full_spec");
    let ext_path = dir.join("weights.bin");
    let ext_data: Vec<u8> = (0u8..=255).take(200).collect();
    std::fs::write(&ext_path, &ext_data).unwrap();

    let ext_offset = 64u64;
    let ext_len = 120u64;
    let raw_bytes: Vec<u8> = (0u8..=255).cycle().take(1024).collect();

    let make_tensor_type =
        |elem_type: DataType, dims: Vec<pb::Dimension>, denotation: Option<&str>| pb::TypeProto {
            value: Some(pb::TypeVal::Tensor(pb::TypeTensor {
                elem_type: Some(elem_type as i32),
                shape: Some(pb::TensorShape { dim: dims }),
            })),
            denotation: denotation.map(str::to_owned),
        };

    let raw_tensor = pb::TensorProto {
        dims: vec![16, 16],
        data_type: Some(DataType::Float as i32),
        name: Some("w_raw".into()),
        raw_data: Some(raw_bytes.clone()),
        doc_string: Some("raw weights doc".into()),
        segment: Some(pb::Segment {
            begin: Some(0),
            end: Some(256),
        }),
        metadata_props: vec![kv("quant", "none")],
        ..Default::default()
    };

    let float_tensor = pb::TensorProto {
        dims: vec![4],
        data_type: Some(DataType::Float as i32),
        name: Some("w_f32".into()),
        float_data: vec![1.5, -2.25, 0.0, 42.0],
        doc_string: Some(String::new()),
        ..Default::default()
    };

    let double_tensor = pb::TensorProto {
        dims: vec![3],
        data_type: Some(DataType::Double as i32),
        name: Some("w_f64".into()),
        double_data: vec![std::f64::consts::PI, -0.5, 1e100],
        ..Default::default()
    };

    let i32_tensor = pb::TensorProto {
        dims: vec![5],
        data_type: Some(DataType::Int32 as i32),
        name: Some("w_i32".into()),
        int32_data: vec![-1000, -1, 0, 1, i32::MAX],
        ..Default::default()
    };

    let i64_tensor = pb::TensorProto {
        dims: vec![4],
        data_type: Some(DataType::Int64 as i32),
        name: Some("w_i64".into()),
        int64_data: vec![i64::MIN, -42, 0, i64::MAX],
        ..Default::default()
    };

    let u64_tensor = pb::TensorProto {
        dims: vec![3],
        data_type: Some(DataType::Uint64 as i32),
        name: Some("w_u64".into()),
        uint64_data: vec![0, 123_456_789, u64::MAX],
        ..Default::default()
    };

    let f6_tensor = pb::TensorProto {
        dims: vec![4],
        data_type: Some(DataType::Float6e2m3 as i32),
        name: Some("w_f6".into()),
        int32_data: vec![0, 1, 31, 63],
        ..Default::default()
    };

    let str_tensor = pb::TensorProto {
        dims: vec![3],
        data_type: Some(DataType::String as i32),
        name: Some("w_str".into()),
        string_data: vec![b"hello".to_vec(), Vec::new(), b"\xff\x00world".to_vec()],
        ..Default::default()
    };

    let ext_tensor = pb::TensorProto {
        dims: vec![ext_len as i64],
        data_type: Some(DataType::Uint8 as i32),
        name: Some("w_ext".into()),
        data_location: Some(DataLocation::External as i32),
        external_data: vec![
            kv("location", "weights.bin"),
            kv("offset", &ext_offset.to_string()),
            kv("length", &ext_len.to_string()),
            kv("checksum", "deadbeef1234"),
        ],
        ..Default::default()
    };

    let ext_eof_tensor = pb::TensorProto {
        dims: vec![16],
        data_type: Some(DataType::Uint8 as i32),
        name: Some("w_ext_eof".into()),
        data_location: Some(DataLocation::External as i32),
        external_data: vec![
            kv("location", "weights.bin"),
            kv("offset", &(ext_offset + ext_len).to_string()),
        ],
        ..Default::default()
    };

    let sparse_init = pb::SparseTensorProto {
        values: Some(pb::TensorProto {
            dims: vec![2],
            data_type: Some(DataType::Float as i32),
            name: Some("sparse_w".into()),
            float_data: vec![3.5, 7.5],
            ..Default::default()
        }),
        indices: Some(pb::TensorProto {
            dims: vec![2],
            data_type: Some(DataType::Int64 as i32),
            int64_data: vec![1, 5],
            ..Default::default()
        }),
        dims: vec![10],
    };

    let sub_graph = pb::GraphProto {
        name: Some("branch_graph".into()),
        node: vec![pb::NodeProto {
            input: vec!["sub_in".into()],
            output: vec!["sub_out".into()],
            name: Some("sub_relu".into()),
            op_type: Some("Relu".into()),
            ..Default::default()
        }],
        input: vec![pb::ValueInfoProto {
            name: Some("sub_in".into()),
            r#type: Some(make_tensor_type(DataType::Float, vec![], None)),
            ..Default::default()
        }],
        output: vec![pb::ValueInfoProto {
            name: Some("sub_out".into()),
            r#type: Some(make_tensor_type(DataType::Float, vec![], None)),
            ..Default::default()
        }],
        ..Default::default()
    };

    let seq_type = pb::TypeProto {
        value: Some(pb::TypeVal::Sequence(Box::new(pb::TypeSequence {
            elem_type: Some(Box::new(make_tensor_type(DataType::Float, vec![], None))),
        }))),
        denotation: Some("SEQ_DENOT".into()),
    };
    let map_type = pb::TypeProto {
        value: Some(pb::TypeVal::Map(Box::new(pb::TypeMap {
            key_type: Some(DataType::String as i32),
            value_type: Some(Box::new(pb::TypeProto {
                value: Some(pb::TypeVal::Optional(Box::new(pb::TypeOptional {
                    elem_type: Some(Box::new(pb::TypeProto {
                        value: Some(pb::TypeVal::Opaque(pb::TypeOpaque {
                            domain: Some("custom.dom".into()),
                            name: Some("MyOpaque".into()),
                        })),
                        denotation: None,
                    })),
                }))),
                denotation: None,
            })),
        }))),
        denotation: None,
    };
    let sparse_type = pb::TypeProto {
        value: Some(pb::TypeVal::SparseTensor(pb::TypeTensor {
            elem_type: Some(DataType::Int2 as i32),
            shape: Some(pb::TensorShape {
                dim: vec![pb::Dimension {
                    value: Some(pb::DimVal::Value(8)),
                    denotation: Some("DATA_FEATURE".into()),
                }],
            }),
        })),
        denotation: Some("SPARSE_DENOT".into()),
    };

    let full_node = pb::NodeProto {
        input: vec!["x".into(), "w_raw".into()],
        output: vec!["y".into()],
        name: Some("rich_node".into()),
        op_type: Some("CustomOp".into()),
        domain: Some("com.example".into()),
        overload: Some("v2".into()),
        doc_string: Some("rich op docs".into()),
        metadata_props: vec![kv("fused", "true")],
        device_configurations: vec![pb::NodeDeviceConfig {
            configuration_id: Some("mesh0".into()),
            pipeline_stage: Some(2),
            sharding_spec: vec![pb::ShardingSpec {
                tensor_name: Some("w_raw".into()),
                device: vec![0, 1],
                index_to_device_group_map: vec![pb::IntListEntry {
                    key: Some(0),
                    value: vec![0, 2],
                }],
                sharded_dim: vec![pb::ShardedDim {
                    axis: Some(-1),
                    simple_sharding: vec![
                        pb::SimpleShardedDim {
                            dim: Some(pb::DimVal::Value(16)),
                            num_shards: Some(2),
                        },
                        pb::SimpleShardedDim {
                            dim: Some(pb::DimVal::Param("shard_n".into())),
                            num_shards: Some(4),
                        },
                    ],
                }],
            }],
        }],
        attribute: vec![
            pb::AttributeProto {
                name: Some("a_undef".into()),
                r#type: Some(AttributeType::Undefined as i32),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_f".into()),
                r#type: Some(AttributeType::Float as i32),
                f: Some(2.5),
                doc_string: Some("float attr doc".into()),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_i".into()),
                r#type: Some(AttributeType::Int as i32),
                i: Some(-99),
                doc_string: Some(String::new()),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_s".into()),
                r#type: Some(AttributeType::String as i32),
                s: Some(b"SAME_UPPER".to_vec()),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_t".into()),
                r#type: Some(AttributeType::Tensor as i32),
                t: Some(float_tensor.clone()),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_g".into()),
                r#type: Some(AttributeType::Graph as i32),
                g: Some(sub_graph.clone()),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_st".into()),
                r#type: Some(AttributeType::SparseTensor as i32),
                sparse_tensor: Some(sparse_init.clone()),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_tp".into()),
                r#type: Some(AttributeType::TypeProto as i32),
                tp: Some(seq_type.clone()),
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_floats".into()),
                r#type: Some(AttributeType::Floats as i32),
                floats: vec![0.1, 0.2],
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_ints".into()),
                r#type: Some(AttributeType::Ints as i32),
                ints: vec![1, 2, 3],
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_strings".into()),
                r#type: Some(AttributeType::Strings as i32),
                strings: vec![b"a".to_vec(), b"b".to_vec()],
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_tensors".into()),
                r#type: Some(AttributeType::Tensors as i32),
                tensors: vec![i32_tensor.clone()],
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_graphs".into()),
                r#type: Some(AttributeType::Graphs as i32),
                graphs: vec![sub_graph.clone()],
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_sts".into()),
                r#type: Some(AttributeType::SparseTensors as i32),
                sparse_tensors: vec![sparse_init.clone()],
                ..Default::default()
            },
            pb::AttributeProto {
                name: Some("a_tps".into()),
                r#type: Some(AttributeType::TypeProtos as i32),
                type_protos: vec![map_type.clone(), sparse_type.clone()],
                ..Default::default()
            },
        ],
    };

    let proto = pb::ModelProto {
        ir_version: Some(14),
        opset_import: vec![
            pb::OpsetId {
                domain: Some(String::new()),
                version: Some(21),
            },
            pb::OpsetId {
                domain: Some("com.example".into()),
                version: Some(3),
            },
        ],
        producer_name: Some("prost-test".into()),
        producer_version: Some("1.2.3".into()),
        domain: Some("org.test".into()),
        model_version: Some(7),
        doc_string: Some("model docs".into()),
        graph: Some(pb::GraphProto {
            name: Some("main_graph".into()),
            doc_string: Some("graph docs".into()),
            metadata_props: vec![kv("g_key", "g_val")],
            node: vec![full_node],
            initializer: vec![
                raw_tensor,
                float_tensor,
                double_tensor,
                i32_tensor,
                i64_tensor,
                u64_tensor,
                f6_tensor,
                str_tensor,
                ext_tensor,
                ext_eof_tensor,
            ],
            sparse_initializer: vec![sparse_init],
            quantization_annotation: vec![pb::TensorAnnotation {
                tensor_name: Some("w_raw".into()),
                quant_parameter_tensor_names: vec![kv("SCALE_TENSOR", "w_scale")],
            }],
            input: vec![
                pb::ValueInfoProto {
                    name: Some("x".into()),
                    r#type: Some(make_tensor_type(
                        DataType::Float4e2m1,
                        vec![
                            pb::Dimension {
                                value: Some(pb::DimVal::Param("batch".into())),
                                denotation: Some("DATA_BATCH".into()),
                            },
                            pb::Dimension {
                                value: Some(pb::DimVal::Value(16)),
                                denotation: None,
                            },
                        ],
                        Some("TENSOR_DENOT"),
                    )),
                    doc_string: Some("input x doc".into()),
                    metadata_props: vec![kv("role", "input")],
                },
                pb::ValueInfoProto {
                    name: Some("seq_in".into()),
                    r#type: Some(seq_type),
                    doc_string: Some("seq input".into()),
                    metadata_props: vec![
                        kv("kind", "seq"),
                        pb::StringEntry {
                            key: Some("empty_val_key".into()),
                            value: None,
                        },
                    ],
                },
                pb::ValueInfoProto {
                    name: Some("empty_vi".into()),
                    r#type: None,
                    doc_string: Some(String::new()),
                    ..Default::default()
                },
                pb::ValueInfoProto {
                    name: Some("refined_shape".into()),
                    r#type: Some(pb::TypeProto {
                        value: Some(pb::TypeVal::Tensor(pb::TypeTensor {
                            elem_type: Some(DataType::Float as i32),
                            shape: None,
                        })),
                        denotation: None,
                    }),
                    ..Default::default()
                },
            ],
            output: vec![pb::ValueInfoProto {
                name: Some("y".into()),
                r#type: Some(make_tensor_type(
                    DataType::Float8e8m0,
                    vec![pb::Dimension {
                        value: Some(pb::DimVal::Value(16)),
                        denotation: None,
                    }],
                    None,
                )),
                ..Default::default()
            }],
            value_info: vec![
                pb::ValueInfoProto {
                    name: Some("map_val".into()),
                    r#type: Some(map_type),
                    ..Default::default()
                },
                pb::ValueInfoProto {
                    name: Some("sparse_val".into()),
                    r#type: Some(sparse_type),
                    ..Default::default()
                },
                pb::ValueInfoProto {
                    name: Some("w_f32".into()),
                    r#type: Some(pb::TypeProto {
                        value: None,
                        denotation: Some("DENOT_ONLY".into()),
                    }),
                    doc_string: Some("untyped vi doc".into()),
                    metadata_props: vec![kv("source", "vi")],
                },
                pb::ValueInfoProto {
                    name: Some("scalar_tensor".into()),
                    r#type: Some(make_tensor_type(DataType::Int32, vec![], None)),
                    ..Default::default()
                },
                pb::ValueInfoProto {
                    name: Some("unknown_rank".into()),
                    r#type: Some(pb::TypeProto {
                        value: Some(pb::TypeVal::Tensor(pb::TypeTensor {
                            elem_type: Some(DataType::Float as i32),
                            shape: None,
                        })),
                        denotation: None,
                    }),
                    ..Default::default()
                },
                pb::ValueInfoProto {
                    name: Some("refined_shape".into()),
                    r#type: Some(make_tensor_type(
                        DataType::Float,
                        vec![pb::Dimension {
                            value: Some(pb::DimVal::Value(4)),
                            denotation: None,
                        }],
                        None,
                    )),
                    ..Default::default()
                },
                pb::ValueInfoProto {
                    name: Some("unknown_rank_seq".into()),
                    r#type: Some(pb::TypeProto {
                        value: Some(pb::TypeVal::Sequence(Box::new(pb::TypeSequence {
                            elem_type: Some(Box::new(pb::TypeProto {
                                value: Some(pb::TypeVal::Tensor(pb::TypeTensor {
                                    elem_type: Some(DataType::Float as i32),
                                    shape: None,
                                })),
                                denotation: None,
                            })),
                        }))),
                        denotation: None,
                    }),
                    ..Default::default()
                },
            ],
        }),
        metadata_props: vec![kv("author", "test")],
        training_info: vec![pb::TrainingInfoProto {
            initialization: Some(sub_graph.clone()),
            algorithm: Some(sub_graph),
            initialization_binding: vec![kv("w_raw", "sub_out")],
            update_binding: vec![kv("w_raw", "sub_out")],
        }],
        functions: vec![pb::FunctionProto {
            name: Some("MyFunc".into()),
            domain: Some("com.example".into()),
            overload: Some("fp16".into()),
            input: vec!["fx".into()],
            output: vec!["fy".into()],
            attribute: vec!["alpha".into()],
            attribute_proto: vec![pb::AttributeProto {
                name: Some("beta".into()),
                r#type: Some(AttributeType::Float as i32),
                f: Some(1.0),
                doc_string: Some("default beta".into()),
                ..Default::default()
            }],
            node: vec![pb::NodeProto {
                input: vec!["fx".into()],
                output: vec!["fy".into()],
                name: Some(String::new()),
                op_type: Some("Elu".into()),
                attribute: vec![pb::AttributeProto {
                    name: Some("alpha".into()),
                    r#type: Some(AttributeType::Float as i32),
                    ref_attr_name: Some("alpha".into()),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            doc_string: Some("function doc".into()),
            opset_import: vec![pb::OpsetId {
                domain: Some(String::new()),
                version: Some(21),
            }],
            value_info: vec![pb::ValueInfoProto {
                name: Some("fx".into()),
                r#type: Some(make_tensor_type(DataType::Float16, vec![], None)),
                ..Default::default()
            }],
            metadata_props: vec![kv("f_meta", "1")],
        }],
        configuration: vec![pb::DeviceConfigProto {
            name: Some("mesh0".into()),
            num_devices: Some(2),
            device: vec!["gpu:0".into(), "gpu:1".into()],
        }],
    };

    let encoded = proto.encode_to_vec();
    let model_path = dir.join("full_spec.onnx");
    std::fs::write(&model_path, &encoded).unwrap();

    let file_model = Model::load_from_file(&model_path).expect("load_from_file");
    let mem_model =
        Model::load_from_bytes_with_path(&encoded, &dir).expect("load_from_bytes_with_path");

    for (is_file, model) in [(true, &file_model), (false, &mem_model)] {
        assert_eq!(model.ir_version(), 14);
        assert_eq!(model.producer_name(), Some("prost-test"));
        assert_eq!(model.producer_version(), Some("1.2.3"));
        assert_eq!(model.domain(), Some("org.test"));
        assert_eq!(model.model_version(), Some(7));
        assert_eq!(model.doc_string(), Some("model docs"));
        assert_eq!(model.default_opset_version(), Some(21));
        assert_eq!(model.opsets().get("com.example"), Some(&3));
        assert_eq!(
            model.metadata().get("author").map(String::as_str),
            Some("test")
        );

        assert_eq!(model.configurations().len(), 1);
        assert_eq!(model.configurations()[0].devices, vec!["gpu:0", "gpu:1"]);

        assert_eq!(model.training_info().len(), 1);
        assert_eq!(
            model.training_info()[0]
                .initialization
                .as_ref()
                .unwrap()
                .name(),
            Some("branch_graph")
        );

        assert_eq!(model.functions().len(), 1);
        let func = &model.functions()[0];
        assert_eq!(func.name.as_deref(), Some("MyFunc"));
        assert!(matches!(
            func.attribute_protos["beta"],
            AttributeValue::Float(v) if v == 1.0
        ));
        assert_eq!(
            func.attribute_docs.get("beta").map(String::as_str),
            Some("default beta")
        );
        assert_eq!(func.operations[0].name(), None);
        assert!(matches!(
            &func.operations[0].attributes()["alpha"],
            AttributeValue::Ref {
                attr_name,
                attr_type: AttributeType::Float,
            } if attr_name == "alpha"
        ));

        let g = model.graph();
        assert_eq!(g.name(), Some("main_graph"));
        assert_eq!(g.doc_string(), Some("graph docs"));
        assert_eq!(g.quantization_annotations().len(), 1);
        assert_eq!(g.sparse_initializers().len(), 1);
        assert_eq!(g.sparse_initializers()[0].name(), Some("sparse_w"));

        let seq_in = &g.value_infos()["seq_in"];
        assert_eq!(
            seq_in.metadata.get("empty_val_key").map(String::as_str),
            Some("")
        );
        assert!(matches!(
            seq_in.value_type.as_ref().unwrap().value,
            Some(ValueType::Sequence(Some(ref elem)))
                if matches!(elem.value, Some(ValueType::Tensor { shape: Some(ref s), .. }) if s.is_empty())
        ));
        assert!(matches!(
            g.value_infos()["unknown_rank_seq"]
                .value_type
                .as_ref()
                .unwrap()
                .value,
            Some(ValueType::Sequence(Some(ref elem)))
                if matches!(elem.value, Some(ValueType::Tensor { shape: None, .. }))
        ));
        assert!(matches!(
            g.value_infos()["map_val"]
                .value_type
                .as_ref()
                .unwrap()
                .value,
            Some(ValueType::Map {
                key_type: DataType::String,
                ..
            })
        ));
        assert!(matches!(
            g.value_infos()["sparse_val"]
                .value_type
                .as_ref()
                .unwrap()
                .value,
            Some(ValueType::SparseTensor {
                elem_type: DataType::Int2,
                ..
            })
        ));

        let x = &g.tensors()["x"];
        assert_eq!(x.shape(), &[-1, 16]);
        assert_eq!(x.data_type(), DataType::Float4e2m1);
        assert_eq!(x.doc_string(), Some("input x doc"));
        assert_eq!(x.type_denotation(), Some("TENSOR_DENOT"));
        let dims = x.dimensions().expect("dimensions present");
        assert_eq!(dims.len(), 2);
        assert_eq!(dims[0].value, Some(DimensionValue::Param("batch".into())));
        assert_eq!(dims[0].denotation.as_deref(), Some("DATA_BATCH"));

        let y = &g.tensors()["y"];
        assert_eq!(y.dimensions().unwrap().len(), 1);
        assert_eq!(
            y.dimensions().unwrap()[0].value,
            Some(DimensionValue::Value(16))
        );

        let w_f32 = &g.tensors()["w_f32"];
        assert_eq!(w_f32.doc_string(), Some("untyped vi doc"));
        assert_eq!(w_f32.type_denotation(), Some("DENOT_ONLY"));
        assert_eq!(
            w_f32.metadata().get("source").map(String::as_str),
            Some("vi")
        );
        assert!(!g.value_infos().contains_key("w_f32"));

        let scalar = &g.tensors()["scalar_tensor"];
        assert_eq!(scalar.data_type(), DataType::Int32);
        assert_eq!(scalar.dimensions(), Some(&[][..]));
        assert!(!g.value_infos().contains_key("empty_vi"));
        assert_eq!(g.tensors()["unknown_rank"].dimensions(), None);
        let refined = &g.tensors()["refined_shape"];
        assert_eq!(refined.shape(), &[4]);
        assert_eq!(refined.dimensions().unwrap().len(), 1);

        let op = g.get_operation("rich_node").unwrap();
        assert_eq!(op.domain(), Some("com.example"));
        assert_eq!(op.overload(), Some("v2"));
        assert_eq!(op.doc_string(), Some("rich op docs"));
        assert_eq!(
            op.attribute_docs().get("a_f").map(String::as_str),
            Some("float attr doc")
        );
        assert!(!op.attribute_docs().contains_key("a_i"));
        assert_eq!(op.device_configurations().len(), 1);
        assert_eq!(op.device_configurations()[0].pipeline_stage, Some(2));

        let attrs = op.attributes();
        assert!(matches!(attrs["a_undef"], AttributeValue::Undefined));
        assert!(matches!(attrs["a_f"], AttributeValue::Float(v) if v == 2.5));
        assert!(matches!(attrs["a_i"], AttributeValue::Int(-99)));
        assert_eq!(attrs["a_s"].as_string_validated().unwrap(), "SAME_UPPER");
        assert!(matches!(attrs["a_t"], AttributeValue::Tensor(_)));
        assert!(matches!(attrs["a_g"], AttributeValue::Graph(_)));
        assert!(matches!(attrs["a_st"], AttributeValue::SparseTensor(_)));
        assert!(matches!(attrs["a_tp"], AttributeValue::TypeProto(_)));
        assert!(matches!(&attrs["a_floats"], AttributeValue::Floats(v) if v == &[0.1, 0.2]));
        assert!(matches!(&attrs["a_ints"], AttributeValue::Ints(v) if v == &[1, 2, 3]));
        assert_eq!(
            &*attrs["a_strings"].as_strings_validated().unwrap(),
            &["a", "b"]
        );
        assert!(matches!(&attrs["a_tensors"], AttributeValue::Tensors(v) if v.len() == 1));
        assert!(matches!(&attrs["a_graphs"], AttributeValue::Graphs(v) if v.len() == 1));
        assert!(matches!(&attrs["a_sts"], AttributeValue::SparseTensors(v) if v.len() == 1));
        assert!(matches!(&attrs["a_tps"], AttributeValue::TypeProtos(v) if v.len() == 2));

        let w_raw = &g.tensors()["w_raw"];
        assert_eq!(w_raw.doc_string(), Some("raw weights doc"));
        assert_eq!(w_raw.segment(), Some(TensorSegment { begin: 0, end: 256 }));
        assert_eq!(w_raw.byte_len().unwrap(), 1024);
        assert_eq!(w_raw.file_offset().is_some(), is_file);
        let mut slice = [0u8; 32];
        w_raw.read_range(100, &mut slice).unwrap();
        assert_eq!(&slice[..], &raw_bytes[100..132]);

        assert!(
            matches!(g.tensors()["w_f32"].data().unwrap(), TensorData::F32(v) if v == [1.5, -2.25, 0.0, 42.0])
        );
        assert!(
            matches!(g.tensors()["w_f64"].data().unwrap(), TensorData::F64(v) if v == [std::f64::consts::PI, -0.5, 1e100])
        );
        assert!(
            matches!(g.tensors()["w_i32"].data().unwrap(), TensorData::I32(v) if v == [-1000, -1, 0, 1, i32::MAX])
        );
        assert!(
            matches!(g.tensors()["w_i64"].data().unwrap(), TensorData::I64(v) if v == [i64::MIN, -42, 0, i64::MAX])
        );
        assert!(
            matches!(g.tensors()["w_u64"].data().unwrap(), TensorData::U64(v) if v == [0, 123_456_789, u64::MAX])
        );
        let w_f6 = &g.tensors()["w_f6"];
        assert_eq!(w_f6.data_type(), DataType::Float6e2m3);
        assert!(w_f6.data_type().is_float());
        assert!(!w_f6.data_type().is_integer());
        assert_eq!(w_f6.data_type().size_in_bytes(), Some(1));
        assert!(DataType::Float6e3m2.is_float());
        assert_eq!(DataType::Float6e3m2.size_in_bytes(), Some(1));
        assert!(matches!(w_f6.data().unwrap(), TensorData::I32(v) if v == [0, 1, 31, 63]));

        let w_str = &g.tensors()["w_str"];
        assert!(matches!(w_str.byte_len(), Err(Error::NonContiguousData)));
        assert!(matches!(
            w_str.data().unwrap(),
            TensorData::Strings(s) if s == [b"hello".to_vec(), Vec::new(), b"\xff\x00world".to_vec()]
        ));

        let w_ext = &g.tensors()["w_ext"];
        assert_eq!(w_ext.data_location(), DataLocation::External);
        assert_eq!(w_ext.external_location(), Some("weights.bin"));
        assert_eq!(w_ext.external_checksum(), Some("deadbeef1234"));
        assert_eq!(w_ext.file_offset(), Some(ext_offset));
        assert_eq!(w_ext.byte_len().unwrap(), ext_len);
        let mut ext_slice = [0u8; 20];
        w_ext.read_range(10, &mut ext_slice).unwrap();
        assert_eq!(&ext_slice[..], &ext_data[74..94]);

        let w_ext_eof = &g.tensors()["w_ext_eof"];
        assert_eq!(w_ext_eof.byte_len().unwrap(), 16);
        assert_eq!(
            w_ext_eof.data().unwrap().as_slice().unwrap(),
            &ext_data[184..200]
        );
    }

    assert!(matches!(
        Model::load_from_bytes(&encoded),
        Err(Error::ExternalDataRequiresPath)
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::cast_possible_truncation)]
fn concurrent_streaming_pread_is_thread_safe() {
    let dir = temp_dir("concurrent");
    let mut initializers = Vec::new();
    for idx in 0..8u8 {
        let payload: Vec<u8> = (0usize..65_536)
            .map(|i| idx.wrapping_add((i % 251) as u8))
            .collect();
        initializers.push(pb::TensorProto {
            dims: vec![65_536],
            data_type: Some(DataType::Uint8 as i32),
            name: Some(format!("t_{idx}")),
            raw_data: Some(payload),
            ..Default::default()
        });
    }

    let proto = pb::ModelProto {
        ir_version: Some(10),
        graph: Some(pb::GraphProto {
            initializer: initializers,
            ..Default::default()
        }),
        ..Default::default()
    };
    let model_path = dir.join("concurrent.onnx");
    std::fs::write(&model_path, proto.encode_to_vec()).unwrap();

    let model = Arc::new(Model::load_from_file(&model_path).unwrap());
    let mut handles = Vec::new();
    for idx in 0..8u8 {
        let model = Arc::clone(&model);
        handles.push(thread::spawn(move || {
            let tensor = &model.graph().tensors()[&format!("t_{idx}")];
            let mut buf = [0u8; 4096];
            for chunk_idx in 0..16u64 {
                let offset = chunk_idx * 4096;
                tensor.read_range(offset, &mut buf).unwrap();
                for (j, &b) in buf.iter().enumerate() {
                    let pos = usize::try_from(offset).unwrap() + j;
                    assert_eq!(b, idx.wrapping_add((pos % 251) as u8));
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn streaming_bounds_errors() {
    let dir = temp_dir("bounds_errors");
    let proto = pb::ModelProto {
        ir_version: Some(10),
        graph: Some(pb::GraphProto {
            initializer: vec![
                pb::TensorProto {
                    dims: vec![4],
                    data_type: Some(DataType::Uint8 as i32),
                    name: Some("small".into()),
                    raw_data: Some(vec![1, 2, 3, 4]),
                    ..Default::default()
                },
                pb::TensorProto {
                    dims: vec![16],
                    data_type: Some(DataType::Uint8 as i32),
                    name: Some("ext_missing".into()),
                    data_location: Some(DataLocation::External as i32),
                    external_data: vec![
                        kv("location", "does_not_exist.bin"),
                        kv("offset", "0"),
                        kv("length", "16"),
                    ],
                    ..Default::default()
                },
            ],
            ..Default::default()
        }),
        ..Default::default()
    };

    let model = Model::load_from_bytes_with_path(proto.encode_to_vec(), &dir).unwrap();
    let t = &model.graph().tensors()["small"];

    assert!(matches!(
        t.read_range(2, &mut [0u8; 3]),
        Err(Error::ReadOutOfBounds {
            offset: 2,
            len: 3,
            data_len: 4
        })
    ));
    assert!(matches!(
        t.read_into(&mut [0u8; 2]),
        Err(Error::BufferLengthMismatch {
            expected: 4,
            actual: 2
        })
    ));
    assert!(t.read_range(4, &mut []).is_ok());

    // Explicit external `length` mismatch fails before opening the backing file.
    let ext_missing = &model.graph().tensors()["ext_missing"];
    assert!(matches!(
        ext_missing.read_into(&mut [0u8; 8]),
        Err(Error::BufferLengthMismatch {
            expected: 16,
            actual: 8
        })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}
