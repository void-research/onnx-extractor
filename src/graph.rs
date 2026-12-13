use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet, VecDeque};

use crate::onnx_generated::{GraphProto, TypeProto, ValueInfoProto, type_proto};
use crate::{
    AttributeValue, DataType, Error, LoadContext, Operation, SparseTensor, Tensor, TensorDimension,
    non_empty, pairs_to_map,
};

/// ONNX type variant
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueType {
    Tensor {
        elem_type: DataType,
        /// `None` indicates unknown rank; `Some(vec![])` indicates a 0-D scalar.
        shape: Option<Vec<TensorDimension>>,
    },
    Sequence(Option<Box<TypeInfo>>),
    Map {
        key_type: DataType,
        value_type: Option<Box<TypeInfo>>,
    },
    Optional(Option<Box<TypeInfo>>),
    SparseTensor {
        elem_type: DataType,
        /// `None` indicates unknown rank; `Some(vec![])` indicates a 0-D scalar.
        shape: Option<Vec<TensorDimension>>,
    },
    Opaque {
        domain: Option<String>,
        name: Option<String>,
    },
}

/// ONNX type descriptor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeInfo {
    pub value: Option<ValueType>,
    pub denotation: Option<String>,
}

impl TypeInfo {
    pub(crate) fn from_proto(tp: TypeProto) -> Self {
        let value = tp.value.map(|v| match v {
            type_proto::Value::TensorType(t) => ValueType::Tensor {
                elem_type: DataType::from_onnx_type(t.elem_type.unwrap_or(0)),
                shape: t.shape.map(TensorDimension::from_shape_proto),
            },
            type_proto::Value::SequenceType(seq) => {
                ValueType::Sequence(seq.elem_type.map(|t| Box::new(TypeInfo::from_proto(*t))))
            }
            type_proto::Value::MapType(m) => ValueType::Map {
                key_type: DataType::from_onnx_type(m.key_type.unwrap_or(0)),
                value_type: m.value_type.map(|t| Box::new(TypeInfo::from_proto(*t))),
            },
            type_proto::Value::OptionalType(opt) => {
                ValueType::Optional(opt.elem_type.map(|t| Box::new(TypeInfo::from_proto(*t))))
            }
            type_proto::Value::SparseTensorType(st) => ValueType::SparseTensor {
                elem_type: DataType::from_onnx_type(st.elem_type.unwrap_or(0)),
                shape: st.shape.map(TensorDimension::from_shape_proto),
            },
            type_proto::Value::OpaqueType(op) => ValueType::Opaque {
                domain: non_empty(op.domain),
                name: non_empty(op.name),
            },
        });
        TypeInfo {
            value,
            denotation: non_empty(tp.denotation),
        }
    }
}

/// Named value descriptor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueInfo {
    pub name: Option<String>,
    pub value_type: Option<TypeInfo>,
    pub doc_string: Option<String>,
    pub metadata: HashMap<String, String>,
}

impl ValueInfo {
    pub(crate) fn from_proto(vi: ValueInfoProto) -> Self {
        ValueInfo {
            name: non_empty(vi.name),
            value_type: vi.r#type.map(TypeInfo::from_proto),
            doc_string: non_empty(vi.doc_string),
            metadata: pairs_to_map(vi.metadata_props),
        }
    }
}

/// Quantization annotation mapping a tensor to its scale and zero-point tensors
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorAnnotation {
    pub tensor_name: Option<String>,
    pub quant_parameter_tensor_names: HashMap<String, String>,
}

/// Represents a computational graph in an ONNX model
#[derive(Debug)]
pub struct Graph {
    name: Option<String>,
    tensors: HashMap<String, Tensor>,
    operations: Vec<Operation>,
    inputs: Vec<String>,
    outputs: Vec<String>,
    doc_string: Option<String>,
    metadata: HashMap<String, String>,
    sparse_initializers: Vec<SparseTensor>,
    quantization_annotations: Vec<TensorAnnotation>,
    value_infos: HashMap<String, ValueInfo>,
}

impl Graph {
    pub(crate) fn from_proto(graph: GraphProto, ctx: LoadContext<'_>) -> Result<Self, Error> {
        let mut tensors = HashMap::with_capacity(
            graph.initializer.len()
                + graph.value_info.len()
                + graph.input.len()
                + graph.output.len(),
        );
        let mut value_infos = HashMap::new();

        for init in graph.initializer {
            let tensor = Tensor::from_proto(init, ctx)?;
            let name = tensor
                .name()
                .ok_or(Error::MissingField("initialiser tensor name"))?
                .to_owned();
            tensors.insert(name, tensor);
        }

        let sparse_initializers = graph
            .sparse_initializer
            .into_iter()
            .map(|st| SparseTensor::from_proto(st, ctx))
            .collect::<Result<Vec<_>, Error>>()?;

        let sparse_names: HashSet<&str> = sparse_initializers
            .iter()
            .filter_map(SparseTensor::name)
            .collect();

        let mut inputs = Vec::with_capacity(graph.input.len());
        for mut input in graph.input {
            let name =
                non_empty(input.name.take()).ok_or(Error::MissingField("graph input name"))?;
            if !tensors.contains_key(&name) && !sparse_names.contains(name.as_str()) {
                inputs.push(name.clone());
            }
            register_value_info(name, input, &mut tensors, &mut value_infos);
        }

        let mut outputs = Vec::with_capacity(graph.output.len());
        for mut output in graph.output {
            let name =
                non_empty(output.name.take()).ok_or(Error::MissingField("graph output name"))?;
            outputs.push(name.clone());
            register_value_info(name, output, &mut tensors, &mut value_infos);
        }

        for mut vi in graph.value_info {
            if let Some(name) = non_empty(vi.name.take()) {
                register_value_info(name, vi, &mut tensors, &mut value_infos);
            }
        }

        let operations = graph
            .node
            .into_iter()
            .map(|n| Operation::from_proto(n, ctx))
            .collect::<Result<Vec<_>, Error>>()?;

        let quantization_annotations = graph
            .quantization_annotation
            .into_iter()
            .map(|ann| TensorAnnotation {
                tensor_name: non_empty(ann.tensor_name),
                quant_parameter_tensor_names: pairs_to_map(ann.quant_parameter_tensor_names),
            })
            .collect();

        Ok(Graph {
            name: non_empty(graph.name),
            tensors,
            operations,
            inputs,
            outputs,
            doc_string: non_empty(graph.doc_string),
            metadata: pairs_to_map(graph.metadata_props),
            sparse_initializers,
            quantization_annotations,
            value_infos,
        })
    }

    /// Reference to all tensors in this graph
    #[must_use]
    pub fn tensors(&self) -> &HashMap<String, Tensor> {
        &self.tensors
    }

    /// Mutable reference to all tensors in this graph.
    ///
    /// Allows removing, draining, or modifying tensors directly.
    pub fn tensors_mut(&mut self) -> &mut HashMap<String, Tensor> {
        &mut self.tensors
    }

    /// Get all operations in the graph
    #[must_use]
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }

    /// Mutable reference to all operations in the graph.
    ///
    /// Allows removing, draining, or modifying operations directly.
    pub fn operations_mut(&mut self) -> &mut Vec<Operation> {
        &mut self.operations
    }

    /// Get names of graph inputs
    #[must_use]
    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    /// Get names of graph outputs
    #[must_use]
    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }

    /// Get graph name, if specified
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Get documentation string, if specified
    #[must_use]
    pub fn doc_string(&self) -> Option<&str> {
        self.doc_string.as_deref()
    }

    /// Get custom metadata properties
    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Get sparse tensor initialisers
    #[must_use]
    pub fn sparse_initializers(&self) -> &[SparseTensor] {
        &self.sparse_initializers
    }

    /// Mutable reference to sparse tensor initialisers
    pub fn sparse_initializers_mut(&mut self) -> &mut Vec<SparseTensor> {
        &mut self.sparse_initializers
    }

    /// Get quantization annotations
    #[must_use]
    pub fn quantization_annotations(&self) -> &[TensorAnnotation] {
        &self.quantization_annotations
    }

    /// Get non-tensor value info entries (such as sequence, map, optional, sparse tensor, or opaque types)
    #[must_use]
    pub fn value_infos(&self) -> &HashMap<String, ValueInfo> {
        &self.value_infos
    }

    /// Get all operations of a specific type in this graph
    pub fn get_operations_by_type(&self, op_type: &str) -> impl Iterator<Item = &Operation> {
        self.operations
            .iter()
            .filter(move |&op| op.op_type() == op_type)
    }

    /// Get operation by name in this graph
    #[must_use]
    pub fn get_operation(&self, name: &str) -> Option<&Operation> {
        self.operations.iter().find(|op| op.name() == Some(name))
    }

    /// Get all operation types in this graph
    #[must_use]
    pub fn operation_types(&self) -> HashSet<&str> {
        self.operations.iter().map(Operation::op_type).collect()
    }

    /// Count operations by type in this graph
    #[must_use]
    pub fn count_operations_by_type(&self) -> HashMap<&str, usize> {
        let mut counts = HashMap::new();
        for op in &self.operations {
            *counts.entry(op.op_type()).or_insert(0) += 1;
        }
        counts
    }

    /// Get input tensors in this graph
    pub fn get_input_tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.inputs.iter().filter_map(|name| self.tensors.get(name))
    }

    /// Get output tensors in this graph
    pub fn get_output_tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.outputs
            .iter()
            .filter_map(|name| self.tensors.get(name))
    }

    /// Get tensors with data (initialisers/weights) in this graph
    pub fn get_weight_tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.tensors.values().filter(|&t| t.has_data())
    }

    /// Return operations in topological order using Kahn's algorithm.
    ///
    /// The returned vector contains references into `self.operations` and
    /// represents an order such that producers appear before their consumers.
    /// Operations are processed in FIFO order to preserve the graph's natural node ordering.
    ///
    /// # Errors
    ///
    /// If the graph contains cycles or there are unresolved dependencies,
    /// the function returns an [`Error::InvalidGraph`].
    pub fn topological_order(&self) -> Result<Vec<&Operation>, Error> {
        let op_count = self.operations.len();

        // map tensor name -> producer op index
        let mut producer = HashMap::with_capacity(op_count);
        for (idx, op) in self.operations.iter().enumerate() {
            for output in op.outputs() {
                if !output.is_empty() {
                    producer.insert(output.as_str(), idx);
                }
            }
        }

        // build consumer lists and in-degree counts
        let mut consumers = vec![Vec::new(); op_count];
        let mut indegree = vec![0; op_count];

        for (idx, op) in self.operations.iter().enumerate() {
            for input in op.inputs() {
                if !input.is_empty()
                    && let Some(&prod_idx) = producer.get(input.as_str())
                {
                    indegree[idx] += 1;
                    consumers[prod_idx].push(idx);
                }
            }
        }

        // start with ops that have indegree 0 in FIFO order
        let mut queue: VecDeque<usize> = indegree
            .iter()
            .enumerate()
            .filter_map(|(idx, &d)| (d == 0).then_some(idx))
            .collect();

        let mut ordered = Vec::with_capacity(op_count);

        while let Some(idx) = queue.pop_front() {
            ordered.push(&self.operations[idx]);
            for &cidx in &consumers[idx] {
                indegree[cidx] -= 1;
                if indegree[cidx] == 0 {
                    queue.push_back(cidx);
                }
            }
        }

        if ordered.len() == op_count {
            Ok(ordered)
        } else {
            Err(Error::InvalidGraph)
        }
    }

    fn format_recursive(
        &self,
        f: &mut std::fmt::Formatter<'_>,
        indent_level: usize,
    ) -> std::fmt::Result {
        let indent = "  ".repeat(indent_level);
        let weight_count = self.get_weight_tensors().count();
        let op_counts = self.count_operations_by_type();

        writeln!(f, "{indent}ONNX Graph: {:?}", self.name)?;
        writeln!(
            f,
            "{indent}Inputs: {} | Outputs: {} | Operations: {} | Tensors: {}",
            self.inputs.len(),
            self.outputs.len(),
            self.operations.len(),
            self.tensors.len()
        )?;

        writeln!(f, "{indent}Operation types: {op_counts:?}")?;
        writeln!(f, "{indent}Weight tensors: {weight_count}")?;
        writeln!(f, "{indent}Input Names: {:?}", self.inputs)?;
        writeln!(f, "{indent}Output Names: {:?}", self.outputs)?;

        writeln!(f, "\n{indent}Tensors ({}):", self.tensors.len())?;
        for (name, tensor) in &self.tensors {
            let role = if self.inputs.contains(name) {
                ", input"
            } else if self.outputs.contains(name) {
                ", output"
            } else {
                ""
            };
            let status = if tensor.has_data() { "data" } else { "no data" };
            writeln!(
                f,
                "{indent}  {name}: {:?} ({:?}) [{status}{role}]",
                tensor.shape(),
                tensor.data_type()
            )?;
        }

        writeln!(f, "\n{indent}Operations ({}):", self.operations.len())?;
        for (op_type, count) in &op_counts {
            writeln!(f, "{indent}  {op_type}: {count} operations")?;
        }

        writeln!(f, "\n{indent}Operation Details:")?;
        for op in &self.operations {
            writeln!(
                f,
                "{indent}  {:?} ({}): {} -> {}",
                op.name(),
                op.op_type(),
                op.inputs().join(", "),
                op.outputs().join(", ")
            )?;

            if !op.attributes().is_empty() {
                writeln!(f, "{indent}    Attributes: {:?}", op.attributes().keys())?;

                for (attr_name, attr_val) in op.attributes() {
                    match attr_val {
                        AttributeValue::Graph(subgraph) => {
                            writeln!(f, "{indent}      {attr_name} (Subgraph):")?;
                            subgraph.format_recursive(f, indent_level + 4)?;
                        }
                        AttributeValue::Graphs(subgraphs) => {
                            writeln!(
                                f,
                                "{indent}      {attr_name} ({} subgraphs):",
                                subgraphs.len()
                            )?;
                            for (sub_idx, subgraph) in subgraphs.iter().enumerate() {
                                writeln!(f, "{indent}        [{sub_idx}]:")?;
                                subgraph.format_recursive(f, indent_level + 6)?;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.format_recursive(f, 0)
    }
}

fn register_value_info(
    name: String,
    vi: ValueInfoProto,
    tensors: &mut HashMap<String, Tensor>,
    non_tensor_infos: &mut HashMap<String, ValueInfo>,
) {
    let doc_string = non_empty(vi.doc_string);
    let metadata = pairs_to_map(vi.metadata_props);
    let (raw_value, denotation) = match vi.r#type {
        Some(tp) => (tp.value, non_empty(tp.denotation)),
        None => (None, None),
    };

    let value_type = match raw_value {
        Some(type_proto::Value::TensorType(tensor_type)) => {
            match tensors.entry(name) {
                Entry::Vacant(entry) => {
                    let tensor_name = entry.key().clone();
                    entry.insert(Tensor::from_value_info(
                        tensor_name,
                        tensor_type,
                        denotation,
                        doc_string,
                        metadata,
                    ));
                }
                Entry::Occupied(mut entry) => {
                    let dimensions = tensor_type.shape.map(TensorDimension::from_shape_proto);
                    entry
                        .get_mut()
                        .merge_value_info(doc_string, metadata, dimensions, denotation);
                }
            }
            return;
        }
        None => {
            if let Some(tensor) = tensors.get_mut(&name) {
                tensor.merge_value_info(doc_string, metadata, None, denotation);
                return;
            }
            denotation.map(|d| TypeInfo {
                value: None,
                denotation: Some(d),
            })
        }
        Some(other) => Some(TypeInfo::from_proto(TypeProto {
            value: Some(other),
            denotation,
        })),
    };

    if value_type.is_none() && doc_string.is_none() && metadata.is_empty() {
        return;
    }
    if let Entry::Vacant(entry) = non_tensor_infos.entry(name) {
        let vi_name = entry.key().clone();
        entry.insert(ValueInfo {
            name: Some(vi_name),
            value_type,
            doc_string,
            metadata,
        });
    }
}
