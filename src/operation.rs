use std::collections::HashMap;

use crate::onnx_generated::{NodeDeviceConfigurationProto, NodeProto, simple_sharded_dim_proto};
use crate::{AttributeValue, DimensionValue, Error, LoadContext, non_empty, pairs_to_map};

/// Multi-device sharding and pipeline configuration on an operation
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeDeviceConfiguration {
    pub configuration_id: Option<String>,
    pub sharding_specs: Vec<ShardingSpec>,
    pub pipeline_stage: Option<i32>,
}

/// Tensor sharding specification
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardingSpec {
    pub tensor_name: Option<String>,
    pub devices: Vec<i64>,
    pub index_to_device_group_map: HashMap<i64, Vec<i64>>,
    pub sharded_dims: Vec<ShardedDim>,
}

/// Per-axis sharding descriptor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardedDim {
    pub axis: Option<i64>,
    pub simple_sharding: Vec<SimpleShardedDim>,
}

/// Simple axis sharding descriptor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimpleShardedDim {
    pub dim: Option<DimensionValue>,
    pub num_shards: Option<i64>,
}

/// An ONNX operation/node in the computational graph
#[derive(Debug)]
pub struct Operation {
    name: Option<String>,
    op_type: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attributes: HashMap<String, AttributeValue>,
    domain: Option<String>,
    overload: Option<String>,
    doc_string: Option<String>,
    metadata: HashMap<String, String>,
    device_configurations: Vec<NodeDeviceConfiguration>,
    attribute_docs: HashMap<String, String>,
}

impl Operation {
    pub(crate) fn from_proto(node: NodeProto, ctx: LoadContext<'_>) -> Result<Self, Error> {
        let op_type = non_empty(node.op_type).ok_or(Error::MissingField("node op_type"))?;
        let (attributes, attribute_docs) = AttributeValue::map_from_protos(node.attribute, ctx)?;

        Ok(Operation {
            name: non_empty(node.name),
            op_type,
            inputs: node.input,
            outputs: node.output,
            attributes,
            domain: non_empty(node.domain),
            overload: non_empty(node.overload),
            doc_string: non_empty(node.doc_string),
            metadata: pairs_to_map(node.metadata_props),
            device_configurations: node
                .device_configurations
                .into_iter()
                .map(node_device_config_from_proto)
                .collect(),
            attribute_docs,
        })
    }

    /// Operation name
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Operation type (e.g., "Conv", "Relu")
    #[must_use]
    pub fn op_type(&self) -> &str {
        &self.op_type
    }

    /// Operator domain, if specified
    #[must_use]
    pub fn domain(&self) -> Option<&str> {
        self.domain.as_deref()
    }

    /// Function overload identifier, if specified
    #[must_use]
    pub fn overload(&self) -> Option<&str> {
        self.overload.as_deref()
    }

    /// Documentation string, if specified
    #[must_use]
    pub fn doc_string(&self) -> Option<&str> {
        self.doc_string.as_deref()
    }

    /// Custom metadata properties
    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Multi-device sharding and pipeline configurations
    #[must_use]
    pub fn device_configurations(&self) -> &[NodeDeviceConfiguration] {
        &self.device_configurations
    }

    /// Documentation strings attached to named attributes
    #[must_use]
    pub fn attribute_docs(&self) -> &HashMap<String, String> {
        &self.attribute_docs
    }

    /// Input tensor names
    #[must_use]
    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    /// Output tensor names
    #[must_use]
    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }

    /// Reference to all attributes
    #[must_use]
    pub fn attributes(&self) -> &HashMap<String, AttributeValue> {
        &self.attributes
    }

    /// Mutable reference to all attributes.
    ///
    /// Allows removing, draining, or modifying attributes directly.
    pub fn attributes_mut(&mut self) -> &mut HashMap<String, AttributeValue> {
        &mut self.attributes
    }
}

fn node_device_config_from_proto(cfg: NodeDeviceConfigurationProto) -> NodeDeviceConfiguration {
    NodeDeviceConfiguration {
        configuration_id: non_empty(cfg.configuration_id),
        pipeline_stage: cfg.pipeline_stage,
        sharding_specs: cfg
            .sharding_spec
            .into_iter()
            .map(|spec| ShardingSpec {
                tensor_name: non_empty(spec.tensor_name),
                devices: spec.device,
                index_to_device_group_map: spec
                    .index_to_device_group_map
                    .into_iter()
                    .filter_map(|e| e.key.map(|k| (k, e.value)))
                    .collect(),
                sharded_dims: spec
                    .sharded_dim
                    .into_iter()
                    .map(|sd| ShardedDim {
                        axis: sd.axis,
                        simple_sharding: sd
                            .simple_sharding
                            .into_iter()
                            .map(|s| SimpleShardedDim {
                                dim: s.dim.map(|d| match d {
                                    simple_sharded_dim_proto::Dim::DimValue(v) => {
                                        DimensionValue::Value(v)
                                    }
                                    simple_sharded_dim_proto::Dim::DimParam(p) => {
                                        DimensionValue::Param(p)
                                    }
                                }),
                                num_shards: s.num_shards,
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
    }
}
