use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use prost::Message;
use prost::bytes::Bytes;

use crate::external_data::ExternalDataLoader;
use crate::file_span::FileSource;
use crate::onnx_generated::{FunctionProto, ModelProto, OperatorSetIdProto, TrainingInfoProto};
use crate::{
    AttributeValue, Error, Graph, LoadContext, Operation, ValueInfo, non_empty, pairs_to_map,
};

/// Multi-device configuration on a model
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceConfiguration {
    pub name: Option<String>,
    pub num_devices: Option<i32>,
    pub devices: Vec<String>,
}

/// Training initialization and update graphs
#[derive(Debug)]
pub struct TrainingInfo {
    pub initialization: Option<Graph>,
    pub algorithm: Option<Graph>,
    pub initialization_binding: HashMap<String, String>,
    pub update_binding: HashMap<String, String>,
}

/// Model-local function definition
#[derive(Debug)]
pub struct Function {
    pub name: Option<String>,
    pub domain: Option<String>,
    pub overload: Option<String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// Required attribute names (without default values)
    pub attributes: Vec<String>,
    /// Attributes with default values
    pub attribute_protos: HashMap<String, AttributeValue>,
    pub attribute_docs: HashMap<String, String>,
    pub operations: Vec<Operation>,
    pub doc_string: Option<String>,
    pub opsets: HashMap<String, i64>,
    pub value_infos: Vec<ValueInfo>,
    pub metadata: HashMap<String, String>,
}

/// Main ONNX model container
#[derive(Debug)]
#[allow(clippy::struct_field_names)]
pub struct Model {
    graph: Graph,
    ir_version: i64,
    producer_name: Option<String>,
    producer_version: Option<String>,
    domain: Option<String>,
    model_version: Option<i64>,
    doc_string: Option<String>,
    metadata: HashMap<String, String>,
    opsets: HashMap<String, i64>,
    training_info: Vec<TrainingInfo>,
    functions: Vec<Function>,
    configurations: Vec<DeviceConfiguration>,
}

impl Model {
    /// Load an ONNX model from a file path.
    ///
    /// Tensor payloads are stored as file byte offsets rather than kept in memory, so weights can
    /// be loaded on demand with [`crate::Tensor::data`] or streamed directly with
    /// [`crate::Tensor::read_range`].
    ///
    /// The parent directory of `path` is used to resolve external data files.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if opening or reading `path` fails, [`Error::Decode`] if
    /// protobuf decoding fails, or [`Error::MissingField`] / [`Error::ParseInt`] /
    /// [`Error::UnsupportedAttributeType`] if required model metadata or attributes are invalid.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let file_source = FileSource::new(file, &mmap);
        let bytes = Bytes::from_owner(mmap);

        let model_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok());

        Self::decode_model(bytes, model_dir, Some(&file_source))
    }

    /// Load ONNX model from byte buffer (e.g., `&[u8]`, `Vec<u8>`, `&'static [u8]`).
    ///
    /// Use [`Model::load_from_bytes_with_path`] if the model references external data files.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Decode`] if protobuf decoding fails, [`Error::ExternalDataRequiresPath`]
    /// if the model references external tensor files, or [`Error::MissingField`] /
    /// [`Error::ParseInt`] / [`Error::UnsupportedAttributeType`] if model fields are invalid.
    pub fn load_from_bytes(data: impl AsRef<[u8]>) -> Result<Self, Error> {
        Self::decode_model(data.as_ref(), None, None)
    }

    /// Load ONNX model from byte buffer (e.g., `&[u8]`, `Vec<u8>`, `&'static [u8]`)
    /// with a directory path for resolving external data files.
    ///
    /// Note: `path` must be the folder/directory containing the external data files, not a file path.
    /// Use [`Model::load_from_bytes`] if the model contains no external data files.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Decode`] if protobuf decoding fails, or [`Error::MissingField`] /
    /// [`Error::ParseInt`] / [`Error::UnsupportedAttributeType`] if model fields are invalid.
    pub fn load_from_bytes_with_path<P: AsRef<Path>>(
        data: impl AsRef<[u8]>,
        path: P,
    ) -> Result<Self, Error> {
        Self::decode_model(data.as_ref(), Some(path.as_ref().to_path_buf()), None)
    }

    fn decode_model<B: prost::bytes::Buf>(
        data: B,
        model_dir: Option<PathBuf>,
        file_source: Option<&FileSource>,
    ) -> Result<Self, Error> {
        let model = ModelProto::decode(data)?;
        let graph = model.graph.ok_or(Error::MissingField("model graph"))?;
        let ir_version = model
            .ir_version
            .ok_or(Error::MissingField("model ir_version"))?;

        let external = model_dir.map(|dir| Arc::new(ExternalDataLoader::new(dir)));
        let ctx = LoadContext {
            external: external.as_ref(),
            file: file_source,
        };

        let opsets = opsets_from_proto(model.opset_import)?;

        let training_info = model
            .training_info
            .into_iter()
            .map(|ti| training_info_from_proto(ti, ctx))
            .collect::<Result<Vec<_>, Error>>()?;

        let functions = model
            .functions
            .into_iter()
            .map(|f| function_from_proto(f, ctx))
            .collect::<Result<Vec<_>, Error>>()?;

        let configurations = model
            .configuration
            .into_iter()
            .map(|cfg| DeviceConfiguration {
                name: non_empty(cfg.name),
                num_devices: cfg.num_devices,
                devices: cfg.device,
            })
            .collect();

        Ok(Model {
            graph: Graph::from_proto(graph, ctx)?,
            ir_version,
            producer_name: non_empty(model.producer_name),
            producer_version: non_empty(model.producer_version),
            domain: non_empty(model.domain),
            model_version: model.model_version,
            doc_string: non_empty(model.doc_string),
            metadata: pairs_to_map(model.metadata_props),
            opsets,
            training_info,
            functions,
            configurations,
        })
    }

    /// Reference to the root graph of the model
    #[must_use]
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Mutable reference to the root graph of the model
    pub fn graph_mut(&mut self) -> &mut Graph {
        &mut self.graph
    }

    /// Consume the model and return the root graph
    #[must_use]
    pub fn into_graph(self) -> Graph {
        self.graph
    }

    /// Get IR version
    #[must_use]
    pub fn ir_version(&self) -> i64 {
        self.ir_version
    }

    /// Get producer name
    #[must_use]
    pub fn producer_name(&self) -> Option<&str> {
        self.producer_name.as_deref()
    }

    /// Get producer version
    #[must_use]
    pub fn producer_version(&self) -> Option<&str> {
        self.producer_version.as_deref()
    }

    /// Get model domain
    #[must_use]
    pub fn domain(&self) -> Option<&str> {
        self.domain.as_deref()
    }

    /// Get model version
    #[must_use]
    pub fn model_version(&self) -> Option<i64> {
        self.model_version
    }

    /// Get documentation string
    #[must_use]
    pub fn doc_string(&self) -> Option<&str> {
        self.doc_string.as_deref()
    }

    /// Get custom metadata properties
    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Get operator set imports (domain -> version)
    #[must_use]
    pub fn opsets(&self) -> &HashMap<String, i64> {
        &self.opsets
    }

    /// Get the imported opset version for the default ONNX domain ("")
    #[must_use]
    pub fn default_opset_version(&self) -> Option<i64> {
        self.opsets.get("").copied()
    }

    /// Get training information entries
    #[must_use]
    pub fn training_info(&self) -> &[TrainingInfo] {
        &self.training_info
    }

    /// Mutable reference to training information entries
    pub fn training_info_mut(&mut self) -> &mut Vec<TrainingInfo> {
        &mut self.training_info
    }

    /// Get model-local function definitions
    #[must_use]
    pub fn functions(&self) -> &[Function] {
        &self.functions
    }

    /// Mutable reference to model-local function definitions
    pub fn functions_mut(&mut self) -> &mut Vec<Function> {
        &mut self.functions
    }

    /// Get multi-device configurations
    #[must_use]
    pub fn configurations(&self) -> &[DeviceConfiguration] {
        &self.configurations
    }
}

impl std::fmt::Display for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "ONNX Model Information:")?;
        writeln!(f, "IR Version: {}", self.ir_version)?;
        writeln!(f, "Producer Name: {:?}", self.producer_name)?;
        writeln!(f, "Producer Version: {:?}", self.producer_version)?;
        writeln!(f, "Domain: {:?}", self.domain)?;
        writeln!(f, "Model Version: {:?}", self.model_version)?;
        writeln!(f, "Description: {:?}", self.doc_string)?;
        writeln!(f, "Metadata: {:?}", self.metadata)?;
        writeln!(f, "Opsets: {:?}", self.opsets)?;

        writeln!(f, "\nRoot Graph & Subgraph Details:")?;
        write!(f, "{}", self.graph)
    }
}

fn opsets_from_proto(imports: Vec<OperatorSetIdProto>) -> Result<HashMap<String, i64>, Error> {
    let mut opsets = HashMap::with_capacity(imports.len());
    for opset in imports {
        let version = opset.version.ok_or(Error::MissingField("opset version"))?;
        opsets.insert(opset.domain.unwrap_or_default(), version);
    }
    Ok(opsets)
}

fn training_info_from_proto(
    info: TrainingInfoProto,
    ctx: LoadContext<'_>,
) -> Result<TrainingInfo, Error> {
    Ok(TrainingInfo {
        initialization: info
            .initialization
            .map(|g| Graph::from_proto(g, ctx))
            .transpose()?,
        algorithm: info
            .algorithm
            .map(|g| Graph::from_proto(g, ctx))
            .transpose()?,
        initialization_binding: pairs_to_map(info.initialization_binding),
        update_binding: pairs_to_map(info.update_binding),
    })
}

fn function_from_proto(func: FunctionProto, ctx: LoadContext<'_>) -> Result<Function, Error> {
    let (attribute_protos, attribute_docs) =
        AttributeValue::map_from_protos(func.attribute_proto, ctx)?;

    let operations = func
        .node
        .into_iter()
        .map(|n| Operation::from_proto(n, ctx))
        .collect::<Result<Vec<_>, Error>>()?;

    Ok(Function {
        name: non_empty(func.name),
        domain: non_empty(func.domain),
        overload: non_empty(func.overload),
        inputs: func.input,
        outputs: func.output,
        attributes: func.attribute,
        attribute_protos,
        attribute_docs,
        operations,
        doc_string: non_empty(func.doc_string),
        opsets: opsets_from_proto(func.opset_import)?,
        value_infos: func
            .value_info
            .into_iter()
            .map(ValueInfo::from_proto)
            .collect(),
        metadata: pairs_to_map(func.metadata_props),
    })
}
