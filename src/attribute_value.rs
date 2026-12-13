pub use crate::onnx_generated::attribute_proto::AttributeType;

use std::collections::HashMap;

use crate::onnx_generated::AttributeProto;
use crate::{Error, Graph, LoadContext, SparseTensor, Tensor, TypeInfo, non_empty};

/// ONNX attribute values
#[derive(Debug)]
pub enum AttributeValue {
    Undefined,
    Float(f32),
    Int(i64),
    String(Vec<u8>),
    Tensor(Box<Tensor>),
    Graph(Box<Graph>),
    SparseTensor(Box<SparseTensor>),
    TypeProto(Box<TypeInfo>),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<Vec<u8>>),
    Tensors(Vec<Tensor>),
    Graphs(Vec<Graph>),
    SparseTensors(Vec<SparseTensor>),
    TypeProtos(Vec<TypeInfo>),
    /// Reference to an attribute in the enclosing function
    Ref {
        attr_name: String,
        attr_type: AttributeType,
    },
}

pub(crate) type AttributeMaps = (HashMap<String, AttributeValue>, HashMap<String, String>);

impl AttributeValue {
    pub(crate) fn map_from_protos(
        attrs: Vec<AttributeProto>,
        ctx: LoadContext<'_>,
    ) -> Result<AttributeMaps, Error> {
        let mut values = HashMap::with_capacity(attrs.len());
        let mut docs = HashMap::new();
        for attr in attrs {
            let (name, val, doc) = Self::from_proto(attr, ctx)?;
            if let Some(doc) = doc {
                docs.insert(name.clone(), doc);
            }
            values.insert(name, val);
        }
        Ok((values, docs))
    }

    fn from_proto(
        attr: AttributeProto,
        ctx: LoadContext<'_>,
    ) -> Result<(String, Self, Option<String>), Error> {
        let name = non_empty(attr.name).ok_or(Error::MissingField("attribute name"))?;
        let doc_string = non_empty(attr.doc_string);

        if let Some(ref_name) = non_empty(attr.ref_attr_name) {
            let attr_type = match attr.r#type {
                Some(rt) => {
                    AttributeType::try_from(rt).map_err(|_| Error::UnsupportedAttributeType(rt))?
                }
                None => AttributeType::Undefined,
            };
            return Ok((
                name,
                AttributeValue::Ref {
                    attr_name: ref_name,
                    attr_type,
                },
                doc_string,
            ));
        }

        let raw_type = attr.r#type.ok_or(Error::MissingField("attribute type"))?;
        let attr_type = AttributeType::try_from(raw_type)
            .map_err(|_| Error::UnsupportedAttributeType(raw_type))?;

        let value = match attr_type {
            AttributeType::Undefined => AttributeValue::Undefined,
            AttributeType::Float => AttributeValue::Float(attr.f.unwrap_or(0.0)),
            AttributeType::Int => AttributeValue::Int(attr.i.unwrap_or(0)),
            AttributeType::String => AttributeValue::String(attr.s.unwrap_or_default()),
            AttributeType::Tensor => {
                let t = attr.t.ok_or(Error::MissingField("tensor attribute data"))?;
                AttributeValue::Tensor(Box::new(Tensor::from_proto(t, ctx)?))
            }
            AttributeType::Graph => {
                let g = attr.g.ok_or(Error::MissingField("graph attribute data"))?;
                AttributeValue::Graph(Box::new(Graph::from_proto(g, ctx)?))
            }
            AttributeType::SparseTensor => {
                let st = attr
                    .sparse_tensor
                    .ok_or(Error::MissingField("sparse tensor attribute data"))?;
                AttributeValue::SparseTensor(Box::new(SparseTensor::from_proto(st, ctx)?))
            }
            AttributeType::TypeProto => {
                let tp = attr
                    .tp
                    .ok_or(Error::MissingField("type proto attribute data"))?;
                AttributeValue::TypeProto(Box::new(TypeInfo::from_proto(tp)))
            }
            AttributeType::Floats => AttributeValue::Floats(attr.floats),
            AttributeType::Ints => AttributeValue::Ints(attr.ints),
            AttributeType::Strings => AttributeValue::Strings(attr.strings),
            AttributeType::Tensors => AttributeValue::Tensors(
                attr.tensors
                    .into_iter()
                    .map(|t| Tensor::from_proto(t, ctx))
                    .collect::<Result<Vec<_>, Error>>()?,
            ),
            AttributeType::Graphs => AttributeValue::Graphs(
                attr.graphs
                    .into_iter()
                    .map(|g| Graph::from_proto(g, ctx))
                    .collect::<Result<Vec<_>, Error>>()?,
            ),
            AttributeType::SparseTensors => AttributeValue::SparseTensors(
                attr.sparse_tensors
                    .into_iter()
                    .map(|st| SparseTensor::from_proto(st, ctx))
                    .collect::<Result<Vec<_>, Error>>()?,
            ),
            AttributeType::TypeProtos => AttributeValue::TypeProtos(
                attr.type_protos
                    .into_iter()
                    .map(TypeInfo::from_proto)
                    .collect(),
            ),
        };

        Ok((name, value, doc_string))
    }

    /// Get string value as a validated UTF-8 `&str`.
    ///
    /// The returned `&str` borrows directly from the underlying buffer with no copy.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingField`] if the variant is not `String`, or [`Error::Utf8`]
    /// if the bytes are not valid UTF-8.
    pub fn as_string_validated(&self) -> Result<&str, Error> {
        match self {
            AttributeValue::String(s) => Ok(std::str::from_utf8(s)?),
            _ => Err(Error::MissingField("string attribute")),
        }
    }

    /// Get string array value as validated `&str` entries.
    ///
    /// Each `&str` borrows directly from the underlying buffer with no copy,
    /// but the returned `Vec<&str>` is a new allocation for the pointer array.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingField`] if the variant is not `Strings`, or [`Error::Utf8`]
    /// if any entry is not valid UTF-8.
    pub fn as_strings_validated(&self) -> Result<Vec<&str>, Error> {
        match self {
            AttributeValue::Strings(strings) => strings
                .iter()
                .map(|s| Ok(std::str::from_utf8(s)?))
                .collect(),
            _ => Err(Error::MissingField("strings attribute")),
        }
    }
}
