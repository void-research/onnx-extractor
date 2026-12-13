use std::{env, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=proto/onnx.proto");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let repo_proto = manifest_dir.join("proto").join("onnx.proto");

    // Only `TensorProto.raw_data` uses `Bytes` so `load_from_file` can extract byte offsets
    // from the temporary mmap without touching weight pages, while attributes and other
    // fields decode directly into independent `Vec<u8>`s and never pin the mmap.
    prost_build::Config::new()
        .bytes([".onnx.TensorProto.raw_data"])
        .compile_protos(&[&repo_proto], &[&manifest_dir])?;

    Ok(())
}
