use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?).join("proto");
    println!("cargo:rerun-if-changed={}", spec.display());
    prost_build::Config::new()
        .bytes([".rlmesh.spaces.v1.SpaceValue.leaves"])
        .compile_protos(
            &[
                spec.join("rlmesh/core/v1/env_contract.proto"),
                spec.join("rlmesh/env/v1/interaction.proto"),
                spec.join("rlmesh/spaces/v1/meta.proto"),
                spec.join("rlmesh/spaces/v1/spaces.proto"),
                spec.join("rlmesh/spaces/v1/types.proto"),
                spec.join("rlmesh/spaces/v1/value.proto"),
            ],
            &[spec],
        )?;
    Ok(())
}
