//! The step loop's driver data types, generated from this crate's `.proto` files.

pub mod core {
    pub mod v1 {
        include!(concat!(env!("OUT_DIR"), "/rlmesh.core.v1.rs"));
    }
}

pub mod env {
    pub mod v1 {
        include!(concat!(env!("OUT_DIR"), "/rlmesh.env.v1.rs"));
    }
}

pub mod spaces {
    pub mod v1 {
        include!(concat!(env!("OUT_DIR"), "/rlmesh.spaces.v1.rs"));
    }
}
