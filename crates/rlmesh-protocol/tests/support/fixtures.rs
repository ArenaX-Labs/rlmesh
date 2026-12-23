use rlmesh_protocol::wire::{ChannelId, PartSpec};

macro_rules! by_name {
    ($dir:literal: $($name:literal),* $(,)?) => {
        |name: &str| -> &'static str {
            match name {
                $($name => include_str!(concat!("../fixtures/", $dir, "/", $name, ".json")),)*
                _ => panic!("no fixture {}/{name}.json", $dir),
            }
        }
    };
}

pub fn robot_json(name: &str) -> &'static str {
    by_name!("robots": "aloha2", "aloha2_no_cam_low", "eye", "fixed_cam", "g1", "go2", "lamp",
        "libero", "libero_joint_only", "skull", "ur10e", "ur10e_rtde", "ur10e_sim")(name)
}

pub fn controller_json(name: &str) -> &'static str {
    by_name!("controllers": "dex_grasp", "eyeball_tracker", "force_controller",
        "force_controller_20hz", "haptic_operator", "lamp_keeper", "loco_go2",
        "loco_go2_no_rotation", "my_vla", "pi05_libero", "pi0_aloha", "pi0_single", "planner_2hz",
        "vla_20hz")(name)
}

pub fn number_channels(parts: &mut [PartSpec]) {
    let mut next = 0;
    for part in parts {
        next += 1;
        part.channel = ChannelId(next);
        if part.command.is_some() {
            next += 1;
            part.applied_channel = Some(ChannelId(next));
        }
    }
}
