namespace RLMesh.Adapters;

/// <summary>The roles models look for. Any other text is a role of your own, which only a model that names it finds.</summary>
public static class Roles
{
    public const string ImagePrimary = "image/primary";
    public const string ImageSecondary = "image/secondary";
    public const string Instruction = "text/instruction";
    public const string JointPos = "proprio/joint_pos";
    public const string JointVel = "proprio/joint_vel";
    public const string ActionJointPos = "action/joint_pos";
    public const string ActionJointVel = "action/joint_vel";
    public const string ImageWrist = "image/wrist";
    public const string EefPos = "proprio/eef_pos";
    public const string EefRot = "proprio/eef_rot";
    public const string GripperPos = "proprio/gripper";
    public const string EefWrench = "proprio/eef_wrench";
    public const string ActionDeltaPos = "action/delta_eef_pos";
    public const string ActionDeltaRot = "action/delta_eef_rot";
    public const string ActionGripper = "action/gripper";
    public const string ActionEefPos = "action/eef_pos";
    public const string ActionEefRot = "action/eef_rot";
    public const string BaseAngVel = "proprio/base_ang_vel";
    public const string BaseRot = "proprio/base_rot";
    public const string CommandBaseVel = "command/base_vel";
}

/// <summary>Names for the parts of a body, for a role that repeats, such as two arms with a gripper each.</summary>
public static class Parts
{
    public const string LeftArm = "left_arm";
    public const string RightArm = "right_arm";
    public const string Head = "head";
    public const string Torso = "torso";
    public const string Base = "base";
    public const string LeftLeg = "left_leg";
    public const string RightLeg = "right_leg";
}
