#include <cassert>
#include <rlmesh.hpp>
#include <span>

#include "../../crates/rlmesh-capi/tests/authored_json.h"

namespace {
struct Any {
  template <class T>
  operator T() const;
};
template <class C, class... Fields>
constexpr size_t field_count(Fields... fields) {
  if constexpr (requires { C{fields..., Any{}}; })
    return field_count<C>(fields..., Any{});
  else
    return sizeof...(fields);
}
// A field added to a C struct changes its count: give the C++ struct the field too.
static_assert(field_count<RLMeshImageTag>() == 6);
static_assert(field_count<RLMeshStateTag>() == 11);
static_assert(field_count<RLMeshField>() == 12);
static_assert(field_count<RLMeshSplit>() == 3);
static_assert(field_count<RLMeshTextTag>() == 3);
static_assert(field_count<RLMeshImage>() == 31);
static_assert(field_count<RLMeshStatePart>() == 34);
static_assert(field_count<RLMeshState>() == 9);
static_assert(field_count<RLMeshText>() == 5);
static_assert(field_count<RLMeshCustom>() == 3);
static_assert(field_count<RLMeshActuator>() == 26);
static_assert(field_count<RLMeshEnvTagsDesc>() == 4);
static_assert(field_count<RLMeshModelSpecDesc>() == 12);

void every_field_reaches_the_declaration() {
  using namespace rlmesh::adapters;
  const EnvTags tags(
      {{"camera", ImageTag{.role = IMAGE_PRIMARY,
                           .part = "head",
                           .layout = ImageLayout::Chw,
                           .upside_down = true}},
       {"arm", ObsNode::Tuple{StateTag{.role = EEF_ROT,
                                       .encoding = RotationEncoding::AxisAngle,
                                       .frame = Frame::Tool,
                                       .range = Range{-3, 3},
                                       .part = "arm",
                                       .provenance = Provenance::Estimated,
                                       .polarity = Polarity::Open,
                                       .labels = {"x", "y", "z"}},
                              TextTag{.role = INSTRUCTION}}},
       {"flat", Split{.fields = {{.dim = 2},
                                 {.role = EEF_ROT,
                                  .dim = 4,
                                  .encoding = RotationEncoding::QuatWxyz,
                                  .frame = Frame::World,
                                  .range = Range{0, 1},
                                  .part = "base",
                                  .provenance = Provenance::Privileged,
                                  .polarity = Polarity::Close,
                                  .labels = {"a", "b", "c", "d"}}}}}},
      {.components =
           {{.role = ACTION_DELTA_ROT,
             .dim = 3,
             .encoding = RotationEncoding::AxisAngle,
             .frame = Frame::RobotBase,
             .range = Range{-1, 1},
             .part = "arm",
             .reference = Reference::Target,
             .unit = 0.05,
             .scale = 2,
             .offset = 0,
             .labels = {"x", "y", "z"}},
            {.role = ACTION_GRIPPER,
             .dim = 1,
             .range = Range{0, 1},
             .polarity = Polarity::Close,
             .binary = true,
             .invert = true,
             .clip = true,
             .optional = true,
             .fill = 1,
             .threshold = 0.5},
            {.role = ACTION_JOINT_POS, .dim = 2, .axis_scale = {1, 2}, .axis_offset = {0, 1}}},
       .clip = Range{-1, 1}});
  assert(tags == EnvTags::from_json(TAGS_JSON));

  const ModelSpec spec(
      {{"image", Image{.role = IMAGE_PRIMARY,
                       .part = "head",
                       .height = 224,
                       .width = 200,
                       .fit = {FitMode::Pad, FitMode::Crop},
                       .layout = ImageLayout::Chw,
                       .dtype = rlmesh::DType::Float32,
                       .normalize = Range{-1, 1},
                       .resample = Resample::Lanczos3Aa,
                       .render = {256, 320},
                       .channel_order = ChannelOrder::Bgr,
                       .channels = 3,
                       .lead_dims = 1,
                       .upside_down = true,
                       .allow_upscale = true,
                       .optional = true,
                       .fill = uint8_t{0},
                       .stack = 2,
                       .stack_pad = StackPad::Black,
                       .offsets = {-4, 0},
                       .crop = 0.9,
                       .crop_mode = CropMode::Slice,
                       .jpeg_quality = 95}},
       {"state",
        State{.components = {{.role = EEF_ROT,
                              .dim = 3,
                              .encoding = {RotationEncoding::Rot6d, RotationEncoding::AxisAngle},
                              .frame = Frame::World,
                              .range = Range{-1, 1},
                              .part = "arm",
                              .provenance = {Provenance::Sensed, Provenance::Estimated},
                              .optional = true,
                              .fill = 0.5,
                              .scale = 2,
                              .offset = 0,
                              .post_rotate = Rotation{RotationEncoding::QuatXyzw, {0, 0, 0, 1}}},
                             {.role = GRIPPER_POS, .polarity = Polarity::Open, .index = 0u},
                             {.role = JOINT_POS,
                              .dim = 2,
                              .axis_scale = {1, 2},
                              .axis_offset = {0, 1},
                              .labels = {"a", "b"}},
                             {.role = ACTION_GRIPPER, .source = PartSource::Action},
                             {.dim = 2, .fill = 1}},
              .pad_to = 32,
              .dtype = rlmesh::DType::Float64,
              .reshape = {1, 32},
              .container = StateContainer::List,
              .clip = Range{-5, 5}}},
       {"prompt", Text{.role = INSTRUCTION, .container = TextContainer::List, .fill = "go"}},
       {"mine", Custom{.transform = "module:function"}}},
      {.components = {{.role = ACTION_EEF_ROT,
                       .dim = 3,
                       .custom_encoding =
                           CustomEncoding{RotationEncoding::Rot6d, "mine", "m:f", "m:t"}}}},
      {Projection::DropAction, Projection::SelectState, Projection::RebindCamera,
       Projection::FlipGripper, Projection::ConvertUnits},
      10);
  assert(spec == ModelSpec::from_json(SPEC_JSON));

  const EnvTags extra(StateTag{.role = EEF_POS, .extra = R"({"frame": "tool"})"}, {});
  assert(extra == EnvTags(StateTag{.role = EEF_POS, .frame = Frame::Tool}, {}));
}
}  // namespace

int main() {
  every_field_reaches_the_declaration();
  const rlmesh::RunOptions options{.episodes = 2, .seeds = {0, 1}};
  assert(options.episodes == 2 && options.seeds->size() == 2);
  std::array<int, 2> values{3, 4};
  rlmesh::Span<const int> view = std::span<int, 2>(values);
  assert(view.data() == values.data() && view[1] == 4);
}
