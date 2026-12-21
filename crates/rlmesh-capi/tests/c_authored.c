#include <rlmesh.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                                      \
  do {                                                                                        \
    if (!(condition)) {                                                                       \
      const char* error = rlmesh_last_error_message();                                        \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #condition, error ? error : ""); \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

static int warnings;
static RLMeshStatus on_warning(void* user_data, RLMeshWarningCategory category,
                               const char* message) {
  (void)user_data;
  (void)category;
  fprintf(stderr, "%s\n", message);
  ++warnings;
  return RLMESH_OK;
}

static void check_json(RLMeshBytes json, const char* expected) {
  if (json.len != strlen(expected) || memcmp(json.data, expected, json.len) != 0) {
    fprintf(stderr, "got  %.*s\nwant %s\n", (int)json.len, (const char*)json.data, expected);
    exit(1);
  }
  rlmesh_bytes_free(json);
}
/* The description must be the declaration `json` is. */
static void check_tags(const RLMeshEnvTagsDesc* desc, const char* json) {
  RLMeshEnvTags *tags = NULL, *parsed = NULL;
  RLMeshBytes got = {0}, want = {0};
  CHECK(rlmesh_env_tags_new(desc, &tags) == RLMESH_OK);
  CHECK(rlmesh_env_tags_from_json(json, &parsed) == RLMESH_OK);
  CHECK(rlmesh_env_tags_to_json(tags, &got) == RLMESH_OK);
  CHECK(rlmesh_env_tags_to_json(parsed, &want) == RLMESH_OK);
  char* expected = calloc(want.len + 1, 1);
  memcpy(expected, want.data, want.len);
  check_json(got, expected);
  free(expected);
  rlmesh_bytes_free(want);
  rlmesh_env_tags_free(tags);
  rlmesh_env_tags_free(parsed);
}
static void check_spec(const RLMeshModelSpecDesc* desc, const char* json) {
  RLMeshModelSpec *spec = NULL, *parsed = NULL;
  CHECK(rlmesh_model_spec_new(desc, &spec) == RLMESH_OK);
  CHECK(rlmesh_model_spec_from_json(json, &parsed) == RLMESH_OK);
  CHECK(rlmesh_model_spec_equals(spec, parsed));
  rlmesh_model_spec_free(spec);
  rlmesh_model_spec_free(parsed);
}
static void refuses_tags(RLMeshNode observation, const char* message) {
  RLMeshEnvTags* tags = NULL;
  RLMeshEnvTagsDesc desc = {.struct_size = sizeof desc, .observation = observation};
  CHECK(rlmesh_env_tags_new(&desc, &tags) == RLMESH_ERR_INVALID_ARGUMENT && !tags);
  if (strcmp(rlmesh_last_error_message(), message) != 0) {
    fprintf(stderr, "got  %s\nwant %s\n", rlmesh_last_error_message(), message);
    exit(1);
  }
}

static const RLMeshEnvTagsDesc TAGS = {
    .struct_size = sizeof(RLMeshEnvTagsDesc),
    .observation = RLMESH_DICT(
        {"camera", RLMESH_IMAGE_TAG(.role = RLMESH_ADAPTERS_IMAGE_PRIMARY, .part = "head",
                                    .layout = RLMESH_LAYOUT_CHW, .upside_down = true)},
        {"arm",
         RLMESH_TUPLE(
             {NULL, RLMESH_STATE_TAG(.role = RLMESH_ADAPTERS_EEF_ROT,
                                     .encoding = RLMESH_ROTATION_AXIS_ANGLE,
                                     .frame = RLMESH_FRAME_TOOL, .range = RLMESH_RANGE(-3, 3),
                                     .part = "arm", .provenance = RLMESH_PROVENANCE_ESTIMATED,
                                     .polarity = RLMESH_POLARITY_OPEN,
                                     .labels = (const char*[]){"x", "y", "z"}, .labels_len = 3)},
             {NULL, RLMESH_TEXT_TAG(.role = RLMESH_ADAPTERS_INSTRUCTION)})},
        {"flat",
         RLMESH_SPLIT(.fields = RLMESH_FIELDS(
                          RLMESH_FIELD(.dim = 2),
                          RLMESH_FIELD(.role = RLMESH_ADAPTERS_EEF_ROT, .dim = 4,
                                       .encoding = RLMESH_ROTATION_QUAT_WXYZ,
                                       .frame = RLMESH_FRAME_WORLD, .range = RLMESH_RANGE(0, 1),
                                       .part = "base", .provenance = RLMESH_PROVENANCE_PRIVILEGED,
                                       .polarity = RLMESH_POLARITY_CLOSE,
                                       .labels = (const char*[]){"a", "b", "c", "d"},
                                       .labels_len = 4)))}),
    .action = RLMESH_ACTUATORS(
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_DELTA_ROT, .dim = 3,
                        .encoding = RLMESH_ROTATION_AXIS_ANGLE, .frame = RLMESH_FRAME_ROBOT_BASE,
                        .range = RLMESH_RANGE(-1, 1), .part = "arm",
                        .reference = RLMESH_REFERENCE_TARGET, .unit = 0.05,
                        .scale = RLMESH_NUMBER(2), .offset = RLMESH_NUMBER(0),
                        .labels = (const char*[]){"x", "y", "z"}, .labels_len = 3),
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_GRIPPER, .dim = 1, .binary = true,
                        .invert = true, .clip = true, .optional = true, .fill = 1,
                        .range = RLMESH_RANGE(0, 1), .polarity = RLMESH_POLARITY_CLOSE,
                        .threshold = RLMESH_NUMBER(0.5)),
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_JOINT_POS, .dim = 2,
                        .axis_scale = (double[]){1, 2}, .axis_scale_len = 2,
                        .axis_offset = (double[]){0, 1}, .axis_offset_len = 2)),
    .clip = RLMESH_RANGE(-1, 1),
};
static const char TAGS_JSON[] =
    "{\"observation\":{"
    "\"camera\":{\"type\":\"image\",\"role\":\"image/"
    "primary\",\"part\":\"head\",\"layout\":\"chw\","
    "\"upside_down\":true},"
    "\"arm\":[{\"type\":\"state\",\"role\":\"proprio/eef_rot\",\"encoding\":\"axis_angle\","
    "\"frame\":\"tool\",\"range\":[-3,3],\"part\":\"arm\",\"provenance\":\"estimated\","
    "\"polarity\":\"open\",\"labels\":[\"x\",\"y\",\"z\"]},"
    "{\"type\":\"text\",\"role\":\"text/instruction\"}],"
    "\"flat\":{\"type\":\"split\",\"fields\":[{\"dim\":2},{\"role\":\"proprio/eef_rot\",\"dim\":4,"
    "\"encoding\":\"quat_wxyz\",\"frame\":\"world\",\"range\":[0,1],\"part\":\"base\","
    "\"provenance\":\"privileged\",\"polarity\":\"close\",\"labels\":[\"a\",\"b\",\"c\",\"d\"]}]}},"
    "\"action\":{\"components\":["
    "{\"role\":\"action/delta_eef_rot\",\"dim\":3,\"encoding\":\"axis_angle\",\"frame\":"
    "\"robot_base\",\"range\":[-1,1],\"part\":\"arm\",\"reference\":\"target\",\"unit\":0.05,"
    "\"scale\":2,\"offset\":0,\"labels\":[\"x\",\"y\",\"z\"]},"
    "{\"role\":\"action/gripper\",\"dim\":1,\"binary\":true,\"invert\":true,\"clip\":true,"
    "\"optional\":true,\"fill\":1,\"range\":[0,1],\"polarity\":\"close\",\"threshold\":0.5},"
    "{\"role\":\"action/joint_pos\",\"dim\":2,\"axis_scale\":[1,2],\"axis_offset\":[0,1]}],"
    "\"clip\":[-1,1]}}";

static const RLMeshModelSpecDesc SPEC = {
    .struct_size = sizeof(RLMeshModelSpecDesc),
    .input = RLMESH_DICT(
        {"image",
         RLMESH_IMAGE(.role = RLMESH_ADAPTERS_IMAGE_PRIMARY, .part = "head", .height = 224,
                      .width = 200, .fit = {RLMESH_FIT_PAD, RLMESH_FIT_CROP},
                      .layout = RLMESH_LAYOUT_CHW, .dtype = RLMESH_DTYPE_FLOAT32,
                      .normalize = RLMESH_RANGE(-1, 1), .resample = RLMESH_RESAMPLE_LANCZOS3_AA,
                      .render = {256, 320}, .channel_order = RLMESH_ORDER_BGR, .channels = 3,
                      .lead_dims = 1, .upside_down = true, .allow_upscale = true, .optional = true,
                      .fill = &(uint8_t){0}, .stack = 2, .stack_pad = RLMESH_STACK_PAD_BLACK,
                      .offsets = (int32_t[]){-4, 0}, .offsets_len = 2, .crop = 0.9,
                      .crop_mode = RLMESH_CROP_SLICE, .jpeg_quality = 95)},
        {"state",
         RLMESH_STATE(
                 .components = RLMESH_STATE_PARTS(
                     RLMESH_STATE_PART(.role = RLMESH_ADAPTERS_EEF_ROT, .dim = 3,
                                       .encoding = {RLMESH_ROTATION_ROT6D,
                                                    RLMESH_ROTATION_AXIS_ANGLE},
                                       .frame = RLMESH_FRAME_WORLD, .range = RLMESH_RANGE(-1, 1),
                                       .part = "arm",
                                       .provenance = {RLMESH_PROVENANCE_SENSED,
                                                      RLMESH_PROVENANCE_ESTIMATED},
                                       .optional = true, .fill = 0.5,
                                       .post_rotate = &(RLMeshRotation){RLMESH_ROTATION_QUAT_XYZW,
                                                                        {0, 0, 0, 1}},
                                       .scale = RLMESH_NUMBER(2), .offset = RLMESH_NUMBER(0)),
                     RLMESH_STATE_PART(.role = RLMESH_ADAPTERS_GRIPPER_POS, .index = &(uint32_t){0},
                                       .polarity = RLMESH_POLARITY_OPEN),
                     RLMESH_STATE_PART(.role = RLMESH_ADAPTERS_JOINT_POS, .dim = 2,
                                       .axis_scale = (double[]){1, 2}, .axis_scale_len = 2,
                                       .axis_offset = (double[]){0, 1}, .axis_offset_len = 2,
                                       .labels = (const char*[]){"a", "b"}, .labels_len = 2),
                     RLMESH_STATE_PART(.role = RLMESH_ADAPTERS_ACTION_GRIPPER,
                                       .source = RLMESH_SOURCE_ACTION),
                     RLMESH_STATE_PART(.dim = 2, .fill = 1)),
                 .pad_to = 32, .dtype = RLMESH_DTYPE_FLOAT64, .reshape = (int64_t[]){1, 32},
                 .reshape_len = 2, .container = RLMESH_STATE_AS_LIST, .clip = RLMESH_RANGE(-5, 5))},
        {"prompt", RLMESH_TEXT(.role = RLMESH_ADAPTERS_INSTRUCTION,
                               .container = RLMESH_TEXT_AS_LIST, .fill = "go")},
        {"mine", RLMESH_CUSTOM(.transform = "module:function")}),
    .output = RLMESH_ACTUATORS(
        RLMESH_ACTUATOR(.role = RLMESH_ADAPTERS_ACTION_EEF_ROT, .dim = 3,
                        .custom_encoding = &(RLMeshCustomEncoding){.base = RLMESH_ROTATION_ROT6D,
                                                                   .name = "mine",
                                                                   .from_base = "m:f",
                                                                   .to_base = "m:t"})),
    .allow = {RLMESH_ALLOW_DROP_ACTION, RLMESH_ALLOW_SELECT_STATE, RLMESH_ALLOW_REBIND_CAMERA,
              RLMESH_ALLOW_FLIP_GRIPPER, RLMESH_ALLOW_CONVERT_UNITS},
    .execution = 10,
};
static const char SPEC_JSON[] =
    "{\"input\":{"
    "\"image\":{\"type\":\"image\",\"role\":\"image/primary\",\"part\":\"head\",\"height\":224,"
    "\"width\":200,\"fit\":[\"pad\",\"crop\"],\"layout\":\"chw\",\"dtype\":\"float32\","
    "\"normalize\":[-1,1],\"resample\":\"lanczos3_aa\",\"render\":[256,320],"
    "\"channel_order\":\"bgr\",\"channels\":3,\"lead_dims\":1,\"upside_down\":true,"
    "\"allow_upscale\":true,\"optional\":true,\"fill\":0,\"stack\":2,\"stack_pad\":\"black\","
    "\"offsets\":[-4,0],\"crop\":0.9,\"crop_mode\":\"slice\",\"jpeg_quality\":95},"
    "\"state\":{\"type\":\"state\",\"components\":["
    "{\"role\":\"proprio/eef_rot\",\"dim\":3,\"encoding\":[\"rot6d\",\"axis_angle\"],\"frame\":"
    "\"world\",\"range\":[-1,1],\"part\":\"arm\",\"provenance\":[\"sensed\",\"estimated\"],"
    "\"optional\":true,\"fill\":0.5,\"post_rotate\":{\"encoding\":\"quat_xyzw\",\"value\":"
    "[0,0,0,1]},\"scale\":2,\"offset\":0},"
    "{\"role\":\"proprio/gripper\",\"index\":0,\"polarity\":\"open\"},"
    "{\"role\":\"proprio/joint_pos\",\"dim\":2,\"axis_scale\":[1,2],\"axis_offset\":[0,1],"
    "\"labels\":[\"a\",\"b\"]},"
    "{\"role\":\"action/gripper\",\"source\":\"action\"},{\"dim\":2,\"fill\":1}],"
    "\"pad_to\":32,\"dtype\":\"float64\",\"reshape\":[1,32],\"container\":\"list\",\"clip\":[-5,5]}"
    ","
    "\"prompt\":{\"type\":\"text\",\"role\":\"text/instruction\",\"container\":\"list\",\"fill\":"
    "\"go\"},\"mine\":{\"type\":\"custom\",\"transform\":\"module:function\"}},"
    "\"output\":{\"components\":[{\"role\":\"action/eef_rot\",\"dim\":3,\"encoding\":{\"base\":"
    "\"rot6d\",\"name\":\"mine\",\"from_base\":\"m:f\",\"to_base\":\"m:t\"}}]},"
    "\"allow\":[\"drop_action\",\"select_state\",\"rebind_camera\",\"flip_gripper\","
    "\"convert_units\"],\"timing\":{\"execution\":10}}";

/* Constant i + 1 must write word i. */
#define CHECK_WORDS(words, field)                                             \
  for (size_t i = 0; i < sizeof(words) / sizeof(*words); ++i) {               \
    RLMeshModelSpec* spec = NULL;                                             \
    RLMeshBytes json = {0};                                                   \
    const RLMeshImage image = {                                               \
        .struct_size = sizeof image, .role = "image/primary", field = i + 1}; \
    const RLMeshModelSpecDesc desc = {.struct_size = sizeof desc,             \
                                      .input = {RLMESH_NODE_IMAGE, &image}};  \
    CHECK(rlmesh_model_spec_new(&desc, &spec) == RLMESH_OK);                  \
    CHECK(rlmesh_model_spec_to_json(spec, &json) == RLMESH_OK);               \
    char* text = calloc(json.len + 1, 1);                                     \
    memcpy(text, json.data, json.len);                                        \
    CHECK(strstr(text, words[i]));                                            \
    free(text);                                                               \
    rlmesh_bytes_free(json);                                                  \
    rlmesh_model_spec_free(spec);                                             \
  }

static void words(void) {
  static const char* const ENCODINGS[] = {"quat_xyzw",      "quat_wxyz", "axis_angle", "rot6d",
                                          "rot6d_rowmajor", "euler_xyz", "gravity_xyz"};
  for (int i = 0; i < 7; ++i) {
    char json[256];
    snprintf(
        json, sizeof json,
        "{\"observation\":{\"type\":\"state\",\"role\":\"proprio/eef_rot\",\"encoding\":\"%s\"},"
        "\"action\":{\"components\":[]}}",
        ENCODINGS[i]);
    const RLMeshEnvTagsDesc desc = {
        .struct_size = sizeof desc,
        .observation = RLMESH_STATE_TAG(.role = RLMESH_ADAPTERS_EEF_ROT,
                                        .encoding = (RLMeshRotationEncoding)(i + 1))};
    check_tags(&desc, json);
  }
  CHECK(RLMESH_ROTATION_GRAVITY_XYZ == 7);
  static const char* const RESAMPLES[] = {"bilinear", "bilinear_aa", "bicubic_aa", "lanczos3_aa",
                                          "area"};
  static const char* const FITS[] = {"stretch", "crop", "pad"};
  CHECK_WORDS(RESAMPLES, .resample)
  CHECK_WORDS(FITS, .fit[0])
}

static void assigned_fields(void) {
  const double range[2] = {0, 0.04};
  RLMeshStateTag gripper = {.struct_size = sizeof gripper};
  gripper.role = RLMESH_ADAPTERS_GRIPPER_POS;
  gripper.range = range;
  RLMeshNodeEntry entries[1];
  entries[0].key = "gripper";
  entries[0].node.kind = RLMESH_NODE_STATE_TAG;
  entries[0].node.value = &gripper;
  RLMeshNodeList dict = {entries, 1};
  RLMeshEnvTagsDesc desc = {.struct_size = sizeof desc};
  desc.observation.kind = RLMESH_NODE_DICT;
  desc.observation.value = &dict;
  check_tags(&desc,
             "{\"observation\":{\"gripper\":{\"type\":\"state\",\"role\":\"proprio/gripper\","
             "\"range\":[0,0.04]}},\"action\":{\"components\":[]}}");
}

static void refusals(void) {
  const RLMeshNodeList empty = {NULL, 0};
  refuses_tags((RLMeshNode){0}, "observation: nothing is described here");
  refuses_tags((RLMeshNode){RLMESH_NODE_DICT, &empty}, "observation: the dict or tuple is empty");
  refuses_tags((RLMeshNode){RLMESH_NODE_DICT, NULL}, "observation: null RLMeshNodeList");
  refuses_tags((RLMeshNode){RLMESH_NODE_STATE_TAG, NULL}, "observation: null RLMeshStateTag");
  refuses_tags(
      (RLMeshNode)RLMESH_DICT({"arm", RLMESH_DICT({"pos", RLMESH_STATE_TAG(.part = "a")})}),
      "observation.arm.pos: missing field `role`");
  refuses_tags((RLMeshNode)RLMESH_DICT({"pos", RLMESH_TEXT_TAG(.role = "text/instruction")},
                                       {"pos", RLMESH_TEXT_TAG(.role = "text/instruction")}),
               "observation.pos: the dict has this key twice");
  refuses_tags((RLMeshNode)RLMESH_DICT({NULL, RLMESH_TEXT_TAG(.role = "text/instruction")}),
               "observation[0]: a dict entry needs a key");
  refuses_tags((RLMeshNode)RLMESH_TUPLE({"pos", RLMESH_TEXT_TAG(.role = "text/instruction")}),
               "observation[0]: a tuple entry takes no key, got \"pos\"");
  char message[128];
  snprintf(message, sizeof message,
           "observation.pos: RLMeshStateTag.struct_size 0 is below its minimum %zu",
           sizeof(RLMeshStateTag));
  refuses_tags((RLMeshNode)RLMESH_DICT({"pos", {RLMESH_NODE_STATE_TAG, &(RLMeshStateTag){0}}}),
               message);
  refuses_tags((RLMeshNode)RLMESH_STATE_TAG(.role = "proprio/eef_pos", .frame = (RLMeshFrame)9),
               "observation.frame: no enum constant has the value 9");
  refuses_tags(
      (RLMeshNode)RLMESH_STATE_TAG(.role = "proprio/eef_pos", .labels = (const char*[]){"x"}),
      "observation.labels: a list is set and its length is 0");
  refuses_tags((RLMeshNode)RLMESH_SPLIT(.fields = RLMESH_FIELDS(RLMESH_FIELD(.dim = 1),
                                                                RLMESH_FIELD(.role = "a/b"))),
               "observation.fields[1]: missing field `dim`");
  refuses_tags((RLMeshNode)RLMESH_STATE_TAG(.role = "proprio/eef_pos", .extra = "[1]"),
               "observation: extra: not a JSON object: invalid type: sequence, expected a map at "
               "line 1 column 0");
  refuses_tags(
      (RLMeshNode)RLMESH_STATE_TAG(.role = "proprio/eef_pos", .extra = "{\"role\": \"a\"}"),
      "observation: extra: \"role\" is set twice");
  refuses_tags(
      (RLMeshNode)RLMESH_STATE_TAG(.role = "proprio/eef_pos", .extra = "{\"new\": 1}"),
      "feature \"<root>\" declares unrecognized field \"new\"; upgrade the runtime or drop "
      "the field (or prefix it `x-` to mark it ignorable)");

  RLMeshEnvTags* tags = NULL;
  const RLMeshEnvTagsDesc no_size = {0};
  CHECK(rlmesh_env_tags_new(&no_size, &tags) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(strstr(rlmesh_last_error_message(), "RLMeshEnvTagsDesc.struct_size 0"));
  CHECK(rlmesh_env_tags_new(NULL, &tags) == RLMESH_ERR_INVALID_ARGUMENT);
  CHECK(rlmesh_env_tags_new(&TAGS, NULL) == RLMESH_ERR_INVALID_ARGUMENT);
}

static void arrays(void) {
  const int64_t shape[] = {2, 2};
  const float data[] = {1, 2, 3, 4};
  float back[4] = {0};
  double wide[4];
  RLMeshValue* value = NULL;
  CHECK(rlmesh_value_array(data, RLMESH_DTYPE_FLOAT32, shape, 2, &value) == RLMESH_OK);
  CHECK(rlmesh_value_read_array(value, RLMESH_DTYPE_FLOAT32, back, 4) == RLMESH_OK);
  CHECK(memcmp(data, back, sizeof data) == 0);
  CHECK(rlmesh_value_read_array(value, RLMESH_DTYPE_FLOAT32, back, 3) == RLMESH_ERR_TYPE);
  CHECK(rlmesh_value_read_array(value, RLMESH_DTYPE_FLOAT64, wide, 4) == RLMESH_ERR_TYPE);
  CHECK(strcmp(rlmesh_last_error_message(), "expected 4 float64 elements, got 4 float32") == 0);
  rlmesh_value_free(value);
  const int64_t negative[] = {-1};
  CHECK(rlmesh_value_array(data, RLMESH_DTYPE_FLOAT32, negative, 1, &value) ==
        RLMESH_ERR_INVALID_ARGUMENT);
}

int main(void) {
  CHECK(rlmesh_set_warning_handler(on_warning, NULL, NULL) == RLMESH_OK);
  check_tags(&TAGS, TAGS_JSON);
  check_spec(&SPEC, SPEC_JSON);
  const RLMeshEnvTagsDesc local = {
      .struct_size = sizeof local,
      .observation =
          RLMESH_STATE_TAG(.role = RLMESH_ADAPTERS_EEF_POS, .extra = "{\"frame\": \"tool\"}"),
      .action = RLMESH_ACTUATORS(RLMESH_ACTUATOR(.dim = 1))};
  check_tags(
      &local,
      "{\"observation\":{\"type\":\"state\",\"role\":\"proprio/eef_pos\",\"frame\":\"tool\"},"
      "\"action\":{\"components\":[{\"dim\":1}]}}");
  words();
  assigned_fields();
  refusals();
  arrays();
  CHECK(warnings == 0);
  puts("c_authored OK");
  return 0;
}
