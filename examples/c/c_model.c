/* A model that moves a point to the origin, run against an env at an address. */
#include <math.h>
#include <rlmesh.h>
#include <stdio.h>

static RLMeshStatus predict(void* self, const RLMeshValue* position,
                            const RLMeshPredictContext* context, RLMeshValue** action) {
  (void)self, (void)context;
  const int64_t shape[] = {3};
  float move[3];
  RLMeshStatus status = rlmesh_value_read_array(position, RLMESH_DTYPE_FLOAT32, move, 3);
  if (status) return status;
  for (int i = 0; i < 3; ++i) move[i] = fminf(fmaxf(-10 * move[i], -1), 1);
  return rlmesh_value_array(move, RLMESH_DTYPE_FLOAT32, shape, 1, action);
}

int main(int argc, char** argv) {
  const char* address = argc > 1 ? argv[1] : "localhost:7447/env";
  const int64_t seeds[] = {7, 8, 9};
  RLMeshModel* model = NULL;
  RLMeshRunResult* result = NULL;

  RLMeshModelVtable callbacks = RLMESH_MODEL_VTABLE_INIT;
  callbacks.predict = predict;
  RLMeshRunOptions options = RLMESH_RUN_OPTIONS_INIT;
  options.seeds = seeds;
  options.seeds_len = 3;

  RLMeshStatus status = rlmesh_model_new(&callbacks, NULL, NULL, &model);
  if (!status)
    status =
        rlmesh_run(rlmesh_model_target(model), rlmesh_address_target(address), &options, &result);
  if (status) fprintf(stderr, "%s\n", rlmesh_last_error_message());

  for (size_t i = 0; i < rlmesh_run_result_episodes_len(result); ++i) {
    RLMeshEpisodeResult episode = RLMESH_EPISODE_RESULT_INIT;
    rlmesh_run_result_episodes_get(result, i, &episode);
    printf("seed %lld: %lld steps, reward %g\n", (long long)episode.seed, (long long)episode.steps,
           episode.reward);
  }
  rlmesh_run_result_free(result);
  rlmesh_model_free(model);
  return status != RLMESH_OK;
}
