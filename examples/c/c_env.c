/* A point that must reach the origin, served to models at an address. */
#include <math.h>
#include <rlmesh.h>
#include <stdio.h>
#include <stdlib.h>

static const int64_t SHAPE[] = {3};

typedef struct PointReach {
  float position[3];
  int steps;
} PointReach;

static RLMeshStatus reset(void* self, const int64_t* seed, const RLMeshValue* options,
                          RLMeshValue** observation, RLMeshValue** info) {
  PointReach* env = self;
  (void)options, (void)info;
  if (seed) srand((unsigned)*seed);
  for (int i = 0; i < 3; ++i) env->position[i] = 2 * (rand() / (double)RAND_MAX) - 1;
  env->steps = 0;
  return rlmesh_value_array(env->position, RLMESH_DTYPE_FLOAT32, SHAPE, 1, observation);
}

static RLMeshStatus step(void* self, const RLMeshValue* action, RLMeshValue** observation,
                         double* reward, bool* terminated, bool* truncated, RLMeshValue** info) {
  PointReach* env = self;
  (void)info;
  float move[3];
  RLMeshStatus status = rlmesh_value_read_array(action, RLMESH_DTYPE_FLOAT32, move, 3);
  if (status) return status;

  double squared = 0;
  for (int i = 0; i < 3; ++i) {
    env->position[i] += 0.1f * move[i];
    squared += env->position[i] * env->position[i];
  }
  *reward = -sqrt(squared);
  *terminated = *reward > -0.01;
  *truncated = ++env->steps == 100;
  return rlmesh_value_array(env->position, RLMESH_DTYPE_FLOAT32, SHAPE, 1, observation);
}

int main(int argc, char** argv) {
  PointReach point = {0};
  RLMeshSpace *position = NULL, *move = NULL;
  RLMeshEnv* env = NULL;
  RLMeshEnvServer* server = NULL;

  RLMeshEnvVtable callbacks = RLMESH_ENV_VTABLE_INIT;
  callbacks.reset = reset;
  callbacks.step = step;
  RLMeshEnvAttributes attributes = RLMESH_ENV_ATTRIBUTES_INIT;
  RLMeshEnvServerOptions options = RLMESH_ENV_SERVER_OPTIONS_INIT;
  options.address = argc > 1 ? argv[1] : "localhost:7447/env";

  RLMeshStatus status = rlmesh_box_new(rlmesh_bound_float(-INFINITY), rlmesh_bound_float(INFINITY),
                                       SHAPE, 1, NULL, &position);
  if (!status)
    status = rlmesh_box_new(rlmesh_bound_float(-1), rlmesh_bound_float(1), SHAPE, 1, NULL, &move);
  attributes.observation_space = position;
  attributes.action_space = move;
  if (!status) status = rlmesh_env_new(&callbacks, &point, &attributes, &env);
  if (!status) status = rlmesh_env_server_new(&env, 1, &options, &server);
  if (!status) status = rlmesh_env_server_serve(server);
  if (status && status != RLMESH_ERR_CANCELLED)
    fprintf(stderr, "%s\n", rlmesh_last_error_message());

  rlmesh_env_server_free(server);
  rlmesh_env_free(env);
  rlmesh_space_free(move);
  rlmesh_space_free(position);
  return status && status != RLMESH_ERR_CANCELLED;
}
