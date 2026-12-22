#include <memory>
#include <atomic>
#include <chrono>
#include <thread>

#include "RLMeshGameThreadEnv.h"
#include "cpp_gate.hpp"

int main(int argc, char** argv)
try
{
	const std::string verb = argc > 1 ? argv[1] : "";
	if (verb != "env" || argc != 4)
		throw gate::Unsupported{"the Unreal plugin serves envs only"};
	auto env = std::make_shared<gate::EchoEnv>(argv[2]);
	FRLMeshEnvParts parts(
		env->observation_space(), env->action_space(), "Gate-v0",
		[env](std::optional<int64_t> Seed, const rlmesh::InfoDict& Options)
		{
			return env->reset(Seed, Options);
		},
		[env](const rlmesh::Value& Action)
		{
			return env->step(std::move(Action));
		});
	parts.Render = [env]
	{
		return env->render();
	};
	parts.RenderMode = "rgb_array";
	auto server = std::make_unique<FRLMeshGameThreadServer>(std::move(parts), argv[3]);
	std::printf("listening on %s\n", server->Address().c_str());
	std::fflush(stdout);
	std::atomic<bool> ended{false};
	std::thread(
		[&ended]
		{
			gate::wait_for_eof();
			ended = true;
		})
		.detach();
	while (!ended)
	{
		server->Pump();
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	server.reset();
	return 0;
}
catch (const gate::Unsupported& unsupported)
{
	std::printf("unsupported: %s\n", unsupported.why.c_str());
	return 0;
}
catch (const std::exception& error)
{
	std::fprintf(stderr, "%s\n", error.what());
	return 1;
}
