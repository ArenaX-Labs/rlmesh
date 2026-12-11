#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#include "RLMeshGameThreadEnv.h"

namespace
{
// A point that moves to a target, observed as a camera image and two state vectors.
class FReachScene
{
public:
	rlmesh::spaces::Space ObservationSpace() const
	{
		using namespace rlmesh::spaces;
		return Dict({{"camera", Box(0, 255, {256, 256, 3}, BoxOptions{}.with_dtype(rlmesh::DType::Uint8))},
					 {"eef_pos", Box(-INFINITY, INFINITY, {3})},
					 {"target_pos", Box(-INFINITY, INFINITY, {3})}});
	}

	rlmesh::spaces::Space ActionSpace() const { return rlmesh::spaces::Box(-1, 1, {3}); }

	rlmesh::adapters::EnvTags Tags() const
	{
		namespace adapters = rlmesh::adapters;
		adapters::ImageTag Camera{};
		Camera.role = adapters::IMAGE_PRIMARY;
		adapters::StateTag PositionTag{};
		PositionTag.role = adapters::EEF_POS;
		adapters::StateTag TargetTag{};
		TargetTag.role = "x/target_pos";
		adapters::Actuator Move{};
		Move.role = adapters::ACTION_DELTA_POS;
		Move.dim = 3;
		adapters::Action Command{};
		Command.components = {Move};
		Command.clip = std::pair<double, double>{-1, 1};
		return adapters::EnvTags(
			adapters::ObsNode::dict({{"camera", Camera}, {"eef_pos", PositionTag}, {"target_pos", TargetTag}}),
			Command);
	}

	rlmesh::Metadata Metadata() const
	{
		return {{std::string(rlmesh::ENV_RESET_OPTIONS_KEY), rlmesh::Value::list({"trial_index"})}};
	}

	rlmesh::ResetResult Reset(std::optional<int64_t> Seed, const std::optional<rlmesh::InfoDict>& Options)
	{
		OnGameThread();
		const std::optional<int64_t> Trial = rlmesh::trial_index(Options);
		std::printf("reset seed=%lld trial=%lld\n", static_cast<long long>(Seed.value_or(-1)),
					static_cast<long long>(Trial.value_or(-1)));
		std::fflush(stdout);
		Steps = 0;
		Position = {0, 0, 0};
		Target = {0.1f * static_cast<float>((Seed.value_or(0) + Trial.value_or(0)) % 5 + 1), 0.2f, -0.3f};
		return {Observe(), {}};
	}

	rlmesh::StepResult Step(std::optional<rlmesh::Value> Action)
	{
		OnGameThread();
		if (!Action)
			throw rlmesh::TypeError("step without an action");
		const rlmesh::Tensor Delta = Action->as_tensor();
		if (Delta.dtype() != rlmesh::DType::Float32 || Delta.size() != 3)
			throw rlmesh::TypeError("expected a float32[3] action");
		const auto* Values = reinterpret_cast<const float*>(Delta.buffer().data());
		double Distance = 0;
		for (size_t Axis = 0; Axis < 3; ++Axis)
		{
			Position[Axis] += 0.1f * Values[Axis];
			Distance += std::pow(Position[Axis] - Target[Axis], 2);
		}
		Distance = std::sqrt(Distance);
		++Steps;
		const bool bReached = Distance < 0.02;
		return {Observe(), -Distance, bReached, !bReached && Steps >= 50, {{"is_success", bReached}}};
	}

	std::optional<rlmesh::Value> Render()
	{
		OnGameThread();
		return Frame(32);
	}

	int CallsOffGameThread() const { return OffGameThread; }

private:
	void OnGameThread()
	{
		if (std::this_thread::get_id() != GameThread)
			++OffGameThread;
	}

	// Every pixel holds the step count, so a client can tell a frame is the current one.
	rlmesh::Value Frame(size_t Size) const
	{
		const std::vector<uint8_t> Pixels(Size * Size * 3, static_cast<uint8_t>(Steps));
		return rlmesh::Tensor(Pixels.data(), Pixels.size(), {Size, Size, 3}, rlmesh::DType::Uint8);
	}

	rlmesh::Value Observe() const
	{
		return rlmesh::Metadata{
			{"camera", Frame(256)},
			{"eef_pos", rlmesh::Tensor(Position.data(), 3 * sizeof(float), {3}, rlmesh::DType::Float32)},
			{"target_pos", rlmesh::Tensor(Target.data(), 3 * sizeof(float), {3}, rlmesh::DType::Float32)}};
	}

	std::thread::id GameThread = std::this_thread::get_id();
	std::vector<float> Position{0, 0, 0};
	std::vector<float> Target{0, 0, 0};
	int Steps = 0;
	int OffGameThread = 0;
};
} // namespace

int main(int argc, char** argv)
try
{
	auto scene = std::make_shared<FReachScene>();
	FRLMeshEnvParts parts(
		scene->ObservationSpace(), scene->ActionSpace(), "GameThreadReach-v0",
		[scene](std::optional<int64_t> Seed, const std::optional<rlmesh::InfoDict>& Options)
		{
			return scene->Reset(Seed, Options);
		},
		[scene](std::optional<rlmesh::Value> Action)
		{
			return scene->Step(std::move(Action));
		});
	parts.Render = [scene]
	{
		return scene->Render();
	};
	parts.RenderMode = "rgb_array";
	parts.Metadata = scene->Metadata();
	parts.Tags = scene->Tags();
	FRLMeshGameThreadServer server(std::move(parts), argc > 1 ? argv[1] : ":0/env");
	std::printf("listening on %s\n", server.Address().c_str());
	std::fflush(stdout);
	std::atomic<bool> ended{false};
	std::thread(
		[&ended]
		{
			while (std::fgetc(stdin) != EOF)
			{
			}
			ended = true;
		})
		.detach();
	while (!ended)
	{
		server.Pump();
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	server.Shutdown();
	std::printf("calls off the game thread: %d\n", scene->CallsOffGameThread());
	return 0;
}
catch (const std::exception& error)
{
	std::fprintf(stderr, "%s\n", error.what());
	return 1;
}
