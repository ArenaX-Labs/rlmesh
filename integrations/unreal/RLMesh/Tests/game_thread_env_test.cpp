#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "RLMeshGameThreadEnv.h"

#define EXPECT(cond)                                                                                                   \
	do                                                                                                                 \
	{                                                                                                                  \
		if (!(cond))                                                                                                   \
		{                                                                                                              \
			std::fprintf(stderr, "%s:%d: expected %s\n", __FILE__, __LINE__, #cond);                                   \
			return 1;                                                                                                  \
		}                                                                                                              \
	} while (0)

namespace
{
template <class Fn> auto pumped(FRLMeshGameThreadServer& server, Fn&& function) -> decltype(function())
{
	auto done = std::async(std::launch::async, std::forward<Fn>(function));
	while (done.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready)
		server.Pump();
	return done.get();
}

rlmesh::Value vector3(float value)
{
	const float values[3] = {value, value, value};
	return rlmesh::Tensor(values, sizeof(values), {3}, rlmesh::DType::Float32);
}

rlmesh::spaces::Space observation_space()
{
	return rlmesh::spaces::Dict({{"position", rlmesh::spaces::Box(0, 10, {3})}});
}

rlmesh::adapters::EnvTags counter_tags()
{
	return rlmesh::adapters::EnvTags::from_json(R"({
		"observation": {"position": {"type": "state", "role": "proprio/eef_pos"}},
		"action": {"components": [{"role": "action/delta_eef_pos", "dim": 3}]}
	})");
}
} // namespace

int main()
try
{
	const std::thread::id game_thread = std::this_thread::get_id();
	float position = 0;
	int64_t trial = -1;
	int renders = 0;
	bool every_call_on_game_thread = true;
	const auto observe = [&]
	{
		return rlmesh::Value(rlmesh::Metadata{{"position", vector3(position)}});
	};
	const auto counter = [&]
	{
		return FRLMeshEnvParts(
			observation_space(), rlmesh::spaces::Box(-1, 1, {3}), "Counter-v0",
			[&](std::optional<int64_t>, const rlmesh::InfoDict& options)
			{
				every_call_on_game_thread &= std::this_thread::get_id() == game_thread;
				position = 0;
				trial = rlmesh::trial_index(options).value_or(-1);
				return rlmesh::ResetResult{observe(), {}};
			},
			[&](const rlmesh::Value&)
			{
				every_call_on_game_thread &= std::this_thread::get_id() == game_thread;
				++position;
				return rlmesh::StepResult{observe(), 1.0, position >= 3, false, {}};
			});
	};
	const auto frame = [&]() -> std::optional<rlmesh::Value>
	{
		every_call_on_game_thread &= std::this_thread::get_id() == game_thread;
		++renders;
		const std::vector<uint8_t> pixels(2 * 2 * 3, static_cast<uint8_t>(position));
		return rlmesh::Tensor(pixels.data(), pixels.size(), {2, 2, 3}, rlmesh::DType::Uint8);
	};

	FRLMeshEnvParts parts = counter();
	parts.Render = frame;
	parts.RenderMode = "rgb_array";
	parts.Metadata = rlmesh::Metadata{{rlmesh::ENV_RESET_OPTIONS_KEY, rlmesh::Value::list({"trial_index"})}};
	parts.Tags = counter_tags();
	FRLMeshGameThreadServer server(std::move(parts), ":0/env");
	const std::string address = server.Address();

	rlmesh::RunResult result = pumped(server,
									  [&]
									  {
										  rlmesh::Model model(
											  [](const rlmesh::Value&)
											  {
												  return vector3(1);
											  },
											  rlmesh::ModelOptions{rlmesh::NO_ADAPTER});
										  return model.run(address, rlmesh::RunOptions{2});
									  });
	EXPECT(result.num_episodes() == 2);
	EXPECT(result.total_steps() == 6);

	{
		rlmesh::RemoteEnv remote(rlmesh::RemoteEnvOptions{address});
		EXPECT(remote.env_contract().id() == "Counter-v0");
		EXPECT(remote.env_contract().render_mode() == std::optional<std::string>("rgb_array"));
		EXPECT(remote.metadata().contains_key(rlmesh::ENV_RESET_OPTIONS_KEY));
		const rlmesh::Value published = remote.metadata().at(rlmesh::adapters::ENV_METADATA_KEY);
		EXPECT(rlmesh::adapters::EnvTags::from_dict(published.as_dict()) == counter_tags());

		pumped(server,
			   [&]
			   {
				   remote.reset(7, rlmesh::InfoDict{{"trial_index", int64_t{2}}});
				   remote.step(vector3(1));
			   });
		EXPECT(trial == 2);
		const std::optional<rlmesh::Value> rendered = pumped(server,
															 [&]
															 {
																 return remote.render();
															 });
		EXPECT(renders == 1);
		EXPECT(rendered.has_value());
		const rlmesh::Tensor pixels = rendered->as_tensor();
		EXPECT(pixels.dtype() == rlmesh::DType::Uint8 && pixels.size() == 12);
		EXPECT(pixels.buffer().data()[0] == std::byte{1});
		pumped(server,
			   [&]
			   {
				   remote.close();
			   });
	}
	EXPECT(every_call_on_game_thread);

	{
		FRLMeshEnvParts silent = counter();
		silent.Render = frame;
		auto plain = std::make_unique<FRLMeshGameThreadServer>(std::move(silent), ":0/env");
		rlmesh::RemoteEnv remote(rlmesh::RemoteEnvOptions{plain->Address()});
		EXPECT(!remote.env_contract().render_mode());
		EXPECT(remote.metadata().empty());
		EXPECT(!pumped(*plain,
					   [&]
					   {
						   return remote.render();
					   }));
		EXPECT(renders == 1);

		auto blocked = std::async(std::launch::async,
								  [&]
								  {
									  remote.reset();
								  });
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		plain.reset();
		bool failed = false;
		try
		{
			blocked.get();
		}
		catch (const std::exception&)
		{
			failed = true;
		}
		EXPECT(failed);
	}

	{
		std::vector<size_t> plans;
		FRLMeshEnvParts chunked = counter();
		chunked.Metadata = rlmesh::Metadata{{rlmesh::ENV_CHUNK_KEY, 2}};
		chunked.Plan = [&](rlmesh::Span<const rlmesh::Value> actions)
		{
			every_call_on_game_thread &= std::this_thread::get_id() == game_thread;
			plans.push_back(actions.size());
		};
		auto planned = std::make_unique<FRLMeshGameThreadServer>(std::move(chunked), ":0/env",
																 rlmesh::ServeOptions{{}, {}, {"classical"}});
		struct Two
		{
			rlmesh::Value predict(const rlmesh::Value&) { return vector3(1); }
			rlmesh::Value predict_chunk(const rlmesh::Value&) { return rlmesh::Value::list({vector3(1), vector3(1)}); }
		};
		const auto run = pumped(*planned,
								[&]
								{
									rlmesh::Model model(Two{}, rlmesh::ModelOptions{rlmesh::NO_ADAPTER});
									return model.run(planned->Address());
								});
		EXPECT(run.total_steps() == 3);
		EXPECT(run.clock && run.clock->env_chunk == 2);
		EXPECT((plans == std::vector<size_t>{2, 2}));
		EXPECT(every_call_on_game_thread);
		planned.reset();

		bool refused = false;
		try
		{
			FRLMeshGameThreadServer unknown(counter(), ":0/env", rlmesh::ServeOptions{{}, {}, {"no-such-suite"}});
		}
		catch (const rlmesh::ValueError&)
		{
			refused = true;
		}
		EXPECT(refused);
	}

	auto thread = std::make_shared<FRLMeshGameThread>();
	bool ran_on_game_thread = false;
	auto queued = std::async(std::launch::async,
							 [&]
							 {
								 thread->Call(
									 [&]
									 {
										 ran_on_game_thread = std::this_thread::get_id() == game_thread;
									 });
							 });
	while (queued.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready)
		thread->Pump();
	queued.get();
	EXPECT(ran_on_game_thread);

	auto blocked = std::async(std::launch::async,
							  [&]
							  {
								  return thread->Call(
									  []
									  {
										  return 1;
									  });
							  });
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	thread->Close();
	bool failed = false;
	try
	{
		static_cast<void>(blocked.get());
	}
	catch (const std::runtime_error&)
	{
		failed = true;
	}
	EXPECT(failed);
	failed = false;
	try
	{
		static_cast<void>(thread->Call(
			[]
			{
				return 1;
			}));
	}
	catch (const std::runtime_error&)
	{
		failed = true;
	}
	EXPECT(failed);

	{
		std::unique_ptr<FRLMeshGameThreadServer> ending;
		int steps = 0;
		FRLMeshEnvParts ends_itself = counter();
		ends_itself.Step = [&](const rlmesh::Value&)
		{
			++steps;
			ending.reset();
			return rlmesh::StepResult{observe(), 1.0, false, false, {}};
		};
		ending = std::make_unique<FRLMeshGameThreadServer>(std::move(ends_itself), ":0/env");
		auto client = std::async(std::launch::async,
								 [address = ending->Address()]
								 {
									 rlmesh::RemoteEnv remote(rlmesh::RemoteEnvOptions{address});
									 remote.reset();
									 remote.step(vector3(1));
									 remote.step(vector3(1));
								 });
		while (ending)
			ending->Pump();
		bool lost = false;
		try
		{
			client.get();
		}
		catch (const std::exception&)
		{
			lost = true;
		}
		EXPECT(lost && steps == 1);
	}

	std::printf("game thread env OK\n");
	return 0;
}
catch (const std::exception& error)
{
	std::fprintf(stderr, "error: %s\n", error.what());
	return 1;
}
