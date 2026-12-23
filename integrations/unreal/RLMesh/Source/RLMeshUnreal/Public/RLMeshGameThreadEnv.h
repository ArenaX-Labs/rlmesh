#pragma once

#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "RLMeshIncludes.h"

// Calls posted from server threads, run by whichever thread calls Pump().
class FRLMeshGameThread
{
public:
	// On a server thread: runs Fn on the pumping thread and returns its result,
	// rethrowing what it throws. Throws once Close() has been called.
	template <class Fn> auto Call(Fn&& Function) -> decltype(Function())
	{
		using Result = decltype(Function());
		auto Promise = std::make_shared<std::promise<Result>>();
		std::future<Result> Future = Promise->get_future();
		FJob Job;
		Job.Run = [Promise, Function = std::forward<Fn>(Function)]() mutable
		{
			try
			{
				if constexpr (std::is_void_v<Result>)
				{
					Function();
					Promise->set_value();
				}
				else
				{
					Promise->set_value(Function());
				}
			}
			catch (...)
			{
				Promise->set_exception(std::current_exception());
			}
		};
		Job.Fail = [Promise](std::exception_ptr Error)
		{
			Promise->set_exception(Error);
		};
		{
			std::lock_guard<std::mutex> Lock(Mutex);
			if (bClosed)
				throw std::runtime_error(ClosedMessage);
			Queue.push_back(std::move(Job));
		}
		return Future.get();
	}

	// On the game thread, once per tick: runs every call posted so far.
	void Pump()
	{
		std::deque<FJob> Jobs;
		{
			std::lock_guard<std::mutex> Lock(Mutex);
			Jobs.swap(Queue);
		}
		bPumping = true;
		for (FJob& Job : Jobs)
		{
			if (IsClosed())
				Job.Fail(ClosedError());
			else
				Job.Run();
		}
		bPumping = false;
		for (std::function<void()>& Release : std::exchange(AfterPump, {}))
			Release();
	}

	// On the game thread: runs Release now, or after the running Pump() when a job calls this.
	void RunAfterPump(std::function<void()> Release)
	{
		if (bPumping)
			AfterPump.push_back(std::move(Release));
		else
			Release();
	}

	// Fails pending and later calls, so a server thread blocked in Call() returns
	// and the server can shut down without waiting for another tick.
	void Close()
	{
		std::deque<FJob> Jobs;
		{
			std::lock_guard<std::mutex> Lock(Mutex);
			bClosed = true;
			Jobs.swap(Queue);
		}
		for (FJob& Job : Jobs)
			Job.Fail(ClosedError());
	}

private:
	struct FJob
	{
		std::function<void()> Run;
		std::function<void(std::exception_ptr)> Fail;
	};
	static std::exception_ptr ClosedError() { return std::make_exception_ptr(std::runtime_error(ClosedMessage)); }
	bool IsClosed()
	{
		std::lock_guard<std::mutex> Lock(Mutex);
		return bClosed;
	}
	static constexpr const char* ClosedMessage = "the Unreal world serving this env has ended";

	std::mutex Mutex;
	std::deque<FJob> Queue;
	bool bClosed = false;
	// The game thread's own.
	bool bPumping = false;
	std::vector<std::function<void()>> AfterPump;
};

// The parts of one env. Plan, Render, RenderMode, Metadata and Tags are optional.
struct FRLMeshEnvParts
{
	using FReset = std::function<rlmesh::ResetResult(std::optional<int64_t> Seed, const rlmesh::InfoDict& Options)>;
	using FStep = std::function<rlmesh::StepResult(const rlmesh::Value& Action)>;
	using FPlan = std::function<void(rlmesh::Span<const rlmesh::Value> Actions)>;
	using FRender = std::function<std::optional<rlmesh::Value>()>;

	FRLMeshEnvParts(rlmesh::spaces::Space InObservationSpace, rlmesh::spaces::Space InActionSpace, std::string InId,
					FReset InReset, FStep InStep)
		: ObservationSpace(std::move(InObservationSpace)), ActionSpace(std::move(InActionSpace)), Id(std::move(InId)),
		  Reset(std::move(InReset)), Step(std::move(InStep))
	{
	}

	rlmesh::spaces::Space ObservationSpace;
	rlmesh::spaces::Space ActionSpace;
	std::string Id;
	FReset Reset;
	FStep Step;
	// Takes the next chunk of actions before the first is stepped, for an env whose Metadata sets
	// rlmesh::ENV_CHUNK_KEY above 1.
	FPlan Plan;
	// The current frame, or nothing. Called only when RenderMode is set.
	FRender Render;
	// A Gymnasium render mode, such as "rgb_array". Unset, the env renders nothing.
	std::optional<std::string> RenderMode;
	// Sent to clients with the env's spaces, for example the reset options the env reads, its step
	// rate (rlmesh::ENV_TICK_HZ_KEY) and its chunk (rlmesh::ENV_CHUNK_KEY).
	std::optional<rlmesh::Metadata> Metadata;
	// What each observation key and action component means, so a model's spec can resolve an adapter.
	std::optional<rlmesh::adapters::EnvTags> Tags;
};

// An env for rlmesh::EnvServer whose reset, step, plan and render run through a game thread.
class FRLMeshGameThreadEnv
{
public:
	FRLMeshGameThreadEnv(std::shared_ptr<FRLMeshGameThread> InGameThread, FRLMeshEnvParts InParts)
		: GameThread(std::move(InGameThread)), Parts(std::move(InParts))
	{
	}

	rlmesh::spaces::Space observation_space() const { return Parts.ObservationSpace; }
	rlmesh::spaces::Space action_space() const { return Parts.ActionSpace; }
	std::optional<std::string> id() const { return Parts.Id; }
	std::optional<std::string> render_mode() const { return Parts.RenderMode; }
	std::optional<rlmesh::Metadata> metadata() const { return Parts.Metadata; }

	rlmesh::ResetResult reset(std::optional<int64_t> Seed, const rlmesh::InfoDict& Options)
	{
		return GameThread->Call(
			[&]
			{
				return Parts.Reset(Seed, Options);
			});
	}

	rlmesh::StepResult step(const rlmesh::Value& Action)
	{
		return GameThread->Call(
			[&]
			{
				return Parts.Step(Action);
			});
	}

	void plan(rlmesh::Span<const rlmesh::Value> Actions)
	{
		if (!Parts.Plan)
			return;
		GameThread->Call(
			[&]
			{
				Parts.Plan(Actions);
			});
	}

	std::optional<rlmesh::Value> render()
	{
		if (!Parts.Render || !Parts.RenderMode)
			return std::nullopt;
		return GameThread->Call(
			[&]
			{
				return Parts.Render();
			});
	}

private:
	std::shared_ptr<FRLMeshGameThread> GameThread;
	FRLMeshEnvParts Parts;
};

// Serves one env from the thread that pumps it: the server's threads take the requests, and
// each reset, step, plan and render runs inside Pump().
class FRLMeshGameThreadServer
{
public:
	// Starts serving at InAddress, and publishes InParts.Tags for adapters. InServe sets how the
	// server protects its traffic. Throws what rlmesh::EnvServer throws.
	FRLMeshGameThreadServer(FRLMeshEnvParts InParts, const std::string& InAddress,
							std::optional<rlmesh::ServeOptions> InServe = std::nullopt)
		: GameThread(std::make_shared<FRLMeshGameThread>()),
		  Server(MakeServer(GameThread, std::move(InParts), InAddress, std::move(InServe)))
	{
		Server.start();
	}

	// On the game thread. A reset, step, plan or render may destroy its own server: the server
	// waits for that call, so it is released once Pump() has finished it.
	~FRLMeshGameThreadServer()
	{
		GameThread->Close();
		GameThread->RunAfterPump(
			[Kept = std::make_shared<rlmesh::EnvServer>(std::move(Server))]() mutable
			{
				Kept.reset();
			});
	}

	// On the game thread, once per tick.
	void Pump()
	{
		const std::shared_ptr<FRLMeshGameThread> Kept = GameThread;
		Kept->Pump();
	}

	std::string Address() const { return Server.address(); }
	std::string ToString() const { return Server.to_string(); }

private:
	static rlmesh::EnvServer MakeServer(std::shared_ptr<FRLMeshGameThread> InGameThread, FRLMeshEnvParts InParts,
										const std::string& InAddress, std::optional<rlmesh::ServeOptions> InServe)
	{
		rlmesh::EnvServerOptions Options;
		Options.address = InAddress;
		Options.tags = std::move(InParts.Tags);
		if (InServe)
			Options.options = std::move(*InServe);
		return rlmesh::EnvServer(FRLMeshGameThreadEnv(std::move(InGameThread), std::move(InParts)), std::move(Options));
	}

	// Declared first: Server is built from it.
	std::shared_ptr<FRLMeshGameThread> GameThread;
	rlmesh::EnvServer Server;
};
