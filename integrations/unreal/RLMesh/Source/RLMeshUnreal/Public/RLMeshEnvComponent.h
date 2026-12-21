#pragma once

#include <memory>

#include "Components/ActorComponent.h"
#include "CoreMinimal.h"
#include "Math/RandomStream.h"
#include "RLMeshGameThreadEnv.h"

#include "RLMeshEnvComponent.generated.h"

RLMESHUNREAL_API DECLARE_LOG_CATEGORY_EXTERN(LogRLMesh, Log, All);

UCLASS(Abstract)
class RLMESHUNREAL_API URLMeshEnvComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	URLMeshEnvComponent();

	/** Session participant address to serve at. Port 0 picks a free port; GetServedAddress returns it. */
	UPROPERTY(EditAnywhere, Category = "RLMesh")
	FString Address = TEXT("127.0.0.1:7447/env");

	/** Env id reported to clients. */
	UPROPERTY(EditAnywhere, Category = "RLMesh")
	FString EnvId = TEXT("Unreal-v0");

	/** Make the owner's root Movable at BeginPlay. Turn off for envs that only observe a static scene. */
	UPROPERTY(EditAnywhere, Category = "RLMesh")
	bool bMakeOwnerMovable = true;

	/** The address the env is served on, or empty when it is not serving. */
	UFUNCTION(BlueprintCallable, Category = "RLMesh")
	FString GetServedAddress() const { return ServedAddress; }

	virtual void TickComponent(float DeltaTime, ELevelTick TickType,
							   FActorComponentTickFunction* ThisTickFunction) override;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

	virtual rlmesh::spaces::Space ObservationSpace() const
		PURE_VIRTUAL(URLMeshEnvComponent::ObservationSpace, return rlmesh::spaces::Discrete(1););
	virtual rlmesh::spaces::Space ActionSpace() const
		PURE_VIRTUAL(URLMeshEnvComponent::ActionSpace, return rlmesh::spaces::Discrete(1););
	virtual rlmesh::ResetResult ResetEnv(std::optional<int64_t> Seed, const std::optional<rlmesh::InfoDict>& Options)
		PURE_VIRTUAL(URLMeshEnvComponent::ResetEnv, return rlmesh::ResetResult(););
	virtual rlmesh::StepResult StepEnv(const std::optional<rlmesh::Value>& Action)
		PURE_VIRTUAL(URLMeshEnvComponent::StepEnv, return rlmesh::StepResult(););

	/**
	 * The next chunk of actions, before the first of them reaches StepEnv. Runs on the game thread, once
	 * per chunk, for an env whose EnvMetadata sets rlmesh::ENV_CHUNK_KEY above 1.
	 */
	virtual void PlanEnv(rlmesh::Span<const rlmesh::Value> Actions) {}
	/** The current frame. Runs on the game thread, and only when RenderMode returns a mode. */
	virtual std::optional<rlmesh::Value> RenderEnv() { return std::nullopt; }
	/** A Gymnasium render mode such as "rgb_array", for an env that overrides RenderEnv. */
	virtual std::optional<std::string> RenderMode() const { return std::nullopt; }
	/**
	 * Sent to clients with the spaces, for example the reset options the env reads, its step rate
	 * (rlmesh::ENV_TICK_HZ_KEY) and its chunk (rlmesh::ENV_CHUNK_KEY).
	 */
	virtual std::optional<rlmesh::Metadata> EnvMetadata() const { return std::nullopt; }
	/** What each observation key and action component means, so a model's spec can resolve an adapter. */
	virtual std::optional<rlmesh::adapters::EnvTags> Tags() const { return std::nullopt; }

	/** How the server protects its traffic. Unset, RLMESH_PAIR_PROTECTION and RLMESH_PAIR_SUITES decide. */
	virtual std::optional<rlmesh::ServeOptions> ServeOptions() const { return std::nullopt; }

	/** Reseeded from each seeded reset before ResetEnv runs; an unseeded reset continues it. */
	FRandomStream Random;

private:
	std::unique_ptr<FRLMeshGameThreadServer> Server;
	FString ServedAddress;
};
