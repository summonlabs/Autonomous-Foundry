// Contract cases of the coordinator, the reference worker and the operator tool.
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "autonomous_foundry/coordinator.hpp"
#include "autonomous_foundry/foundry.hpp"
#include "autonomous_foundry/hash.hpp"
#include "autonomous_foundry/persistence.hpp"
#include "autonomous_foundry/process.hpp"
#include "autonomous_foundry/worker_runtime.hpp"
#include "distributed_support.hpp"
#include "test_support.hpp"

using namespace autonomous_foundry;  // NOLINT(google-build-using-namespace)
using namespace af_dist;             // NOLINT(google-build-using-namespace)

namespace {

constexpr std::uint32_t kSalt = 0x61u;

/// A coordinator inside this process, on a port of its own.
struct Server {
  explicit Server(const af_test::TestContext& ctx, bool fresh = true,
                  const std::function<void(CoordinatorConfig&)>& change = nullptr)
      : directory("af-contract") {
    std::error_code error;
    std::filesystem::create_directories(directory.child("state"), error);
    AF_DIST_REQUIRE(ctx, !error, "the state directory could not be created");
    config.endpoint.host = "127.0.0.1";
    config.state_path = directory.child("state") / "coordinator.state";
    config.workspace_root = directory.child("workspace");
    config.evaluation_concurrency = 2;
    config.fresh_start = fresh;
    config.enable_toolchain_probe = false;
    if (change) {
      change(config);
    }
  }
  void start(const af_test::TestContext& ctx) {
    coordinator = std::make_unique<FoundryCoordinator>(config);
    REQUIRE_OK(ctx, coordinator->start());
  }
  [[nodiscard]] Endpoint endpoint() const {
    Endpoint value;
    value.host = "127.0.0.1";
    value.port = coordinator->port();
    return value;
  }
  [[nodiscard]] FoundryCore& core() const { return coordinator->core(); }

  af_test::TempDirectory directory;
  CoordinatorConfig config;
  std::unique_ptr<FoundryCoordinator> coordinator;
};

void greet(const af_test::TestContext& ctx, const Server& server, ProtocolClient& client) {
  REQUIRE_OK(ctx, client.connect(server.endpoint()));
  AF_DIST_REQUIRE_OK(ctx, client.hello(ctx, SessionRole::Controller, WorkerId(), WorkerBootId(),
                                       "contract", "controller"));
}

WorkerSessionAuthority greet_worker(const af_test::TestContext& ctx, const Server& server,
                                    ProtocolClient& client, std::uint32_t worker,
                                    std::uint32_t boot) {
  REQUIRE_OK(ctx, client.connect(server.endpoint()));
  REQUIRE_VALUE(ctx, HelloAckMessage, ack,
                client.hello(ctx, SessionRole::Worker, worker_identity(kSalt, worker),
                             boot_identity(kSalt, boot), "raw", "reference"));
  return worker_session(ack, worker_identity(kSalt, worker), boot_identity(kSalt, boot));
}

/// Task, policy and one population, created through the core.
PopulationBinding define(const af_test::TestContext& ctx, FoundryCore& core,
                         std::uint32_t candidates = 1,
                         const std::function<void(TaskSpec&, FoundryPolicy&)>& change = nullptr) {
  FoundryPolicy policy = make_reference_policy(placeholder_policy_id(kSalt),
                                               PolicyGeneration::first());
  REQUIRE_VALUE(ctx, TaskSpec, task,
                reference_task(kSalt, policy.id, PolicyGeneration::first(), candidates));
  for (EvaluationRequirement& requirement : task.requirements) {
    requirement.requirement_class = RequirementClass::Optional;
  }
  if (change) {
    change(task, policy);
  }
  REQUIRE_OK(ctx, core.define_policy(policy));
  REQUIRE_OK(ctx, core.define_task(task));
  PopulationSpec spec;
  spec.name = "P";
  spec.task = task.id;
  spec.task_generation = TaskGeneration::first();
  spec.policy = policy.id;
  spec.policy_generation = PolicyGeneration::first();
  spec.candidate_budget = candidates;
  spec.worker_budget = 1;
  spec.population_index = 1;
  REQUIRE_VALUE(ctx, PopulationId, population, core.create_population(spec));
  return population_binding(population, PopulationGeneration::first(), task.id,
                            TaskGeneration::first(), policy.id, PolicyGeneration::first());
}

AssignAttemptMessage next_assignment(const af_test::TestContext& ctx, ProtocolClient& client,
                                     const WorkerSessionAuthority& session) {
  HeartbeatMessage heartbeat;
  heartbeat.session = session;
  heartbeat.sequence = 1;
  REQUIRE_VALUE(ctx, std::string, payload, encode_payload(heartbeat));
  REQUIRE_VALUE(ctx, Frame, frame,
                client.exchange(ctx, MessageType::Heartbeat, payload,
                                {MessageType::AssignAttempt}));
  REQUIRE_VALUE(ctx, AssignAttemptMessage, message, decode_assign_attempt(frame.payload));
  return message;
}

WorkerOperationAuthority authority_of(const AssignAttemptMessage& message) {
  WorkerOperationAuthority authority;
  authority.session = message.session;
  authority.population = message.package.population;
  authority.population_generation = message.package.population_generation;
  authority.task = message.package.task;
  authority.task_generation = message.package.task_generation;
  authority.candidate = message.package.candidate;
  authority.candidate_generation = message.package.candidate_generation;
  authority.attempt = message.package.attempt;
  authority.attempt_generation = message.package.attempt_generation;
  authority.assignment = message.package.assignment;
  return authority;
}

template <typename Message>
Result<Frame> ask(const af_test::TestContext& ctx, ProtocolClient& client, MessageType type,
                  const Message& message, MessageType reply) {
  std::string payload;
  AF_TRY_ASSIGN(payload, encode_payload(message));
  return client.exchange(ctx, type, std::move(payload), {reply});
}

ArtifactRef solution(std::string_view source) {
  ArtifactRef artifact;
  artifact.name = std::string(kReferenceTaskSourceArtifact);
  artifact.size_bytes = source.size();
  artifact.content_digest = sha256_hex(source);
  return artifact;
}

void publish(const af_test::TestContext& ctx, ProtocolClient& client,
             const WorkerOperationAuthority& authority) {
  CandidatePublishMessage message;
  message.authority = authority;
  message.artifacts = {solution("source")};
  message.declared_strategy = "raw";
  message.self_reported_success = true;
  AF_DIST_REQUIRE_OK(ctx, ask(ctx, client, MessageType::CandidatePublish, message,
                              MessageType::PublishAck));
}

/// Produce and evaluate one candidate through the core alone.
CandidateId produce(const af_test::TestContext& ctx, FoundryCore& core, bool evaluate) {
  WorkerRegistrationRequest request;
  request.worker = worker_identity(kSalt, 9);
  request.boot = boot_identity(kSalt, 9);
  request.label = "core";
  request.capability = "reference";
  REQUIRE_VALUE(ctx, WorkerSessionAuthority, session, core.register_worker(request));
  REQUIRE_OK(ctx, core.worker_ready(session, "reference"));
  REQUIRE_VALUE(ctx, PendingDispatch, pending, core.authorize_attempt(session));
  REQUIRE_VALUE(ctx, AttemptPackage, package,
                core.confirm_dispatch(session, pending.attempt.id, pending.attempt.generation));
  AssignAttemptMessage message;
  message.session = session;
  message.package = package;
  REQUIRE_OK(ctx, core.publish_candidate(authority_of(message), {solution("source")}, "core"));
  if (evaluate) {
    REQUIRE_VALUE(ctx, TaskSpec, task, core.task(package.task));
    REQUIRE_VALUE(ctx, PopulationRecord, population, core.population(package.population));
    for (const EvaluationRequirement& requirement : task.requirements) {
      EvaluationRecord record;
      record.candidate = package.candidate;
      record.candidate_generation = package.candidate_generation;
      record.task = package.task;
      record.task_generation = package.task_generation;
      record.population = package.population;
      record.population_generation = population.generation;
      record.evaluator =
          EvaluatorId::from_raw((static_cast<std::uint64_t>(IdKind::Evaluator) << 56) | 1u);
      record.evaluator_key = requirement.evaluator_key;
      record.requirement_class = requirement.requirement_class;
      record.outcome = EvaluationOutcome::Pass;
      record.complete = true;
      record.decided_epoch = core.epoch();
      REQUIRE_OK(ctx, core.record_evaluation(record));
    }
  }
  return package.candidate;
}

void decide(const af_test::TestContext& ctx, FoundryCore& core, PopulationId population) {
  REQUIRE_VALUE(ctx, SelectionDecision, selection, core.prepare_selection(population));
  REQUIRE_OK(ctx, core.commit_selection(selection));
  REQUIRE_VALUE(ctx, RetentionDecision, retention, core.prepare_retention(population));
  REQUIRE_OK(ctx, core.commit_retention(retention));
}

/// The coordinator's side of one worker connection, played by the case.
struct Stage {
  explicit Stage(const af_test::TestContext& ctx) : directory("af-contract") {
    REQUIRE_OK(ctx, SocketSubsystem::ensure_initialized());
    Result<TcpListener> bound = TcpListener::bind(Endpoint{});
    REQUIRE_OK(ctx, to_status(bound));
    listener = std::move(bound).value();
    config.coordinator.port = listener.port();
    config.worker = worker_identity(kSalt, 1);
    config.workspace_root = directory.child("workspace");
    std::filesystem::create_directories(config.workspace_root);
    worker = std::make_unique<ReferenceWorkerRuntime>(config);
    outcome = std::async(std::launch::async, [this] { return worker->run(); });
    Result<SocketHandle> accepted = listener.accept();
    REQUIRE_OK(ctx, to_status(accepted));
    ConnectionCallbacks callbacks;
    callbacks.on_frame = [box = inbox](const Frame& frame) {
      const std::lock_guard<std::mutex> guard(box->mutex);
      box->frames.push_back(frame);
      box->wake.notify_all();
    };
    callbacks.on_closed = [box = inbox](const Status&) {
      const std::lock_guard<std::mutex> guard(box->mutex);
      box->closed = true;
      box->wake.notify_all();
    };
    connection = std::make_shared<Connection>(std::move(accepted).value(), "worker",
                                              std::move(callbacks));
    REQUIRE_OK(ctx, connection->start());
    expect(ctx, MessageType::Hello);
    HelloAckMessage ack;
    ack.coordinator_epoch = CoordinatorEpoch::from_value(1);
    ack.run = FoundryRunId::from_raw((static_cast<std::uint64_t>(IdKind::FoundryRun) << 56) | 1u);
    ack.session = SessionId::from_raw((static_cast<std::uint64_t>(IdKind::Session) << 56) | 1u);
    ack.session_generation = WorkerSessionGeneration::first();
    say(ctx, MessageType::HelloAck, ack);
    expect(ctx, MessageType::WorkerReady);
    assignment.session.coordinator_epoch = ack.coordinator_epoch;
    assignment.session.run = ack.run;
    assignment.session.worker = config.worker;
    assignment.session.boot = worker->boot();
    assignment.session.session = ack.session;
    assignment.session.session_generation = ack.session_generation;
  }
  ~Stage() {
    if (connection) {
      connection->request_close(Status(ErrorCode::ConnectionClosed, "the case is over"));
    }
    if (outcome.valid()) {
      outcome.wait();
    }
  }
  Stage(const Stage&) = delete;
  Stage& operator=(const Stage&) = delete;

  /// The next frame of this type; heartbeats and self reports are not of interest.
  Frame expect(const af_test::TestContext& ctx, MessageType type) {
    std::unique_lock<std::mutex> lock(inbox->mutex);
    for (;;) {
      inbox->wake.wait(lock, [this] { return inbox->closed || !inbox->frames.empty(); });
      if (inbox->frames.empty()) {
        ctx.fail_at(__FILE__, __LINE__,
                    "the worker closed the connection instead of sending " +
                        std::string(message_type_name(type)));
      }
      const Frame frame = inbox->frames.front();
      inbox->frames.pop_front();
      if (frame.header.type == type) {
        return frame;
      }
    }
  }
  template <typename Message>
  void say(const af_test::TestContext& ctx, MessageType type, const Message& message) {
    REQUIRE_VALUE(ctx, std::string, payload, encode_payload(message));
    REQUIRE_OK(ctx, connection->send(type, payload));
  }
  void assign(const af_test::TestContext& ctx, std::uint64_t number) {
    const auto id = [number](IdKind kind) {
      return (static_cast<std::uint64_t>(kind) << 56) | number;
    };
    AttemptPackage& package = assignment.package;
    package.population = PopulationId::from_raw(id(IdKind::Population));
    package.population_generation = PopulationGeneration::first();
    package.task = TaskId::from_raw(id(IdKind::Task));
    package.task_generation = TaskGeneration::first();
    package.candidate = CandidateId::from_raw(id(IdKind::Candidate));
    package.candidate_generation = CandidateGeneration::first();
    package.attempt = AttemptId::from_raw(id(IdKind::Attempt));
    package.attempt_generation = AttemptGeneration::first();
    package.assignment = AssignmentId::from_raw(id(IdKind::Assignment));
    package.task_name = "task";
    say(ctx, MessageType::AssignAttempt, assignment);
    expect(ctx, MessageType::CandidatePublish);
  }
  void accept(const af_test::TestContext& ctx) {
    PublishAckMessage ack;
    ack.candidate = assignment.package.candidate;
    ack.candidate_generation = assignment.package.candidate_generation;
    ack.accepted = true;
    say(ctx, MessageType::PublishAck, ack);
  }

  af_test::TempDirectory directory;
  TcpListener listener;
  WorkerRuntimeConfig config;
  /// Shared with the callbacks, which can run a moment longer than the case.
  struct Inbox {
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<Frame> frames;
    bool closed{false};
  };
  std::shared_ptr<Inbox> inbox{std::make_shared<Inbox>()};
  AssignAttemptMessage assignment;
  std::unique_ptr<ReferenceWorkerRuntime> worker;
  std::future<Status> outcome;
  std::shared_ptr<Connection> connection;
};

}  // namespace

// -- the reference worker -----------------------------------------------------------

AF_TEST_CASE(contract_worker, serves_more_than_one_assignment) {
  Stage stage(af_ctx);
  stage.assign(af_ctx, 1);
  stage.accept(af_ctx);
  stage.assign(af_ctx, 2);
  stage.accept(af_ctx);
}

AF_TEST_CASE(contract_worker, reports_a_refused_publication_and_goes_on) {
  Stage stage(af_ctx);
  stage.assign(af_ctx, 1);
  ErrorResponseMessage refused;
  refused.code = ErrorCode::StalePopulationGeneration;
  refused.detail = "the population moved on";
  refused.in_reply_to = MessageType::CandidatePublish;
  stage.say(af_ctx, MessageType::ErrorResponse, refused);
  stage.expect(af_ctx, MessageType::AttemptFailed);
  stage.assign(af_ctx, 2);
}

AF_TEST_CASE(contract_worker, ends_cleanly_and_leaves_no_files) {
  Stage stage(af_ctx);
  stage.assign(af_ctx, 1);
  stage.accept(af_ctx);
  REQUIRE_OK(af_ctx, stage.connection->send(MessageType::ShutdownCoordinator, std::string()));
  EXPECT_OK(af_ctx, stage.outcome.get());
  EXPECT_EQ(af_ctx, stage.worker->assignments_served(), std::uint64_t{1});
  EXPECT_TRUE(af_ctx, std::filesystem::is_empty(stage.config.workspace_root));
}

// -- sessions -------------------------------------------------------------------------

AF_TEST_CASE(contract_server, connection_has_one_session) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient client;
  greet(af_ctx, server, client);
  EXPECT_NOT_OK(af_ctx, client.hello(af_ctx, SessionRole::Worker, worker_identity(kSalt, 1),
                                     boot_identity(kSalt, 1), "second", "reference"));
}

AF_TEST_CASE(contract_server, controller_needs_a_session_of_this_epoch) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient client;
  greet(af_ctx, server, client);
  QueryStatisticsMessage query;
  query.session = controller_session(client.ack());
  EXPECT_OK(af_ctx, ask(af_ctx, client, MessageType::QueryStatistics, query,
                        MessageType::StatisticsDetail));
  query.session.coordinator_epoch = CoordinatorEpoch::from_value(7);
  EXPECT_STATUS_CODE(af_ctx,
                     ask(af_ctx, client, MessageType::QueryStatistics, query,
                         MessageType::StatisticsDetail),
                     ErrorCode::StaleCoordinatorEpoch);
  ProtocolClient silent;
  REQUIRE_OK(af_ctx, silent.connect(server.endpoint()));
  query.session = controller_session(client.ack());
  EXPECT_NOT_OK(af_ctx, ask(af_ctx, silent, MessageType::QueryStatistics, query,
                            MessageType::StatisticsDetail));
}

AF_TEST_CASE(contract_server, controllers_have_different_sessions) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient first;
  ProtocolClient second;
  REQUIRE_OK(af_ctx, first.connect(server.endpoint()));
  REQUIRE_OK(af_ctx, second.connect(server.endpoint()));
  {
    // Both connections are accepted before either of them speaks.
    ProtocolClient probe;
    greet(af_ctx, server, probe);
  }
  AF_DIST_REQUIRE_OK(af_ctx, first.hello(af_ctx, SessionRole::Controller));
  AF_DIST_REQUIRE_OK(af_ctx, second.hello(af_ctx, SessionRole::Controller));
  EXPECT_TRUE(af_ctx, first.ack().session != second.ack().session);
}

AF_TEST_CASE(contract_server, worker_speaks_for_its_own_session_only) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient first;
  ProtocolClient second;
  const WorkerSessionAuthority victim = greet_worker(af_ctx, server, first, 1, 1);
  (void)greet_worker(af_ctx, server, second, 2, 2);
  EXPECT_NOT_OK(af_ctx, worker_ready(af_ctx, second, victim, "reference"));
}

AF_TEST_CASE(contract_server, registration_that_was_not_saved_can_be_repeated) {
  Server server(af_ctx);
  server.start(af_ctx);
  const std::filesystem::path state = server.directory.child("state");
  const std::filesystem::path parked = server.directory.child("parked");
  std::filesystem::rename(state, parked);
  ProtocolClient client;
  REQUIRE_OK(af_ctx, client.connect(server.endpoint()));
  EXPECT_NOT_OK(af_ctx, client.hello(af_ctx, SessionRole::Worker, worker_identity(kSalt, 1),
                                     boot_identity(kSalt, 1), "raw", "reference"));
  std::filesystem::rename(parked, state);
  EXPECT_OK(af_ctx, client.hello(af_ctx, SessionRole::Worker, worker_identity(kSalt, 1),
                                 boot_identity(kSalt, 1), "raw", "reference"));
}

AF_TEST_CASE(contract_server, protocol_violation_is_explained_before_the_end) {
  Server server(af_ctx);
  server.start(af_ctx);
  for (int round = 0; round < 20; ++round) {
    ProtocolClient client;
    greet(af_ctx, server, client);
    EXPECT_STATUS_CODE(af_ctx,
                       client.exchange(af_ctx, MessageType::StatisticsDetail, std::string(),
                                       {MessageType::ControlAck}),
                       ErrorCode::ProtocolViolation);
  }
}

// -- dispatch and results ----------------------------------------------------------------

AF_TEST_CASE(contract_server, assignment_goes_to_the_current_incarnation) {
  Server server(af_ctx);
  server.start(af_ctx);
  const PopulationBinding binding = define(af_ctx, server.core());
  ProtocolClient old_connection;
  const WorkerSessionAuthority old_session = greet_worker(af_ctx, server, old_connection, 1, 1);
  AF_DIST_REQUIRE_OK(af_ctx, worker_ready(af_ctx, old_connection, old_session, "reference"));
  ProtocolClient current;
  const WorkerSessionAuthority session = greet_worker(af_ctx, server, current, 1, 2);
  AF_DIST_REQUIRE_OK(af_ctx, worker_ready(af_ctx, current, session, "reference"));
  REQUIRE_OK(af_ctx, server.core().start_population(binding.population,
                                                    PopulationGeneration::first()));
  EXPECT_EQ(af_ctx, next_assignment(af_ctx, current, session).session.boot,
            boot_identity(kSalt, 2));
}

AF_TEST_CASE(contract_server, sent_assignment_is_dispatched_on_disk) {
  Server server(af_ctx);
  server.start(af_ctx);
  const PopulationBinding binding = define(af_ctx, server.core());
  ProtocolClient client;
  const WorkerSessionAuthority session = greet_worker(af_ctx, server, client, 1, 1);
  REQUIRE_OK(af_ctx, server.core().start_population(binding.population,
                                                    PopulationGeneration::first()));
  AF_DIST_REQUIRE_OK(af_ctx, worker_ready(af_ctx, client, session, "reference"));
  const AssignAttemptMessage message = next_assignment(af_ctx, client, session);
  REQUIRE_VALUE(af_ctx, FoundrySnapshot, saved, SnapshotStore(server.config.state_path).load());
  EXPECT_EQ(af_ctx, saved.attempts.at(message.package.attempt).state, AttemptState::Dispatched);
}

AF_TEST_CASE(contract_server, reports_after_a_publication_change_nothing) {
  Server server(af_ctx);
  server.start(af_ctx);
  const PopulationBinding binding = define(af_ctx, server.core());
  ProtocolClient client;
  const WorkerSessionAuthority session = greet_worker(af_ctx, server, client, 1, 1);
  AF_DIST_REQUIRE_OK(af_ctx, worker_ready(af_ctx, client, session, "reference"));
  REQUIRE_OK(af_ctx, server.core().start_population(binding.population,
                                                    PopulationGeneration::first()));
  const WorkerOperationAuthority authority =
      authority_of(next_assignment(af_ctx, client, session));
  publish(af_ctx, client, authority);
  SelfReportMessage claim;
  claim.authority = authority;
  claim.claim = "it works";
  claim.claimed_success = true;
  EXPECT_OK(af_ctx, ask(af_ctx, client, MessageType::SelfReport, claim, MessageType::ControlAck));
  AttemptResultMessage result;
  result.authority = authority;
  result.detail = "finished";
  EXPECT_OK(af_ctx,
            ask(af_ctx, client, MessageType::AttemptResult, result, MessageType::ControlAck));
  REQUIRE_VALUE(af_ctx, AttemptRecord, attempt, server.core().attempt(authority.attempt));
  EXPECT_TRUE(af_ctx, attempt.state != AttemptState::Failed);
}

AF_TEST_CASE(contract_server, recovered_candidate_is_evaluated_after_revalidation) {
  Server server(af_ctx, false);
  PopulationBinding binding;
  CandidateId candidate;
  {
    FoundryConfig config;
    config.foundry = FoundryId::from_raw((static_cast<std::uint64_t>(IdKind::Foundry) << 56) | 5u);
    config.run = make_foundry_run_id();
    config.id_salt = kSalt;
    FoundryCore core(config);
    binding = define(af_ctx, core);
    REQUIRE_OK(af_ctx, core.start_population(binding.population, PopulationGeneration::first()));
    candidate = produce(af_ctx, core, false);
    REQUIRE_OK(af_ctx, SnapshotStore(server.config.state_path).save(core.snapshot()));
  }
  server.start(af_ctx);
  ProtocolClient client;
  greet(af_ctx, server, client);
  // The population awaits its explicit revalidation, and this is it.
  REQUIRE_VALUE(af_ctx, RevalidationAppliedMessage, applied,
                request_revalidation(af_ctx, client, binding, "after the restart"));
  EXPECT_EQ(af_ctx, applied.state, PopulationState::Evaluating);
  await_true(af_ctx, "WAIT", [&] {
    return server.core().candidate(candidate).value().state == CandidateState::Evaluated;
  });
}

// -- controller plane -----------------------------------------------------------------------

AF_TEST_CASE(contract_server, reply_names_the_digest_the_runtime_computed) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient client;
  greet(af_ctx, server, client);
  FoundryPolicy policy =
      make_reference_policy(placeholder_policy_id(kSalt), PolicyGeneration::first());
  policy.content_digest = "not a digest";
  REQUIRE_VALUE(af_ctx, PolicyDefinedMessage, defined, define_policy(af_ctx, client, policy));
  EXPECT_EQ(af_ctx, defined.content_digest,
            server.core().policy(policy.id).value().content_digest);
}

AF_TEST_CASE(contract_server, cancellation_names_the_population_of_the_attempt) {
  Server server(af_ctx);
  server.start(af_ctx);
  const PopulationBinding binding = define(af_ctx, server.core());
  PopulationSpec spec;
  spec.name = "other";
  spec.task = binding.task;
  spec.task_generation = binding.task_generation;
  spec.policy = binding.policy;
  spec.policy_generation = binding.policy_generation;
  spec.candidate_budget = 1;
  spec.worker_budget = 1;
  spec.population_index = 1;
  REQUIRE_VALUE(af_ctx, PopulationId, other, server.core().create_population(spec));
  ProtocolClient worker;
  const WorkerSessionAuthority session = greet_worker(af_ctx, server, worker, 1, 1);
  AF_DIST_REQUIRE_OK(af_ctx, worker_ready(af_ctx, worker, session, "reference"));
  REQUIRE_OK(af_ctx, server.core().start_population(binding.population,
                                                    PopulationGeneration::first()));
  const AssignAttemptMessage assigned = next_assignment(af_ctx, worker, session);
  ProtocolClient client;
  greet(af_ctx, server, client);
  PopulationBinding wrong = binding;
  wrong.population = other;
  CancelAttemptRequestMessage cancel;
  cancel.authority = operation_authority(client.ack(), wrong);
  cancel.attempt = assigned.package.attempt;
  cancel.attempt_generation = assigned.package.attempt_generation;
  cancel.reason = "wrong population";
  EXPECT_NOT_OK(af_ctx, ask(af_ctx, client, MessageType::CancelAttemptRequest, cancel,
                            MessageType::AttemptCancelled));
  // A request bound to another policy is refused as well.
  PopulationBinding stale = binding;
  stale.policy_generation = PolicyGeneration::from_value(9);
  EXPECT_NOT_OK(af_ctx, request_revalidation(af_ctx, client, stale, "wrong policy"));
}

AF_TEST_CASE(contract_server, ancestry_does_not_name_the_candidate_itself) {
  Server server(af_ctx);
  server.start(af_ctx);
  const PopulationBinding binding =
      define(af_ctx, server.core(), 1, [](TaskSpec&, FoundryPolicy& policy) {
        policy.carry_forward_elite = true;
      });
  FoundryCore& core = server.core();
  REQUIRE_OK(af_ctx, core.start_population(binding.population, PopulationGeneration::first()));
  const CandidateId parent = produce(af_ctx, core, true);
  decide(af_ctx, core, binding.population);
  REQUIRE_OK(af_ctx, core.close_population(binding.population));
  REQUIRE_VALUE(af_ctx, PopulationId, successor, core.advance_population(binding.population, "P2"));
  ProtocolClient client;
  greet(af_ctx, server, client);
  QueryLineageMessage query;
  query.session = controller_session(client.ack());
  query.root = core.population_candidates(successor).front();
  REQUIRE_VALUE(af_ctx, Frame, frame, ask(af_ctx, client, MessageType::QueryLineage, query,
                                          MessageType::LineageDetail));
  REQUIRE_VALUE(af_ctx, LineageDetailMessage, detail, decode_lineage_detail(frame.payload));
  EXPECT_EQ(af_ctx, detail.nodes.size(), std::size_t{1});
  EXPECT_EQ(af_ctx, detail.nodes.front().candidate, parent);
}

AF_TEST_CASE(contract_server, promotion_reaches_the_local_sink) {
  Server server(af_ctx);
  server.config.promotion_sink_directory = server.directory.child("promotion");
  server.start(af_ctx);
  const PopulationBinding binding = define(af_ctx, server.core());
  FoundryCore& core = server.core();
  REQUIRE_OK(af_ctx, core.start_population(binding.population, PopulationGeneration::first()));
  (void)produce(af_ctx, core, true);
  decide(af_ctx, core, binding.population);
  ProtocolClient client;
  greet(af_ctx, server, client);
  RequestPromotionMessage request;
  request.authority = operation_authority(client.ack(), binding);
  REQUIRE_VALUE(af_ctx, Frame, frame, ask(af_ctx, client, MessageType::RequestPromotion, request,
                                          MessageType::PromotionRequestMessage));
  REQUIRE_VALUE(af_ctx, PromotionRequestMessage, answer,
                decode_promotion_request(frame.payload));
  EXPECT_EQ(af_ctx, answer.receipt.handoff, PromotionHandoffState::AcceptedForProcessing);
}

// -- start, stop, durability -----------------------------------------------------------------

AF_TEST_CASE(contract_server, counters_are_reported) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient client;
  greet(af_ctx, server, client);
  EXPECT_TRUE(af_ctx, server.coordinator->statistics().frames_received >= 1u);
}

AF_TEST_CASE(contract_server, failed_save_is_repeated) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient client;
  greet(af_ctx, server, client);
  const std::filesystem::path state = server.directory.child("state");
  const std::filesystem::path parked = server.directory.child("parked");
  std::filesystem::rename(state, parked);
  EXPECT_NOT_OK(af_ctx, define_policy(af_ctx, client,
                                      make_reference_policy(placeholder_policy_id(kSalt),
                                                            PolicyGeneration::first())));
  std::filesystem::rename(parked, state);
  await_true(af_ctx, "WAIT", [&] {
    const Result<FoundrySnapshot> saved = SnapshotStore(server.config.state_path).load();
    return saved.ok() && saved.value().policies.size() == 1u;
  });
}

AF_TEST_CASE(contract_server, fresh_start_begins_another_run) {
  Server server(af_ctx);
  server.start(af_ctx);
  const FoundryRunId first = server.core().run();
  REQUIRE_OK(af_ctx, server.coordinator->shutdown("again"));
  REQUIRE_OK(af_ctx, server.coordinator->start());
  EXPECT_TRUE(af_ctx, server.core().run() != first);
  EXPECT_FALSE(af_ctx, server.coordinator->shutting_down());
}

AF_TEST_CASE(contract_server, failed_start_gives_the_port_back) {
  REQUIRE_VALUE(af_ctx, std::uint16_t, port, reserve_free_port());
  Server server(af_ctx, true, [port](CoordinatorConfig& config) {
    config.endpoint.port = port;
    config.state_path = config.state_path.parent_path() / "missing" / "coordinator.state";
  });
  FoundryCoordinator coordinator(server.config);
  EXPECT_NOT_OK(af_ctx, coordinator.start());
  EXPECT_OK(af_ctx, TcpListener::bind(server.config.endpoint));
}

AF_TEST_CASE(contract_server, state_is_not_kept_where_shutdown_deletes) {
  Server server(af_ctx, true, [](CoordinatorConfig& config) {
    config.state_path = config.workspace_root / "coordinator.state";
    std::filesystem::create_directories(config.workspace_root);
  });
  FoundryCoordinator coordinator(server.config);
  EXPECT_NOT_OK(af_ctx, coordinator.start());
}

AF_TEST_CASE(contract_server, workers_are_told_about_the_shutdown) {
  Server server(af_ctx);
  server.start(af_ctx);
  ProtocolClient client;
  const WorkerSessionAuthority session = greet_worker(af_ctx, server, client, 1, 1);
  AF_DIST_REQUIRE_OK(af_ctx, worker_ready(af_ctx, client, session, "reference"));
  // The heartbeat is answered first; the frame after it is the notice.
  std::future<Status> stopped = std::async(std::launch::async, [&server] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    return server.coordinator->shutdown("the end");
  });
  HeartbeatMessage heartbeat;
  heartbeat.session = session;
  EXPECT_OK(af_ctx, ask(af_ctx, client, MessageType::Heartbeat, heartbeat,
                        MessageType::ShutdownCoordinator));
  EXPECT_OK(af_ctx, stopped.get());
  // The last snapshot describes the end: nobody is connected any more.
  REQUIRE_VALUE(af_ctx, FoundrySnapshot, saved, SnapshotStore(server.config.state_path).load());
  EXPECT_EQ(af_ctx, saved.workers.at(session.worker).state, WorkerState::Offline);
}

// -- operator tool -----------------------------------------------------------------------------

AF_TEST_CASE(contract_tool, exit_codes_tell_what_happened) {
  const std::filesystem::path tool =
      require_executable(af_ctx, locate_executable("AF_CLI_EXE", "af_cli.exe"), "af_cli");
  af_test::TempDirectory directory("af-contract");
  FoundryConfig config;
  config.foundry = FoundryId::from_raw((static_cast<std::uint64_t>(IdKind::Foundry) << 56) | 5u);
  config.run = make_foundry_run_id();
  const std::filesystem::path state = directory.child("state");
  REQUIRE_OK(af_ctx, SnapshotStore(state).save(FoundryCore(config).snapshot()));
  const std::string unknown =
      std::to_string((static_cast<std::uint64_t>(IdKind::Candidate) << 56) | 1u);
  const auto run = [&](std::vector<std::string> arguments) {
    ChildProcessOptions options;
    options.executable = tool;
    options.arguments = {"--state", state.string()};
    options.arguments.insert(options.arguments.end(), arguments.begin(), arguments.end());
    return af_test::require_value(af_ctx, run_process(options), "af_cli", __FILE__, __LINE__)
        .exit_code;
  };
  EXPECT_EQ(af_ctx, run({"check"}), 0);
  EXPECT_EQ(af_ctx, run({"show-evaluations", unknown}), 2);
  EXPECT_EQ(af_ctx, run({"show-lineage", unknown}), 2);
  EXPECT_EQ(af_ctx, run({"check", "surplus"}), 3);
}
