// Contract cases of the runtime core, the durable image and the transport.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "autonomous_foundry/evaluator.hpp"
#include "autonomous_foundry/foundry.hpp"
#include "autonomous_foundry/hash.hpp"
#include "autonomous_foundry/persistence.hpp"
#include "autonomous_foundry/protocol.hpp"
#include "autonomous_foundry/transport.hpp"
#include "autonomous_foundry/workspace.hpp"
#include "test_fixture.hpp"
#include "test_support.hpp"

using namespace autonomous_foundry;  // NOLINT(google-build-using-namespace)

namespace {

using Change = std::function<void(TaskSpec&, FoundryPolicy&)>;

/// A running population whose task and policy the case changes first.
void build(const af_test::TestContext& ctx, af_test::FoundryFixture& fixture,
           std::uint32_t candidates, const Change& change) {
  TaskSpec task = af_test::make_task(TaskId(), PolicyId(), candidates);
  FoundryPolicy policy = af_test::make_policy(PolicyId());
  if (change) {
    change(task, policy);
  }
  REQUIRE_VALUE(ctx, PolicyId, policy_id, fixture.core.define_policy(policy));
  task.policy = policy_id;
  task.policy_generation = PolicyGeneration::first();
  REQUIRE_VALUE(ctx, TaskId, task_id, fixture.core.define_task(task));
  PopulationSpec spec;
  spec.name = "P1";
  spec.task = task_id;
  spec.task_generation = TaskGeneration::first();
  spec.policy = policy_id;
  spec.policy_generation = PolicyGeneration::first();
  spec.candidate_budget = candidates;
  spec.worker_budget = 4;
  spec.population_index = 1;
  REQUIRE_VALUE(ctx, PopulationId, population, fixture.core.create_population(spec));
  REQUIRE_OK(ctx, fixture.core.start_population(population, PopulationGeneration::first()));
  fixture.task = task_id;
  fixture.policy = policy_id;
  fixture.population = population;
}

EvaluationRequirement optional(std::string key, double weight = 1.0) {
  EvaluationRequirement requirement;
  requirement.requirement_class = RequirementClass::Optional;
  requirement.evaluator_key = std::move(key);
  requirement.ranking_weight = weight;
  return requirement;
}

/// Quality is the only factor that counts.
void rank_by_quality(TaskSpec& task, FoundryPolicy& policy,
                     std::vector<EvaluationRequirement> requirements) {
  task.requirements = std::move(requirements);
  policy.selection.factors.erase(policy.selection.factors.begin() + 1,
                                 policy.selection.factors.begin() + 3);
}

struct Running {
  WorkerSessionAuthority session;
  WorkerOperationAuthority authority;
};

Running dispatch(const af_test::TestContext& ctx, FoundryCore& core,
                 const WorkerSessionAuthority& session) {
  REQUIRE_VALUE(ctx, PendingDispatch, pending, core.authorize_attempt(session));
  REQUIRE_VALUE(ctx, AttemptPackage, package,
                core.confirm_dispatch(session, pending.attempt.id, pending.attempt.generation));
  Running running;
  running.session = session;
  running.authority.session = session;
  running.authority.population = package.population;
  running.authority.population_generation = package.population_generation;
  running.authority.task = package.task;
  running.authority.task_generation = package.task_generation;
  running.authority.candidate = package.candidate;
  running.authority.candidate_generation = package.candidate_generation;
  running.authority.attempt = package.attempt;
  running.authority.attempt_generation = package.attempt_generation;
  running.authority.assignment = package.assignment;
  return running;
}

CandidateId produce(const af_test::TestContext& ctx, af_test::FoundryFixture& fixture,
                    std::uint32_t slot) {
  const WorkerSessionAuthority session = af_test::connect_worker(ctx, fixture.core, slot);
  return af_test::produce_candidate(ctx, fixture.core, session, "source " + std::to_string(slot),
                                    "strategy-" + std::to_string(slot));
}

void score(const af_test::TestContext& ctx, FoundryCore& core, CandidateId id, std::string_view key,
           double value, EvaluatorKind kind = EvaluatorKind::PortableReference) {
  af_test::record_evidence(ctx, core, af_test::load_candidate(ctx, core, id), key,
                           EvaluationOutcome::Pass, kind, RequirementClass::Optional, true, value);
}

struct Score {
  std::string key;
  double value;
  EvaluatorKind kind{EvaluatorKind::PortableReference};
};

/// Two evaluated candidates, in the order they were produced. Production goes
/// on only when nothing is under evaluation any more.
std::pair<CandidateId, CandidateId> two(const af_test::TestContext& ctx,
                                        af_test::FoundryFixture& fixture,
                                        const std::vector<Score>& first_scores,
                                        const std::vector<Score>& second_scores) {
  const auto evaluated = [&](std::uint32_t slot, const std::vector<Score>& scores) {
    const CandidateId id = produce(ctx, fixture, slot);
    for (const Score& entry : scores) {
      score(ctx, fixture.core, id, entry.key, entry.value, entry.kind);
    }
    return id;
  };
  const CandidateId first = evaluated(1, first_scores);
  af_test::reopen_population_for_dispatch(ctx, fixture);
  return {first, evaluated(2, second_scores)};
}

Status reload(const FoundryCore& core) {
  const Result<std::string> image = serialize_snapshot(core.snapshot());
  return image.ok() ? to_status(deserialize_snapshot(image.value())) : image.status();
}

WorkerRegistrationRequest registration(std::uint32_t worker, std::uint32_t boot) {
  WorkerRegistrationRequest request;
  request.worker = af_test::worker_identity(worker);
  request.boot = af_test::boot_identity(boot);
  request.label = "worker";
  request.capability = "reference";
  return request;
}

CandidateState state_of(const af_test::TestContext& ctx, FoundryCore& core, CandidateId id) {
  return af_test::load_candidate(ctx, core, id).state;
}

/// A snapshot image whose records are rearranged and signed again.
std::string rewrite(const std::string& image, const std::function<void(std::string&)>& change) {
  std::string payload = image.substr(24);
  change(payload);
  std::string out = image.substr(0, 8);
  const std::uint64_t length = payload.size();
  for (unsigned index = 0; index < 8; ++index) {
    out.push_back(static_cast<char>((length >> (8 * index)) & 0xFFu));
  }
  const std::uint32_t crc = crc32c(payload);
  for (unsigned index = 0; index < 4; ++index) {
    out.push_back(static_cast<char>((crc >> (8 * index)) & 0xFFu));
  }
  return out + image.substr(20, 4) + payload;
}
std::uint32_t read_u32(const std::string& text, std::size_t at) {
  std::uint32_t value = 0;
  for (unsigned index = 0; index < 4; ++index) {
    value |= static_cast<std::uint32_t>(static_cast<unsigned char>(text[at + index])) << (8 * index);
  }
  return value;
}
void write_u32(std::string& text, std::size_t at, std::uint32_t value) {
  for (unsigned index = 0; index < 4; ++index) {
    text[at + index] = static_cast<char>((value >> (8 * index)) & 0xFFu);
  }
}

}  // namespace

// -- budgets -------------------------------------------------------------------

AF_TEST_CASE(contract, active_attempt_limit_is_free_again_after_a_publication) {
  af_test::FoundryFixture fixture(af_test::make_config(9001));
  build(af_ctx, fixture, 3, [](TaskSpec&, FoundryPolicy& policy) {
    policy.budgets.max_active_attempts = 1;
  });
  (void)af_test::drive_full_candidate(af_ctx, fixture, 1, af_test::FullEvidence{});
  af_test::reopen_population_for_dispatch(af_ctx, fixture);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 2);
  EXPECT_OK(af_ctx, fixture.core.authorize_attempt(session));
}

AF_TEST_CASE(contract, failed_attempts_spend_the_retry_budget) {
  af_test::FoundryFixture fixture(af_test::make_config(9002));
  build(af_ctx, fixture, 1, [](TaskSpec&, FoundryPolicy& policy) {
    policy.budgets.max_retries = 1;
  });
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  const Running first = dispatch(af_ctx, fixture.core, session);
  REQUIRE_OK(af_ctx, fixture.core.report_attempt_failure(first.authority, "first"));
  const Running retry = dispatch(af_ctx, fixture.core, session);
  REQUIRE_OK(af_ctx, fixture.core.report_attempt_failure(retry.authority, "second"));
  EXPECT_EQ(af_ctx, state_of(af_ctx, fixture.core, first.authority.candidate),
            CandidateState::ProductionFailed);
}

AF_TEST_CASE(contract, slot_without_retries_does_not_stay_open_after_a_disconnect) {
  af_test::FoundryFixture fixture(af_test::make_config(9003));
  build(af_ctx, fixture, 2, [](TaskSpec&, FoundryPolicy& policy) {
    policy.budgets.max_retries = 0;
  });
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  const Running lost = dispatch(af_ctx, fixture.core, session);
  REQUIRE_OK(af_ctx, fixture.core.worker_disconnected(session, "gone"));
  EXPECT_EQ(af_ctx, state_of(af_ctx, fixture.core, lost.authority.candidate),
            CandidateState::ProductionFailed);
  const WorkerSessionAuthority other = af_test::connect_worker(af_ctx, fixture.core, 2);
  EXPECT_OK(af_ctx, fixture.core.authorize_attempt(other));
}

AF_TEST_CASE(contract, evaluation_attempts_are_limited) {
  af_test::FoundryFixture fixture(af_test::make_config(9004));
  build(af_ctx, fixture, 1, [](TaskSpec& task, FoundryPolicy& policy) {
    rank_by_quality(task, policy, {optional("one"), optional("two")});
    policy.budgets.max_evaluation_attempts = 1;
  });
  const CandidateId id = produce(af_ctx, fixture, 1);
  score(af_ctx, fixture.core, id, "one", 1.0);
  EvaluationRecord second = fixture.core.candidate_evaluations(id).front();
  second.id = EvaluationId();
  second.evaluator_key = "two";
  EXPECT_STATUS_CODE(af_ctx, fixture.core.record_evaluation(second), ErrorCode::BudgetExhausted);
  EXPECT_TRUE(af_ctx, fixture.core.candidates_awaiting_evaluation().empty());
}

AF_TEST_CASE(contract, retained_candidates_are_limited_by_the_budget) {
  af_test::FoundryFixture fixture(af_test::make_config(9005));
  build(af_ctx, fixture, 2, [](TaskSpec& task, FoundryPolicy& policy) {
    rank_by_quality(task, policy, {optional("one")});
    task.budgets.max_retained_candidates = 1;
  });
  (void)two(af_ctx, fixture, {{"one", 1.0}}, {{"one", 2.0}});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_selection(selection));
  REQUIRE_VALUE(af_ctx, RetentionDecision, retention,
                fixture.core.prepare_retention(fixture.population));
  EXPECT_EQ(af_ctx, retention.retained.size(), std::size_t{1});
}

AF_TEST_CASE(contract, task_budget_limits_its_populations) {
  af_test::FoundryFixture fixture(af_test::make_config(9006));
  build(af_ctx, fixture, 1, [](TaskSpec& task, FoundryPolicy&) {
    task.budgets.max_candidates = 1;
  });
  PopulationSpec spec;
  spec.name = "P2";
  spec.task = fixture.task;
  spec.task_generation = TaskGeneration::first();
  spec.policy = fixture.policy;
  spec.policy_generation = PolicyGeneration::first();
  spec.candidate_budget = 2;
  spec.worker_budget = 1;
  spec.population_index = 1;
  EXPECT_STATUS_CODE(af_ctx, fixture.core.create_population(spec), ErrorCode::BudgetExhausted);
}

AF_TEST_CASE(contract, undeclared_budget_kind_is_refused) {
  BudgetLedger ledger;
  const auto kind = static_cast<BudgetKind>(200);
  EXPECT_STATUS_CODE(af_ctx, ledger.reserve(kind), ErrorCode::InvalidArgument);
  EXPECT_STATUS_CODE(af_ctx, ledger.consume(kind), ErrorCode::InvalidArgument);
}

// -- attempts and workers --------------------------------------------------------

AF_TEST_CASE(contract, unsent_assignment_of_a_lost_worker_is_cancelled) {
  af_test::FoundryFixture fixture(af_test::make_config(9010));
  build(af_ctx, fixture, 1, nullptr);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  REQUIRE_VALUE(af_ctx, PendingDispatch, pending, fixture.core.authorize_attempt(session));
  REQUIRE_OK(af_ctx, fixture.core.worker_disconnected(session, "gone"));
  REQUIRE_VALUE(af_ctx, AttemptRecord, attempt, fixture.core.attempt(pending.attempt.id));
  EXPECT_EQ(af_ctx, attempt.state, AttemptState::Cancelled);
}

AF_TEST_CASE(contract, revalidation_ends_work_in_flight) {
  af_test::FoundryFixture fixture(af_test::make_config(9011));
  build(af_ctx, fixture, 1, nullptr);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  const Running running = dispatch(af_ctx, fixture.core, session);
  af_test::reopen_population_for_dispatch(af_ctx, fixture);
  REQUIRE_VALUE(af_ctx, AttemptRecord, attempt, fixture.core.attempt(running.authority.attempt));
  EXPECT_EQ(af_ctx, attempt.state, AttemptState::OutcomeUnknown);
  // The worker is free, and the slot can be produced under the new generation.
  EXPECT_OK(af_ctx, fixture.core.authorize_attempt(session));
}

AF_TEST_CASE(contract, failure_report_does_not_rewrite_a_published_attempt) {
  af_test::FoundryFixture fixture(af_test::make_config(9012));
  build(af_ctx, fixture, 1, nullptr);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  const Running running = dispatch(af_ctx, fixture.core, session);
  ArtifactRef artifact;
  artifact.name = std::string(kReferenceTaskSourceArtifact);
  artifact.size_bytes = 1;
  artifact.content_digest = sha256_hex("x");
  REQUIRE_OK(af_ctx, fixture.core.publish_candidate(running.authority, {artifact}, "s"));
  EXPECT_NOT_OK(af_ctx, fixture.core.report_attempt_failure(running.authority, "late"));
  REQUIRE_VALUE(af_ctx, AttemptRecord, attempt, fixture.core.attempt(running.authority.attempt));
  EXPECT_EQ(af_ctx, attempt.state, AttemptState::Published);
}

AF_TEST_CASE(contract, unknown_outcome_frees_the_worker) {
  af_test::FoundryFixture fixture(af_test::make_config(9013));
  build(af_ctx, fixture, 1, nullptr);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  const Running running = dispatch(af_ctx, fixture.core, session);
  REQUIRE_OK(af_ctx,
             fixture.core.force_attempt_outcome_unknown(running.authority.attempt, "operator"));
  EXPECT_OK(af_ctx, fixture.core.authorize_attempt(session));
}

AF_TEST_CASE(contract, cancelled_output_is_not_revalidated) {
  af_test::FoundryFixture fixture(af_test::make_config(9014));
  build(af_ctx, fixture, 1, nullptr);
  const CandidateId id = produce(af_ctx, fixture, 1);
  REQUIRE_OK(af_ctx, fixture.core.request_population_revalidation(fixture.population, "check"));
  REQUIRE_OK(af_ctx, fixture.core.cancel_attempt(
                         af_test::load_candidate(af_ctx, fixture.core, id).attempt, "operator"));
  REQUIRE_VALUE(af_ctx, PopulationRecord, population,
                fixture.core.population(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.revalidate_population(fixture.population, population.generation,
                                                        "again"));
  EXPECT_TRUE(af_ctx, candidate_state_is_terminal(state_of(af_ctx, fixture.core, id)));
}

AF_TEST_CASE(contract, replaced_incarnation_cannot_come_back) {
  FoundryCore core(af_test::make_config(9015));
  REQUIRE_OK(af_ctx, core.register_worker(registration(1, 1)));
  REQUIRE_VALUE(af_ctx, WorkerSessionAuthority, current,
                core.register_worker(registration(1, 2)));
  EXPECT_STATUS_CODE(af_ctx, core.register_worker(registration(1, 1)), ErrorCode::StaleWorkerBoot);
  EXPECT_OK(af_ctx, core.worker_ready(current, "reference"));
}

AF_TEST_CASE(contract, replaced_incarnation_is_known_after_a_restart) {
  af_test::FoundryFixture fixture(af_test::make_config(9016));
  build(af_ctx, fixture, 1, nullptr);
  (void)produce(af_ctx, fixture, 1);
  REQUIRE_OK(af_ctx, fixture.core.register_worker(registration(1, 7)));
  af_test::FoundryFixture restarted(af_test::make_config(9016));
  REQUIRE_OK(af_ctx, restarted.core.recover(fixture.core.snapshot()));
  EXPECT_STATUS_CODE(af_ctx, restarted.core.register_worker(registration(1, 1)),
                     ErrorCode::StaleWorkerBoot);
}

AF_TEST_CASE(contract, rejected_worker_stays_rejected_and_loses_its_work) {
  af_test::FoundryFixture fixture(af_test::make_config(9017));
  build(af_ctx, fixture, 1, nullptr);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  const Running running = dispatch(af_ctx, fixture.core, session);
  REQUIRE_OK(af_ctx, fixture.core.reject_worker_session(session, "misbehaved"));
  REQUIRE_VALUE(af_ctx, AttemptRecord, attempt, fixture.core.attempt(running.authority.attempt));
  EXPECT_TRUE(af_ctx, attempt_state_is_terminal(attempt.state));
  EXPECT_STATUS_CODE(af_ctx, fixture.core.register_worker(registration(1, 1)),
                     ErrorCode::AuthorityWithdrawn);
}

AF_TEST_CASE(contract, second_connection_cannot_take_over_a_session_awaiting_revalidation) {
  FoundryCore core(af_test::make_config(9018));
  REQUIRE_OK(af_ctx, core.register_worker(registration(1, 1)));
  FoundryCore restarted(af_test::make_config(9018));
  REQUIRE_OK(af_ctx, restarted.recover(core.snapshot()));
  REQUIRE_VALUE(af_ctx, WorkerSessionAuthority, session,
                restarted.register_worker(registration(1, 1)));
  EXPECT_STATUS_CODE(af_ctx, restarted.register_worker(registration(1, 1)),
                     ErrorCode::AlreadyExists);
  EXPECT_OK(af_ctx, restarted.revalidate_worker(session, "back"));
}

AF_TEST_CASE(contract, revised_task_gets_no_work_and_no_evaluation) {
  af_test::FoundryFixture fixture(af_test::make_config(9019));
  build(af_ctx, fixture, 2, nullptr);
  const CandidateId id = produce(af_ctx, fixture, 1);
  af_test::reopen_population_for_dispatch(af_ctx, fixture);
  REQUIRE_VALUE(af_ctx, TaskSpec, task, fixture.core.task(fixture.task));
  task.objective = "something else";
  REQUIRE_OK(af_ctx, fixture.core.revise_task(fixture.task, task));
  EXPECT_TRUE(af_ctx, fixture.core.candidates_awaiting_evaluation().empty());
  EXPECT_NOT_OK(af_ctx, fixture.core.begin_evaluation(id));
}

AF_TEST_CASE(contract, revised_task_is_not_dispatched) {
  af_test::FoundryFixture fixture(af_test::make_config(9020));
  build(af_ctx, fixture, 1, nullptr);
  REQUIRE_VALUE(af_ctx, TaskSpec, task, fixture.core.task(fixture.task));
  task.objective = "something else";
  REQUIRE_OK(af_ctx, fixture.core.revise_task(fixture.task, task));
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  EXPECT_STATUS_CODE(af_ctx, fixture.core.authorize_attempt(session), ErrorCode::Unavailable);
}

// -- evidence ----------------------------------------------------------------------

AF_TEST_CASE(contract, incomplete_pass_satisfies_nothing) {
  af_test::FoundryFixture fixture(af_test::make_config(9030));
  build(af_ctx, fixture, 1, nullptr);
  const CandidateId id = produce(af_ctx, fixture, 1);
  af_test::record_evidence(af_ctx, fixture.core, af_test::load_candidate(af_ctx, fixture.core, id),
                           kEvaluatorSourcePolicy, EvaluationOutcome::Pass,
                           EvaluatorKind::SourcePolicy, RequirementClass::Mandatory, false, 0.0);
  EvaluationRecord unfinished = fixture.core.candidate_evaluations(id).front();
  unfinished.id = EvaluationId();
  unfinished.evaluator_key = std::string(kEvaluatorCompileAndRun);
  unfinished.kind = EvaluatorKind::ProcessCommand;
  unfinished.complete = false;
  (void)fixture.core.record_evaluation(unfinished);
  REQUIRE_VALUE(af_ctx, std::vector<EvaluationRequirement>, pending,
                fixture.core.pending_evaluations(id));
  const bool open = std::any_of(pending.begin(), pending.end(), [](const auto& requirement) {
    return requirement.evaluator_key == kEvaluatorCompileAndRun;
  });
  EXPECT_TRUE(af_ctx, open);
}

AF_TEST_CASE(contract, evidence_needs_published_output) {
  af_test::FoundryFixture fixture(af_test::make_config(9031));
  build(af_ctx, fixture, 1, nullptr);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  const Running running = dispatch(af_ctx, fixture.core, session);
  EvaluationRecord early;
  early.candidate = running.authority.candidate;
  early.candidate_generation = running.authority.candidate_generation;
  early.task = running.authority.task;
  early.task_generation = running.authority.task_generation;
  early.population = running.authority.population;
  early.population_generation = running.authority.population_generation;
  early.evaluator = EvaluatorId::from_raw((static_cast<std::uint64_t>(IdKind::Evaluator) << 56) | 1u);
  early.evaluator_key = std::string(kEvaluatorCompileAndRun);
  early.kind = EvaluatorKind::ProcessCommand;
  early.outcome = EvaluationOutcome::Pass;
  early.complete = true;
  EXPECT_NOT_OK(af_ctx, fixture.core.record_evaluation(early));
}

AF_TEST_CASE(contract, evaluation_identity_is_used_once) {
  af_test::FoundryFixture fixture(af_test::make_config(9032));
  build(af_ctx, fixture, 1, nullptr);
  const CandidateId id = produce(af_ctx, fixture, 1);
  score(af_ctx, fixture.core, id, kEvaluatorPerformance, 1.0);
  EvaluationRecord other = fixture.core.candidate_evaluations(id).front();
  other.evaluator_key = std::string(kEvaluatorParsimony);
  // The record is either refused or kept. It is not acknowledged and dropped.
  const Status recorded = fixture.core.record_evaluation(other);
  EXPECT_EQ(af_ctx, recorded.ok(), fixture.core.candidate_evaluations(id).size() == 2u);
}

// -- selection and retention ----------------------------------------------------------

AF_TEST_CASE(contract, self_reported_score_does_not_rank) {
  af_test::FoundryFixture fixture(af_test::make_config(9040));
  build(af_ctx, fixture, 2, [](TaskSpec& task, FoundryPolicy& policy) {
    rank_by_quality(task, policy, {optional("one")});
  });
  const auto candidates =
      two(af_ctx, fixture, {{"one", 2.0}},
          {{"claim", 1000.0, EvaluatorKind::WorkerSelfReport}, {"one", 1.0}});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  EXPECT_EQ(af_ctx, selection.selected, candidates.first);
}

AF_TEST_CASE(contract, undeclared_evaluator_does_not_rank) {
  af_test::FoundryFixture fixture(af_test::make_config(9041));
  build(af_ctx, fixture, 2, [](TaskSpec& task, FoundryPolicy& policy) {
    rank_by_quality(task, policy, {optional("one")});
  });
  const auto candidates =
      two(af_ctx, fixture, {{"one", 2.0}}, {{"undeclared", 1000.0}, {"one", 1.0}});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  EXPECT_EQ(af_ctx, selection.selected, candidates.first);
}

AF_TEST_CASE(contract, requirement_weight_applies_to_the_ranking) {
  af_test::FoundryFixture fixture(af_test::make_config(9042));
  build(af_ctx, fixture, 2, [](TaskSpec& task, FoundryPolicy& policy) {
    rank_by_quality(task, policy, {optional("important", 10.0), optional("minor", 0.1)});
  });
  const auto candidates = two(af_ctx, fixture, {{"important", 5.0}, {"minor", 0.0}},
                              {{"important", 0.0}, {"minor", 9.0}});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  EXPECT_EQ(af_ctx, selection.selected, candidates.first);
}

AF_TEST_CASE(contract, score_below_its_floor_does_not_rank) {
  af_test::FoundryFixture fixture(af_test::make_config(9043));
  build(af_ctx, fixture, 2, [](TaskSpec& task, FoundryPolicy& policy) {
    EvaluationRequirement one = optional("one");
    one.has_score_floor = true;
    one.score_floor = 10.0;
    rank_by_quality(task, policy, {one, optional("two")});
  });
  const auto candidates =
      two(af_ctx, fixture, {{"one", 0.0}, {"two", 3.0}}, {{"one", 9.0}, {"two", 0.0}});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  EXPECT_EQ(af_ctx, selection.selected, candidates.first);
}

AF_TEST_CASE(contract, ranking_total_is_always_a_number) {
  af_test::FoundryFixture fixture(af_test::make_config(9044));
  build(af_ctx, fixture, 1, [](TaskSpec& task, FoundryPolicy& policy) {
    task.requirements = {optional("performance")};
    policy.selection.factors[1].kind = RankingFactorKind::EfficiencyScore;
    policy.selection.factors[1].direction = RankingDirection::LowerIsBetter;
    policy.selection.factors[1].weight = 3.0;
  });
  const CandidateId id = produce(af_ctx, fixture, 1);
  score(af_ctx, fixture.core, id, "performance", std::numeric_limits<double>::max());
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  EXPECT_TRUE(af_ctx, std::isfinite(selection.ranking.front().total_score));
}

AF_TEST_CASE(contract, winner_of_a_commit_is_the_one_state_leads_to) {
  af_test::FoundryFixture fixture(af_test::make_config(9045));
  build(af_ctx, fixture, 2, [](TaskSpec& task, FoundryPolicy& policy) {
    rank_by_quality(task, policy, {optional("one")});
  });
  const auto candidates = two(af_ctx, fixture, {{"one", 2.0}}, {{"one", 1.0}});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  SelectionDecision forged = selection;
  forged.selected = candidates.second;
  EXPECT_NOT_OK(af_ctx, fixture.core.commit_selection(forged));
  EXPECT_OK(af_ctx, fixture.core.commit_selection(selection));
}

AF_TEST_CASE(contract, retained_set_of_a_commit_is_the_one_state_leads_to) {
  af_test::FoundryFixture fixture(af_test::make_config(9046));
  build(af_ctx, fixture, 2, [](TaskSpec& task, FoundryPolicy& policy) {
    rank_by_quality(task, policy, {optional("one")});
    policy.retention.retain_top_k = 1;
  });
  const auto candidates = two(af_ctx, fixture, {{"one", 2.0}}, {{"one", 1.0}});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_selection(selection));
  REQUIRE_VALUE(af_ctx, RetentionDecision, retention,
                fixture.core.prepare_retention(fixture.population));
  RetentionDecision forged = retention;
  forged.retained.push_back(candidates.second);
  forged.retired.clear();
  EXPECT_NOT_OK(af_ctx, fixture.core.commit_retention(forged));
  REQUIRE_OK(af_ctx, fixture.core.commit_retention(retention));

  // The released candidate keeps its lineage node, and the node says so.
  bool retired = false;
  for (const LineageNode& node : fixture.core.lineage_nodes()) {
    retired = retired || (node.candidate == candidates.second && node.retired);
  }
  EXPECT_TRUE(af_ctx, retired);
}

AF_TEST_CASE(contract, closure_needs_retention_for_the_current_selection) {
  af_test::FoundryFixture fixture(af_test::make_config(9047));
  build(af_ctx, fixture, 1, nullptr);
  (void)af_test::drive_full_candidate(af_ctx, fixture, 1, af_test::FullEvidence{});
  REQUIRE_VALUE(af_ctx, SelectionDecision, first,
                fixture.core.prepare_selection(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_selection(first));
  REQUIRE_VALUE(af_ctx, RetentionDecision, retention,
                fixture.core.prepare_retention(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_retention(retention));
  REQUIRE_VALUE(af_ctx, SelectionDecision, second,
                fixture.core.prepare_selection(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_selection(second));
  EXPECT_NOT_OK(af_ctx, fixture.core.close_population(fixture.population));
  REQUIRE_VALUE(af_ctx, RetentionDecision, renewed,
                fixture.core.prepare_retention(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_retention(renewed));
  EXPECT_OK(af_ctx, fixture.core.close_population(fixture.population));
}

// -- durable state -----------------------------------------------------------------------

AF_TEST_CASE(contract, state_with_many_closure_blockers_can_be_loaded) {
  af_test::FoundryFixture fixture(af_test::make_config(9050));
  build(af_ctx, fixture, 70, nullptr);
  const WorkerSessionAuthority session = af_test::connect_worker(af_ctx, fixture.core, 1);
  for (int index = 0; index < 70; ++index) {
    (void)af_test::produce_candidate(af_ctx, fixture.core, session, "s" + std::to_string(index),
                                     "s");
    if (index + 1 < 70) {
      REQUIRE_OK(af_ctx, fixture.core.request_population_revalidation(fixture.population, "next"));
      REQUIRE_VALUE(af_ctx, PopulationRecord, population,
                    fixture.core.population(fixture.population));
      REQUIRE_OK(af_ctx, fixture.core.revalidate_population(fixture.population,
                                                            population.generation, "next"));
      // Production resumes only while nothing is under evaluation.
      for (const CandidateId id : fixture.core.population_candidates(fixture.population)) {
        const CandidateRecord candidate = af_test::load_candidate(af_ctx, fixture.core, id);
        if (candidate.state == CandidateState::Evaluating) {
          af_test::record_full_evidence(af_ctx, fixture.core, candidate, EvaluationOutcome::Pass,
                                        EvaluatorKind::ProcessCommand, 1.0);
        }
      }
      REQUIRE_OK(af_ctx, fixture.core.request_population_revalidation(fixture.population, "next"));
      REQUIRE_VALUE(af_ctx, PopulationRecord, reopened,
                    fixture.core.population(fixture.population));
      REQUIRE_OK(af_ctx, fixture.core.revalidate_population(fixture.population,
                                                            reopened.generation, "next"));
    }
  }
  // Every candidate awaits revalidation, and each of them blocks closure.
  REQUIRE_OK(af_ctx, fixture.core.request_population_revalidation(fixture.population, "all"));
  EXPECT_NOT_OK(af_ctx, fixture.core.close_population(fixture.population));
  EXPECT_OK(af_ctx, reload(fixture.core));
}

AF_TEST_CASE(contract, state_with_a_long_reason_can_be_loaded) {
  af_test::FoundryFixture fixture(af_test::make_config(9051));
  build(af_ctx, fixture, 1, nullptr);
  const CandidateId id = produce(af_ctx, fixture, 1);
  REQUIRE_OK(af_ctx, fixture.core.cancel_attempt(
                         af_test::load_candidate(af_ctx, fixture.core, id).attempt,
                         std::string(kMaxDiagnosticsLength, 'r')));
  EXPECT_OK(af_ctx, reload(fixture.core));
}

AF_TEST_CASE(contract, state_with_short_requirement_names_can_be_loaded) {
  af_test::FoundryFixture fixture(af_test::make_config(9052));
  build(af_ctx, fixture, 1, [](TaskSpec& task, FoundryPolicy&) {
    task.requirements.resize(1);
    for (int index = 0; index < 31; ++index) {
      task.requirements.push_back(
          optional(std::string(1, static_cast<char>(index < 26 ? 'a' + index : 'A' + index - 26))));
    }
  });
  const CandidateId id = produce(af_ctx, fixture, 1);
  af_test::record_evidence(af_ctx, fixture.core, af_test::load_candidate(af_ctx, fixture.core, id),
                           kEvaluatorCompileAndRun, EvaluationOutcome::Pass,
                           EvaluatorKind::ProcessCommand, RequirementClass::Mandatory, false, 0.0);
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_selection(selection));
  REQUIRE_VALUE(af_ctx, RetentionDecision, retention,
                fixture.core.prepare_retention(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_retention(retention));
  REQUIRE_OK(af_ctx, fixture.core.prepare_promotion_request(fixture.population));
  EXPECT_OK(af_ctx, reload(fixture.core));
}

AF_TEST_CASE(contract, recovery_never_issues_an_existing_identity) {
  af_test::FoundryFixture fixture(af_test::make_config(9053));
  build(af_ctx, fixture, 1, nullptr);
  FoundrySnapshot snapshot = fixture.core.snapshot();
  snapshot.id_counters = {};
  FoundryCore restarted(af_test::make_config(9053));
  REQUIRE_OK(af_ctx, restarted.recover(snapshot));
  EXPECT_OK(af_ctx, restarted.define_policy(af_test::make_policy(PolicyId())));
}

AF_TEST_CASE(contract, image_without_its_identity_header_is_refused) {
  FoundryCore core(af_test::make_config(9054));
  REQUIRE_VALUE(af_ctx, std::string, image, serialize_snapshot(core.snapshot()));
  const std::string headless = rewrite(image, [](std::string& payload) {
    const std::uint32_t body = read_u32(payload, 5);
    payload.erase(4, 5u + body);
    write_u32(payload, 0, read_u32(payload, 0) - 1u);
  });
  EXPECT_NOT_OK(af_ctx, deserialize_snapshot(headless));
  const std::string doubled = rewrite(image, [](std::string& payload) {
    const std::uint32_t body = read_u32(payload, 5);
    payload.insert(4, payload.substr(4, 5u + body));
    write_u32(payload, 0, read_u32(payload, 0) + 1u);
  });
  EXPECT_NOT_OK(af_ctx, deserialize_snapshot(doubled));
}

AF_TEST_CASE(contract, population_with_a_missing_candidate_is_refused) {
  af_test::FoundryFixture fixture(af_test::make_config(9055));
  build(af_ctx, fixture, 1, nullptr);
  FoundrySnapshot snapshot = fixture.core.snapshot();
  snapshot.populations.at(fixture.population)
      .candidates.push_back(CandidateId::from_raw(
          (static_cast<std::uint64_t>(IdKind::Candidate) << 56) | 77u));
  REQUIRE_VALUE(af_ctx, std::string, image, serialize_snapshot(snapshot));
  EXPECT_NOT_OK(af_ctx, deserialize_snapshot(image));
}

AF_TEST_CASE(contract, receipt_may_name_the_request_by_its_encoding) {
  af_test::FoundryFixture fixture(af_test::make_config(9056));
  build(af_ctx, fixture, 1, nullptr);
  (void)af_test::drive_full_candidate(af_ctx, fixture, 1, af_test::FullEvidence{});
  REQUIRE_VALUE(af_ctx, SelectionDecision, selection,
                fixture.core.prepare_selection(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_selection(selection));
  REQUIRE_VALUE(af_ctx, RetentionDecision, retention,
                fixture.core.prepare_retention(fixture.population));
  REQUIRE_OK(af_ctx, fixture.core.commit_retention(retention));
  REQUIRE_VALUE(af_ctx, PromotionRequest, request,
                fixture.core.prepare_promotion_request(fixture.population));
  PromotionReceipt receipt;
  receipt.handoff = PromotionHandoffState::AcceptedForProcessing;
  receipt.request_digest = sha256_hex(encode_promotion_request_canonical(request));
  EXPECT_OK(af_ctx, fixture.core.record_promotion_receipt(request.id, receipt));
  receipt.request_digest = sha256_hex("another request");
  EXPECT_NOT_OK(af_ctx, fixture.core.record_promotion_receipt(request.id, receipt));
}

// -- wire, sockets, files --------------------------------------------------------------------

AF_TEST_CASE(contract, large_population_survives_the_wire) {
  FoundryCore core(af_test::make_config(9060));
  af_test::FoundryFixture fixture(af_test::make_config(9060));
  build(af_ctx, fixture, 1, nullptr);
  PopulationDetailMessage message;
  REQUIRE_VALUE(af_ctx, PopulationRecord, population,
                fixture.core.population(fixture.population));
  for (std::uint64_t index = 1; index <= 20000; ++index) {
    population.candidates.push_back(CandidateId::from_raw(
        (static_cast<std::uint64_t>(IdKind::Candidate) << 56) | index));
  }
  message.population = population;
  REQUIRE_VALUE(af_ctx, std::string, payload, encode_payload(message));
  REQUIRE_VALUE(af_ctx, PopulationDetailMessage, decoded, decode_population_detail(payload));
  EXPECT_EQ(af_ctx, decoded.population.candidates.size(), std::size_t{20000});
}

AF_TEST_CASE(contract, sockets_outlive_a_subsystem_guard) {
  { const SocketSubsystem guard; }
  EXPECT_OK(af_ctx, SocketSubsystem::ensure_initialized());
  Endpoint endpoint;
  EXPECT_OK(af_ctx, TcpListener::bind(endpoint));
}

namespace {
/// Two connected sockets on the loopback interface.
std::pair<SocketHandle, SocketHandle> socket_pair(const af_test::TestContext& ctx) {
  REQUIRE_OK(ctx, SocketSubsystem::ensure_initialized());
  Endpoint endpoint;
  Result<TcpListener> listener = TcpListener::bind(endpoint);
  REQUIRE_OK(ctx, to_status(listener));
  endpoint.port = listener.value().port();
  Result<SocketHandle> near = connect_to(endpoint);
  REQUIRE_OK(ctx, to_status(near));
  Result<SocketHandle> far = listener.value().accept();
  REQUIRE_OK(ctx, to_status(far));
  return {std::move(near).value(), std::move(far).value()};
}
}  // namespace

AF_TEST_CASE(contract, closed_connection_is_released) {
  auto sockets = socket_pair(af_ctx);
  auto connection = std::make_shared<Connection>(std::move(sockets.first), "peer",
                                                 ConnectionCallbacks{});
  REQUIRE_OK(af_ctx, connection->start());
  const std::weak_ptr<Connection> watch = connection;
  connection->request_close(Status(ErrorCode::ConnectionClosed, "done"));
  connection.reset();
  while (!watch.expired()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

AF_TEST_CASE(contract, frame_no_peer_would_accept_is_not_sent) {
  auto sockets = socket_pair(af_ctx);
  auto connection = std::make_shared<Connection>(std::move(sockets.first), "peer",
                                                 ConnectionCallbacks{});
  REQUIRE_OK(af_ctx, connection->start());
  const Status refused = connection->send(
      MessageType::Heartbeat, std::string(std::size_t{kMaxFramePayloadBytes} + 1u, 'x'));
  connection->request_close(Status(ErrorCode::ConnectionClosed, "done"));
  EXPECT_STATUS_CODE(af_ctx, refused, ErrorCode::FrameTooLarge);
}

#if defined(_WIN32)
AF_TEST_CASE(contract, directory_that_cannot_be_created_is_reported) {
  // Windows refuses to create a directory whose path is longer than 247
  // characters, while it still answers questions about it.
  af_test::TempDirectory root("af-contract");
  const std::size_t used = root.path().native().size() + 1u + std::string("-12345-0").size();
  EXPECT_NOT_OK(af_ctx, make_unique_directory(root.path(), std::string(252u - used, 'd')));
}
#endif

AF_TEST_CASE(contract, missing_compiler_is_no_verdict_on_the_candidate) {
  af_test::TempDirectory root("af-contract");
  EvaluationRequest request;
  request.artifacts[std::string(kReferenceTaskSourceArtifact)] = "int x;";
  request.scratch_directory = root.path();
  request.toolchain.compiler = root.child("no-such-compiler.exe");
  request.toolchain.flavour = "gnu";
  CompileAndRunEvaluator evaluator;
  EXPECT_EQ(af_ctx, evaluator.evaluate(request).outcome, EvaluationOutcome::Error);
}
