// c764: a core::StepModel whose sequences live in another process (the DeepSeek-V4.1 TP4 engine, tools/ds41_serve/iq), so B-Line's own
// scheduler (core::BatchEngine: slots, admission, prompt chunks between decode steps, sampling, stop rules, streaming) drives that
// engine the way it drives the Qwen model: one decode row per active slot every step, all rows in ONE engine step (Forward::run_multi_tp4).
// Every call is one loopback HTTP request (protocol: tools/ds41_serve/ds41_step_proto.hpp, /v1/sm/*). Plain decode (no drafter on this bridge);
// prompt logprobs (c836) when the engine advertises them on /v1/sm/info, and prefix-cache snapshots (c809) when it has them. A transport or engine error throws std::runtime_error
// (the batch engine fails the request); the engine refuses bad arguments with a message.
// Copyright 2026 nxtlvltech. Unofficial DeepSeek-V4.1 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/core/batch_engine.hpp"

namespace xenithium::core {

struct RemoteStepConfig {
  std::string host = "127.0.0.1";  // loopback only (the engine process has no authentication)
  int port = 0;
  int connect_timeout_ms = 5000;
  int io_timeout_ms = 3600 * 1000;  // a 512-row prompt chunk at long context can take seconds; a stuck engine must not hang forever
};

class RemoteStepModel final : public StepModel {
 public:
  // Connects once for /v1/sm/info (slots, capacity, vocab, rows, chunk); throws when the engine does not answer.
  explicit RemoteStepModel(RemoteStepConfig cfg);
  int slots() const override { return slots_; }
  int64_t capacity() const override { return capacity_; }
  int64_t vocab() const override { return vocab_; }
  int max_rows() const override { return max_rows_; }
  int prefill_chunk() const override { return prefill_chunk_; }
  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;
  // c836: prompt logprobs, when the engine advertised them in /v1/sm/info. The engine computes the top-k logprobs on its side
  // (/v1/sm/prefill_lp); decode rows' logprobs are computed here from the logits the step already kept (/v1/sm/logits).
  bool prompt_logprobs() const override { return prompt_logprobs_; }
  bool device_logprobs() const override { return prompt_logprobs_; }
  bool prefill_row_logprobs(int slot, const int32_t *tokens, int n, int32_t next, const int32_t *targets, int top_n, TokenLogprob *out) override;
  void prefill_logprobs(int32_t token, int top_n, TokenLogprob &out) override;
  void row_logprobs(int rows, const int32_t *targets, int top_n, TokenLogprob *out) override;
  // c809 prefix cache: snapshots live in the engine process (small sequence state + position; pool rows are append-only), B-Line's BatchEngine does the matching.
  int snap_capacity() const override { return snap_capacity_; }
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  int snap_align() const override { return snap_capacity_ > 0 ? snap_align_ : 1; }
  bool prefix_strict() const override { return false; }  // no drafter on this bridge

  // counters for logs / tests
  int64_t calls() const { return calls_; }
  int64_t steps() const { return steps_; }
  int64_t step_rows() const { return step_rows_; }

 private:
  // POST path with a JSON body; returns the response body (status 200) or throws with the engine's error text.
  std::string post(const std::string &path, const std::string &body, std::string *ctype = nullptr);
  RemoteStepConfig cfg_;
  int slots_ = 0, max_rows_ = 0, prefill_chunk_ = 0, snap_capacity_ = 0, snap_align_ = 64;
  int64_t capacity_ = 0, vocab_ = 0;
  bool prompt_logprobs_ = false;  // c836: from /v1/sm/info ("prompt_logprobs")
  int32_t pf_pick_ = -1;
  std::vector<int32_t> picks_;
  int64_t calls_ = 0, steps_ = 0, step_rows_ = 0;
};

}  // namespace xenithium::core
