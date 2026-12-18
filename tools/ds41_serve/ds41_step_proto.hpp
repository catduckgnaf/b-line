// c764: the step bridge between B-Line's own scheduler (core::BatchEngine, the Qwen slot scheduler) and the DeepSeek engine process.
// B-Line's server holds a core::RemoteStepModel (include/xenithium/core/remote_step_model.hpp); every StepModel call it makes is one
// loopback HTTP request to the engine process, which answers it from a StepEngine (the real one: the TP4 server's slots, prefill chunk
// and run_multi_tp4 decode step; the host test: a toy model). Host-only header (no SYCL): the protocol, the greedy pick rule and the
// request routing live here so the host gate tests exactly what the engine runs.
//
// Protocol (loopback only; JSON in; JSON or raw little-endian float32 out):
//   POST /v1/sm/info                              -> {"ok":true,"slots":S,"capacity":C,"vocab":V,"max_rows":R,"prefill_chunk":P}
//   POST /v1/sm/begin   {"slot":s}                -> {"ok":true}                      a fresh sequence on the slot (position 0)
//   POST /v1/sm/prefill {"slot":s,"ids":[...]}    -> {"ok":true,"pick":t,"nonfinite":k}  n = 1..P prompt tokens after what the slot holds;
//                                                    the pick is the greedy id of the LAST row; its logits are kept for prefill_logits
//   c836 prompt logprobs (only when "prompt_logprobs":true in /v1/sm/info; the engine needs it to be able to compute them):
//   POST /v1/sm/prefill_lp {"slot":s,"ids":[...],"targets":[...],"top_n":k}
//                                                 -> {"ok":true,"pick":t,"nonfinite":k,"rows":[{"t":target,"lp":logprob,"rank":r,"top":[[id,logprob],...]},...]}
//                                                    n prompt tokens, like prefill; rows[j] is the next-token distribution after ids[0..j] (top-k logprobs,
//                                                    normalised over the whole vocab; targets[j] = the token to score or -1); the pick is the greedy id of the
//                                                    LAST row and its logits are kept for /v1/sm/prefill_logits
//   POST /v1/sm/step    {"slots":[...],"ids":[...]} -> {"ok":true,"picks":[...],"nonfinite":[...]}  one decode row per slot (R = slots),
//                                                    rows in the request's order; the logits [R][V] are kept for /v1/sm/logits
//   POST /v1/sm/prefill_logits                    -> application/octet-stream, V float32 (the last prefill's last row)
//   c809 prefix cache (only when "snap_capacity" > 0 in /v1/sm/info; "snap_align" = the call alignment, 64):
//   POST /v1/sm/snap_save    {"slot":s}           -> {"ok":true,"id":k}   the slot's small state (window rings + compressor carry) at its position, right after a prefill call; k = -1: the store is full
//   POST /v1/sm/snap_restore {"slot":s,"id":k}    -> {"ok":true}          the slot back at the snapshot's position (its pool rows below that position are intact: the same slot, no write below it since)
//   POST /v1/sm/snap_fork    {"dst":d,"src":s,"id":k} -> {"ok":true}      slot d gets slot s's pool rows below the snapshot's position and the snapshot's state
//   POST /v1/sm/snap_free    {"id":k}             -> {"ok":true}
//   POST /v1/sm/logits  {"rows":r}                -> application/octet-stream, r x V float32 (the first r rows of the last step)
// Errors: {"ok":false,"error":"..."} with status 400 (bad request) or 500 (the engine threw); a failed call clears the kept rows.
// Greedy pick = c673::sample_next_token's temperature-0 rule: the FIRST index of the largest finite logit (non-finite values skipped).
// Copyright 2026 nxtlvltech. Unofficial DeepSeek-V4.1 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/util/json.hpp"

namespace c764 {

// c836: one row of a /v1/sm/prefill_lp answer.
struct LpRow {
  int32_t target = -1;
  float logprob = 0.0f;
  int32_t rank = 0;
  std::vector<std::pair<int32_t, float>> top;  // token id and logprob, descending
};

struct StepEngine {
  virtual ~StepEngine() = default;
  virtual int slots() const = 0;
  virtual int64_t capacity() const = 0;   // tokens per slot (prompt + output)
  virtual int64_t vocab() const = 0;
  virtual int max_rows() const = 0;       // decode rows (sequences) per step
  virtual int prefill_chunk() const = 0;  // most prompt tokens per prefill call
  virtual int64_t position(int slot) const = 0;  // tokens the slot holds
  virtual void begin(int slot) = 0;
  // n prompt tokens on the slot after what it holds; the logits row of the last of them -> last (vocab floats)
  virtual void prefill(int slot, const int32_t *ids, int n, std::vector<float> &last) = 0;
  // one decode row per slot (token ids[r] on slots[r]); logits [R][vocab] -> out
  virtual void step(const std::vector<int> &slots, const std::vector<int32_t> &ids, std::vector<float> &out) = 0;
  // c836 prompt logprobs (default: not available; /v1/sm/info then reports "prompt_logprobs":false and /v1/sm/prefill_lp answers 400).
  virtual bool prompt_logprobs() const { return false; }
  // n prompt tokens like prefill; rows[j] = top-k logprobs of the distribution after ids[0..j] (targets[j] >= 0: its logprob/rank too);
  // pick = the greedy id of the last row; last = the last row's full logits (kept for /v1/sm/prefill_logits); nonfinite = skipped non-finite logits
  virtual void prefill_lp(int slot, const int32_t *ids, int n, const int32_t *targets, int top_n, std::vector<LpRow> &rows, int32_t &pick,
                          std::vector<float> &last, int &nonfinite) {
    (void)slot, (void)ids, (void)n, (void)targets, (void)top_n, (void)rows, (void)pick, (void)last, (void)nonfinite;
    throw std::runtime_error("prefill_lp: this engine has no prompt logprobs");
  }
  // c809 prefix cache (defaults: none)
  virtual int snap_capacity() const { return 0; }
  virtual int snap_align() const { return 64; }
  virtual int snap_save(int slot) { (void)slot; return -1; }
  virtual void snap_restore(int slot, int id) { (void)slot, (void)id; }
  virtual void snap_fork(int dst, int src, int id) { (void)dst, (void)src, (void)id; }
  virtual void snap_free(int id) { (void)id; }
};

// The greedy rule of c673::sample_next_token(temperature 0): first index of the largest finite value.
inline int32_t greedy_pick(const float *row, size_t V, int &nonfinite) {
  nonfinite = 0;
  float best = -INFINITY;
  int32_t arg = 0;
  for (size_t i = 0; i < V; ++i) {
    const float v = row[i];
    if (!std::isfinite(v)) {
      ++nonfinite;
      continue;
    }
    if (v > best) best = v, arg = static_cast<int32_t>(i);
  }
  return arg;
}

class StepServer {
 public:
  explicit StepServer(StepEngine &e) : e_(e) {}
  static bool is_route(const std::string &path) { return path.rfind("/v1/sm/", 0) == 0; }
  // Answers one request on a /v1/sm/ path. Returns false for other paths (the caller routes them). status / content type / body out.
  bool handle(const std::string &method, const std::string &path, const std::string &body, int &status, std::string &ctype, std::string &out) {
    namespace J = xenithium::json;
    if (!is_route(path)) return false;
    ctype = "application/json";
    status = 200;
    if (method != "POST") return fail(405, "POST only", status, out);
    J::Value in = J::Value::object();
    if (!body.empty()) {
      std::string jerr;
      if (!J::parse(body, in, &jerr) || !in.is_object()) return fail(400, "invalid json", status, out);
    }
    try {
      if (path == "/v1/sm/info") {
        J::Value v = J::Value::object();
        v.set("ok", J::Value::boolean(true));
        v.set("slots", J::Value::integer(e_.slots()));
        v.set("capacity", J::Value::integer(e_.capacity()));
        v.set("vocab", J::Value::integer(e_.vocab()));
        v.set("max_rows", J::Value::integer(e_.max_rows()));
        v.set("prefill_chunk", J::Value::integer(e_.prefill_chunk()));
        v.set("snap_capacity", J::Value::integer(e_.snap_capacity()));  // c809
        v.set("snap_align", J::Value::integer(e_.snap_align()));
        v.set("prompt_logprobs", J::Value::boolean(e_.prompt_logprobs()));  // c836
        out = J::dump(v);
        return true;
      }
      if (path == "/v1/sm/begin") {
        int s = 0;
        if (!slot_of(in, "slot", s)) return fail(400, "begin: slot outside 0 .. slots - 1", status, out);
        clear();
        e_.begin(s);
        out = "{\"ok\":true}";
        return true;
      }
      if (path == "/v1/sm/prefill") {
        int s = 0;
        if (!slot_of(in, "slot", s)) return fail(400, "prefill: slot outside 0 .. slots - 1", status, out);
        std::vector<int32_t> ids;
        if (!ids_of(in, "ids", ids) || ids.empty() || static_cast<int>(ids.size()) > e_.prefill_chunk())
          return fail(400, "prefill: ids must be 1 .. prefill_chunk token ids inside the vocab", status, out);
        if (e_.position(s) + static_cast<int64_t>(ids.size()) > e_.capacity()) return fail(400, "prefill: the slot's capacity would be passed", status, out);
        clear();
        e_.prefill(s, ids.data(), static_cast<int>(ids.size()), pf_);
        if (static_cast<int64_t>(pf_.size()) != e_.vocab()) throw std::runtime_error("prefill: the engine returned " + std::to_string(pf_.size()) + " logits, not vocab");
        int nf = 0;
        const int32_t t = greedy_pick(pf_.data(), pf_.size(), nf);
        J::Value v = J::Value::object();
        v.set("ok", J::Value::boolean(true));
        v.set("pick", J::Value::integer(t));
        v.set("nonfinite", J::Value::integer(nf));
        out = J::dump(v);
        return true;
      }
      if (path == "/v1/sm/prefill_lp") {  // c836
        if (!e_.prompt_logprobs()) return fail(400, "prefill_lp: this engine has no prompt logprobs", status, out);
        int s = 0;
        if (!slot_of(in, "slot", s)) return fail(400, "prefill_lp: slot outside 0 .. slots - 1", status, out);
        std::vector<int32_t> ids;
        if (!ids_of(in, "ids", ids) || ids.empty() || static_cast<int>(ids.size()) > e_.prefill_chunk())
          return fail(400, "prefill_lp: ids must be 1 .. prefill_chunk token ids inside the vocab", status, out);
        if (e_.position(s) + static_cast<int64_t>(ids.size()) > e_.capacity()) return fail(400, "prefill_lp: the slot's capacity would be passed", status, out);
        std::vector<int32_t> targets(ids.size(), -1);
        if (const auto *ta = in.get_array("targets")) {
          if (ta->arr.size() != ids.size()) return fail(400, "prefill_lp: targets must be one per prompt token (-1 = none)", status, out);
          for (size_t i = 0; i < ids.size(); ++i) {
            const auto &x = ta->arr[i];
            if (!x.is_number()) return fail(400, "prefill_lp: targets must be integers (-1 = none)", status, out);
            const double d = x.num;
            if (d != std::floor(d) || d < -1 || d >= static_cast<double>(e_.vocab())) return fail(400, "prefill_lp: target outside -1 .. vocab - 1", status, out);
            targets[i] = static_cast<int32_t>(d);
          }
        }
        int top_n = 5;
        if (const J::Value *tv = in.get("top_n")) {
          if (!tv->is_number()) return fail(400, "prefill_lp: top_n must be an integer in 1 .. 64", status, out);
          const double d = tv->num;
          if (d != std::floor(d) || d < 1 || d > 64) return fail(400, "prefill_lp: top_n must be an integer in 1 .. 64", status, out);
          top_n = static_cast<int>(d);
        }
        clear();
        std::vector<LpRow> rows;
        int32_t pick = 0;
        std::vector<float> last;
        int nf = 0;
        e_.prefill_lp(s, ids.data(), static_cast<int>(ids.size()), targets.data(), top_n, rows, pick, last, nf);
        if (rows.size() != ids.size()) throw std::runtime_error("prefill_lp: the engine returned " + std::to_string(rows.size()) + " rows, not one per prompt token");
        if (static_cast<int64_t>(last.size()) != e_.vocab()) throw std::runtime_error("prefill_lp: the engine returned " + std::to_string(last.size()) + " last-row logits, not vocab");
        pf_ = std::move(last);  // prefill_logits serves the last row of this call
        J::Value v = J::Value::object();
        v.set("ok", J::Value::boolean(true));
        v.set("pick", J::Value::integer(pick));
        v.set("nonfinite", J::Value::integer(nf));
        J::Value ra = J::Value::array();
        for (const LpRow &r : rows) {
          J::Value o = J::Value::object();
          o.set("t", J::Value::integer(r.target));
          o.set("lp", J::Value::real(r.logprob));
          o.set("rank", J::Value::integer(r.rank));
          J::Value ta = J::Value::array();
          for (const auto &[id, lp] : r.top) {
            J::Value p = J::Value::array();
            p.push(J::Value::integer(id));
            p.push(J::Value::real(lp));
            ta.push(std::move(p));
          }
          o.set("top", std::move(ta));
          ra.push(std::move(o));
        }
        v.set("rows", std::move(ra));
        out = J::dump(v);
        return true;
      }
      if (path == "/v1/sm/step") {
        std::vector<int32_t> sl32, ids;
        if (!ids_of(in, "slots", sl32, e_.slots()) || !ids_of(in, "ids", ids) || sl32.empty() || sl32.size() != ids.size() || static_cast<int>(sl32.size()) > e_.max_rows())
          return fail(400, "step: slots and ids must be 1 .. max_rows matching entries", status, out);
        std::vector<int> sl(sl32.begin(), sl32.end());
        for (size_t i = 0; i < sl.size(); ++i) {
          for (size_t j = 0; j < i; ++j)
            if (sl[j] == sl[i]) return fail(400, "step: a slot twice", status, out);
          if (e_.position(sl[i]) < 1) return fail(400, "step: slot " + std::to_string(sl[i]) + " holds no prompt", status, out);
          if (e_.position(sl[i]) + 1 > e_.capacity()) return fail(400, "step: slot " + std::to_string(sl[i]) + " is full", status, out);
        }
        clear();
        e_.step(sl, ids, st_);
        const size_t V = static_cast<size_t>(e_.vocab());
        if (st_.size() != sl.size() * V) throw std::runtime_error("step: the engine returned " + std::to_string(st_.size()) + " logits, not rows x vocab");
        rows_ = static_cast<int>(sl.size());
        J::Value picks = J::Value::array(), nfs = J::Value::array();
        for (int r = 0; r < rows_; ++r) {
          int nf = 0;
          picks.push(J::Value::integer(greedy_pick(st_.data() + static_cast<size_t>(r) * V, V, nf)));
          nfs.push(J::Value::integer(nf));
        }
        J::Value v = J::Value::object();
        v.set("ok", J::Value::boolean(true));
        v.set("picks", std::move(picks));
        v.set("nonfinite", std::move(nfs));
        out = J::dump(v);
        return true;
      }
      if (path == "/v1/sm/snap_save") {  // c809
        int s = 0;
        if (e_.snap_capacity() < 1) return fail(400, "snap_save: this engine has no prefix cache", status, out);
        if (!slot_of(in, "slot", s)) return fail(400, "snap_save: slot outside 0 .. slots - 1", status, out);
        const int id = e_.snap_save(s);
        out = "{\"ok\":true,\"id\":" + std::to_string(id) + "}";
        return true;
      }
      if (path == "/v1/sm/snap_restore" || path == "/v1/sm/snap_fork" || path == "/v1/sm/snap_free") {  // c809
        if (e_.snap_capacity() < 1) return fail(400, "snap: this engine has no prefix cache", status, out);
        const auto *idv = in.get("id");
        if (!idv || !idv->is_number() || idv->num < 0 || idv->num >= e_.snap_capacity() || idv->num != std::floor(idv->num)) return fail(400, "snap: id outside 0 .. snap_capacity - 1", status, out);
        const int id = static_cast<int>(idv->num);
        clear();
        if (path == "/v1/sm/snap_free") {
          e_.snap_free(id);
        } else if (path == "/v1/sm/snap_restore") {
          int s = 0;
          if (!slot_of(in, "slot", s)) return fail(400, "snap_restore: slot outside 0 .. slots - 1", status, out);
          e_.snap_restore(s, id);
        } else {
          int d = 0, s = 0;
          if (!slot_of(in, "dst", d) || !slot_of(in, "src", s) || d == s) return fail(400, "snap_fork: dst and src must be two slots", status, out);
          e_.snap_fork(d, s, id);
        }
        out = "{\"ok\":true}";
        return true;
      }
      if (path == "/v1/sm/prefill_logits") {
        if (pf_.empty()) return fail(400, "prefill_logits: no prefill result kept", status, out);
        ctype = "application/octet-stream";
        out.assign(reinterpret_cast<const char *>(pf_.data()), pf_.size() * 4);
        return true;
      }
      if (path == "/v1/sm/logits") {
        int64_t r = rows_;
        if (const J::Value *rv = in.get("rows")) {
          if (!rv->is_number()) return fail(400, "logits: rows must be a number", status, out);
          r = static_cast<int64_t>(rv->num);
        }
        if (rows_ < 1 || r < 1 || r > rows_) return fail(400, "logits: rows outside 1 .. the last step's rows", status, out);
        ctype = "application/octet-stream";
        out.assign(reinterpret_cast<const char *>(st_.data()), static_cast<size_t>(r) * static_cast<size_t>(e_.vocab()) * 4);
        return true;
      }
      return fail(404, "unknown step-bridge route", status, out);
    } catch (const std::exception &ex) {
      clear();
      return fail(500, ex.what(), status, out);
    }
  }

 private:
  StepEngine &e_;
  std::vector<float> pf_, st_;
  int rows_ = 0;
  void clear() {
    pf_.clear();
    st_.clear();
    rows_ = 0;
  }
  static bool fail(int code, const std::string &why, int &status, std::string &out) {
    namespace J = xenithium::json;
    status = code;
    J::Value v = J::Value::object();
    v.set("ok", J::Value::boolean(false));
    v.set("error", J::Value::string(why));
    out = J::dump(v);
    return true;
  }
  bool slot_of(const xenithium::json::Value &in, const char *key, int &s) const {
    const auto *v = in.get(key);
    if (!v || !v->is_number()) return false;
    const double d = v->num;
    if (d != std::floor(d) || d < 0 || d >= e_.slots()) return false;
    s = static_cast<int>(d);
    return true;
  }
  // an array of integers in [0, limit) (limit 0 = the vocab)
  bool ids_of(const xenithium::json::Value &in, const char *key, std::vector<int32_t> &out, int64_t limit = 0) const {
    const auto *a = in.get_array(key);
    if (!a) return false;
    const int64_t lim = limit > 0 ? limit : e_.vocab();
    out.clear();
    out.reserve(a->arr.size());
    for (const auto &x : a->arr) {
      if (!x.is_number()) return false;
      const double d = x.num;
      if (d != std::floor(d) || d < 0 || d >= static_cast<double>(lim)) return false;
      out.push_back(static_cast<int32_t>(d));
    }
    return true;
  }
};

}  // namespace c764
