// c764 host gate: the DeepSeek step bridge. B-Line's own scheduler (core::BatchEngine) drives a model that lives in another process
// through core::RemoteStepModel -> loopback HTTP /v1/sm/* -> c764::StepServer (tools/ds41_serve/ds41_step_proto.hpp, the code the
// engine process runs) -> a StepEngine. Here the StepEngine is a toy whose logits are a function of each slot's own history, so a
// request's tokens must not depend on who else is in the step. Checks:
//   protocol: info fields; prefill / step picks = the greedy rule (first index of the largest finite value) on the engine's rows;
//     prefill_logits / logits bytes = the engine's rows; refusals (unknown slot, step before a prompt, too many ids, a slot twice,
//     a full slot) answer 400 with a message and the client throws it; an engine exception answers 500;
//   prompt logprobs (c836): the toy engine advertises prompt_logprobs; /v1/sm/prefill_lp returns every prompt row's top-k
//     logprobs and the target's logprob / rank, equal to Sampler::raw_logprobs (the server's own host path); prefill_pick and
//     prefill_logits still read the last row; decode row_logprobs equal Sampler::raw_logprobs too;
//   scheduler: 7 requests through 4 slots at once (greedy and seeded sampling, prompts longer than one chunk) give exactly the
//     tokens each gives alone, the greedy ones equal the toy's own greedy continuation, and the engine saw steps of more than one row.
//   prompt logprobs through the batch engine: one greedy request with prompt_logprobs=5 and logprobs=5 gets every prompt
//     row's logprobs and the generated tokens' logprobs equal to the same toy rows, and the same tokens as without them.
// No GPU, no checkpoint; loopback only.
// Copyright 2026 nxtlvltech. Unofficial DeepSeek-V4.1 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../tools/ds41_serve/ds41_1214_core.hpp"
#include "../tools/ds41_serve/ds41_step_proto.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/remote_step_model.hpp"
#include "xenithium/core/sampler.hpp"

namespace core = xenithium::core;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr int kSlots = 4, kVocab = 97, kChunk = 16;
constexpr int64_t kCap = 400;
constexpr int32_t kEos = 0;

float toy_logit(uint64_t h, int v) {
  if (v == kEos) return -40.0f;  // the toy never ends a greedy run early
  uint64_t x = h ^ (static_cast<uint64_t>(v) * 0x9E3779B97F4A7C15ull);
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return static_cast<float>(x % 2000) / 200.0f;  // 0 .. 10, ties possible (the first index must win)
}
uint64_t hist_hash(const std::vector<int32_t> &h) {
  uint64_t x = 1469598103934665603ull;
  for (int32_t t : h) x = (x ^ static_cast<uint64_t>(t + 7)) * 1099511628211ull;
  return x;
}
void toy_row(const std::vector<int32_t> &h, float *row) {
  const uint64_t x = hist_hash(h);
  for (int v = 0; v < kVocab; ++v) row[v] = toy_logit(x, v);
}

class ToyEngine final : public c764::StepEngine {
 public:
  ToyEngine() : hist_(kSlots), begun_(kSlots, false) {}
  int slots() const override { return kSlots; }
  int64_t capacity() const override { return kCap; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return kSlots; }
  int prefill_chunk() const override { return kChunk; }
  int64_t position(int s) const override { return static_cast<int64_t>(hist_.at(static_cast<size_t>(s)).size()); }
  void begin(int s) override {
    hist_.at(static_cast<size_t>(s)).clear();
    begun_.at(static_cast<size_t>(s)) = true;
  }
  void prefill(int s, const int32_t *ids, int n, std::vector<float> &last) override {
    if (!begun_.at(static_cast<size_t>(s))) throw std::runtime_error("toy: prefill before begin");
    if (ids[0] == 66 && n == 3) throw std::runtime_error("toy engine fault");  // the 500 path
    auto &h = hist_.at(static_cast<size_t>(s));
    h.insert(h.end(), ids, ids + n);
    last.resize(kVocab);
    toy_row(h, last.data());
    ++prefills_;
  }
  void step(const std::vector<int> &sl, const std::vector<int32_t> &ids, std::vector<float> &out) override {
    out.resize(sl.size() * kVocab);
    for (size_t r = 0; r < sl.size(); ++r) {
      auto &h = hist_.at(static_cast<size_t>(sl[r]));
      h.push_back(ids[r]);
      toy_row(h, out.data() + r * kVocab);
    }
    ++steps_;
    rows_ += static_cast<int64_t>(sl.size());
    if (static_cast<int>(sl.size()) > max_step_rows_) max_step_rows_ = static_cast<int>(sl.size());
  }
  // c836: prompt logprobs: every row's top-k logprobs from the same toy rows; the last row stays for prefill_logits and the pick.
  bool prompt_logprobs() const override { return true; }
  void prefill_lp(int s, const int32_t *ids, int n, const int32_t *targets, int top_n, std::vector<c764::LpRow> &rows, int32_t &pick, std::vector<float> &last,
                  int &nonfinite) override {
    if (!begun_.at(static_cast<size_t>(s))) throw std::runtime_error("toy: prefill_lp before begin");
    auto &h = hist_.at(static_cast<size_t>(s));
    rows.assign(static_cast<size_t>(n), c764::LpRow{});
    nonfinite = 0;
    std::vector<float> row(kVocab);
    for (int r = 0; r < n; ++r) {
      h.push_back(ids[r]);
      toy_row(h, row.data());
      const int32_t tg = targets ? targets[r] : -1;
      const c673::RowLp rl = c673::row_logprobs(row.data(), static_cast<size_t>(kVocab), top_n, tg);
      c764::LpRow &o = rows[static_cast<size_t>(r)];
      o.target = tg;
      o.logprob = rl.target_logprob;
      o.rank = rl.target_rank;
      for (const auto &e : rl.top) o.top.emplace_back(e.id, e.logprob);
      nonfinite += rl.nonfinite;
      if (r + 1 == n) {
        last = row;
        int nf = 0;
        pick = c764::greedy_pick(row.data(), row.size(), nf);
      }
    }
    ++lp_prefills_;
  }
  std::vector<std::vector<int32_t>> hist_;
  std::vector<bool> begun_;
  int64_t prefills_ = 0, lp_prefills_ = 0, steps_ = 0, rows_ = 0;
  int max_step_rows_ = 0;
};

// c809: the toy with a prefix-cache store (a snapshot = the slot's history up to its position; a real engine keeps its small state there). Counts the prompt tokens it was asked to prefill.
class ToySnapEngine final : public c764::StepEngine {
 public:
  explicit ToySnapEngine(int cap) : inner_(), cap_(cap), snaps_(static_cast<size_t>(cap)), used_(static_cast<size_t>(cap), false) {}
  int slots() const override { return inner_.slots(); }
  int64_t capacity() const override { return inner_.capacity(); }
  int64_t vocab() const override { return inner_.vocab(); }
  int max_rows() const override { return inner_.max_rows(); }
  int prefill_chunk() const override { return inner_.prefill_chunk(); }
  int64_t position(int s) const override { return inner_.position(s); }
  void begin(int s) override { inner_.begin(s); }
  void prefill(int s, const int32_t *ids, int n, std::vector<float> &last) override { prefilled_ += n; inner_.prefill(s, ids, n, last); }
  void step(const std::vector<int> &sl, const std::vector<int32_t> &ids, std::vector<float> &out) override { inner_.step(sl, ids, out); }
  int snap_capacity() const override { return cap_; }
  int snap_align() const override { return 16; }
  int snap_save(int s) override {
    for (int i = 0; i < cap_; ++i)
      if (!used_[static_cast<size_t>(i)]) {
        used_[static_cast<size_t>(i)] = true;
        snaps_[static_cast<size_t>(i)] = inner_.hist_.at(static_cast<size_t>(s));
        ++saves_;
        return i;
      }
    return -1;
  }
  void snap_restore(int s, int id) override {
    auto &h = inner_.hist_.at(static_cast<size_t>(s));
    const auto &sn = snaps_.at(static_cast<size_t>(id));
    if (h.size() < sn.size() || !std::equal(sn.begin(), sn.end(), h.begin())) throw std::runtime_error("toy: restore onto a slot that does not hold the snapshot's tokens");
    h.resize(sn.size());
    ++restores_;
  }
  void snap_fork(int d, int s, int id) override {
    const auto &sn = snaps_.at(static_cast<size_t>(id));
    inner_.hist_.at(static_cast<size_t>(d)) = sn;
    inner_.begun_.at(static_cast<size_t>(d)) = true;
    (void)s;
    ++forks_;
  }
  void snap_free(int id) override { used_.at(static_cast<size_t>(id)) = false; }
  ToyEngine inner_;
  int cap_;
  std::vector<std::vector<int32_t>> snaps_;
  std::vector<bool> used_;
  int64_t prefilled_ = 0, saves_ = 0, restores_ = 0, forks_ = 0;
};

// One loopback HTTP listener in front of a StepServer (one connection at a time, as the engine process serves it).
class Listener {
 public:
  explicit Listener(c764::StepServer &sv) : sv_(sv) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::bind(fd_, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0 || ::listen(fd_, 16) != 0) throw std::runtime_error("listener: bind/listen failed");
    socklen_t len = sizeof a;
    ::getsockname(fd_, reinterpret_cast<sockaddr *>(&a), &len);
    port_ = ntohs(a.sin_port);
    th_ = std::thread([this] { loop(); });
  }
  ~Listener() {
    stop_ = true;
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    if (th_.joinable()) th_.join();
  }
  int port() const { return port_; }
  std::atomic<int64_t> served{0};

 private:
  void loop() {
    while (!stop_) {
      const int c = ::accept(fd_, nullptr, nullptr);
      if (c < 0) {
        if (stop_) return;
        continue;
      }
      std::string raw;
      c673::HttpRequest req;
      int rc = 0;
      char buf[8192];
      while (rc == 0) {
        const ssize_t n = ::recv(c, buf, sizeof buf, 0);
        if (n <= 0) {
          rc = -1;
          break;
        }
        raw.append(buf, static_cast<size_t>(n));
        rc = c673::parse_http_request(raw, req);
      }
      if (rc == 1) {
        int st = 200;
        std::string ct, body;
        if (!sv_.handle(req.method, req.path, req.body, st, ct, body)) st = 404, ct = "application/json", body = "{\"ok\":false,\"error\":\"not a step route\"}";
        const std::string resp = "HTTP/1.1 " + std::to_string(st) + " X\r\nContent-Type: " + ct + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        size_t off = 0;
        while (off < resp.size()) {
          const ssize_t n = ::send(c, resp.data() + off, resp.size() - off, MSG_NOSIGNAL);
          if (n <= 0) break;
          off += static_cast<size_t>(n);
        }
        ++served;
      }
      ::close(c);
    }
  }
  c764::StepServer &sv_;
  int fd_ = -1, port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread th_;
};

struct Got {
  std::vector<int32_t> toks;
  std::vector<core::TokenLogprob> prompt_lps;  // c836: the prompt logprobs (first event)
  std::vector<core::TokenLogprob> lps;         // c836: generated tokens' logprobs, in token order
  core::Finish fin = core::Finish::none;
  std::string error;
};
struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Got> by;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      Got &g = by[e[i].id];
      g.toks.insert(g.toks.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (!e[i].prompt_logprobs.empty()) g.prompt_lps = e[i].prompt_logprobs;
      g.lps.insert(g.lps.end(), e[i].logprobs.begin(), e[i].logprobs.end());
      if (e[i].finish != core::Finish::none) g.fin = e[i].finish, g.error = e[i].error;
    }
    cv.notify_all();
  }
  bool wait_all(const std::vector<uint64_t> &ids, double s = 60) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] {
      for (uint64_t id : ids)
        if (by[id].fin == core::Finish::none) return false;
      return true;
    });
  }
};

core::BatchConfig cfg() {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  return bc;
}
std::vector<int32_t> prompt_of(int len, int seed) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 1 + (k * 13 + seed * 7) % (kVocab - 1);
  return p;
}
core::SamplingParams params(int i, int max_tokens) {
  core::SamplingParams p;
  p.max_tokens = max_tokens;
  if (i % 3 == 2) {  // every third request samples (seeded): the logits path
    p.temperature = 0.8f;
    p.has_seed = true;
    p.seed = 1000 + static_cast<uint64_t>(i);
  } else {
    p.temperature = 0.0f;
  }
  return p;
}
std::vector<int32_t> toy_greedy(const std::vector<int32_t> &prompt, int n) {
  std::vector<int32_t> h = prompt, out;
  std::vector<float> row(kVocab);
  for (int i = 0; i < n; ++i) {
    toy_row(h, row.data());
    int nf = 0;
    const int32_t t = c764::greedy_pick(row.data(), row.size(), nf);
    out.push_back(t);
    h.push_back(t);
  }
  return out;
}
bool throws_with(const std::function<void()> &f, const std::string &word, std::string *msg = nullptr) {
  try {
    f();
  } catch (const std::exception &e) {
    if (msg) *msg = e.what();
    return std::string(e.what()).find(word) != std::string::npos;
  }
  return false;
}

void test_protocol() {
  ToyEngine toy;
  c764::StepServer sv(toy);
  Listener ls(sv);
  core::RemoteStepConfig rc;
  rc.port = ls.port();
  core::RemoteStepModel m(rc);
  expect(m.slots() == kSlots && m.capacity() == kCap && m.vocab() == kVocab && m.max_rows() == kSlots && m.prefill_chunk() == kChunk, "info: slots, capacity, vocab, rows, chunk from the engine");
  // greedy rule on ties and non-finite values
  {
    const float r[6] = {1.0f, NAN, 3.0f, INFINITY, 3.0f, -1.0f};
    int nf = 0;
    expect(c764::greedy_pick(r, 6, nf) == 2 && nf == 2, "greedy pick: the first of equal maxima, non-finite skipped and counted");
  }
  m.begin(1);
  const auto p = prompt_of(10, 3);
  m.prefill(1, p.data(), 10, -1);
  std::vector<float> row(kVocab), mine(kVocab);
  toy_row(p, mine.data());
  int nf = 0;
  expect(m.prefill_pick() == c764::greedy_pick(mine.data(), kVocab, nf), "prefill pick = greedy of the engine's last row");
  m.prefill_logits(row);
  expect(std::memcmp(row.data(), mine.data(), kVocab * 4) == 0, "prefill_logits: the engine's row, byte for byte");
  // c836 prompt logprobs: every row's top-k logprobs must equal the server's own host path (Sampler::raw_logprobs) on the same toy rows.
  expect(m.prompt_logprobs() && m.device_logprobs(), "info: prompt_logprobs and device_logprobs from the engine");
  {
    auto top_eq = [](const std::vector<std::pair<int32_t, float>> &a, const std::vector<std::pair<int32_t, float>> &b) {
      if (a.size() != b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i)
        if (a[i].first != b[i].first || std::fabs(a[i].second - b[i].second) > 1e-6f) return false;
      return true;
    };
    const auto lp_prompt = prompt_of(10, 3);
    m.begin(0);
    std::vector<int32_t> tg(lp_prompt.size(), -1);
    for (size_t r = 0; r + 1 < lp_prompt.size(); ++r) tg[r] = lp_prompt[r + 1];
    std::vector<core::TokenLogprob> got(lp_prompt.size());
    expect(m.prefill_row_logprobs(0, lp_prompt.data(), static_cast<int>(lp_prompt.size()), -1, tg.data(), 5, got.data()),
           "prefill_row_logprobs: every prompt row comes back from the engine");
    bool lpok = true, topok = true;
    std::vector<int32_t> h;
    std::vector<float> erow(kVocab);
    for (size_t r = 0; r < lp_prompt.size(); ++r) {
      h.push_back(lp_prompt[r]);
      toy_row(h, erow.data());
      int nf2 = 0;
      const int32_t target = tg[r] >= 0 ? tg[r] : c764::greedy_pick(erow.data(), kVocab, nf2);
      core::TokenLogprob want;
      core::Sampler::raw_logprobs(erow.data(), kVocab, target, 5, want);
      if (tg[r] >= 0 && (std::fabs(got[r].logprob - want.logprob) > 1e-6f || got[r].rank != want.rank)) lpok = false;
      if (!top_eq(got[r].top, want.top)) topok = false;
    }
    expect(lpok, "prefill_lp: target logprob and rank equal Sampler::raw_logprobs");
    expect(topok, "prefill_lp: top-k ids and logprobs equal Sampler::raw_logprobs");
    std::vector<float> erow_last(kVocab);
    toy_row(lp_prompt, erow_last.data());
    int nf3 = 0;
    const int32_t lastpick = c764::greedy_pick(erow_last.data(), kVocab, nf3);
    expect(m.prefill_pick() == lastpick, "prefill_lp: pick = greedy of the last row");
    m.prefill_logits(row);
    expect(std::memcmp(row.data(), erow_last.data(), kVocab * 4) == 0, "prefill_lp: prefill_logits serves the last row");
    core::TokenLogprob lpl, want_last;
    m.prefill_logprobs(lastpick, 5, lpl);
    core::Sampler::raw_logprobs(erow_last.data(), kVocab, lastpick, 5, want_last);
    expect(std::fabs(lpl.logprob - want_last.logprob) <= 1e-6f && lpl.rank == want_last.rank && top_eq(lpl.top, want_last.top),
           "prefill_logprobs: top-k of the last row for the pick equals Sampler::raw_logprobs");
    const int32_t feed0 = 11;
    m.step({0}, &feed0);
    int32_t pk0 = -1;
    m.picks(1, &pk0);
    std::vector<int32_t> h2 = lp_prompt;
    h2.push_back(feed0);
    std::vector<float> erow2(kVocab);
    toy_row(h2, erow2.data());
    std::vector<core::TokenLogprob> dlp(1);
    m.row_logprobs(1, &pk0, 5, dlp.data());
    core::TokenLogprob want2;
    core::Sampler::raw_logprobs(erow2.data(), kVocab, pk0, 5, want2);
    expect(pk0 == c764::greedy_pick(erow2.data(), kVocab, nf3) && std::fabs(dlp[0].logprob - want2.logprob) <= 1e-6f && dlp[0].rank == want2.rank &&
               top_eq(dlp[0].top, want2.top),
           "row_logprobs: a decode row's top-k logprobs equal Sampler::raw_logprobs");
  }
  m.begin(3);
  const auto p3 = prompt_of(5, 9);
  m.prefill(3, p3.data(), 5, -1);
  const int32_t t1 = m.prefill_pick();
  const int32_t feed[2] = {11, t1};
  m.step({1, 3}, feed);
  int32_t pk[2] = {-1, -1};
  m.picks(2, pk);
  std::vector<int32_t> h1 = p, h3 = p3;
  h1.push_back(11), h3.push_back(t1);
  std::vector<float> e1(kVocab), e3(kVocab);
  toy_row(h1, e1.data()), toy_row(h3, e3.data());
  expect(pk[0] == c764::greedy_pick(e1.data(), kVocab, nf) && pk[1] == c764::greedy_pick(e3.data(), kVocab, nf), "step picks: row r = slot r's greedy, in the request's order");
  std::vector<float> lg;
  m.logits(2, lg);
  expect(lg.size() == 2u * kVocab && std::memcmp(lg.data(), e1.data(), kVocab * 4) == 0 && std::memcmp(lg.data() + kVocab, e3.data(), kVocab * 4) == 0, "logits: both rows byte for byte");
  m.logits(1, lg);
  expect(lg.size() == static_cast<size_t>(kVocab), "logits(1): the first row only");
  std::string msg;
  {
    const bool ok_ = throws_with([&] { const int32_t t = 5; m.step({2}, &t); }, "holds no prompt", &msg);
    expect(ok_, "a step on a slot without a prompt: refused (" + msg + ")");
  }
  expect(throws_with([&] { m.begin(7); }, "slot"), "begin on a slot outside the engine: refused");
  {
    const bool ok_ = throws_with([&] { const int32_t t[2] = {5, 6}; m.step({1, 1}, t); }, "slot twice", &msg);
    expect(ok_, "the same slot twice in a step: refused (" + msg + ")");
  }
  expect(throws_with([&] { const auto big = prompt_of(kChunk + 1, 1); m.prefill(1, big.data(), kChunk + 1, -1); }, "prefill takes"), "a prefill longer than the chunk: refused by the client");
  {
    const int32_t bad[3] = {66, 1, 2};
    m.begin(0);
    {
      const bool ok_ = throws_with([&] { m.prefill(0, bad, 3, -1); }, "(500)", &msg) && msg.find("toy engine fault") != std::string::npos;
      expect(ok_, "an engine exception: 500 with its text (" + msg + ")");
    }
    expect(throws_with([&] { m.prefill_logits(row); }, "no prefill result"), "after a failed call no stale rows are served");
  }
  {  // a full slot
    m.begin(2);
    int64_t pos = 0;
    while (pos + kChunk <= kCap) {
      const auto c = prompt_of(kChunk, static_cast<int>(pos));
      m.prefill(2, c.data(), kChunk, -1);
      pos += kChunk;
    }
    const int left = static_cast<int>(kCap - pos);
    if (left > 0) {
      const auto c = prompt_of(left, 5);
      m.prefill(2, c.data(), left, -1);
    }
    {
      const bool ok_ = throws_with([&] { const int32_t t = 4; m.step({2}, &t); }, "full", &msg);
      expect(ok_, "a step on a full slot: refused (" + msg + ")");
    }
    {
      const bool ok_ = throws_with([&] { const int32_t t = 4; m.prefill(2, &t, 1, -1); }, "capacity", &msg);
      expect(ok_, "a prefill past the capacity: refused (" + msg + ")");
    }
  }
}

std::map<uint64_t, Got> run(const std::vector<int> &which, const std::vector<std::vector<int32_t>> &prompts, int max_tokens, ToyEngine *&toy_out, std::unique_ptr<ToyEngine> &keep) {
  keep = std::make_unique<ToyEngine>();
  toy_out = keep.get();
  c764::StepServer sv(*keep);
  Listener ls(sv);
  core::RemoteStepConfig rc;
  rc.port = ls.port();
  core::RemoteStepModel m(rc);
  core::BatchEngine e(m, cfg());
  Collect sink;
  e.start(&sink);
  std::vector<uint64_t> ids;
  for (int i : which) {
    e.submit(static_cast<uint64_t>(i + 1), prompts[static_cast<size_t>(i)], params(i, max_tokens));
    ids.push_back(static_cast<uint64_t>(i + 1));
  }
  const bool done = sink.wait_all(ids);
  e.stop();
  if (!done) std::printf("[FAIL] timeout waiting for requests\n"), ++g_failures;
  return sink.by;
}

void test_scheduler() {
  const int N = 7, T = 40;
  std::vector<std::vector<int32_t>> prompts;
  for (int i = 0; i < N; ++i) prompts.push_back(prompt_of(5 + i * 9, i));  // 5 .. 59 tokens: up to 4 chunks of 16
  std::vector<int> all;
  for (int i = 0; i < N; ++i) all.push_back(i);
  ToyEngine *toy = nullptr;
  std::unique_ptr<ToyEngine> keep;
  const auto together = run(all, prompts, T, toy, keep);
  const int max_rows = toy->max_step_rows_;
  const int64_t steps = toy->steps_, rows = toy->rows_;
  expect(max_rows >= 3 && rows > steps, "the engine saw shared decode steps: up to " + std::to_string(max_rows) + " rows a step, " + std::to_string(rows) + " rows in " + std::to_string(steps) + " steps");
  int same = 0, greedy_ok = 0, greedy_n = 0;
  for (int i = 0; i < N; ++i) {
    ToyEngine *t1 = nullptr;
    std::unique_ptr<ToyEngine> k1;
    const auto alone = run({i}, prompts, T, t1, k1);
    const Got &g = together.at(static_cast<uint64_t>(i + 1)), &a = alone.at(static_cast<uint64_t>(i + 1));
    const bool eq = g.fin == core::Finish::length && g.toks.size() == static_cast<size_t>(T) && g.toks == a.toks;
    same += eq;
    if (!eq) std::printf("  request %d: together %zu tokens (fin %d) vs alone %zu: %s\n", i, g.toks.size(), static_cast<int>(g.fin), a.toks.size(), g.error.c_str());
    if (params(i, T).temperature == 0.0f) {
      ++greedy_n;
      greedy_ok += g.toks == toy_greedy(prompts[static_cast<size_t>(i)], T);
    }
  }
  expect(same == N, "7 requests through 4 slots at once: every request's " + std::to_string(T) + " tokens equal its run alone (" + std::to_string(same) + "/7, greedy and seeded sampling)");
  expect(greedy_ok == greedy_n, "the greedy requests equal the toy's own greedy continuation (" + std::to_string(greedy_ok) + "/" + std::to_string(greedy_n) + ")");
}

// c809: B-Line's prefix cache over the bridge: turn 2 = turn 1 + its answer + a new user part. The tokens of turn 2 equal a cold run of turn 2 (the toy's logits depend on the whole history,
// so a wrong restore / fork would change them) and the engine prefilled only the new part (+ the unaligned tail).
void test_prefix() {
  const auto p1 = prompt_of(96, 4);
  ToySnapEngine eng(8);
  c764::StepServer sv(eng);
  Listener ls(sv);
  core::RemoteStepConfig rc;
  rc.port = ls.port();
  core::RemoteStepModel m(rc);
  expect(m.snap_capacity() == 8 && m.snap_align() == 16, "info: snap_capacity and snap_align reach the client");
  core::BatchConfig bc = cfg();
  bc.prefix_min_tokens = 32;  // the toy's slots hold 400 tokens: the production minimums (256 / 1024) are scaled down
  bc.prefix_mark_min = 16;
  core::BatchEngine e(m, bc);
  Collect sink;
  e.start(&sink);
  e.submit(1, p1, params(0, 20));
  const bool d1 = sink.wait_all({1});
  std::vector<int32_t> p2 = p1;
  const auto a1 = sink.by[1].toks;
  p2.insert(p2.end(), a1.begin(), a1.end());
  const auto extra = prompt_of(40, 11);
  p2.insert(p2.end(), extra.begin(), extra.end());
  const int64_t before = eng.prefilled_;
  e.submit(2, p2, params(0, 20));
  const bool d2 = sink.wait_all({2});
  const int64_t turn2_rows = eng.prefilled_ - before;
  e.stop();
  expect(d1 && d2, "both turns finished");
  expect(sink.by[2].toks == toy_greedy(p2, 20), "turn 2 tokens equal the toy's greedy continuation of the whole conversation");
  expect(eng.saves_ > 0 && (eng.restores_ + eng.forks_) > 0, "snapshots were saved (" + std::to_string(eng.saves_) + ") and turn 2 continued from one (restores " + std::to_string(eng.restores_) + ", forks " + std::to_string(eng.forks_) + ")");
  expect(turn2_rows < static_cast<int64_t>(p2.size()) - 64, "turn 2 prefilled " + std::to_string(turn2_rows) + " of " + std::to_string(p2.size()) + " prompt tokens");
}

// c836: a greedy request with prompt_logprobs + logprobs through the BatchEngine: every prompt row and every generated token's
// logprobs equal Sampler::raw_logprobs on the toy rows, and the tokens equal the same request without logprobs.
void test_prompt_logprobs() {
  auto keep = std::make_unique<ToyEngine>();
  ToyEngine &toy = *keep;
  c764::StepServer sv(toy);
  Listener ls(sv);
  core::RemoteStepConfig rc;
  rc.port = ls.port();
  core::RemoteStepModel m(rc);
  core::BatchEngine e(m, cfg());
  Collect sink;
  e.start(&sink);
  const auto prompt = prompt_of(35, 2);
  core::SamplingParams p;
  p.max_tokens = 6;
  p.temperature = 0.0f;
  p.logprobs = 5;
  p.prompt_logprobs = 5;
  e.submit(1, prompt, p);
  const bool done = sink.wait_all({1});
  e.stop();
  expect(done, "prompt_logprobs: the request finished");
  const Got &g = sink.by[1];
  const auto greedy = toy_greedy(prompt, 6);
  expect(g.toks == greedy, "prompt_logprobs: tokens equal the toy's greedy continuation");
  auto top_eq = [](const std::vector<std::pair<int32_t, float>> &a, const std::vector<std::pair<int32_t, float>> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
      if (a[i].first != b[i].first || std::fabs(a[i].second - b[i].second) > 1e-6f) return false;
    return true;
  };
  bool ok = g.prompt_lps.size() == prompt.size() && g.lps.size() == 6;
  if (ok) {
    std::vector<float> erow(kVocab);
    for (size_t i = 1; i < prompt.size() && ok; ++i) {  // prompt_lps[i] = the distribution after prompt[0..i-1] predicting prompt[i]
      std::vector<int32_t> h(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(i));
      toy_row(h, erow.data());
      core::TokenLogprob want;
      core::Sampler::raw_logprobs(erow.data(), kVocab, prompt[i], 5, want);
      const core::TokenLogprob &got = g.prompt_lps[i];
      if (std::fabs(got.logprob - want.logprob) > 1e-6f || got.rank != want.rank || !top_eq(got.top, want.top)) ok = false;
    }
    std::vector<int32_t> h = prompt;
    for (size_t j = 0; j < g.toks.size() && ok; ++j) {  // lps[j] = the distribution after prompt + toks[0..j-1] predicting toks[j]
      toy_row(h, erow.data());
      core::TokenLogprob want;
      core::Sampler::raw_logprobs(erow.data(), kVocab, g.toks[j], 5, want);
      const core::TokenLogprob &got = g.lps[j];
      if (std::fabs(got.logprob - want.logprob) > 1e-6f || got.rank != want.rank || !top_eq(got.top, want.top)) ok = false;
      h.push_back(g.toks[j]);
    }
  }
  expect(ok, "prompt_logprobs: every prompt row and generated token's logprobs equal Sampler::raw_logprobs on the toy rows");
  expect(toy.lp_prefills_ >= 1, "prompt_logprobs: the engine's prefill_lp ran for the prompt (" + std::to_string(toy.lp_prefills_) + " call(s))");
}

}  // namespace

int main() {
  test_protocol();
  test_scheduler();
  test_prefix();
  test_prompt_logprobs();
  std::printf("ds41 step bridge gate: %d failure(s)\n", g_failures);
  return g_failures ? 1 : 0;
}
