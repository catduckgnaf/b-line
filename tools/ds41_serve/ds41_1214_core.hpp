// c673: pure-host core helpers for DeepSeek-V4.1-Flash-1214 4-card test server.
// Zero SYCL, zero Level Zero: compiles and unit-tests cleanly on any host with g++.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 weights/reference are MIT.
#pragma once

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace c673 {

struct TopEntry {
  int32_t id = -1;
  float logit = 0.0f;
};

struct SampleResult {
  int32_t token = 0;
  std::vector<TopEntry> top5;
  int nonfinite = 0;
};

inline SampleResult sample_next_token(const std::vector<float> &logits, double temperature, double top_p,
                                      std::mt19937_64 &rng, int top_k = 0) {
  SampleResult res;
  const size_t V = logits.size();
  if (V == 0) return res;

  int nf = 0;
  float max_v = -INFINITY;
  int32_t argmax = 0;
  for (size_t i = 0; i < V; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) {
      ++nf;
      continue;
    }
    if (v > max_v) {
      max_v = v;
      argmax = static_cast<int32_t>(i);
    }
  }
  res.nonfinite = nf;

  // Top-5 finite entries for logging/diagnostics
  // c746 / c747: XEN_DS41_TOPK (default 5) = how many top entries the first-token list carries (KL probes use 64 for a near-full-distribution KL)
  static const size_t kTop = [] { const char *e = std::getenv("XEN_DS41_TOPK"); const long v = e ? std::atol(e) : 5; return static_cast<size_t>(v < 5 ? 5 : (v > 256 ? 256 : v)); }();
  const size_t k = std::min<size_t>(kTop, V);
  std::vector<int32_t> idx(V);
  std::iota(idx.begin(), idx.end(), 0);
  auto cmp = [&](int32_t a, int32_t b) {
    const float va = std::isfinite(logits[static_cast<size_t>(a)]) ? logits[static_cast<size_t>(a)] : -INFINITY;
    const float vb = std::isfinite(logits[static_cast<size_t>(b)]) ? logits[static_cast<size_t>(b)] : -INFINITY;
    if (va != vb) return va > vb;
    return a < b;
  };
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(), cmp);
  res.top5.reserve(k);
  for (size_t i = 0; i < k; ++i) {
    res.top5.push_back({idx[i], logits[static_cast<size_t>(idx[i])]});
  }

  if (temperature <= 0.0 || !std::isfinite(max_v)) {
    res.token = argmax;
    return res;
  }

  // Numerically stable softmax + nucleus (top-p) sampling.
  // Keep candidates with exp((v - max_v)/T) >= 1e-8 so sorting is fast and exact.
  const double inv_t = 1.0 / temperature;
  double sum_all = 0.0;
  std::vector<std::pair<double, int32_t>> cand;
  cand.reserve(256);
  for (size_t i = 0; i < V; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    const double d = (static_cast<double>(v) - static_cast<double>(max_v)) * inv_t;
    if (d < -30.0) continue;  // exp(-30) ~ 9.4e-14
    const double w = std::exp(d);
    sum_all += w;
    if (w >= 1e-9) cand.emplace_back(w, static_cast<int32_t>(i));
  }
  if (cand.empty() || sum_all <= 0.0) {
    res.token = argmax;
    return res;
  }
  std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });

  // c810: top_k (0 = off) keeps the k most likely tokens first (ties: lowest id), then top_p applies to the mass of those k
  if (top_k > 0 && cand.size() > static_cast<size_t>(top_k)) {
    cand.resize(static_cast<size_t>(top_k));
    sum_all = 0.0;
    for (const auto &c : cand) sum_all += c.first;
  }
  const double p_cut = (top_p > 0.0 && top_p < 1.0) ? top_p : 1.0;
  const double target_mass = p_cut * sum_all;
  double cum = 0.0;
  size_t keep = 0;
  for (size_t i = 0; i < cand.size(); ++i) {
    cum += cand[i].first;
    keep = i + 1;
    if (cum >= target_mass) break;
  }
  if (keep == 0) keep = 1;
  double kept_sum = 0.0;
  for (size_t i = 0; i < keep; ++i) kept_sum += cand[i].first;

  std::uniform_real_distribution<double> udist(0.0, kept_sum);
  const double r = udist(rng);
  double acc = 0.0;
  res.token = cand[keep - 1].second;
  for (size_t i = 0; i < keep; ++i) {
    acc += cand[i].first;
    if (r <= acc) {
      res.token = cand[i].second;
      break;
    }
  }
  return res;
}

// c836: one row's top-k logprobs (normalised over the whole finite vocabulary) for the step bridge's prompt_logprobs path.
// Same rules as the server's Sampler::raw_logprobs: logprob = logit - log-sum-exp over the full vocab, rank = 1 + the finite
// tokens with a larger logit, top sorted descending (ties: lower id first). The log-sum-exp is the same 16-lane float sum
// into a double that Sampler::raw_logprob_stats uses.
struct LpEntry {
  int32_t id = -1;
  float logprob = 0.0f;
};
struct RowLp {
  std::vector<LpEntry> top;  // at most top_n, descending
  float target_logprob = 0.0f;
  int32_t target_rank = 0;  // target >= 0 only
  int nonfinite = 0;        // non-finite logits skipped
};
inline RowLp row_logprobs(const float *logits, size_t V, int top_n, int32_t target) {
  RowLp out;
  if (V == 0) return out;
  struct Best {
    int32_t id;
    float logit;
  };
  const int k = static_cast<int>(std::min<size_t>(static_cast<size_t>(std::max(1, std::min(top_n, 256))), V));
  auto better = [](const Best &a, const Best &b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
  std::vector<Best> best;
  best.reserve(static_cast<size_t>(k));
  float max_v = -INFINITY;
  for (size_t i = 0; i < V; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) {
      ++out.nonfinite;
      continue;
    }
    if (v > max_v) max_v = v;
    const Best cand{static_cast<int32_t>(i), v};
    if (static_cast<int>(best.size()) < k) {
      best.push_back(cand);
      size_t p = best.size() - 1;
      while (p > 0 && better(best[p], best[p - 1])) std::swap(best[p], best[p - 1]), --p;
    } else if (better(cand, best.back())) {
      best.back() = cand;
      size_t p = best.size() - 1;
      while (p > 0 && better(best[p], best[p - 1])) std::swap(best[p], best[p - 1]), --p;
    }
  }
  if (!std::isfinite(max_v)) return out;  // no finite logit in the row
  double z = 0.0;
  constexpr size_t kBlock = 4096;
  for (size_t b = 0; b < V; b += kBlock) {
    const size_t e = std::min(V, b + kBlock);
    float s[16] = {};
    size_t i = b;
    for (; i + 16 <= e; i += 16)
      for (int j = 0; j < 16; ++j) {
        const float x = logits[i + static_cast<size_t>(j)];
        if (std::isfinite(x)) s[j] += std::exp(x - max_v);
      }
    for (; i < e; ++i) {
      const float x = logits[i];
      if (std::isfinite(x)) s[0] += std::exp(x - max_v);
    }
    for (float v : s) z += static_cast<double>(v);
  }
  const double lse = static_cast<double>(max_v) + std::log(z);
  out.top.reserve(best.size());
  for (const Best &b : best) out.top.push_back({b.id, static_cast<float>(static_cast<double>(b.logit) - lse)});
  if (target >= 0 && static_cast<size_t>(target) < V && std::isfinite(logits[static_cast<size_t>(target)])) {
    const float xt = logits[static_cast<size_t>(target)];
    int64_t above = 0;
    for (size_t i = 0; i < V; ++i) {
      const float v = logits[i];
      if (std::isfinite(v) && v > xt) ++above;
    }
    out.target_rank = static_cast<int32_t>(above + 1);
    out.target_logprob = static_cast<float>(static_cast<double>(xt) - lse);
  }
  return out;
}

// Speculative-decoding accept result (see spec_accept): accepted = number of draft tokens the target
// model confirmed; tokens = emitted tokens, size accepted+1 (includes the bonus token when all drafts
// were right); nonfinite = sum of the sample results' nonfinite counts over the emitted tokens.
// c749: merge of the per-card (max, global index) pairs of one row (value of the card's best FINITE logit, its index, or index 0x7fffffff when the slice has none): the largest value wins, a tie goes to the
// lowest card (the slices are in vocab order, so the lowest index), strict > exactly as sample_next_token's scan; no finite logit anywhere gives token 0 (its fallback).
inline int32_t pick_merge(const float *val, const int32_t *idx, int n) {
  float bv = -INFINITY;
  int32_t bi = 0;
  for (int i = 0; i < n; ++i)
    if (idx[i] != 0x7fffffff && val[i] > bv) bv = val[i], bi = idx[i];
  return bi;
}

struct SpecAccept {
  int accepted = 0;
  std::vector<int32_t> tokens;
  int nonfinite = 0;
};

// Verify k = n_rows-1 deterministic (argmax) drafts against target-model logits. verify_logits is
// n_rows x V row-major; row j = logits after the token at verify row j. For j = 0..k: take
// t_j = sample_next_token(row j, temperature, top_p, rng).token (greedy when temperature <= 0) and
// emit t_j; if j < k and t_j == draft[j] the draft was right and we continue with row j+1, otherwise
// stop; if all k drafts were right the loop ends after emitting t_k (the bonus token). The rng is
// consumed exactly once per emitted token, so the sampled result for a given seed does not depend on
// k. Greedy case (temperature <= 0) equals plain argmax decoding step for step.
inline SpecAccept spec_accept(const std::vector<float> &verify_logits, int n_rows, size_t V, const int32_t *draft,
                              double temperature, double top_p, std::mt19937_64 &rng, int top_k = 0) {
  SpecAccept out;
  if (n_rows <= 0) return out;
  const int k = n_rows - 1;  // number of drafts
  if (k > 0 && draft == nullptr) return out;
  if (verify_logits.size() < static_cast<size_t>(n_rows) * V) return out;  // caller contract: n_rows x V rows

  std::vector<float> row;
  row.reserve(V);
  out.tokens.reserve(static_cast<size_t>(k) + 1);
  for (int j = 0; j <= k; ++j) {
    const size_t off = static_cast<size_t>(j) * V;
    row.assign(verify_logits.begin() + static_cast<std::ptrdiff_t>(off),
               verify_logits.begin() + static_cast<std::ptrdiff_t>(off + V));
    const SampleResult sr = sample_next_token(row, temperature, top_p, rng, top_k);
    out.nonfinite += sr.nonfinite;
    const int32_t t = sr.token;
    out.tokens.push_back(t);
    if (j < k) {
      if (t != draft[j]) break;  // draft wrong: stop; accepted stays at j
      ++out.accepted;            // draft right: continue with row j+1
    }
    // j == k: bonus token emitted, loop ends
  }
  return out;
}

template <typename T>
class StageQueue {
 public:
  void push(T item) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (closed_) return;
      q_.push_back(std::move(item));
    }
    cv_.notify_one();
  }

  bool pop(T &out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    return true;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  void reopen() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = false;
    q_.clear();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<T> q_;
  bool closed_ = false;
};

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

// Parse HTTP/1.1 request from raw bytes. Returns: 1 = complete, 0 = need more bytes, -1 = invalid/too large.
inline int parse_http_request(const std::string &buf, HttpRequest &req, size_t max_body_bytes = 32u * 1024u * 1024u) {
  const size_t hdr_end = buf.find("\r\n\r\n");
  if (hdr_end == std::string::npos) {
    return buf.size() > 65536 ? -1 : 0;
  }
  const std::string hdr = buf.substr(0, hdr_end);
  const size_t line_end = hdr.find("\r\n");
  const std::string req_line = line_end == std::string::npos ? hdr : hdr.substr(0, line_end);
  const size_t sp1 = req_line.find(' ');
  if (sp1 == std::string::npos) return -1;
  const size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string::npos) return -1;
  req.method = req_line.substr(0, sp1);
  req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t qpos = req.path.find('?');
  if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);

  size_t content_len = 0;
  if (line_end != std::string::npos) {
    size_t pos = line_end + 2;
    while (pos < hdr.size()) {
      size_t nxt = hdr.find("\r\n", pos);
      const std::string ln = nxt == std::string::npos ? hdr.substr(pos) : hdr.substr(pos, nxt - pos);
      const size_t colon = ln.find(':');
      if (colon != std::string::npos) {
        std::string key = ln.substr(0, colon);
        for (char &ch : key) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (key == "content-length") {
          std::string val = ln.substr(colon + 1);
          size_t s = val.find_first_not_of(" \t");
          if (s == std::string::npos) return -1;
          char *endp = nullptr;
          const unsigned long long n = std::strtoull(val.c_str() + s, &endp, 10);
          if (endp == val.c_str() + s || n > max_body_bytes) return -1;
          content_len = static_cast<size_t>(n);
        }
      }
      if (nxt == std::string::npos) break;
      pos = nxt + 2;
    }
  }
  const size_t total = hdr_end + 4 + content_len;
  if (buf.size() < total) return 0;
  req.body = buf.substr(hdr_end + 4, content_len);
  return 1;
}

inline std::string build_http_response(int status, const char *status_text, const std::string &json_body) {
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " " << status_text << "\r\n"
     << "Content-Type: application/json\r\n"
     << "Content-Length: " << json_body.size() << "\r\n"
     << "Connection: close\r\n\r\n"
     << json_body;
  return os.str();
}

// Verify that ~/larry-ds/start-ds41-8slot.sh is the HOLD stub (never a live starter for old 1017 Larry-DS).
inline bool check_hold_stub_file(const std::string &path, std::string &why) {
  std::ifstream f(path);
  if (!f) {
    why = "hold stub missing or unreadable: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  bool has_held = text.find("HELD") != std::string::npos;
  bool has_exit1 = text.find("exit 1") != std::string::npos;
  // Ignore comment lines when checking for dangerous active directives
  std::istringstream ls(text);
  std::string line;
  while (std::getline(ls, line)) {
    size_t p = line.find_first_not_of(" \t");
    if (p == std::string::npos || line[p] == '#') continue;
    if (line.find("setsid") != std::string::npos || line.find("DS41_CONFIG=") != std::string::npos ||
        line.find("claude-stop.sh") != std::string::npos) {
      why = "hold stub contains active start directive: " + line;
      return false;
    }
  }
  if (!has_held || !has_exit1) {
    why = "hold stub lacks HELD marker or exit 1: " + path;
    return false;
  }
  return true;
}

inline double proc_rss_gib() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      double kb = 0.0;
      if (std::sscanf(line.c_str() + 6, "%lf", &kb) == 1) return kb / (1024.0 * 1024.0);
    }
  }
  return -1.0;
}

inline double meminfo_avail_gib() {
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      double kb = 0.0;
      if (std::sscanf(line.c_str() + 13, "%lf", &kb) == 1) return kb / (1024.0 * 1024.0);
    }
  }
  return -1.0;
}

}  // namespace c673
