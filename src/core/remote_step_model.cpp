// c764: see include/xenithium/core/remote_step_model.hpp. Host only (sockets + JSON); the ds41 serving backend builds it.
// Copyright 2026 nxtlvltech. Unofficial DeepSeek-V4.1 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <algorithm>
#include "xenithium/core/remote_step_model.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "xenithium/core/sampler.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::core {

namespace {
namespace J = xenithium::json;

bool loopback(const std::string &h) { return h == "127.0.0.1" || h == "localhost"; }

int connect_to(const std::string &host, int port, int connect_ms, int io_ms) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, host == "localhost" ? "127.0.0.1" : host.c_str(), &a.sin_addr);
  timeval tv{connect_ms / 1000, (connect_ms % 1000) * 1000};
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0) {
    ::close(fd);
    return -1;
  }
  timeval io{io_ms / 1000, (io_ms % 1000) * 1000};
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &io, sizeof io);
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &io, sizeof io);
  return fd;
}

bool send_all(int fd, const std::string &s) {
  size_t off = 0;
  while (off < s.size()) {
    const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

// Reads the whole response (the engine closes the connection after it); false on a socket error or timeout.
bool read_all(int fd, std::string &out) {
  char buf[65536];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) return false;
    if (n == 0) return true;
    out.append(buf, static_cast<size_t>(n));
  }
}

int64_t int_field(const J::Value &v, const char *k) {
  const J::Value *x = v.get(k);
  if (!x || !x->is_number() || x->num != std::floor(x->num)) throw std::runtime_error(std::string("ds41 step bridge: /v1/sm/info has no integer \"") + k + "\"");
  return static_cast<int64_t>(x->num);
}

std::string ids_json(const int32_t *t, size_t n) {
  std::string s = "[";
  for (size_t i = 0; i < n; ++i) {
    if (i) s += ',';
    s += std::to_string(t[i]);
  }
  return s + "]";
}
}  // namespace

RemoteStepModel::RemoteStepModel(RemoteStepConfig cfg) : cfg_(std::move(cfg)) {
  if (!loopback(cfg_.host)) throw std::invalid_argument("ds41 step bridge: the engine address must be loopback (127.0.0.1), not " + cfg_.host);
  if (cfg_.port < 1 || cfg_.port > 65535) throw std::invalid_argument("ds41 step bridge: port outside 1..65535");
  J::Value v;
  const std::string body = post("/v1/sm/info", "{}");
  std::string jerr;
  if (!J::parse(body, v, &jerr) || !v.is_object()) throw std::runtime_error("ds41 step bridge: /v1/sm/info is not JSON: " + jerr);
  slots_ = static_cast<int>(int_field(v, "slots"));
  capacity_ = int_field(v, "capacity");
  vocab_ = int_field(v, "vocab");
  max_rows_ = static_cast<int>(int_field(v, "max_rows"));
  prefill_chunk_ = static_cast<int>(int_field(v, "prefill_chunk"));
  if (const J::Value *sc = v.get("snap_capacity"); sc && sc->is_number()) snap_capacity_ = std::max(0, static_cast<int>(sc->num));  // c809: absent = an engine without a prefix cache
  if (const J::Value *sa = v.get("snap_align"); sa && sa->is_number() && sa->num >= 1) snap_align_ = static_cast<int>(sa->num);
  if (const J::Value *pl = v.get("prompt_logprobs"); pl && pl->is_bool()) prompt_logprobs_ = pl->b;  // c836: absent = an engine without prompt logprobs
  if (slots_ < 1 || capacity_ < 2 || vocab_ < 2 || max_rows_ < 1 || max_rows_ > slots_ || prefill_chunk_ < 1)
    throw std::runtime_error("ds41 step bridge: /v1/sm/info out of range: " + body);
}

std::string RemoteStepModel::post(const std::string &path, const std::string &body, std::string *ctype) {
  ++calls_;
  const int fd = connect_to(cfg_.host, cfg_.port, cfg_.connect_timeout_ms, cfg_.io_timeout_ms);
  if (fd < 0) throw std::runtime_error("ds41 step bridge: cannot connect to the engine at " + cfg_.host + ":" + std::to_string(cfg_.port) + " (" + path + ")");
  std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n" + body;
  std::string raw;
  const bool ok = send_all(fd, req) && read_all(fd, raw);
  ::close(fd);
  if (!ok) throw std::runtime_error("ds41 step bridge: " + path + ": the engine connection failed or timed out");
  const size_t he = raw.find("\r\n\r\n");
  if (raw.rfind("HTTP/1.", 0) != 0 || he == std::string::npos) throw std::runtime_error("ds41 step bridge: " + path + ": not an HTTP response");
  const size_t sp = raw.find(' ');
  const int status = std::atoi(raw.c_str() + sp + 1);
  std::string head = raw.substr(0, he);
  std::string out = raw.substr(he + 4);
  for (char &c : head) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  const size_t cl = head.find("\r\ncontent-length:");
  if (cl != std::string::npos) {
    const size_t want = static_cast<size_t>(std::strtoull(head.c_str() + cl + 17, nullptr, 10));
    if (out.size() != want) throw std::runtime_error("ds41 step bridge: " + path + ": body " + std::to_string(out.size()) + " bytes, Content-Length " + std::to_string(want));
  }
  if (ctype) {
    const size_t ct = head.find("\r\ncontent-type:");
    *ctype = ct == std::string::npos ? std::string() : head.substr(ct + 15, head.find("\r\n", ct + 2) - (ct + 15));
    while (!ctype->empty() && ctype->front() == ' ') ctype->erase(0, 1);
  }
  if (status != 200) {
    J::Value e;
    std::string msg = out;
    if (J::parse(out, e) && e.is_object())
      if (const std::string *m = e.get_string("error")) msg = *m;
    throw std::runtime_error("ds41 engine " + path + " (" + std::to_string(status) + "): " + msg);
  }
  return out;
}

void RemoteStepModel::begin(int slot) {
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("ds41 step bridge: begin: slot outside 0 .. slots - 1");
  post("/v1/sm/begin", "{\"slot\":" + std::to_string(slot) + "}");
  pf_pick_ = -1;
}

void RemoteStepModel::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  (void)next;  // no drafter on this bridge
  if (n < 1 || n > prefill_chunk_) throw std::invalid_argument("ds41 step bridge: prefill takes 1 .. prefill_chunk tokens (n " + std::to_string(n) + ", chunk " + std::to_string(prefill_chunk_) + ")");
  pf_pick_ = -1;
  const std::string body = post("/v1/sm/prefill", "{\"slot\":" + std::to_string(slot) + ",\"ids\":" + ids_json(tokens, static_cast<size_t>(n)) + "}");
  J::Value v;
  if (!J::parse(body, v) || !v.is_object()) throw std::runtime_error("ds41 step bridge: prefill answer is not JSON");
  const J::Value *p = v.get("pick");
  if (!p || !p->is_number()) throw std::runtime_error("ds41 step bridge: prefill answer has no pick");
  pf_pick_ = static_cast<int32_t>(p->num);
}

int32_t RemoteStepModel::prefill_pick() {
  if (pf_pick_ < 0) throw std::logic_error("ds41 step bridge: prefill_pick without a prefill");
  return pf_pick_;
}

void RemoteStepModel::prefill_logits(std::vector<float> &row) {
  std::string ct;
  const std::string b = post("/v1/sm/prefill_logits", "{}", &ct);
  if (b.size() != static_cast<size_t>(vocab_) * 4) throw std::runtime_error("ds41 step bridge: prefill_logits returned " + std::to_string(b.size()) + " bytes");
  row.resize(static_cast<size_t>(vocab_));
  std::memcpy(row.data(), b.data(), b.size());
}

void RemoteStepModel::step(const std::vector<int> &slots, const int32_t *tokens) {
  if (slots.empty() || static_cast<int>(slots.size()) > max_rows_) throw std::invalid_argument("ds41 step bridge: step takes 1 .. max_rows slots");
  picks_.clear();
  std::vector<int32_t> s32(slots.begin(), slots.end());
  const std::string body = post("/v1/sm/step", "{\"slots\":" + ids_json(s32.data(), s32.size()) + ",\"ids\":" + ids_json(tokens, slots.size()) + "}");
  J::Value v;
  if (!J::parse(body, v) || !v.is_object()) throw std::runtime_error("ds41 step bridge: step answer is not JSON");
  const J::Value *a = v.get_array("picks");
  if (!a || a->arr.size() != slots.size()) throw std::runtime_error("ds41 step bridge: step answer has not one pick per row");
  for (const J::Value &x : a->arr) picks_.push_back(static_cast<int32_t>(x.num));
  ++steps_;
  step_rows_ += static_cast<int64_t>(slots.size());
}

int RemoteStepModel::snap_save(int slot) {
  const std::string body = post("/v1/sm/snap_save", "{\"slot\":" + std::to_string(slot) + "}");
  J::Value v;
  if (!J::parse(body, v) || !v.is_object()) throw std::runtime_error("ds41 step bridge: snap_save answer is not JSON");
  const J::Value *p = v.get("id");
  if (!p || !p->is_number()) throw std::runtime_error("ds41 step bridge: snap_save answer has no id");
  return static_cast<int>(p->num);
}
void RemoteStepModel::snap_restore(int slot, int id) { post("/v1/sm/snap_restore", "{\"slot\":" + std::to_string(slot) + ",\"id\":" + std::to_string(id) + "}"); pf_pick_ = -1; }
void RemoteStepModel::snap_fork(int dst, int src, int id) { post("/v1/sm/snap_fork", "{\"dst\":" + std::to_string(dst) + ",\"src\":" + std::to_string(src) + ",\"id\":" + std::to_string(id) + "}"); }
void RemoteStepModel::snap_free(int id) { post("/v1/sm/snap_free", "{\"id\":" + std::to_string(id) + "}"); }

void RemoteStepModel::picks(int rows, int32_t *out) {
  if (rows < 1 || rows > static_cast<int>(picks_.size())) throw std::logic_error("ds41 step bridge: picks for more rows than the last step");
  for (int i = 0; i < rows; ++i) out[i] = picks_[static_cast<size_t>(i)];
}

void RemoteStepModel::logits(int rows, std::vector<float> &out) {
  if (rows < 1 || rows > static_cast<int>(picks_.size())) throw std::logic_error("ds41 step bridge: logits for more rows than the last step");
  std::string ct;
  const std::string b = post("/v1/sm/logits", "{\"rows\":" + std::to_string(rows) + "}", &ct);
  const size_t want = static_cast<size_t>(rows) * static_cast<size_t>(vocab_) * 4;
  if (b.size() != want) throw std::runtime_error("ds41 step bridge: logits returned " + std::to_string(b.size()) + " bytes, want " + std::to_string(want));
  out.resize(static_cast<size_t>(rows) * static_cast<size_t>(vocab_));
  std::memcpy(out.data(), b.data(), want);
}

bool RemoteStepModel::prefill_row_logprobs(int slot, const int32_t *tokens, int n, int32_t next, const int32_t *targets, int top_n, TokenLogprob *out) {
  (void)next;  // no drafter on this bridge
  if (!prompt_logprobs_) return false;  // old engine: the batch engine keeps its prompt_logprobs() false and the server answers 400
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("ds41 step bridge: prefill_row_logprobs: slot outside 0 .. slots - 1");
  if (n < 1 || n > prefill_chunk_) throw std::invalid_argument("ds41 step bridge: prefill_row_logprobs takes 1 .. prefill_chunk tokens (n " + std::to_string(n) + ", chunk " + std::to_string(prefill_chunk_) + ")");
  if (top_n < 1 || top_n > 64) throw std::invalid_argument("ds41 step bridge: prefill_row_logprobs: top_n outside 1 .. 64");
  pf_pick_ = -1;
  std::string body = "{\"slot\":" + std::to_string(slot) + ",\"ids\":" + ids_json(tokens, static_cast<size_t>(n)) + ",\"targets\":[";
  for (int i = 0; i < n; ++i) {
    if (i) body += ',';
    body += std::to_string(targets ? targets[i] : -1);
  }
  body += "],\"top_n\":" + std::to_string(top_n) + "}";
  const std::string ans = post("/v1/sm/prefill_lp", body);
  J::Value v;
  if (!J::parse(ans, v) || !v.is_object()) throw std::runtime_error("ds41 step bridge: prefill_lp answer is not JSON");
  const J::Value *ra = v.get_array("rows");
  if (!ra || ra->arr.size() != static_cast<size_t>(n)) throw std::runtime_error("ds41 step bridge: prefill_lp answer has not one row per prompt token");
  for (int r = 0; r < n; ++r) {
    const J::Value &o = ra->arr[static_cast<size_t>(r)];
    if (!o.is_object()) throw std::runtime_error("ds41 step bridge: prefill_lp row " + std::to_string(r) + " is not an object");
    TokenLogprob &lp = out[r];
    lp.top.clear();
    if (const J::Value *ta = o.get_array("top")) {
      for (const J::Value &p : ta->arr) {
        if (!p.is_array() || p.arr.size() != 2 || !p.arr[0].is_number() || !p.arr[1].is_number())
          throw std::runtime_error("ds41 step bridge: prefill_lp row " + std::to_string(r) + ": top entry is not [id, logprob]");
        lp.top.emplace_back(static_cast<int32_t>(p.arr[0].num), static_cast<float>(p.arr[1].num));
      }
    }
    const J::Value *lv = o.get("lp");
    const J::Value *rv = o.get("rank");
    lp.logprob = lv && lv->is_number() ? static_cast<float>(lv->num) : 0.0f;
    lp.rank = rv && rv->is_number() ? static_cast<int32_t>(rv->num) : 0;
  }
  const J::Value *p = v.get("pick");
  if (!p || !p->is_number()) throw std::runtime_error("ds41 step bridge: prefill_lp answer has no pick");
  pf_pick_ = static_cast<int32_t>(p->num);
  return true;
}

void RemoteStepModel::prefill_logprobs(int32_t token, int top_n, TokenLogprob &out) {
  if (!prompt_logprobs_) throw std::logic_error("ds41 step bridge: prefill_logprobs on an engine without prompt logprobs");
  std::string ct;
  const std::string b = post("/v1/sm/prefill_logits", "{}", &ct);  // the last row of the last prefill / prefill_lp call
  if (b.size() != static_cast<size_t>(vocab_) * 4) throw std::runtime_error("ds41 step bridge: prefill_logprobs returned " + std::to_string(b.size()) + " bytes");
  Sampler::raw_logprobs(reinterpret_cast<const float *>(b.data()), vocab_, token, top_n, out);
}

void RemoteStepModel::row_logprobs(int rows, const int32_t *targets, int top_n, TokenLogprob *out) {
  if (!prompt_logprobs_) throw std::logic_error("ds41 step bridge: row_logprobs on an engine without prompt logprobs");
  if (rows < 1 || rows > static_cast<int>(picks_.size())) throw std::logic_error("ds41 step bridge: row_logprobs for more rows than the last step");
  std::string ct;
  const std::string b = post("/v1/sm/logits", "{\"rows\":" + std::to_string(rows) + "}", &ct);  // the step's rows, already kept by the engine
  const size_t want = static_cast<size_t>(rows) * static_cast<size_t>(vocab_) * 4;
  if (b.size() != want) throw std::runtime_error("ds41 step bridge: row_logprobs: logits returned " + std::to_string(b.size()) + " bytes, want " + std::to_string(want));
  const float *lg = reinterpret_cast<const float *>(b.data());
  for (int r = 0; r < rows; ++r)
    if (targets[r] >= 0) Sampler::raw_logprobs(lg + static_cast<size_t>(r) * static_cast<size_t>(vocab_), vocab_, targets[r], top_n, out[r]);
}

}  // namespace xenithium::core
