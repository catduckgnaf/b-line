// c676 IQ PREVIEW variant of the c673 server: IQ1_XS/IQ2_XXS experts all resident in VRAM, own SYCL kernels (iq/inc/moe_iq.hpp) via Forward::set_remote_moe.
// Xenithium · DeepSeek-V4.1-Flash-1214 4-Card PP4 Test Server (Job c673).
// Reuses the proven 1017 ds41 engine libraries (e2ab4d6: balanced 4-stage pipeline 0-7|8-19|20-31|32-39
// with side hand-off, DS41_TRUNK=fp8, XEN_DS41_XF4_V8=1, XEN_DS41_ROUTER_WIDE=1, XEN_DS41_QUEUE_NOPROF=1,
// XEN_DS41_MOE_GROUPED=1, XEN_DS41_ENGRAM=1, XEN_DS41_CAND=1, XEN_P2P_MODE=host, forbid_in_place=1,
// and AVX2 CPU-expert fallback) and adds:
//   - arbitrary token-ID prompts (from 1214 encoding/encoding.py tokenize_prompt),
//   - greedy AND temperature/top-p sampled decoding with EOS stop,
//   - true 4-user 4-stage pipelined concurrent decoding across all 4 cards (POST /v1/generate_batch),
//   - exact VRAM hot-expert hit-rate, slab-fill, CPU-expert, prefill/decode tok/s, and VRAM/RAM telemetry,
//   - clean loopback-only HTTP server (127.0.0.1:<port>) with exact-PID SIGTERM / /v1/shutdown drain.
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 weights and reference code are MIT.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include "xenithium/rt/graph_policy.hpp"  // c786
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "cpu_experts.hpp"
#include "device_alloc.hpp"
#include "device_arena.hpp"
#include "device_weights.hpp"
#include "ds41/attn.hpp"
#include "ds41/moe.hpp"
#include "ds41_1214_core.hpp"
#include "ds41_constrain.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "engram_cache.hpp"  // c761: the bounded Engram hot-row cache (includes engram_rows.hpp)
#include "engram_rows.hpp"
#include "expert_pool.hpp"
#include "forward.hpp"
#include "ds41/head_q8.hpp"
#include "arch/ds41/launch_stats.hpp"
#include "forward_ops.hpp"
#include "m3_device_iface.hpp"
#include "xenithium/rt/fabric.hpp"
#include "ep4_iq.hpp"
#include "ds41_1214_spec.hpp"
#include "ds41_draft_policy.hpp"
#include "ds41_prompt_lookup.hpp"  // c680/c699/c742
#include "ds41_step_proto.hpp"     // c764: the step bridge (B-Line BatchEngine -> /v1/sm/*)
#include "tp4_dense.hpp"
#include "tp4_sycl.hpp"
#include "iq_loader.hpp"
#include "iq_pf_exact.hpp"  // c763: exact grouped MoE prefill
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace l0 = xenithium::l0;
namespace ld = xenithium::arch::ds41;
namespace E = xenithium::ds41::engram;
namespace J = xenithium::json;

namespace {

std::atomic<bool> g_stop{false};
std::atomic<int> g_sig_no{0}, g_sig_pid{0};  // c764: who stopped us (an outside SIGTERM ended window 1 after its first request): the sender's pid, printed at exit
void on_signal(int) { g_stop = true; }
void on_signal_info(int sig, siginfo_t *si, void *) {
  g_sig_no.store(sig);
  g_sig_pid.store(si ? static_cast<int>(si->si_pid) : -1);
  g_stop = true;
}
void print_stop_sender() {  // c764: called (once) right after the accept loop sees g_stop, while the sender is most likely still alive
  static bool done = false;
  if (done || !g_sig_no.load()) return;
  done = true;
  char comm[160] = "?";
  if (FILE *f = std::fopen(("/proc/" + std::to_string(g_sig_pid.load()) + "/cmdline").c_str(), "r")) {
    const size_t n = std::fread(comm, 1, sizeof comm - 1, f);
    comm[n] = 0;
    for (size_t k = 0; k + 1 < n; ++k)
      if (!comm[k]) comm[k] = ' ';
    std::fclose(f);
  }
  std::printf("stopped by signal %d from pid %d (%s)\n", g_sig_no.load(), g_sig_pid.load(), comm);
  std::fflush(stdout);
}

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double gib(uint64_t b) { return static_cast<double>(b) / 1073741824.0; }
std::string env_or(const char *k) {
  const char *v = std::getenv(k);
  return v ? std::string(v) : std::string();
}

// Diagnostic tap writer (XEN_DS41_TAPDIR): raw little-endian host tensor per tap name; a tap is written only by the
// stages that own the layers it names (TP4 rank 0 has every gathered tensor and writes all layers). Off otherwise.
ld::TapFn make_tap_writer(const std::string &dir, bool write) {
  return [dir, write](const std::string &name, const void *host, const char *dtype, int64_t rows, int64_t cols) {
    if (!write) return;
    const bool wide = std::strcmp(dtype, "f32") == 0 || std::strcmp(dtype, "i32") == 0;
    const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * (wide ? 4u : 2u);
    std::string safe = name;
    for (char &ch : safe)
      if (ch == '/') ch = '_';
    std::ofstream f(dir + "/" + safe + ".bin", std::ios::binary | std::ios::trunc);
    if (!f) return;
    f.write(static_cast<const char *>(host), static_cast<std::streamsize>(bytes));
  };
}

// c742: bf16 (uint16_t) -> float, the same bit shift as the DSpark norms (they go to the card as f32)
float bf16f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct ServerCfg {
  std::string model;
  std::string pci;
  std::string split;
  std::string hold_stub;
  std::string pid_file;
  std::string cpu_experts = "avx2";
  int stages = 4;
  int slots = 4;
  int64_t max_ctx = 2047;
  int max_rows = 2048;
  double card_gib = 28.3;
  double pool_gib = 180.0;
  int fill_threads = 12;
  int cpu_threads = 15;
  int idx_tile = 0;        // c743: TP4 indexer tile (tokens scored per pass; 0 = whole call, the default; --idx-tile 128 with XEN_DS41_TP4_LEAN=1): bounds the rank-0 score buffer at long context
  int64_t plan_ctx = 0;    // c743: size the indexer work space for this context (the 8 x 1M plan) while the pools stay at --ctx
  double kv_reserve_gib = 0.0;  // c743: hold this much VRAM per card for the long-context KV of the plan (a real allocation, taken before the IQ layers pick card or host)
  int lookup_span = 14;  // c812: default 4 -> 14 (c812 window: identity at 9-15-row windows, edit 42.7 -> 135 tok/s with TREE_AUTO, code/math/prose not below the best chain); c760: --lookup-span N: the longest prompt-lookup span (1..14); the verify window is span + 1 rows
  int mtp_k = 0;  // c742: --mtp-k N: the DSpark drafter (TP4-sliced on all 4 cards) drafts N tokens a step (0 = off; needs XEN_DS41_TP4=1)
  int port = 18099;
  std::string tokenizer;  // c762: --tokenizer DIR (tokenizer.json) for constrained requests; default the --model folder
};

struct StageStats {
  int64_t vram_hits = 0;
  int64_t slab_fills = 0;
  int64_t cpu_misses = 0;
  int64_t pool_reads = 0;
  int64_t evictions = 0;
  double t_pool = 0.0;
  double t_slab = 0.0;
  double t_block = 0.0;
  double t_cpu_wait = 0.0;
  double t_stage_busy = 0.0;
  StageStats operator-(const StageStats &o) const {
    return {vram_hits - o.vram_hits, slab_fills - o.slab_fills, cpu_misses - o.cpu_misses,
            pool_reads - o.pool_reads, evictions - o.evictions,
            t_pool - o.t_pool, t_slab - o.t_slab, t_block - o.t_block,
            t_cpu_wait - o.t_cpu_wait, t_stage_busy - o.t_stage_busy};
  }
  void add(const StageStats &o) {
    vram_hits += o.vram_hits;
    slab_fills += o.slab_fills;
    cpu_misses += o.cpu_misses;
    pool_reads += o.pool_reads;
    evictions += o.evictions;
    t_pool += o.t_pool;
    t_slab += o.t_slab;
    t_block += o.t_block;
    t_cpu_wait += o.t_cpu_wait;
    t_stage_busy += o.t_stage_busy;
  }
};

struct Stage {
  int index = 0;
  std::string bdf;
  std::vector<int> layers;
  bool first = false, last = false;
  int side_ex = -1, side_im = -1;
  bool side_carry = false;
  xenithium::Device *dev = nullptr;
  std::unique_ptr<ld::SyclAllocator> dalloc, halloc;
  std::unique_ptr<ld::BudgetAllocator> budget;
  ld::ModelWeights mw;
  c676::IqStage iq;
  int ep4_rank = -1;  // c686: >= 0 when XEN_DS41_EP4=1 (this stage holds its slice of every expert of every layer)
  std::unique_ptr<ld::ExpertPool> pool;
  std::unique_ptr<ld::HotCache> cache;
  std::unique_ptr<ld::ExpertSource> src;  // c742: the DSpark layers' xtp-sliced xf4 experts (this card's rank)
  ld::MtpWeights mtpw;                    // c742: this card's slice of the DSpark drafter (every stage, --mtp-k N)
  std::unique_ptr<ld::Forward> fwd;
  std::unique_ptr<ld::Buffer> kv_reserve;  // c743: --kv-reserve-gib: VRAM held for the long-context KV of the plan
  std::vector<std::unique_ptr<ld::SeqState>> sts;
  std::unique_ptr<E::FileRows> erows_file;  // c761: the FileRows under a LoggedRows view (row log on, cache off)
  std::unique_ptr<E::RowSource> erows;      // per-stage Engram rows (only if stage owns an Engram layer): FileRows, or c761 CachedRows / LoggedRows

  // Per-stage CPU-expert scratch + leaf mutex lock held strictly between cpu_plan_ and cpu_finish_
  std::vector<ld::CpuExpertJob> cpu_jobs;
  std::vector<float> cpu_out;
  int cpu_k = 0;
  std::unique_lock<std::mutex> cpu_lk;

  // Reported static memory numbers
  double trunk_gib = 0.0, scratch_gib = 0.0, seq_total_gib = 0.0, slab_gib = 0.0, live_gib = 0.0, pool_cap_gib = 0.0;
  int64_t slab_slots = 0;

  // Cumulative counters (written ONLY by this stage's owning thread during a run)
  StageStats stats;
};


// c743: the Q8_0 head of the IQ pack (top.safetensors "head.weight.q8_0", U8 [vocab][5440]): rows [row0, row0 + nrows) as raw bytes. False when the file / tensor is missing.
bool read_head_q8_rows(const std::string &file, int64_t vocab, int64_t row0, int64_t nrows, int k, std::vector<uint8_t> &out) {
  std::FILE *f = std::fopen(file.c_str(), "rb");
  if (!f) return false;
  uint64_t hl = 0;
  if (std::fread(&hl, 8, 1, f) != 1 || hl > (64u << 20)) { std::fclose(f); return false; }
  std::string hdr(hl, '\0');
  if (std::fread(hdr.data(), 1, hl, f) != hl) { std::fclose(f); return false; }
  const size_t a = hdr.find("\"head.weight.q8_0\"");
  const size_t d = a == std::string::npos ? a : hdr.find("\"data_offsets\"", a);
  const size_t br = d == std::string::npos ? d : hdr.find('[', d);
  long long o0 = 0, o1 = 0;
  const size_t row = static_cast<size_t>(k / 32) * 34;
  if (br == std::string::npos || std::sscanf(hdr.c_str() + br, "[%lld,%lld]", &o0, &o1) != 2 || static_cast<uint64_t>(o1 - o0) != static_cast<uint64_t>(vocab) * row) { std::fclose(f); return false; }
  out.resize(static_cast<size_t>(nrows) * row);
  const long long off = 8 + static_cast<long long>(hl) + o0 + static_cast<long long>(row0) * static_cast<long long>(row);
  const bool ok = fseeko(f, off, SEEK_SET) == 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

// c743: XEN_DS41_VMEM_REPORT=1: the card as the driver sees it (sysman) next to the budget's own count
void print_vmem(Stage &s, const char *tag) {
  if (env_or("XEN_DS41_VMEM_REPORT") != "1") return;
  s.dev->compute().wait();
  const xenithium::l0::VramState v = xenithium::l0::vram_state(s.dev->info());
  std::printf("stage %d vmem %-28s: card used %.3f / %.3f GiB (sysman%s), budget live %.3f GiB, outside the budget %.3f GiB\n", s.index, tag, gib(v.size - v.free), gib(v.size),
              v.ok ? "" : " NOT READABLE", gib(s.budget->live()), gib(v.size - v.free) - gib(s.budget->live()));
}

struct DrainAll {
  std::vector<xenithium::Device> *devs;
  ~DrainAll() {
    for (xenithium::Device &d : *devs) {
      try { d.compute().wait(); } catch (...) {}
      try { d.sycl_copy().wait(); } catch (...) {}
    }
  }
};

struct GenReq {
  std::string id;
  std::vector<int32_t> prompt_ids;
  int max_tokens = 128;
  double temperature = 0.0;
  double top_p = 1.0;
  int top_k = 0;  // c810: 0 = off
  uint64_t seed = 42;
  std::vector<int32_t> stop_ids = {1};
  bool profile = false;
  bool iq_prefill_off = false;  // c681: this request reads its prompt with the per-row kernels instead of the XMX kernel (the tolerance check compares the two)
  int prefix_reuse = -1;  // c809: -1 = the server default (XEN_DS41_PREFIX_REUSE=1), 0 = off, 1 = on for this request (TP4 single path): a prompt that extends the session's KV exactly reads only its new tokens
  int prefill_chunk = 0;  // c681: rows per prefill call for THIS request (0 = the server's max_rows); the chunk-identity check compares 0 with a small value
  bool mtp = false;  // c742: speculative decode with the DSpark drafter for this request (needs --mtp-k N at the server)
  int mtp_k = 0;     // c742: drafts per pass for this request (1 .. the server's --mtp-k; 0 = the server's)
  int c749 = 0;      // c749: Forward scheduling switches (bit mask, see Forward::set_c749); 0 = c742 behaviour
  int pf = -1;       // c763: -1 = the server's XEN_DS41_PF_* state; else a mask for this request: 1 grouped MoE, 2 bf16 wire + parallel interleave, 4 trunk XMX, 8 the EXACT grouped MoE kernels instead of the DPAS ones (true = 11 = 1+2+8, false = 0); only loaded paths
  int lookup = 0;    // c749: prompt-lookup drafting for this request (needs mtp): 1 = on
  bool lookup_set = false;  // c796: the request named "lookup" (TREE_AUTO turns lookup on unless it says 0)
  int tree_auto = -1;       // c796: -1 = the server default (XEN_DS41_TREE_AUTO), 0 / 1 = off / on for this request: a draft tree sized every round by the cost model
  int lookup_span = 0;  // c760: longest lookup span for this request (1 .. the server's --lookup-span; 0 = the server's)
  int force_rows = 0;   // c760 bisect: every spec round verifies exactly this many rows 
  int adaptive = 0;     // c760: 1 = the adaptive draft length (DraftPolicy picks k and the lookup span every round from the measured acceptance and verify cost); mtp_k then means the deepest k
  bool mtp_check = false;  // c742: compare every drafted id with the full-vocab argmax of the cards' slices (slow: for the identity window)
  std::string dump_tag;                // c726: with XEN_DS41_LOGIT_DUMP=dir, every step's full logits go to dir/<dump_tag>.f32 (debug / quality probe)
  std::vector<int32_t> force_ids;      // c726: teacher forcing: token k of the output is force_ids[k] (the logits are still the model's own)
  std::shared_ptr<const xenithium::core::ConstraintSpec> constraint;  // c762: the request's constraint ("constraint" on /v1/generate); null = none
  int tree = 0;            // c774: draft TREES of up to this many verify rows (2 .. 9; greedy, no adaptive; 0 = the chain)
  double tree_cut = 0.0;   // c774: drop tree nodes whose path probability is below this (0 = always `tree` rows)
  std::vector<int32_t> tree_ref;  // c774 oracle: the plain greedy output of this prompt; the tree's matching path is verified as a chain (exact tree acceptance)
  int last_rows = 0;       // c781 (TP4 prompt read only): return the top-K of the logits of the LAST last_rows (<= 8) rows of the prompt read (teacher-forced next-token distributions at those positions), in rows_top
  int last_chunk = 0;      // c781 (TP4 prompt read only): the LAST chunk has exactly this many rows (>= last_rows, <= 16), so those rows run the decode-sized kernels (c747 DPAS switches) with the earlier rows read in normal chunks
  std::string tap_all;     // c809: non-empty = append every tap (all layers, ops; XEN_DS41_FINE_TAPS=1 for per-op) of the TP4 prompt read, chunk after chunk, to <XEN_DS41_ALL_TAPDIR>/<tap_all>/<tap>.bin (+ ORDER.txt); XEN_DS41_ALL_TAP_FILTER = comma list of substrings
  std::string tap_gate;    // c781 (TP4 prompt read only): non-empty = write every layer's routed top-k expert ids [rows][topk] i32 of the whole prompt read to <XEN_DS41_GATE_TAPDIR>/<tap_gate>/<layer tap name>.bin
  std::function<void(int32_t)> emit;  // c681: streamed requests get each token as it is picked (NDJSON, see /v1/generate "stream")
};

// c726: append one step's full logits to $XEN_DS41_LOGIT_DUMP/<tag>.f32 (k == 0 starts the file)
static void dump_logits(const std::string &tag, const std::vector<float> &lg, int k) {
  const char *d = std::getenv("XEN_DS41_LOGIT_DUMP");
  if (!d || tag.empty()) return;
  static std::map<std::string, xenithium::tp4::DumpSeq> seq;  // c777 audit: step numbering per tag: 0 (prefill) truncates, every later step must be last + 1 (never reopens / overwrites)
  static std::mutex seq_mu;
  {
    std::lock_guard<std::mutex> lk(seq_mu);
    if (!seq[tag].accept(k)) {
      std::fprintf(stderr, "dump_logits: tag %s step %d refused (out of sequence)\n", tag.c_str(), k);
      return;
    }
  }
  std::FILE *f = std::fopen((std::string(d) + "/" + tag + ".f32").c_str(), k == 0 ? "wb" : "ab");
  if (!f) return;
  std::fwrite(lg.data(), sizeof(float), lg.size(), f);
  std::fclose(f);
}

struct GenOut {
  std::string id;
  std::vector<int32_t> output_ids;
  int32_t first_token_id = -1;
  std::vector<c673::TopEntry> top5_first;
  std::vector<std::vector<c673::TopEntry>> rows_top;  // c781: top-K of each of the last last_rows rows (request field last_rows), oldest row first
  int nonfinite = 0;
  int64_t cached_tokens = 0;  // c809: prompt tokens whose KV was reused from the previous request (prefix reuse); 0 = a fresh read
  std::string finish_reason = "length";
  int prompt_tokens = 0;
  double prefill_s = 0.0;
  double decode_s = 0.0;
  StageStats prefill_stats;
  StageStats decode_stats;  // populated for single-request generate
  std::string profile_text;
  std::string prefill_profile;  // c681: per-phase ms of the whole prompt read (summed over the stages), when the request says profile:true
  bool mtp_used = false;  // c742
  int mtp_k_used = 0, mtp_passes = 0, mtp_drafted = 0, mtp_accepted = 0;
  double mtp_lookup_s = 0.0, mtp_push_s = 0.0, mtp_check_s = 0.0;  // c757: host pieces of the pass (prompt lookup, token-history push, peer status check)
  double mtp_draft_s = 0.0, mtp_verify_s = 0.0, mtp_rollback_s = 0.0, mtp_append_s = 0.0;  // c749: + the two host-visible costs of the rest of the pass
  int mtp_lookup_passes = 0;
  struct ByRows { int rows, rounds, accepted, lookup; double verify_s; };
  std::vector<ByRows> mtp_by_rows;  // c760
  c673::SpecResult tree_res;  // c774: the tree counters of the spec loop
  bool tree_used = false;
};

// c774: the tree-round log (XEN_DS41_TREE_LOG=path, append), opened once
FILE *tree_log_file() {
  static FILE *f = [] {
    const char *e = std::getenv("XEN_DS41_TREE_LOG");
    return (e && *e) ? std::fopen(e, "a") : static_cast<FILE *>(nullptr);
  }();
  return f;
}

bool is_stop(int32_t tok, const std::vector<int32_t> &stops) {
  for (int32_t s : stops)
    if (tok == s) return true;
  return false;
}

StageStats sum_stats(const std::vector<std::unique_ptr<Stage>> &S) {
  StageStats out;
  for (const auto &s : S) out.add(s->stats);
  return out;
}

void harvest_block_times(std::vector<std::unique_ptr<Stage>> &S) {
  for (auto &s : S) {
    double b = 0.0, cw = 0.0;
    s->fwd->take_block_times(b, cw);
    s->stats.t_block += b;
    s->stats.t_cpu_wait += cw;
  }
}

J::Value stats_to_json(const StageStats &st) {
  J::Value v = J::Value::object();
  const int64_t total_picks = st.vram_hits + st.slab_fills + st.cpu_misses;
  const double hit_rate = total_picks > 0 ? static_cast<double>(st.vram_hits) / static_cast<double>(total_picks) : 0.0;
  v.set("total_picks", J::Value::integer(total_picks));
  v.set("vram_hits", J::Value::integer(st.vram_hits));
  v.set("slab_fills", J::Value::integer(st.slab_fills));
  v.set("cpu_misses", J::Value::integer(st.cpu_misses));
  v.set("hit_rate", J::Value::real(hit_rate));
  v.set("pool_reads", J::Value::integer(st.pool_reads));
  v.set("evictions", J::Value::integer(st.evictions));
  v.set("t_pool_s", J::Value::real(st.t_pool));
  v.set("t_slab_s", J::Value::real(st.t_slab));
  v.set("card_block_s", J::Value::real(st.t_block));
  v.set("cpu_wait_s", J::Value::real(st.t_cpu_wait));
  v.set("stage_busy_s", J::Value::real(st.t_stage_busy));
  return v;
}

J::Value mem_snapshot_json(const std::vector<std::unique_ptr<Stage>> &S) {
  int64_t pooled = 0, pool_bytes = 0, pool_evicted = 0;
  for (const auto &s : S) {
    if (s->pool) {
      pooled += s->pool->pooled_total();
      pool_bytes += s->pool->bytes();
      pool_evicted += s->pool->evicted();
    }
  }
  J::Value m = J::Value::object();
  m.set("pool_experts", J::Value::integer(pooled));
  m.set("pool_gib", J::Value::real(gib(static_cast<uint64_t>(pool_bytes))));
  m.set("pool_evicted", J::Value::integer(pool_evicted));
  m.set("rss_gib", J::Value::real(c673::proc_rss_gib()));
  m.set("avail_gib", J::Value::real(c673::meminfo_avail_gib()));
  return m;
}

J::Value gen_out_to_json(const GenOut &o) {
  J::Value v = J::Value::object();
  if (!o.id.empty()) v.set("id", J::Value::string(o.id));
  J::Value ids = J::Value::array();
  for (int32_t x : o.output_ids) ids.push(J::Value::integer(x));
  v.set("output_ids", std::move(ids));
  v.set("first_token_id", J::Value::integer(o.first_token_id));
  J::Value t5 = J::Value::array();
  for (const auto &e : o.top5_first) {
    J::Value p = J::Value::array();
    p.push(J::Value::integer(e.id));
    p.push(J::Value::real(e.logit));
    t5.push(std::move(p));
  }
  v.set("top5_first", std::move(t5));
  if (!o.rows_top.empty()) {  // c781
    J::Value rt = J::Value::array();
    for (const auto &row : o.rows_top) {
      J::Value rr = J::Value::array();
      for (const auto &e : row) {
        J::Value p = J::Value::array();
        p.push(J::Value::integer(e.id));
        p.push(J::Value::real(e.logit));
        rr.push(std::move(p));
      }
      rt.push(std::move(rr));
    }
    v.set("rows_top", std::move(rt));
  }
  v.set("nonfinite", J::Value::integer(o.nonfinite));
  v.set("finish_reason", J::Value::string(o.finish_reason));
  v.set("prompt_tokens", J::Value::integer(o.prompt_tokens));
  v.set("cached_tokens", J::Value::integer(o.cached_tokens));  // c809
  v.set("prefill_s", J::Value::real(o.prefill_s));
  v.set("prefill_tok_s", J::Value::real(o.prefill_s > 0.0 ? o.prompt_tokens / o.prefill_s : 0.0));
  const int dec_n = o.output_ids.size() > 1 ? static_cast<int>(o.output_ids.size()) - 1 : 0;
  v.set("generated_tokens", J::Value::integer(static_cast<int64_t>(o.output_ids.size())));
  v.set("decode_tokens", J::Value::integer(dec_n));
  v.set("decode_s", J::Value::real(o.decode_s));
  v.set("decode_tok_s", J::Value::real(o.decode_s > 0.0 ? dec_n / o.decode_s : 0.0));
  v.set("prefill_stats", stats_to_json(o.prefill_stats));
  v.set("decode_stats", stats_to_json(o.decode_stats));
  if (!o.profile_text.empty()) v.set("profile", J::Value::string(o.profile_text));
  if (!o.prefill_profile.empty()) v.set("prefill_profile", J::Value::string(o.prefill_profile));
  if (o.mtp_used) {  // c742
    J::Value m = J::Value::object();
    m.set("k", J::Value::integer(o.mtp_k_used));
    m.set("passes", J::Value::integer(o.mtp_passes));
    m.set("drafted", J::Value::integer(o.mtp_drafted));
    m.set("accepted", J::Value::integer(o.mtp_accepted));
    m.set("tokens_per_pass", J::Value::real(o.mtp_passes > 0 ? static_cast<double>(dec_n) / o.mtp_passes : 0.0));
    m.set("draft_s", J::Value::real(o.mtp_draft_s));
    m.set("verify_s", J::Value::real(o.mtp_verify_s));
    m.set("lookup_s", J::Value::real(o.mtp_lookup_s));
    m.set("push_s", J::Value::real(o.mtp_push_s));
    m.set("check_s", J::Value::real(o.mtp_check_s));
    m.set("rollback_s", J::Value::real(o.mtp_rollback_s));
    m.set("append_s", J::Value::real(o.mtp_append_s));
    m.set("lookup_passes", J::Value::integer(o.mtp_lookup_passes));
    {  // c760: per verify-window size: [rows, rounds, accepted drafts, verify seconds, lookup] (one entry per size and kind that occurred)
      J::Value arr = J::Value::array();
      for (const auto &e : o.mtp_by_rows) {
        J::Value row = J::Value::array();
        row.push(J::Value::integer(e.rows));
        row.push(J::Value::integer(e.rounds));
        row.push(J::Value::integer(e.accepted));
        row.push(J::Value::real(e.verify_s));
        row.push(J::Value::integer(e.lookup));
        arr.push(std::move(row));
      }
      m.set("by_rows", std::move(arr));
    }
    if (o.tree_used) {  // c774
      const c673::SpecResult &t = o.tree_res;
      J::Value tr = J::Value::object();
      tr.set("rounds", J::Value::integer(t.tree_rounds));
      tr.set("rows", J::Value::integer(t.tree_rows));
      tr.set("accepted", J::Value::integer(t.tree_acc));
      tr.set("branch_rounds", J::Value::integer(t.tree_branch));
      tr.set("chain_rounds", J::Value::integer(t.tree_chain_rounds));
      tr.set("draft_s", J::Value::real(t.tree_draft_s));
      tr.set("oracle_rounds", J::Value::integer(t.oracle_rounds));
      tr.set("oracle_rows", J::Value::integer(t.oracle_rows));
      tr.set("oracle_tree_acc", J::Value::integer(t.oracle_tree_acc));
      tr.set("oracle_chain_acc", J::Value::integer(t.oracle_chain_acc));
      J::Value arr = J::Value::array();
      for (int nr = 0; nr < c673::SpecResult::kRows; ++nr)
        if (t.tr_rounds_n[nr] > 0) {
          J::Value row = J::Value::array();
          row.push(J::Value::integer(nr));
          row.push(J::Value::integer(t.tr_rounds_n[nr]));
          row.push(J::Value::integer(t.tr_acc_n[nr]));
          row.push(J::Value::real(t.tr_verify_s_n[nr]));
          arr.push(std::move(row));
        }
      tr.set("by_rows", std::move(arr));
      m.set("tree", std::move(tr));
    }
    v.set("mtp_stats", std::move(m));
  }
  return v;
}

// c796: XEN_DS41_TREE_AUTO=1 (default ON since c800; =0 off) per-round cost-aware draft tree for every greedy speculative request. The tree verify has no step-graph or nvfp4 / host-KV form.
static bool env_on(const char *n) {
  const char *e = std::getenv(n);
  return e && *e && std::string(e) != "0";
}
// c800: default ON (XEN_DS41_TREE_AUTO=0 turns it off)
// c810: a request that does not name "mtp" / "c749" / "lookup" (a user through B-Line's OpenAI server sends none of them) gets the drafted path the RC measured: the DSpark
// drafter on (when the server has --mtp-k), the c749 switches Pick|Rollback|Prefetch (7) and prompt lookup. XEN_DS41_SPEC_DEFAULT=0 restores the old plain default. Greedy output is
// identical to plain (c742/c796 identity); an explicit "mtp": false etc. in the request still wins.
static bool g_mtp_server = false;  // c810: set once the server knows it runs --mtp-k > 0
static bool spec_default_env() { const char *e = std::getenv("XEN_DS41_SPEC_DEFAULT"); return g_mtp_server && !(e && *e && std::string(e) == "0"); }
static bool gumbel_env() { const char *e = std::getenv("XEN_DS41_GUMBEL"); return !(e && *e && std::string(e) == "0"); }  // c810
static bool tree_auto_env() { const char *e = std::getenv("XEN_DS41_TREE_AUTO"); return !(e && *e && std::string(e) == "0"); }
static bool tree_auto_blocked() { return env_on("XEN_DS41_GRAPH"); }  // c819: nvfp4 / host KV rows have a tree verify now (Forward::tree_prepare, TreeRows)
static int64_t g_force_vocab = 0;  // c777: vocab size for the force_ids range check (set once the model config is known)
bool parse_gen_req(const J::Value &obj, GenReq &out, std::string &err, int64_t max_ctx, int max_rows) {
  if (!obj.is_object()) {
    err = "request must be a JSON object";
    return false;
  }
  if (const std::string *id = obj.get_string("id")) out.id = *id;
  const J::Value *pids = obj.get_array("prompt_ids");
  if (!pids || pids->arr.empty()) {
    err = "prompt_ids must be a non-empty integer array";
    return false;
  }
  out.prompt_ids.clear();
  out.prompt_ids.reserve(pids->arr.size());
  for (const J::Value &x : pids->arr) {
    if (!x.is_int()) {
      err = "prompt_ids contains non-integer";
      return false;
    }
    out.prompt_ids.push_back(static_cast<int32_t>(std::stoll(x.str)));
  }
  if (static_cast<int>(out.prompt_ids.size()) > max_rows) {
    err = "prompt length " + std::to_string(out.prompt_ids.size()) + " exceeds max_rows " + std::to_string(max_rows);
    return false;
  }
  if (const J::Value *mt = obj.get("max_tokens"); mt && mt->is_number()) out.max_tokens = std::max(1, static_cast<int>(mt->num));
  if (const J::Value *tp = obj.get("temperature"); tp && tp->is_number()) out.temperature = tp->num;
  if (const J::Value *pp = obj.get("top_p"); pp && pp->is_number()) out.top_p = pp->num;
  if (const J::Value *tk = obj.get("top_k"); tk && tk->is_number()) out.top_k = std::max(0, static_cast<int>(tk->num));  // c810
  if (const J::Value *sd = obj.get("seed"); sd && sd->is_number()) out.seed = static_cast<uint64_t>(sd->num);
  if (const J::Value *ip = obj.get("iq_prefill"); ip && ip->is_bool()) out.iq_prefill_off = !ip->b;
  if (const J::Value *pr = obj.get("prefix_reuse"); pr && pr->is_bool()) out.prefix_reuse = pr->b ? 1 : 0;  // c809
  if (const J::Value *pc = obj.get("prefill_chunk"); pc && pc->is_number()) out.prefill_chunk = std::max(0, static_cast<int>(pc->num));
  if (const J::Value *pr = obj.get("profile"); pr && pr->is_bool()) out.profile = pr->b;
  if (spec_default_env()) {  // c810: the request's own fields below override
    out.mtp = true, out.c749 = 7, out.lookup = 1;
    // Where TREE_AUTO cannot run (nvfp4 / host KV: the 8 x 1M preset, the step graph) a fixed deep chain (k = 8, lookup 8) costs a 9-row verify every pass and is SLOWER than plain on low-acceptance text
    // (chat 29 vs 43 tok/s in the c810 hybrid window); the adaptive policy (c760 DraftPolicy: k and lookup span from the measured acceptance and verify cost, output identical) picks the depth instead.
    if (tree_auto_blocked()) out.adaptive = 1;
  }
  if (const J::Value *mb = obj.get("mtp"); mb && (mb->is_bool() || mb->is_number())) {  // c742; c810: 0 / false = TRULY plain (no drafting, no c749 switches, no lookup) unless the request names them
    out.mtp = mb->is_bool() ? mb->b : mb->num != 0;
    if (!out.mtp) out.c749 = 0, out.lookup = 0;
  }
  if (const J::Value *mk = obj.get("mtp_k"); mk && mk->is_number()) out.mtp_k = static_cast<int>(mk->num);  // c742
  if (const J::Value *c9 = obj.get("c749"); c9 && c9->is_number()) out.c749 = static_cast<int>(c9->num);  // c749
  if (const J::Value *pv = obj.get("pf"); pv && pv->is_bool()) out.pf = pv->b ? 11 : 0;  // c763: true = grouped MoE + wire + the EXACT kernels (bit 8); trunk XMX (4) fails KL-200 and stays opt-in
  else if (pv && pv->is_number()) out.pf = std::max(0, std::min(31, static_cast<int>(pv->num)));  // c793: bit 16 = PF_SKIP
  if (const J::Value *lk = obj.get("lookup"); lk && lk->is_number()) out.lookup = static_cast<int>(lk->num), out.lookup_set = true;  // c749
  if (const J::Value *ta = obj.get("tree_auto"); ta && ta->is_number()) out.tree_auto = static_cast<int>(ta->num);  // c796
  if (const J::Value *ls = obj.get("lookup_span"); ls && ls->is_number()) out.lookup_span = static_cast<int>(ls->num);  // c760
  if (const J::Value *fr = obj.get("force_rows"); fr && fr->is_number()) out.force_rows = static_cast<int>(fr->num);  // c760 bisect
  if (const J::Value *ad = obj.get("adaptive"); ad && ad->is_number()) out.adaptive = static_cast<int>(ad->num);  // c760
  if (const J::Value *mc = obj.get("mtp_check"); mc && mc->is_bool()) out.mtp_check = mc->b;  // c742
  if (const J::Value *dt = obj.get("dump_tag"); dt && dt->is_string()) out.dump_tag = dt->str;
  if (const J::Value *fi = obj.get_array("force_ids"))
    for (const J::Value &x : fi->arr)
      if (x.is_number()) {
        if (x.num < 0 || x.num >= static_cast<double>(g_force_vocab) || x.num != std::floor(x.num)) { err = "force_ids: id out of range [0, vocab)"; return false; }  // c777 audit 1fc1b7d
        out.force_ids.push_back(static_cast<int32_t>(x.num));
      }
  if (const J::Value *tr = obj.get("tree"); tr && tr->is_number()) out.tree = static_cast<int>(tr->num);  // c774
  if (const J::Value *tc = obj.get("tree_cut"); tc && tc->is_number()) out.tree_cut = tc->num;  // c774
  if (const J::Value *rf = obj.get_array("tree_ref")) {  // c774 oracle
    out.tree_ref.clear();
    for (const J::Value &x : rf->arr)
      if (x.is_int()) out.tree_ref.push_back(static_cast<int32_t>(std::stoll(x.str)));
  }
  if (out.tree != 0 && (out.tree < 2 || out.tree > 9)) {
    err = "tree must be 0 (off) or 2 .. 9 verify rows";
    return false;
  }
  if (const J::Value *lr = obj.get("last_rows"); lr && lr->is_number()) out.last_rows = std::max(0, std::min(8, static_cast<int>(lr->num)));  // c781
  if (const J::Value *lc = obj.get("last_chunk"); lc && lc->is_number()) out.last_chunk = std::max(0, std::min(16, static_cast<int>(lc->num)));  // c781
  if (const J::Value *ta = obj.get("tap_all"); ta && ta->is_string()) {  // c809
    out.tap_all = ta->str;
    if (out.tap_all.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.") != std::string::npos || out.tap_all == "." || out.tap_all == "..") {
      err = "tap_all must be a plain name";
      return false;
    }
  }
  if (const J::Value *tg = obj.get("tap_gate"); tg && tg->is_string()) {  // c781: a plain name only (no path separators)
    out.tap_gate = tg->str;
    if (out.tap_gate.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.") != std::string::npos || out.tap_gate == "." || out.tap_gate == "..") {
      err = "tap_gate must be a plain name";
      return false;
    }
  }
  if (const J::Value *st = obj.get_array("stop_ids")) {
    out.stop_ids.clear();
    for (const J::Value &x : st->arr)
      if (x.is_int()) out.stop_ids.push_back(static_cast<int32_t>(std::stoll(x.str)));
  }
  if (static_cast<int64_t>(out.prompt_ids.size()) >= max_ctx) {
    err = "prompt length reaches or exceeds max_ctx";
    return false;
  }
  return true;
}

bool send_all(int fd, const std::string &data) {
  size_t off = 0;
  while (off < data.size()) {
    const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool parse_cli(int argc, char **argv, ServerCfg &c, std::string &err) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char *flag) -> std::string {
      if (i + 1 >= argc) {
        err = std::string("missing value for ") + flag;
        return {};
      }
      return argv[++i];
    };
    if (a == "--model") c.model = need("--model");
    else if (a == "--pci") c.pci = need("--pci");
    else if (a == "--split") c.split = need("--split");
    else if (a == "--hold-stub") c.hold_stub = need("--hold-stub");
    else if (a == "--pid-file") c.pid_file = need("--pid-file");
    else if (a == "--cpu-experts") c.cpu_experts = need("--cpu-experts");
    else if (a == "--stages") c.stages = std::atoi(need("--stages").c_str());
    else if (a == "--slots") c.slots = std::atoi(need("--slots").c_str());
    else if (a == "--ctx") c.max_ctx = std::atoll(need("--ctx").c_str());
    else if (a == "--max-rows") c.max_rows = std::atoi(need("--max-rows").c_str());
    else if (a == "--card-gib") c.card_gib = std::atof(need("--card-gib").c_str());
    else if (a == "--pool-gib") c.pool_gib = std::atof(need("--pool-gib").c_str());
    else if (a == "--fill-threads") c.fill_threads = std::atoi(need("--fill-threads").c_str());
    else if (a == "--cpu-threads") c.cpu_threads = std::atoi(need("--cpu-threads").c_str());
    else if (a == "--idx-tile") c.idx_tile = std::atoi(need("--idx-tile").c_str());
    else if (a == "--plan-ctx") c.plan_ctx = std::atoll(need("--plan-ctx").c_str());
    else if (a == "--kv-reserve-gib") c.kv_reserve_gib = std::atof(need("--kv-reserve-gib").c_str());
    else if (a == "--mtp-k") c.mtp_k = std::atoi(need("--mtp-k").c_str());
    else if (a == "--lookup-span") c.lookup_span = std::atoi(need("--lookup-span").c_str());
    else if (a == "--port") c.port = std::atoi(need("--port").c_str());
    else if (a == "--tokenizer") c.tokenizer = need("--tokenizer");  // c762
    else if (a == "--help" || a == "-h") {
      std::printf("usage: xenithium-ds41-1214 --model DIR --pci BDF,... --hold-stub PATH [--stages 4] [--slots 4] [--ctx 2047] [--max-rows 2048] [--card-gib 28.3] [--pool-gib 180] [--cpu-experts avx2|off] [--cpu-threads 15] [--fill-threads 12] [--split L,L,L] [--idx-tile 0] [--plan-ctx 0] [--kv-reserve-gib 0] [--mtp-k 0] [--port 18099] [--pid-file FILE] [--tokenizer DIR]\n");  // c769: every flag the parser takes
      std::exit(0);
    } else {
      err = "unknown arg: " + a;
      return false;
    }
    if (!err.empty()) return false;
  }
  if (c.model.empty()) { err = "--model required"; return false; }
  if (c.pci.empty()) { err = "--pci required"; return false; }
  if (c.hold_stub.empty()) {
    const char *h = std::getenv("HOME");
    c.hold_stub = std::string(h ? h : "/root") + "/larry-ds/start-ds41-8slot.sh";
  }
  if (c.slots < 1 || c.slots > 8) { err = "--slots must be 1..8"; return false; }
  if (c.mtp_k < 0 || c.mtp_k > 8) { err = "--mtp-k must be 0..8 (0 = the DSpark drafter off; above the model's DSpark block the drafter is chained)"; return false; }
  if (c.lookup_span < 1 || c.lookup_span > 14) { err = "--lookup-span must be 1..14"; return false; }
  // c760: verify windows above 9 rows (lookup span > 8) gave DIFFERENT tokens than plain in the SM window (k3L12 5 mismatches, cause open): refused unless the bisect opts in
  // c812: the c760 guard on windows above 9 rows is lifted: the 10..13-row mismatch was the DPC++ range-rounded ESIMD send kernel (fixed by c765 esimd_items, merged after the c760 base); identity at 10..15 rows is a c812 card gate (a window of span + 1 <= kMaxVerify rows is checked just below)
  if (c.mtp_k + 1 > ld::SeqState::kMaxVerify) { err = "--mtp-k " + std::to_string(c.mtp_k) + " verifies more rows than SeqState::kMaxVerify"; return false; }
  if (c.port < 1024 || c.port > 65535) { err = "--port must be 1024..65535"; return false; }
  return true;
}

int refuse(const std::string &why) {
  std::fprintf(stderr, "xenithium-ds41-1214: REFUSED (no card opened): %s\n", why.c_str());
  return 3;
}

}  // namespace

int main(int argc, char **argv) {
  {  // c764: SA_SIGINFO handler (records the sender), same effect as before: g_stop
    struct sigaction sa {};
    sa.sa_sigaction = on_signal_info;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;  // c783 fix: SA_RESTART as std::signal had it
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    // c783 fix: no SIGHUP handler (the base never had one; a handler replaced nohup's SIG_IGN and a closing terminal stopped the engine)
  }
  (void)on_signal;
  std::signal(SIGPIPE, SIG_IGN);
  {  // c757: drain watchdog. After a device fault (xe page fault / CAT error) the queue never completes: the stage threads sit in q.wait() forever, the cooperative g_stop (SIGTERM, /v1/shutdown)
    // is never looked at and only kill -9 helps (c757 window 1, 16 Dec). Once a stop is requested, give the drain XEN_DS41_DRAIN_S seconds (default 45), then leave the process at once.
    int drain_s = 45;
    if (const char *e = std::getenv("XEN_DS41_DRAIN_S"); e && std::atoi(e) > 0) drain_s = std::atoi(e);
    std::thread([drain_s] {
      int stopped = 0;
      for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (!g_stop) continue;
        if (++stopped > drain_s) {
          std::fprintf(stderr, "drain watchdog: stop requested %d s ago and the process is still running (stuck device wait after a fault?): _exit(3)\n", drain_s);
          std::fflush(stderr);
          _exit(3);
        }
      }
    }).detach();
  }
  const auto t_boot = Clock::now();

  ServerCfg cfg_cli;
  std::string err;
  if (!parse_cli(argc, argv, cfg_cli, err)) {
    std::fprintf(stderr, "xenithium-ds41-1214: %s\n", err.c_str());
    return 2;
  }

  {  // c786 / c790 AUTO KV policy: bf16 KV while slots x ctx fits the card's KV budget, nvfp4 + pinned-host rows when it does not (decided BEFORE any Forward / SeqState reads XEN_DS41_KV_FP4)
    // bf16 KV costs ~3200 B per token per card (replicated on the 4 TP cards: 25 GiB at 8 x 1M, c790). Budget = --kv-reserve-gib (the held plan reserve) or 0.5 GiB. XEN_DS41_KV_FP4 set to anything (0 / 1 / on) = the operator's choice, no auto; XEN_DS41_KV_AUTO=0 turns the policy off.
    if (env_or("XEN_DS41_TP4") == "1" && env_or("XEN_DS41_KV_AUTO") != "0") {
      if (!env_or("XEN_DS41_KV_FP4").empty()) {
        std::printf("kv: mode %s (XEN_DS41_KV_FP4=%s set by the operator%s)\n", (env_or("XEN_DS41_KV_FP4") == "1" || env_or("XEN_DS41_KV_FP4") == "on") ? "nvfp4" : "bf16", env_or("XEN_DS41_KV_FP4").c_str(),
                    env_or("XEN_DS41_KV_HOST").empty() ? "" : ", KV_HOST set");
      } else {
        const double need_gib = static_cast<double>(cfg_cli.slots) * static_cast<double>(cfg_cli.max_ctx) * 3200.0 / 1073741824.0;
        const double budget_gib = cfg_cli.kv_reserve_gib > 0.0 ? cfg_cli.kv_reserve_gib : 0.5;
        if (need_gib > budget_gib) {
          setenv("XEN_DS41_KV_FP4", "1", 1);
          if (env_or("XEN_DS41_KV_HOST").empty()) setenv("XEN_DS41_KV_HOST", "1", 1);
          std::printf("kv: mode nvfp4 + host rows (AUTO: %d slots x %lld ctx needs ~%.2f GiB of bf16 KV per card > budget %.2f GiB)\n", cfg_cli.slots, static_cast<long long>(cfg_cli.max_ctx), need_gib, budget_gib);
        } else {
          std::printf("kv: mode bf16 (AUTO: %d slots x %lld ctx needs ~%.2f GiB per card <= budget %.2f GiB)\n", cfg_cli.slots, static_cast<long long>(cfg_cli.max_ctx), need_gib, budget_gib);
        }
      }
    }
  }

  if (env_or("XEN_DS41_TP4") == "1" && !env_or("XEN_DS41_GRAPH").empty()) {  // c786: the step graph is not supported with the nvfp4 / host KV rows (graph_policy.hpp); say so at start
    std::string why;
    xenithium::rt::graph_policy::resolve(env_or("XEN_DS41_GRAPH").c_str(), xenithium::rt::graph_policy::kv_fp4_from(std::getenv("XEN_DS41_KV_FP4")), xenithium::rt::graph_policy::kv_host_from(std::getenv("XEN_DS41_KV_HOST")), &why);
    if (!why.empty()) std::printf("graph: %s\n", why.c_str());
  }

  // ---- Safety guards BEFORE opening any Level Zero device ------------------------------------------------------
  const char *am = std::getenv("ZE_AFFINITY_MASK"), *ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
  if (!am || !*am) return refuse("ZE_AFFINITY_MASK is not set");
  if (!ds || std::string(ds).rfind("level_zero:", 0) != 0) return refuse("ONEAPI_DEVICE_SELECTOR must start with level_zero:");
  const bool use_tp4 = env_or("XEN_DS41_TP4") == "1";
  const bool pf_xchg_env = env_or("XEN_DS41_PF_XCHG") == "1";  // c763: the bf16 wire + parallel host interleave for prompt chunks (per request: "pf")
  const bool pf_trunk_env = env_or("XEN_DS41_PF_TRUNK") == "1";  // c763: trunk GEMMs of prompt chunks on XMX (per request: "pf"; fails KL-200, keep off)
  const bool pf_exact_env = env_or("XEN_DS41_PF_MOE_EXACT") != "0";  // c763: requests without "pf" take the EXACT grouped MoE (bit-identical); "0" = the DPAS one (fails KL-200)
  const bool pf_skip_env = env_or("XEN_DS41_PF_SKIP") != "0";  // c786: default ON (k3 identity at 8K / 32K + 32K needle held, window c771-c786-rc; multi-user prefill with it not card-tested); "0" = off.  // c793: prompt chunks skip the layers no later work reads (bit-identical for every row the decode can read; request "pf" bit 16, or no "pf" field)
  const std::string tapdir = env_or("XEN_DS41_TAPDIR");
  if (!tapdir.empty()) std::filesystem::create_directories(tapdir);
  if (env_or("XEN_DS41_ENGRAM") != "1" || env_or("XEN_DS41_CAND") != "1")
    return refuse("XEN_DS41_ENGRAM=1 and XEN_DS41_CAND=1 are required");
  if (use_tp4 && env_or("XEN_DS41_EP4") == "1") return refuse("XEN_DS41_TP4=1 and XEN_DS41_EP4=1 are exclusive");
  const std::string p2p = env_or("XEN_P2P_MODE");
  if (use_tp4) {
    if (cfg_cli.stages != 4) return refuse("XEN_DS41_TP4=1 needs exactly 4 cards (--pci names 4)");
    try {
      (void)xenithium::tp4::transport_from_env(p2p.empty() ? nullptr : p2p.c_str());
    } catch (const std::exception &e) {
      return refuse(e.what());
    }
  } else {
    // c706: "peer" only for the EP4 device-side exchange on cards of ONE root complex (checked again below, before any card is opened)
    if (!p2p.empty() && p2p != "host" && !(p2p == "peer" && env_or("XEN_DS41_EP4") == "1" && env_or("XEN_DS41_EP4_DEVX") == "1"))
      return refuse("XEN_P2P_MODE must be host (peer only with XEN_DS41_EP4=1 XEN_DS41_EP4_DEVX=1 on one PCIe root complex)");
    ::setenv("XEN_P2P_MODE", "host", 0);
  }

  // c681: the hold stub is octo's own guard (a production service it keeps from starting beside us). `--hold-stub off` (what scripts/start-ds41.sh passes) skips it.
  if (cfg_cli.hold_stub != "off" && !c673::check_hold_stub_file(cfg_cli.hold_stub, err)) return refuse(err);

  // c542 proven bit-neutral speed defaults
  static const char *const kDefaults[][2] = {
      {"XEN_DS41_ROUTER_WIDE", "1"},
      {"XEN_DS41_QUEUE_NOPROF", "1"},
      {"DS41_TRUNK", "fp8"},
      {"XEN_DS41_XF4_V8", "1"},
      {"XEN_DS41_MOE_GROUPED", "1"},
  };
  for (const auto &d : kDefaults) {
    if (!std::getenv(d[0])) {
      ::setenv(d[0], d[1], 0);
      std::printf("env default: %s=%s\n", d[0], d[1]);
    }
  }

  const auto stages_pci = m3::stage_order(cfg_cli.pci, cfg_cli.stages, err);
  if (stages_pci.empty()) return refuse(err);
  if (use_tp4) {
    std::vector<std::string> bdfs;
    for (const auto &sc : stages_pci) bdfs.push_back(sc.bdf);
    try {
      const auto tr = xenithium::tp4::transport_from_env(p2p.empty() ? nullptr : p2p.c_str());
      const auto topo = xenithium::util::PciTopology::probe(bdfs);
      const bool same_rc = xenithium::tp4::all_same_root_complex(topo, static_cast<int>(bdfs.size()));
      xenithium::tp4::check_peer_allowed(tr, same_rc, "XEN_DS41_TP4", true);  // c721: the build has the peer exchange (Exchange::enable_peer)
      std::printf("tp4: %zu cards, %s exchange, same root complex=%s\n", bdfs.size(), xenithium::tp4::transport_name(tr), same_rc ? "yes" : "no");
    } catch (const std::exception &e) {
      return refuse(e.what());
    }
    std::fflush(stdout);
  }
  const auto cpu_cfg = m3::cpu_expert_config(cfg_cli.cpu_experts, cfg_cli.cpu_threads);
  if (cpu_cfg.mode != m3::CpuExpertsMode::Off && cpu_cfg.threads <= 0) return refuse(cpu_cfg.why);

  if (!cfg_cli.pid_file.empty()) {
    std::ofstream pf(cfg_cli.pid_file);
    if (pf) pf << ::getpid() << "\n";
  }

  // ---- S0: verify visible Level Zero devices match --pci exactly -----------------------------------------------
  l0::Loader loader = l0::Loader::open();
  if (loader.size() != stages_pci.size())
    return refuse(std::to_string(loader.size()) + " devices visible, --pci names " + std::to_string(stages_pci.size()));
  std::vector<size_t> dev_index;
  for (const m3::StageCard &sc : stages_pci) {
    size_t found = loader.size();
    for (size_t k = 0; k < loader.size(); ++k)
      if (loader.info(k).pci_bdf() == sc.bdf) found = k;
    if (found == loader.size()) return refuse("card " + sc.bdf + " not among visible devices");
    for (size_t k : dev_index)
      if (k == found) return refuse("duplicate card " + sc.bdf);
    dev_index.push_back(found);
    const l0::DeviceInfo info = loader.info(found);
    std::printf("S0 stage %d: %s, pci %s (L0 mask idx %zu), vram %.2f GiB, %u EUs\n",
                sc.index, info.name.c_str(), info.pci_bdf().c_str(), found, gib(info.vram_bytes), info.eu_total());
  }
  std::fflush(stdout);

  // c706: XEN_P2P_MODE=peer for the EP4 exchange (XEN_DS41_EP4=1 + XEN_DS41_EP4_DEVX=1): the cards share ONE Level Zero context through the existing
  // Fabric (src/rt/fabric.cpp: one native context, one SYCL context per card, peer-resident mailboxes). Only when every --pci card is on one PCIe
  // root complex (util::PciTopology, the rule of scripts/b70/check-pcie-topo.py); anything else is refused here, never downgraded. Default: host.
  std::unique_ptr<xenithium::Fabric> peer_fabric;
  if ((use_tp4 || env_or("XEN_DS41_EP4") == "1") && env_or("XEN_P2P_MODE") == "peer") {
    if (!use_tp4 && env_or("XEN_DS41_EP4_DEVX") != "1") return refuse("XEN_P2P_MODE=peer for EP4 needs XEN_DS41_EP4_DEVX=1 (the peer exchange is the device-side one)");
    std::vector<std::string> pb;
    for (const m3::StageCard &sc : stages_pci) pb.push_back(sc.bdf);
    const auto topo = xenithium::util::PciTopology::probe(pb);
    bool same_rc = topo.n == pb.size();
    for (size_t a = 0; a < pb.size() && same_rc; ++a)
      for (size_t b = a + 1; b < pb.size(); ++b) same_rc = same_rc && topo.same_root_complex(a, b);
    if (!same_rc) return refuse("XEN_P2P_MODE=peer needs all --pci cards on ONE PCIe root complex (L0 4-7 or 8-11); use XEN_P2P_MODE=host");
    std::vector<size_t> ranks(stages_pci.size());
    for (const m3::StageCard &sc : stages_pci) ranks[static_cast<size_t>(sc.index)] = dev_index[static_cast<size_t>(sc.index)];
    peer_fabric = std::make_unique<xenithium::Fabric>(loader, ranks, false, xenithium::util::P2pMode::Peer);
    std::printf("ep4: peer fabric over %zu cards (one root complex)\n", ranks.size());
    std::fflush(stdout);
  }
  std::vector<xenithium::Device> devs;
  devs.reserve(stages_pci.size());
  for (const m3::StageCard &sc : stages_pci) {
    xenithium::Device dev = peer_fabric ? xenithium::Device::open_in(loader, dev_index[static_cast<size_t>(sc.index)], peer_fabric->card_context(static_cast<size_t>(sc.index)))
                                        : xenithium::Device::open(loader, dev_index[static_cast<size_t>(sc.index)]);
    const size_t slm = dev.compute().get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t need = xenithium::kernels::ds41::kCoreSlmBytes;
    if (slm < need) {
      std::fprintf(stderr, "S0 STOP: SLM %zu < %zu on stage %d\n", slm, need, sc.index);
      return 4;
    }
    const uint64_t cap = static_cast<uint64_t>(cfg_cli.card_gib * 1073741824.0);
    if (cap > dev.budget_vram()) {
      std::fprintf(stderr, "S0 STOP: --card-gib %.2f > budget %.2f on stage %d\n", cfg_cli.card_gib, gib(dev.budget_vram()), sc.index);
      return 4;
    }
    devs.push_back(std::move(dev));
  }

  uint64_t leaked = 0;
  int exit_code = 0;
  {
    // c761: the Engram hot-row cache (XEN_DS41_ENGRAM_CACHE_GIB) and the row log (XEN_DS41_ENGRAM_LOG), shared by every stage: declared before S so
    // they outlive the stages' views
    std::unique_ptr<E::RowCache> ecache;
    std::unique_ptr<FILE, int (*)(FILE *)> elog(nullptr, &std::fclose);
    std::vector<std::unique_ptr<Stage>> S;
    DrainAll drain{&devs};
    try {
      std::vector<std::string> store_dirs{cfg_cli.model};
      if (!env_or("C676_CFG_DIR").empty()) store_dirs.push_back(env_or("C676_CFG_DIR"));
      const ld::Store store = ld::Store::open(store_dirs);
      const auto &mcfg = store.config();
      auto split = m3::stage_layers_balanced(cfg_cli.stages, mcfg.layers, mcfg.kv_sources, mcfg.index_sources, mcfg.candidate_source);
      if (!env_or("C676_STARTS").empty()) {  // explicit stage starts, e.g. 0,8,20,32 (must still be kv/index-source cuts: the checks below throw otherwise)
        std::vector<int> st_;
        const std::string sv_ = env_or("C676_STARTS");
        size_t pos_ = 0;
        while (pos_ < sv_.size()) { size_t c_ = sv_.find(',', pos_); if (c_ == std::string::npos) c_ = sv_.size(); st_.push_back(std::atoi(sv_.substr(pos_, c_ - pos_).c_str())); pos_ = c_ + 1; }
        if (static_cast<int>(st_.size()) != cfg_cli.stages) throw std::runtime_error("C676_STARTS needs one start per stage");
        split.assign(st_.size(), {});
        for (size_t i = 0; i < st_.size(); ++i) for (int l = st_[i]; l < (i + 1 < st_.size() ? st_[i + 1] : mcfg.layers); ++l) split[i].push_back(l);
      }
      if (static_cast<int>(split.size()) != cfg_cli.stages) throw std::runtime_error("balanced split mismatch");
      if (use_tp4) {  // TP4: every card runs the whole dense trunk; the "split" is all layers on all stages
        split.assign(static_cast<size_t>(cfg_cli.stages), {});
        for (size_t i = 0; i < split.size(); ++i)
          for (int l = 0; l < mcfg.layers; ++l) split[i].push_back(l);
      }

      // Side hand-off resolution (layer 20 -> stage 3)
      std::vector<int> side_src(split.size(), -1);
      std::vector<bool> side_carry(split.size(), false);
      {
        const auto roles = xenithium::arch::deepseek41::role_table(mcfg);
        for (size_t si = 0; si < split.size(); ++si) {
          auto on = [&](size_t k, int src) { return std::find(split[k].begin(), split[k].end(), src) != split[k].end(); };
          for (int l : split[si]) {
            const auto &r = roles[static_cast<size_t>(l)];
            if (r.topk_from >= 0 && !on(si, r.topk_from)) throw std::runtime_error("topk_from crosses stage");
            if (r.kv_from >= 0 && !on(si, r.kv_from)) {
              if (si == 0 || !on(si - 1, r.kv_from)) throw std::runtime_error("kv_from > 1 stage back");
              side_src[si] = r.kv_from;
            }
            if (r.uses_candidates && !on(si, mcfg.candidate_source)) {
              if (si == 0 || !on(si - 1, mcfg.candidate_source) || side_src[si] != mcfg.candidate_source)
                throw std::runtime_error("candidate_source invalid");
              side_carry[si] = true;
            }
          }
          std::printf("stage split %zu: layers %d..%d%s\n", si, split[si].front(), split[si].back(),
                      side_src[si] >= 0 ? (" (side hand-off kv_src " + std::to_string(side_src[si]) + (side_carry[si] ? " + carry" : "") + ")").c_str() : "");
        }
      }

      const ld::ExpertSlot slot = ld::slice_slot(mcfg.hidden, mcfg.moe_inter, 1, ld::ExpertFmt::xf4);
      (void)slot;
      g_force_vocab = mcfg.vocab;
      std::printf("model: %s (%d layers, hidden %d, %d routed top-%d, vocab %lld, slot %.2f MiB xf4)\n",
                  cfg_cli.model.c_str(), mcfg.layers, mcfg.hidden, mcfg.n_routed, mcfg.topk,
                  static_cast<long long>(mcfg.vocab), static_cast<double>(slot.bytes) / 1048576.0);

      // Engram plan (loaded once; each Engram-owning stage gets its own FileRows for race-free 4-stage pipeline)
      const E::Plan eplan = E::Plan::load((env_or("C676_ENGRAM_DIR").empty() ? cfg_cli.model : env_or("C676_ENGRAM_DIR")) + "/engram.json");
      const E::Geometry eg{};
      {  // c761
        const E::CacheConfig ecfg = E::CacheConfig::from_env();
        if (!ecfg.log_path.empty()) {
          elog.reset(std::fopen(ecfg.log_path.c_str(), "wb"));
          if (!elog) throw std::runtime_error("XEN_DS41_ENGRAM_LOG: cannot open " + ecfg.log_path);
        }
        if (ecfg.on()) {
          const auto te = Clock::now();
          ecache = std::make_unique<E::RowCache>(eplan, eg, ecfg);
          if (elog) ecache->set_log(elog.get());
          std::printf("engram cache: ON (%s): %llu rows, %.2f GiB with metadata, ready in %.1f s; misses read from the tables in place%s\n", ecfg.describe().c_str(),
                      static_cast<unsigned long long>(ecache->capacity_rows()), static_cast<double>(ecache->bytes()) / 1073741824.0,
                      std::chrono::duration<double>(Clock::now() - te).count(), elog ? "; row log on (stage 0)" : "");
        } else {
          std::printf("engram cache: off (FileRows through the page cache)%s\n", elog ? "; row log on (stage 0)" : "");
        }
      }

      // Shared AVX2 CPU expert pool (guarded by leaf mutex cpu_mu across stages during decode misses)
      std::unique_ptr<ld::CpuExpertPool> cpu;
      std::mutex cpu_mu;
      if (cpu_cfg.active) {
        std::vector<int> allowed;
        cpu_set_t m;
        CPU_ZERO(&m);
        if (sched_getaffinity(0, sizeof m, &m) == 0) {
          for (int k = 0; k < CPU_SETSIZE; ++k)
            if (CPU_ISSET(k, &m)) allowed.push_back(k);
        }
        std::vector<int> cand = allowed;
        if (cpu_cfg.threads > static_cast<int>(allowed.size()) / 2 && !allowed.empty()) {
          const int last = allowed.back();
          cand.erase(std::remove_if(cand.begin(), cand.end(), [last](int k) { return k == last || k == last - 64; }), cand.end());
        }
        const int nt = std::max(1, std::min<int>(cpu_cfg.threads, static_cast<int>(cand.size())));
        std::vector<int> pin(cand.begin(), cand.begin() + static_cast<size_t>(nt));
        cpu = std::make_unique<ld::CpuExpertPool>(mcfg.hidden, mcfg.moe_inter, static_cast<float>(mcfg.swiglu_limit), nt, pin);
        std::string ps;
        for (int k : pin) ps += (ps.empty() ? "" : ",") + std::to_string(k);
        std::printf("cpu experts: avx2 (%d threads pinned to cpus %s)\n", cpu->threads(), ps.c_str());
      } else {
        std::printf("cpu experts: off (pure GPU slab LRU)\n");
      }

      // c742: --mtp-k N > 0 loads this card's slice of the DSpark (MTP) drafter on EVERY card (TP4 only): the 3 blocks' dense weights as row slices, the 3 x 128 xf4 experts
      // as exact xtp slices through a pool + a slab that holds them all (reserved BEFORE the IQ layers, which then spill to pinned host as needed).
      const int mtp_k = cfg_cli.mtp_k;
      const bool mtp_enabled = mtp_k > 0;
      g_mtp_server = mtp_enabled;
      if (mtp_enabled) {
        if (!use_tp4) throw std::runtime_error("--mtp-k needs XEN_DS41_TP4=1 (the drafter runs on the TP4 trunk)");
        if (mcfg.mtp_layers != 3)
          throw std::runtime_error("--mtp-k: this model has no 3-block DSpark stack (config mtp_layers = " + std::to_string(mcfg.mtp_layers) + ")");
        if (mcfg.dspark_block > 8) throw std::runtime_error("the model's DSpark block is above 8 (the drafter buffers hold 8 rows)");
        // c760: --mtp-k above the model's DSpark block = chained blocks (ceil(k / block) drafter calls a round)
        if (mcfg.dspark_experts % cfg_cli.stages || mcfg.vocab % cfg_cli.stages) throw std::runtime_error("--mtp-k: the DSpark experts / vocab are not multiples of the stage count");
        std::printf("mtp: drafter on, TP4-sliced on all %d cards (k = %d a step, %d DSpark blocks, block %d, %d experts, markov rank %d)\n", cfg_cli.stages, mtp_k, mcfg.mtp_layers,
                    mcfg.dspark_block, mcfg.dspark_experts, mcfg.dspark_markov_rank);
      }

      // ---- Load all 4 stages -----------------------------------------------------------------------------------
      const auto t_load = Clock::now();
      ld::ForwardOptions fo;
      fo.max_rows = cfg_cli.max_rows;
      fo.max_ctx = cfg_cli.max_ctx;
      fo.fake_quant = true;
      fo.head_rows = 1;
      fo.experts = ld::ExpertFmt::xf4;
      fo.fine_taps = env_or("XEN_DS41_FINE_TAPS") == "1";
      const bool lean = use_tp4 && env_or("XEN_DS41_TP4_LEAN") == "1";  // c743: the TP4 card's own work space (default OFF = today's footprint; XEN_DS41_TP4_LEAN=1 switches it on)
      // c743: the embedding table in HOST memory, one copy for all 4 stages (the cards no longer hold their vocab slices of it); default OFF, XEN_DS41_EMBED_HOST=1 (with XEN_DS41_TP4_LEAN=1) switches it on
      struct EmbedHost {
        ld::HostAllocator host;
        std::unique_ptr<ld::LoadedTensor> t;
      };
      std::unique_ptr<EmbedHost> embed_host;
      if (lean && env_or("XEN_DS41_EMBED_HOST") == "1") {
        embed_host = std::make_unique<EmbedHost>();
        ld::LoadOptions lo_e;
        ld::Loader Ld_e(store, embed_host->host, lo_e);
        embed_host->t = std::make_unique<ld::LoadedTensor>(Ld_e.load("embed.weight"));
        if (embed_host->t->dtype != xenithium::model::DType::bf16 || embed_host->t->numel() != mcfg.vocab * mcfg.hidden) throw std::runtime_error("embed.weight is not bf16 [vocab][hidden]");
        std::printf("embedding table in host memory: %.2f GiB (one copy, not on the cards)\n", gib(static_cast<uint64_t>(embed_host->t->numel()) * 2));
      }

      for (size_t i = 0; i < stages_pci.size() && !g_stop; ++i) {
        const int64_t pool_cap = static_cast<int64_t>(
            cfg_cli.pool_gib * 1073741824.0 * static_cast<double>(split[i].size()) / static_cast<double>(mcfg.layers));
        auto st = std::make_unique<Stage>();
        Stage &s = *st;
        s.index = static_cast<int>(i);
        s.bdf = stages_pci[i].bdf;
        s.layers = split[i];
        s.first = use_tp4 ? true : (i == 0);
        s.last = use_tp4 ? true : (i + 1 == stages_pci.size());
        s.side_im = side_src[i];
        s.side_carry = side_carry[i];
        s.side_ex = (i + 1 < split.size()) ? side_src[i + 1] : -1;
        s.dev = &devs[i];
        s.dalloc = std::make_unique<ld::SyclAllocator>(*s.dev, l0::MemKind::Device);
        s.halloc = std::make_unique<ld::SyclAllocator>(*s.dev, l0::MemKind::Host);
        s.budget = std::make_unique<ld::BudgetAllocator>(*s.dalloc, static_cast<uint64_t>(cfg_cli.card_gib * 1073741824.0));
        s.cpu_jobs.resize(8);
        s.cpu_out.resize(static_cast<size_t>(8) * static_cast<size_t>(mcfg.hidden));

        // Own FileRows if this stage has an Engram layer (layers 1 or 14)
        for (int el : eplan.layers) {
          if (std::find(s.layers.begin(), s.layers.end(), el) != s.layers.end()) {
            if (ecache) {
              s.erows = std::make_unique<E::CachedRows>(*ecache, elog && i == 0);
            } else if (elog && i == 0) {
              s.erows_file = std::make_unique<E::FileRows>(eplan, eg, 8);
              s.erows = std::make_unique<E::LoggedRows>(*s.erows_file, elog.get(), eplan.layers);
            } else {
              s.erows = std::make_unique<E::FileRows>(eplan, eg, 8);
            }
            break;
          }
        }

        S.push_back(std::move(st));
        ld::UploadOptions uo;
        uo.verify_sha = true;
        uo.threads = cfg_cli.fill_threads;
        uo.experts = ld::ExpertFmt::xf4;
        uo.trunk_fp8_block = 32;
        ld::DeviceWeights dw(store, *s.budget, uo);
        {
          m3::Heartbeat hb("stage " + std::to_string(s.index) + " trunk upload (" + std::to_string(s.layers.size()) + " layers)");
          if (use_tp4) {
            const int tp4_ranks = static_cast<int>(stages_pci.size());
            for (int L : s.layers) {
              if (g_stop) break;
              s.mw.layers.push_back(dw.upload_layer_tp4(L, s.index, tp4_ranks));
            }
            // c743: the head slice as Q8_0 (53 % of the bf16 bytes, bit-identical logits, c735) when the IQ pack's top.safetensors is named in XEN_DS41_HEAD_Q8_FILE (needs XEN_DS41_TP4_LEAN=1; XEN_DS41_HEAD_Q8=0 keeps bf16)
            std::vector<uint8_t> hq8_raw;
            const int64_t hvs = mcfg.vocab / tp4_ranks;
            const bool want_q8 = lean && env_or("XEN_DS41_HEAD_Q8") != "0" && !env_or("XEN_DS41_HEAD_Q8_FILE").empty();
            const bool have_q8 = want_q8 && read_head_q8_rows(env_or("XEN_DS41_HEAD_Q8_FILE"), mcfg.vocab, static_cast<int64_t>(s.index) * hvs, hvs, static_cast<int>(mcfg.hidden), hq8_raw);
            if (want_q8 && !have_q8) std::printf("stage %d: WARNING head Q8_0 not readable from XEN_DS41_HEAD_Q8_FILE, the bf16 head goes on the card\n", s.index);
            s.mw.top = dw.upload_top_tp4(!embed_host, !have_q8, s.index, tp4_ranks);
            if (have_q8) {
              const size_t rb = static_cast<size_t>(hvs) * xenithium::kernels::ds41::head_q8_row_bytes(static_cast<int>(mcfg.hidden));
              std::vector<uint8_t> rep(rb);
              xenithium::kernels::ds41::head_q8_repack_host(hq8_raw.data(), 0, hvs, static_cast<int>(mcfg.hidden), rep.data());
              hq8_raw.clear();
              hq8_raw.shrink_to_fit();
              s.mw.top.head_q8 = ld::Buffer(s.budget.get(), s.budget->alloc(rb, 256), rb);
              s.budget->copy_in(s.mw.top.head_q8.data(), rep.data(), rb);
              s.mw.top.head_q8_p = static_cast<const uint8_t *>(s.mw.top.head_q8.data());
              std::printf("stage %d: head slice as Q8_0 on the card: %.3f GiB (bf16 would be %.3f)\n", s.index, gib(rb), gib(static_cast<uint64_t>(hvs) * mcfg.hidden * 2));
            }
            if (mtp_enabled) {  // c742: this card's slice of the DSpark stack
              for (int b = 0; b < mcfg.mtp_layers; ++b) s.mtpw.blocks.push_back(dw.upload_layer_tp4(mcfg.layers + b, s.index, tp4_ranks));
              ld::HostAllocator host;
              ld::LoadOptions lo;
              ld::Loader Ld(store, host, lo);
              ld::BudgetAllocator &ba = *s.budget;
              auto put = [&](const void *src, size_t bytes) -> const void * {
                ld::Buffer b(&ba, ba.alloc(bytes, 256), bytes);
                ba.copy_in(b.data(), src, bytes);
                s.mtpw.bufs.push_back(std::move(b));
                return s.mtpw.bufs.back().data();
              };
              auto bf16t = [&](const std::string &n, int64_t numel) {
                ld::LoadedTensor t = Ld.load(n);
                if (t.dtype != xenithium::model::DType::bf16 || t.numel() != numel) throw std::runtime_error("mtp: " + n + " is not bf16 of " + std::to_string(numel));
                return t;
              };
              auto normf = [&](const std::string &n) {
                ld::LoadedTensor t = bf16t(n, mcfg.hidden);
                std::vector<float> f(static_cast<size_t>(mcfg.hidden));
                const uint16_t *b = static_cast<const uint16_t *>(t.buf.data());
                for (size_t k = 0; k < f.size(); ++k) f[k] = bf16f(b[k]);
                return static_cast<const float *>(put(f.data(), f.size() * 4));
              };
              const int64_t D = mcfg.hidden, V = mcfg.vocab, rk = mcfg.dspark_markov_rank, R4 = tp4_ranks;
              {  // main_proj [D][3 D]: this card's D / ranks output rows
                ld::LoadedTensor t = bf16t("mtp.0.main_proj.weight", D * 3 * D);
                s.mtpw.main_proj = static_cast<const uint16_t *>(put(static_cast<const uint16_t *>(t.buf.data()) + static_cast<int64_t>(s.index) * (D / R4) * 3 * D,
                                                                     static_cast<size_t>(D / R4 * 3 * D) * 2));
              }
              s.mtpw.main_norm = normf("mtp.0.main_norm.weight");
              s.mtpw.norm = normf("mtp.2.norm.weight");
              {  // markov head [V][rank]: this card's vocab slice
                ld::LoadedTensor t = bf16t("mtp.2.markov_head.head.weight", V * rk);
                s.mtpw.markov_head = static_cast<const uint16_t *>(put(static_cast<const uint16_t *>(t.buf.data()) + static_cast<int64_t>(s.index) * (V / R4) * rk,
                                                                       static_cast<size_t>(V / R4 * rk) * 2));
              }
              {  // markov embed [V][rank]: the whole table (one row a Markov step)
                ld::LoadedTensor t = bf16t("mtp.2.markov_head.embed.weight", V * rk);
                s.mtpw.markov_embed = static_cast<const uint16_t *>(put(t.buf.data(), static_cast<size_t>(V * rk) * 2));
              }
              s.mtpw.head = s.mw.top.head_p;
              s.mtpw.head_q8 = s.mw.top.head_q8_p;
              s.mtpw.embed = s.mw.top.embed_p;
              std::printf("stage %d: DSpark slices (mtp.0..2 trunk rows, main_proj rows, Markov head slice) on the card; budget live %.2f GiB\n", s.index, gib(s.budget->live()));
            }
          } else {
            for (int L : s.layers) {
              if (g_stop) break;
              s.mw.layers.push_back(dw.upload_layer(L));
            }
            s.mw.top = dw.upload_top(s.first, s.last);
          }
        }
        s.dev->compute().wait();
        s.trunk_gib = gib(s.mw.bytes());
        ld::ForwardOptions fos = fo;
        fos.mtp = mtp_enabled;
        if (lean) {
          fos.tp_ranks = cfg_cli.stages;
          fos.tp_rank = s.index;
          fos.idx_tile = cfg_cli.idx_tile;
          fos.plan_ctx = cfg_cli.plan_ctx;
        }
        s.fwd = std::make_unique<ld::Forward>(s.dev->compute(), *s.budget, mcfg, s.layers, fos);
        if (s.side_im >= 0) s.fwd->set_side_import(s.side_im, s.side_carry);
        if (s.side_ex >= 0) s.fwd->set_side_export(s.side_ex, i + 1 < split.size() && side_carry[i + 1]);

        uint64_t seq_b = 0;
        const bool kv_host = !env_or("XEN_DS41_KV_HOST").empty() && env_or("XEN_DS41_KV_HOST") != "0";  // c790: nvfp4 kv rows in pinned host memory (needs XEN_DS41_KV_FP4=1)
        uint64_t kv_host_b = 0;
        s.sts.reserve(static_cast<size_t>(cfg_cli.slots));
        for (int u = 0; u < cfg_cli.slots; ++u) {
          s.sts.push_back(std::make_unique<ld::SeqState>(*s.budget, mcfg, s.layers, cfg_cli.max_ctx, kv_host ? s.halloc.get() : nullptr));
          kv_host_b += static_cast<uint64_t>(s.sts.back()->host_bytes());
          seq_b += static_cast<uint64_t>(s.sts.back()->bytes());
        }
        s.scratch_gib = gib(static_cast<uint64_t>(s.fwd->scratch_bytes()));
        s.seq_total_gib = gib(seq_b);
        if (kv_host) std::printf("stage %d: KV host tier: %d slots x %lld ctx, card %.3f GiB, pinned host %.3f GiB\n", s.index, cfg_cli.slots, static_cast<long long>(cfg_cli.max_ctx), gib(seq_b), gib(kv_host_b));
        // c743: the card as the driver sees it (sysman) next to the budget's own count: what the runtime / mailboxes / kernels hold outside the budget is the difference
        auto vmem = [&](const char *tag) { print_vmem(s, tag); };
        vmem("trunk+scratch+seq (+drafter)");
        if (cfg_cli.kv_reserve_gib > 0.0) {
          const size_t rb = static_cast<size_t>(cfg_cli.kv_reserve_gib * 1073741824.0);
          s.kv_reserve = std::make_unique<ld::Buffer>(s.budget.get(), s.budget->alloc(rb, 256), rb);
          std::printf("stage %d: KV reserve %.3f GiB held on the card (the plan's long-context KV), live %.2f/%.2f GiB\n", s.index, cfg_cli.kv_reserve_gib, gib(s.budget->live()), cfg_cli.card_gib);
          vmem("after the KV reserve");
        }

        if (mtp_enabled) {  // c742: the DSpark blocks' 3 x 128 xf4 experts, this card's exact xtp slice of each, ALL in a slab on the card (taken before the IQ layers)
          const int T = cfg_cli.stages;
          s.src = ld::make_store_source_xtp(store, T, s.index, ld::ExpertFmt::xf4, true);
          const ld::ExpertSlot xs = ld::xtp_slot(mcfg.hidden, mcfg.moe_inter, T, ld::ExpertFmt::xf4);
          ld::PoolOptions po;
          po.hidden = mcfg.hidden;
          po.inter = mcfg.moe_inter;
          po.tp = 1;
          po.slot = xs;
          po.fmt = ld::ExpertFmt::xf4;
          po.threads = cfg_cli.fill_threads;
          po.blob_bytes = 1ll << 30;
          const int64_t all = static_cast<int64_t>(mcfg.mtp_layers) * mcfg.dspark_experts;
          po.cap_bytes = (all + 8) * xs.bytes;
          po.evict = true;
          s.pool = std::make_unique<ld::ExpertPool>(*s.halloc, po);
          std::vector<int> cache_layers;
          for (int b = 0; b < mcfg.mtp_layers; ++b) s.pool->add_layer_lazy(mcfg.layers + b, mcfg.dspark_experts), cache_layers.push_back(mcfg.layers + b);
          const int64_t left = static_cast<int64_t>(s.budget->budget()) - static_cast<int64_t>(s.budget->live()) - (1024ll << 20);
          const int64_t slots_n = std::min<int64_t>(left / xs.bytes, all);
          const int64_t need_min = static_cast<int64_t>(8) * mcfg.dspark_topk;
          if (slots_n < need_min) throw std::runtime_error("stage " + std::to_string(s.index) + ": only " + std::to_string(slots_n) + " DSpark slab slots fit");
          ld::CacheOptions co;
          co.rank = 0;
          co.slots = slots_n;
          co.forbid_in_place = true;
          s.cache = std::make_unique<ld::HotCache>(*s.budget, *s.pool, cache_layers, co);
          std::printf("stage %d: DSpark expert slab %lld of %lld slots (xtp slice %.2f MiB each, %.2f GiB), live %.2f/%.2f GiB\n", s.index, static_cast<long long>(slots_n),
                      static_cast<long long>(all), static_cast<double>(xs.bytes) / 1048576.0, gib(static_cast<uint64_t>(s.cache->slab_bytes())), gib(s.budget->live()), cfg_cli.card_gib);
          vmem("after the DSpark slab");
          Stage *sp2 = &s;
          s.fwd->set_expert_provider([sp2](int layer, const int32_t *picks, int n) -> ld::ExpertPtrs {
            sp2->stats.pool_reads += sp2->pool->ensure(layer, picks, n, *sp2->src);
            const ld::FetchStats fs = sp2->cache->prepare(layer, picks, n);
            sp2->stats.vram_hits += fs.hits;
            sp2->stats.slab_fills += fs.misses;
            sp2->stats.evictions += fs.evictions;
            return sp2->cache->table(layer);
          });
        }

        {  // c676: every routed expert of this stage's layers resident in VRAM (no pool, no slab, no CPU experts)
          const auto t_ex = Clock::now();
          const int64_t rmax = cfg_cli.max_rows;
          s.iq.act = static_cast<float *>(s.budget->alloc(static_cast<size_t>(rmax) * mcfg.topk * mcfg.moe_inter * 4, 256));
          const int part_hidden = use_tp4 ? (mcfg.hidden / cfg_cli.stages) : mcfg.hidden;
          s.iq.part = static_cast<uint16_t *>(s.budget->alloc(static_cast<size_t>(rmax) * mcfg.topk * part_hidden * 2, 256));
          s.iq.owned.push_back(s.iq.act);
          s.iq.owned.push_back(s.iq.part);
          // c686 EP4 (XEN_DS41_EP4=1, default off): with EP4 every stage loads EVERY layer at its rank (it is a donor for the other stages'
          // layers), the tables pre-shifted to this card's slice (iq_load_layer(..., rank, ranks)). Off: this stage's layers, whole experts.
          const bool ep4 = env_or("XEN_DS41_EP4") == "1";
          if (ep4 && (mcfg.moe_inter % cfg_cli.stages || mcfg.hidden % cfg_cli.stages)) throw std::runtime_error("XEN_DS41_EP4=1: hidden / moe_inter are not multiples of the stage count");
          if (use_tp4 && (mcfg.moe_inter % cfg_cli.stages || mcfg.hidden % cfg_cli.stages)) throw std::runtime_error("XEN_DS41_TP4=1: hidden / moe_inter are not multiples of the stage count");
          const bool sliced_moe = ep4 || use_tp4;
          // c721 / c722: XEN_DS41_IQ_XMX=1 (default off) = the expert slices live in the tile-contiguous layout and the NON-EXACT XMX decode kernels (c722t) read them (rows <= 4 per call; bigger
          // calls run in chunks of 4 rows). Only with the TP4 sliced path here. The exact c676 kernels cannot read that layout, so the choice is made at load time.
          const bool xmx_tiled = env_or("XEN_DS41_IQ_XMX") == "1" && use_tp4;
          // c746: activation layout of the XMX experts, per projection: 0 = int8 per 32 (c722), 1 = two int8 planes per 32 (15-bit), 2 = int8 with one scale per 128 (Qwen W4A8 layout); c770: 3 = two planes, pow2 scales
          const auto xmx_var_env = [](const char *k) { const std::string v = env_or(k); return v.empty() ? 3 : std::clamp(std::atoi(v.c_str()), 0, 3); };  // c770: default 3 (two planes, pow2 scales)
          const int xmx_gu_var = xmx_var_env("XEN_DS41_XMX_GU"), xmx_dn_var = xmx_var_env("XEN_DS41_XMX_DN");
          if (xmx_tiled && s.index == 0) c722t::spill_report(s.dev->compute());
          if (xmx_tiled) std::printf("c746: XMX experts, gate/up activation variant %d, down variant %d\n", xmx_gu_var, xmx_dn_var);
          if (env_or("XEN_DS41_IQ_XMX") == "1" && !use_tp4) throw std::runtime_error("XEN_DS41_IQ_XMX=1 is wired for XEN_DS41_TP4=1 only");
          if (xmx_tiled) s.iq.xtabs = c722x::make_tabs(s.dev->compute());  // every card loads its slice of every layer's experts
          // c701 multi-row EXACT kernels (bit-identical to c676 per row; rows that pick the same expert share one weight decode; lookup-table decode): XEN_DS41_IQ_MULTIROW=1, default off, TP4 sliced path
          // c784 (XEN_DS41_IQ_FAST=1, default off): the same exact arithmetic as c701, re-scheduled on a tile-repacked copy of the expert slices (iq_fast.hpp). Implies the c701 path for every row count
          // (chunks of <= 8 rows); the repacked slices cannot be read by the c676 per-row kernels. TP4 sliced path only.
          // c800: IQ_FAST is ON by default for the TP4 exact path (XEN_DS41_IQ_FAST=0 turns it off; needed for the iq-v2 pack and PF_MOE_EXACT=0). Silently off where it cannot apply (no TP4, IQ_XMX, PF_MOE_EXACT=0); explicit =1 there still throws.
          const std::string iqf_env = env_or("XEN_DS41_IQ_FAST");
          const bool iqf_want = iqf_env == "1" || (iqf_env.empty() && env_or("XEN_DS41_PF_MOE_EXACT") != "0");
          const bool fast = iqf_want && use_tp4 && !xmx_tiled;
          if (iqf_env == "1" && !fast) throw std::runtime_error("XEN_DS41_IQ_FAST=1 is wired for XEN_DS41_TP4=1 without XEN_DS41_IQ_XMX only");
          const bool multirow = (env_or("XEN_DS41_IQ_MULTIROW") == "1" || fast) && use_tp4 && !xmx_tiled;
          s.iq.fast = fast;
          const int mr_max = env_or("XEN_DS41_IQ_MR_MAXROWS").empty() ? 16 :  /* c757: default 8 -> 16 (same-window A/B, window c757w BH vs BN: a 9-row verify call 122 -> 99 ms, k3 + lookup span 8 edit 60.6 -> 68.8 tok/s, code 60.6 -> 70.6; identity plain vs k3 k4 k5 k3L8 k5L8 ALL IDENTICAL with 16) */ std::max(0, std::min(16, std::atoi(env_or("XEN_DS41_IQ_MR_MAXROWS").c_str())));  // c760 bisect knob: windows above this many rows use the c676 per-row exact kernels. Default 8 = the proven limit; 9..16 (chunked) only as an explicit opt-in
          if (multirow) {
            s.iq.lut = static_cast<float *>(s.budget->alloc(2ull * 1024 * 8 * 4, 256));
            s.iq.owned.push_back(s.iq.lut);
            c701::iq_lut_build(s.dev->compute(), s.iq.lut).wait();
          }
          // c763 XEN_DS41_PF_MOE=1 (default off): TP4 calls of >= XEN_DS41_PF_MOE_MIN rows (default 64; prefill chunks, never decode / MTP verify windows) run the
          // grouped DPAS MoE on the slices (src/kernels/ds41/iq_pf_tp.hpp): pairs sorted by expert, one weight decode per (expert tile, 16 columns), exact-path numerics
          // up to the fp32 order inside a dot. Not with the tiled XMX layout (it reads the c676 slice rows).
          if (env_or("XEN_DS41_PF_MOE") == "1") {
            if (!use_tp4) throw std::runtime_error("XEN_DS41_PF_MOE=1 is wired for XEN_DS41_TP4=1 only");
            if (xmx_tiled) throw std::runtime_error("XEN_DS41_PF_MOE=1 reads the c676 slice layout: not with XEN_DS41_IQ_XMX=1");
            // c784: with XEN_DS41_IQ_FAST=1 the grouped prefill runs its EXACT kernels on the repacked slices (pf_exact_*_fast); the DPAS variants read the c676 layout and are refused
            if (fast && env_or("XEN_DS41_PF_MOE_EXACT") == "0") throw std::runtime_error("XEN_DS41_PF_MOE_EXACT=0 (DPAS grouped MoE) reads the c676 slice layout: not with XEN_DS41_IQ_FAST=1");
            const int64_t pb = xenithium::kernels::ds41::pf_tp_scratch_bytes(mcfg.topk, mcfg.n_routed, cfg_cli.max_rows);
            void *blk = s.budget->alloc(static_cast<size_t>(pb), 256);
            s.iq.owned.push_back(blk);
            s.iq.pft = xenithium::kernels::ds41::pf_tp_bind(blk, mcfg.topk, mcfg.n_routed, cfg_cli.max_rows);
            s.iq.pft_on = true;
            s.iq.pft_active = true;
            s.iq.pft_exact = env_or("XEN_DS41_PF_MOE_EXACT") != "0";  // c763: default for calls outside run_single_tp4 (batch paths)
            if (const std::string e = env_or("XEN_DS41_PF_MOE_MIN"); !e.empty()) s.iq.pft_min = std::max(9, std::atoi(e.c_str()));
            std::printf("stage %d: c763 XEN_DS41_PF_MOE on: grouped MoE (%s kernels) for TP4 calls of >= %d rows (sort scratch %.1f KiB)\n", s.index, s.iq.pft_exact ? "EXACT" : "DPAS", s.iq.pft_min,
                        static_cast<double>(pb) / 1024.0);
          }
          s.ep4_rank = ep4 ? s.index : -1;
          std::vector<int> load_layers = s.layers;
          if (sliced_moe) {
            load_layers.resize(static_cast<size_t>(mcfg.layers));
            for (int L = 0; L < mcfg.layers; ++L) load_layers[static_cast<size_t>(L)] = L;
          }
          for (int L : load_layers) {
            if (g_stop) break;
            // device while the budget (minus a reserve) has room, else pinned host memory (the kernels read it over PCIe): the pipeline cuts
            // (kv sources / index sources only) cannot give four equal 10-layer stages, so the 12-layer stages overflow by ~2-3 layers.
            // c686: with EP4 only the card's slice of the layer is loaded, so need is 1/ranks of the file size.
            const int ranks = sliced_moe ? cfg_cli.stages : 1;
            const int rank = sliced_moe ? s.index : 0;
            const uint64_t need = (c676::iq_file_bytes(cfg_cli.model, L) + static_cast<uint64_t>(ranks) - 1) / static_cast<uint64_t>(ranks) + (8ull << 20);
            const uint64_t reserve = static_cast<uint64_t>(env_or("C676_RESERVE_MIB").empty() ? 600 : std::atoi(env_or("C676_RESERVE_MIB").c_str())) << 20;
            const bool dev_ok = s.budget->live() + need + reserve <= static_cast<uint64_t>(cfg_cli.card_gib * 1073741824.0) && env_or("C676_ALL_HOST") != "1";
            c676::iq_load_layer(dev_ok ? static_cast<ld::DeviceAllocator &>(*s.budget) : static_cast<ld::DeviceAllocator &>(*s.halloc), *s.budget, cfg_cli.model, L, mcfg.n_routed, mcfg.hidden, mcfg.moe_inter, s.iq, rank, ranks, xmx_tiled, fast);
            (dev_ok ? s.iq.layers_dev : s.iq.layers_host)++;
            s.iq.L[L].on_host = !dev_ok;
          }
          if (s.iq.n_gate_iq2 > 0) {  // c794: iq-v2 pack: some experts have IQ2_XXS gate/up; only the exact kernels (c676 / c701 / c763 exact) read them
            if (s.iq.pft_on) s.iq.pft_exact = true;
            std::printf("stage %d: c794 %d experts with IQ2_XXS gate/up over %d layers (mixed-format gate/up on the exact kernels)\n", s.index, s.iq.n_gate_iq2, static_cast<int>(s.iq.L.size()));
          }
          // c681: the XMX prefill kernel for calls of >= prefill_min rows (XEN_DS41_IQ_PREFILL=0 keeps the per-row kernels); only when every layer of this stage has the table
          bool all_xt = !s.layers.empty() && !sliced_moe;  // the XMX prefill table assumes whole experts: not with EP4 / TP4
          for (int L : s.layers) all_xt = all_xt && s.iq.L.count(L) && s.iq.L.at(L).xt_ok;
          if (env_or("XEN_DS41_IQ_PREFILL") != "0" && all_xt) {
            const int rmax = cfg_cli.max_rows;
            s.iq.xq = static_cast<int8_t *>(s.budget->alloc(static_cast<size_t>(rmax) * mcfg.hidden, 256));
            s.iq.xd = static_cast<float *>(s.budget->alloc(static_cast<size_t>(rmax) * (mcfg.hidden / 32) * 4, 256));
            s.iq.xg = static_cast<int16_t *>(s.budget->alloc(static_cast<size_t>(rmax) * (mcfg.hidden / 8) * 2, 256));
            s.iq.owned.push_back(s.iq.xq);
            s.iq.owned.push_back(s.iq.xd);
            s.iq.owned.push_back(s.iq.xg);
            s.iq.pf = xenithium::kernels::ds41::iq_prefill_create(s.dev->compute(), mcfg.hidden, mcfg.moe_inter, mcfg.topk, mcfg.n_routed, rmax);
            std::printf("stage %d: XMX prefill kernel on (calls of >= %d rows, scratch %.2f GiB)\n", s.index, s.iq.prefill_min,
                        static_cast<double>(xenithium::kernels::ds41::iq_prefill_scratch_bytes(s.iq.pf)) / 1073741824.0);
          }
          s.dev->compute().wait();
          s.live_gib = gib(s.budget->live());
          s.slab_gib = gib(s.iq.bytes);
          vmem("after the IQ experts");
          s.slab_slots = static_cast<int64_t>(load_layers.size()) * mcfg.n_routed;
          int n2 = 0, n1 = 0;
          for (auto &kv : s.iq.L) { n2 += kv.second.n_down_iq2; n1 += kv.second.n_down_iq1; }
          std::printf("stage %d (%s): trunk %.2f GiB, scratch %.2f GiB, seq x%d %.3f GiB, IQ experts %.2f GiB (%lld experts, layers on card %d / pinned host %d, down IQ2_XXS %d / IQ1_XS %d, %.1f s), live %.2f/%.2f GiB\n",
                      s.index, s.bdf.c_str(), s.trunk_gib, s.scratch_gib, cfg_cli.slots, s.seq_total_gib, s.slab_gib,
                      static_cast<long long>(s.slab_slots), s.iq.layers_dev, s.iq.layers_host, n2, n1, since(t_ex), s.live_gib, cfg_cli.card_gib);
          // c743 boot gate: a layer whose experts sit in host memory costs ~1 ms a token each (PCIe reads): never let it hide
          if (s.iq.layers_host > 0) {
            std::printf("stage %d: *** SPILL *** %d of %d layers have their experts in HOST memory (card live %.2f / %.2f GiB): decode runs slower. Cut work space / KV reserve or lower --max-rows.\n", s.index,
                        s.iq.layers_host, s.iq.layers_dev + s.iq.layers_host, s.live_gib, cfg_cli.card_gib);
            if (env_or("XEN_DS41_NO_SPILL") == "1") throw std::runtime_error("stage " + std::to_string(s.index) + ": " + std::to_string(s.iq.layers_host) + " layers spilled to host and XEN_DS41_NO_SPILL=1");
          } else {
            std::printf("stage %d: all %d layers resident on the card, 0 spilled\n", s.index, s.iq.layers_dev);
          }
          Stage *sp = &s;
          sycl::queue *qp = &s.dev->compute();
          const int topk = mcfg.topk, hid = mcfg.hidden, inter = mcfg.moe_inter;
          const float lim = static_cast<float>(mcfg.swiglu_limit);
          if (!ep4) s.fwd->set_remote_moe(
              [sp, qp, topk, hid, inter, lim](int layer, int rows, const int32_t *, const float *, const uint16_t *, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) {
                const c676::IqLayer &le = sp->iq.L.at(layer);
                if (sp->iq.pf && rows >= sp->iq.prefill_min) {  // c681: a prefill chunk: quantise the rows now, the grouped XMX kernel runs in the finish callback (it writes y)
                  namespace kd = xenithium::kernels::ds41;
                  kd::iq_quant_rows<sycl::ext::oneapi::bfloat16>(*qp, rows, hid, reinterpret_cast<const sycl::ext::oneapi::bfloat16 *>(x_dev), kd::IqQ8Buf{sp->iq.xq, sp->iq.xd, sp->iq.xg});
                  sp->iq.cur_idx = idx_dev;
                  sp->iq.cur_w = w_dev;
                  sp->iq.cur_layer = layer;
                  sp->iq.cur_prefill = true;
                  return;
                }
                sp->iq.cur_prefill = false;
                ::xenithium::arch::ds41::note_launch();
                c676::iq_gate_up(*qp, rows, topk, hid, inter, lim, x_dev, idx_dev, w_dev, le.tab, sp->iq.act);
                ld::ops::fq_fp8_rows_f32(*qp, sp->iq.act, static_cast<int64_t>(rows) * topk, inter);  // w2's input: bf16, then the fp8 round trip
                sp->iq.cur_idx = idx_dev;
                sp->iq.cur_layer = layer;
              },
              [sp, qp, topk, hid, inter, lim](int rows, float *y_dev) {
                const c676::IqLayer &le = sp->iq.L.at(sp->iq.cur_layer);
                if (sp->iq.cur_prefill) {
                  namespace kd = xenithium::kernels::ds41;
                  kd::iq_moe_prefill(*qp, sp->iq.pf, rows, kd::IqQ8{sp->iq.xq, sp->iq.xd, sp->iq.xg}, sp->iq.cur_idx, sp->iq.cur_w, le.xt, lim, y_dev);
                  return;
                }
                ::xenithium::arch::ds41::note_launch(2);
                c676::iq_down(*qp, rows, topk, hid, inter, sp->iq.cur_idx, le.tab, sp->iq.act, sp->iq.part, y_dev);
              });
          if (!ep4) s.fwd->set_remote_graph_support(true);  // c706: the one-card remote MoE only enqueues on this queue (recordable, as measured in c694)
          if (use_tp4) {  // TP4: each card computes its gate/up column slice (inter/ranks) and its down output-row slice (hidden/ranks)
            const int ranks = cfg_cli.stages, nc = inter / ranks, hc = hid / ranks;
            // c770: the XMX gate/up K split is FIXED (default 20 threads for every chunk), so a row's float sum order no longer depends on how many rows share
            // the call (c746: KS 20 for 1 row, 10 for more = MTP verify != plain decode). XEN_DS41_XMX_KS = 10 | 20 | auto (auto = the old rows-dependent pick).
            const std::string ks_env = env_or("XEN_DS41_XMX_KS");
            const int xmx_ks = ks_env == "auto" ? 0 : ks_env == "10" ? 10 : 20;
            if (!ks_env.empty() && ks_env != "auto" && ks_env != "10" && ks_env != "20") throw std::runtime_error("XEN_DS41_XMX_KS must be 10, 20 or auto");
            if (xmx_tiled) std::printf("c770: XMX gate/up K split %s\n", xmx_ks ? std::to_string(xmx_ks).c_str() : "auto (rows dependent)");
            // c770 TEST CONTROL (default off): XEN_DS41_TP4_MOE_PERTURB=ulp scales this card's routed-expert sum by (1 + 2^-23) after the down kernels, i.e. a
            // one-ulp fp32 change with no other effect, to measure the full-model gate's floor for ANY non-bit-identical expert path.
            // ulp = every layer x (1 + 2^-23); ulpm = every layer x (1 - 2^-24) (the next float below 1); ulp@N = only layer N x (1 + 2^-23)
            const std::string pmode = env_or("XEN_DS41_TP4_MOE_PERTURB");
            int perturb_layer = -1;  // -1 = every layer
            float perturb_f = 1.f;
            if (pmode == "ulp") perturb_f = std::nextafter(1.f, 2.f);
            else if (pmode == "ulpm") perturb_f = std::nextafter(1.f, 0.f);
            else if (pmode.rfind("ulp@", 0) == 0 && pmode.size() > 4 && pmode.find_first_not_of("0123456789", 4) == std::string::npos) {
              perturb_f = std::nextafter(1.f, 2.f);
              perturb_layer = std::atoi(pmode.c_str() + 4);
            } else if (!pmode.empty()) throw std::runtime_error("XEN_DS41_TP4_MOE_PERTURB must be ulp, ulpm, ulp@<layer> or unset");
            const bool moe_perturb = perturb_f != 1.f;
            if (moe_perturb) std::printf("c770: TEST CONTROL XEN_DS41_TP4_MOE_PERTURB=%s: routed-expert sum x %.9g on %s\n", pmode.c_str(), static_cast<double>(perturb_f),
                                         perturb_layer < 0 ? "every layer" : ("layer " + std::to_string(perturb_layer)).c_str());
            sp->fwd->set_tp4_moe(
                [sp, qp, topk, hid, nc, lim, xmx_tiled, multirow, mr_max, fast, xmx_gu_var, xmx_ks](int layer, int rows, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) -> float * {
                  const c676::IqLayer &le = sp->iq.L.at(layer);
                  sp->iq.cur_idx = idx_dev;
                  sp->iq.cur_w = w_dev;
                  sp->iq.cur_layer = layer;
                  sp->iq.cur_prefill = false;
                  if (sp->iq.pft_active && rows >= sp->iq.pft_min) {  // c763: grouped DPAS MoE; raw dots into the upper part of act (it holds np x inter floats, we need 3 x np x nc)
                    namespace kd = xenithium::kernels::ds41;
                    const int64_t np = static_cast<int64_t>(rows) * topk;
                    float *graw = sp->iq.act + np * nc, *uraw = sp->iq.act + 2 * np * nc;
                    ::xenithium::arch::ds41::note_launch(4);
                    kd::pf_tp_sort(*qp, sp->iq.pft, rows, idx_dev);
                    sp->iq.cur_exact = sp->iq.pft_exact || sp->iq.fast;  // c784: the repacked slices only have exact kernels
                    if (sp->iq.cur_exact) {  // c763: exact grouped (c701 bodies over the sorted tiles): bit-identical to c676
                      if (sp->iq.fast) c763::pf_exact_gate_up_fast<8>(*qp, sp->iq.pft, rows, topk, hid, nc, lim, x_dev, w_dev, le.tab, sp->iq.act, sp->iq.lut);
                      else if (sp->iq.lut) c763::pf_exact_gate_up<8, true>(*qp, sp->iq.pft, rows, topk, hid, nc, lim, x_dev, w_dev, le.tab, sp->iq.act, sp->iq.lut);
                      else c763::pf_exact_gate_up<8, false>(*qp, sp->iq.pft, rows, topk, hid, nc, lim, x_dev, w_dev, le.tab, sp->iq.act, nullptr);
                    } else {
                      kd::pf_tp_gate_up(*qp, sp->iq.pft, rows, hid, nc, x_dev, le.tab.gate, le.tab.up, graw, uraw);
                      kd::pf_tp_act(*qp, rows, topk, nc, idx_dev, w_dev, lim, graw, uraw, sp->iq.act);
                    }
                    sp->iq.cur_prefill = true;
                    return sp->iq.act;
                  }
                  if (xmx_tiled) {  // c722t gate/up on the tiled slices, in chunks of <= 4 rows (act [np][nc] packed: stride nc)
                    c722x::g_tabs = sp->iq.xtabs;
                    for (int r0 = 0; r0 < rows; r0 += 4) {
                      const int rc = std::min(4, rows - r0);
                      const uint16_t *xr = x_dev + static_cast<int64_t>(r0) * hid;
                      const int *ir = idx_dev + static_cast<int64_t>(r0) * topk;
                      const float *wr = w_dev + static_cast<int64_t>(r0) * topk;
                      float *ar = sp->iq.act + static_cast<int64_t>(r0) * topk * nc;
                      if (xmx_ks == 20 || (xmx_ks == 0 && rc * topk <= 8)) c722t::gate_up_var<256, 20>(xmx_gu_var, *qp, rc, topk, hid, nc, nc, lim, c722q::Xq{nullptr, nullptr, nullptr}, xr, ir, wr, le.tab.gate, le.tab.up, ar);
                      else c722t::gate_up_var<256, 10>(xmx_gu_var, *qp, rc, topk, hid, nc, nc, lim, c722q::Xq{nullptr, nullptr, nullptr}, xr, ir, wr, le.tab.gate, le.tab.up, ar);
                    }
                    return sp->iq.act;
                  }
                  if (fast) {  // c784: bit-identical to c701, tile-repacked slices (every row count, chunks of <= 8 rows)
                    if ((reinterpret_cast<uintptr_t>(x_dev) & 15) != 0 || nc % 8) throw std::runtime_error("iq fast: x not 16-byte aligned or slice width not a multiple of 8");
                    for (int r0 = 0; r0 < rows; r0 += 8) {
                      const int rc = std::min(8, rows - r0);
                      c784::iq_gate_up_fast<8, 1, 1, 1, 0>(*qp, rc, topk, hid, nc, lim, x_dev + static_cast<int64_t>(r0) * hid, nullptr, idx_dev + static_cast<int64_t>(r0) * topk,
                                                          w_dev + static_cast<int64_t>(r0) * topk, le.tab, sp->iq.act + static_cast<int64_t>(r0) * topk * nc, sp->iq.lut, nullptr);
                    }
                    return sp->iq.act;
                  }
                  if (multirow && rows <= mr_max && (reinterpret_cast<uintptr_t>(x_dev) & 15) == 0) {  // c701: exact, weights decoded once per expert for all rows that picked it
                    // c760: the kernel's slot bit mask is 64 wide (rows * topk <= 64): windows of 9..16 rows run as chunks of <= 8 rows (rows are independent, so every row's bits are the same)
                    for (int r0 = 0; r0 < rows; r0 += 8) {
                      const int rc = std::min(8, rows - r0);
                      if (rc * topk > 64) throw std::runtime_error("iq multirow: chunk of " + std::to_string(rc) + " rows x topk " + std::to_string(topk) + " exceeds the 64-slot mask");
                      c701::iq_gate_up_mr<8, true>(*qp, rc, topk, hid, nc, lim, x_dev + static_cast<int64_t>(r0) * hid, idx_dev + static_cast<int64_t>(r0) * topk,
                                                   w_dev + static_cast<int64_t>(r0) * topk, le.tab, sp->iq.act + static_cast<int64_t>(r0) * topk * nc, sp->iq.lut);
                    }
                    return sp->iq.act;
                  }
                  c676::iq_gate_up(*qp, rows, topk, hid, nc, lim, x_dev, idx_dev, w_dev, le.tab, sp->iq.act);
                  return sp->iq.act;
                },
                [sp, qp, topk, hc, inter, xmx_tiled, multirow, mr_max, fast, xmx_dn_var, moe_perturb, perturb_f, perturb_layer](int rows, float *out_local) {
                  const c676::IqLayer &le = sp->iq.L.at(sp->iq.cur_layer);
                  struct Perturb {  // c770 test control, see XEN_DS41_TP4_MOE_PERTURB (runs at scope exit, after whichever down path ran)
                    sycl::queue *q; float *y; size_t n; bool on; float f;
                    ~Perturb() {
                      if (!on) return;
                      float *yy = y;
                      const float ff = f;
                      q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { yy[i] = yy[i] * ff; });
                    }
                  } perturb{qp, out_local, static_cast<size_t>(rows) * hc, moe_perturb && (perturb_layer < 0 || perturb_layer == sp->iq.cur_layer), perturb_f};
                  if (sp->iq.cur_prefill) {  // c763: the grouped down over the gathered, fp8-round-tripped act [np][inter] + the ascending-expert combine
                    ::xenithium::arch::ds41::note_launch(2);
                    if (sp->iq.cur_exact) {
                      if (sp->iq.fast) c763::pf_exact_down_fast<8, float>(*qp, sp->iq.pft, rows, topk, hc, inter, sp->iq.cur_idx, le.tab, sp->iq.act, sp->iq.part, out_local, sp->iq.lut);
                      else if (sp->iq.lut) c763::pf_exact_down<8, true, float>(*qp, sp->iq.pft, rows, topk, hc, inter, sp->iq.cur_idx, le.tab, sp->iq.act, sp->iq.part, out_local, sp->iq.lut);
                      else c763::pf_exact_down<8, false, float>(*qp, sp->iq.pft, rows, topk, hc, inter, sp->iq.cur_idx, le.tab, sp->iq.act, sp->iq.part, out_local, nullptr);
                      return;
                    }
                    xenithium::kernels::ds41::pf_tp_down(*qp, sp->iq.pft, rows, inter, hc, sp->iq.cur_idx, le.tab.down, le.tab.dfmt, sp->iq.act, sp->iq.part, out_local);
                    return;
                  }
                  if (xmx_tiled) {  // down on the tiled slices (full gathered act [np][inter]), then the combine of this card's output columns
                    c722x::g_tabs = sp->iq.xtabs;
                    for (int r0 = 0; r0 < rows; r0 += 4) {
                      const int rc = std::min(4, rows - r0);
                      c722t::down_var<256>(xmx_dn_var, *qp, rc, topk, hc, inter, hc, sp->iq.cur_idx + static_cast<int64_t>(r0) * topk, le.tab.down, le.tab.dfmt, c722q::Xq{nullptr, nullptr, nullptr},
                                            sp->iq.act + static_cast<int64_t>(r0) * topk * inter, sp->iq.part + static_cast<int64_t>(r0) * topk * hc);
                      c722t::combine_cols(*qp, rc, topk, hc, hc, sp->iq.cur_idx + static_cast<int64_t>(r0) * topk, sp->iq.part + static_cast<int64_t>(r0) * topk * hc,
                                          out_local + static_cast<int64_t>(r0) * hc);
                    }
                    return;
                  }
                  if (fast) {  // c784: two output columns per sub-group (act is re-read once per two columns), bit-identical to c701
                    if (hc % 16) throw std::runtime_error("iq fast: down slice width not a multiple of 16");
                    for (int r0 = 0; r0 < rows; r0 += 8) {
                      const int rc = std::min(8, rows - r0);
                      c784::iq_down_fast<8, 2, 1, 0>(*qp, rc, topk, hc, inter, sp->iq.cur_idx + static_cast<int64_t>(r0) * topk, le.tab, sp->iq.act + static_cast<int64_t>(r0) * topk * inter,
                                                    sp->iq.part + static_cast<int64_t>(r0) * topk * hc, out_local + static_cast<int64_t>(r0) * hc, sp->iq.lut, nullptr);
                    }
                    return;
                  }
                  if (multirow && rows <= mr_max) {  // c701 (includes the ascending-expert combine); c760: chunks of <= 8 rows (64-slot mask), per-row independent
                    for (int r0 = 0; r0 < rows; r0 += 8) {
                      const int rc = std::min(8, rows - r0);
                      if (rc * topk > 64) throw std::runtime_error("iq multirow: chunk of " + std::to_string(rc) + " rows x topk " + std::to_string(topk) + " exceeds the 64-slot mask");
                      c701::iq_down_mr<8, true>(*qp, rc, topk, hc, inter, sp->iq.cur_idx + static_cast<int64_t>(r0) * topk, le.tab, sp->iq.act + static_cast<int64_t>(r0) * topk * inter,
                                                sp->iq.part + static_cast<int64_t>(r0) * topk * hc, out_local + static_cast<int64_t>(r0) * hc, sp->iq.lut);
                    }
                    return;
                  }
                  c676::iq_down(*qp, rows, topk, hc, inter, sp->iq.cur_idx, le.tab, sp->iq.act, sp->iq.part, out_local);
                });
            if (sp->iq.pft_on)  // c763: the bf16 wire (XEN_DS41_PF_XCHG=1 in the Forward) hands the grouped down its gathered activations as bf16; same threshold as the grouped gate/up
              sp->fwd->set_tp4_moe_down16(
                  [sp, qp, hc, inter, topk](int rows, const uint16_t *act16, float *out_local) {
                    if (!sp->iq.cur_prefill) throw std::runtime_error("c763: bf16-wire down for a call that did not take the grouped gate/up (thresholds differ)");
                    const c676::IqLayer &le = sp->iq.L.at(sp->iq.cur_layer);
                    ::xenithium::arch::ds41::note_launch(2);
                    if (sp->iq.cur_exact) {
                      if (sp->iq.fast) c763::pf_exact_down_fast<8, uint16_t>(*qp, sp->iq.pft, rows, topk, hc, inter, sp->iq.cur_idx, le.tab, act16, sp->iq.part, out_local, sp->iq.lut);
                      else if (sp->iq.lut) c763::pf_exact_down<8, true, uint16_t>(*qp, sp->iq.pft, rows, topk, hc, inter, sp->iq.cur_idx, le.tab, act16, sp->iq.part, out_local, sp->iq.lut);
                      else c763::pf_exact_down<8, false, uint16_t>(*qp, sp->iq.pft, rows, topk, hc, inter, sp->iq.cur_idx, le.tab, act16, sp->iq.part, out_local, nullptr);
                      return;
                    }
                    xenithium::kernels::ds41::pf_tp_down_bf16(*qp, sp->iq.pft, rows, inter, hc, sp->iq.cur_idx, le.tab.down, le.tab.dfmt, act16, sp->iq.part, out_local);
                  },
                  sp->iq.pft_min);
          }
        }
       std::fflush(stdout);
     }

      // c686 EP4 (XEN_DS41_EP4=1, default off): the all-cards sliced MoE. Every stage loaded its slice of every expert above; here the
      // stages' queues and pinned blocks become the cards of one exchange and each stage's Forward gets the EP4 remote MoE. The stage that
      // owns a layer is its home (its Forward's x / idx / w stay on its device; the other cards receive copies through pinned host memory).
      // c693 TP4 (XEN_DS41_TP4=1): one shared host-staged exchange over the four cards; every stage runs all layers and its
      // Forward calls the collectives in the same order. The pinned blocks live in each stage's host allocator.
      std::unique_ptr<xenithium::tp4::Exchange> tp4_ex;
      if (use_tp4) {
        xenithium::tp4::Geom geom;
        geom.ranks = static_cast<int>(S.size());
        geom.hidden = mcfg.hidden;
        geom.moe_inter = mcfg.moe_inter;
        geom.topk = mcfg.topk;
        geom.q_lora = mcfg.q_lora;
        geom.heads = mcfg.heads;
        geom.head_dim = mcfg.head_dim;
        geom.o_groups = mcfg.o_groups;
        geom.o_lora = mcfg.o_lora;
        geom.index_heads = mcfg.index_heads;
        geom.index_dim = mcfg.index_dim;
        geom.index_topk = mcfg.index_topk;
        geom.vocab = mcfg.vocab;
        geom.n_routed = mcfg.n_routed;
        geom.hc_mult = mcfg.hc_mult;
        geom.hc_mix = mcfg.hc_mix();
        geom.layers = mcfg.layers;
        geom.check();
        const auto maxb = geom.max_bytes(cfg_cli.max_rows);
        const auto xlay = xenithium::tp4::ExchangeLayout::plan(static_cast<size_t>(maxb.slice), static_cast<size_t>(maxb.full));
        std::vector<xenithium::tp4::Card> cards;
        for (auto &st : S) {
          uint8_t *blk = static_cast<uint8_t *>(st->halloc->alloc(xlay.total, 256));
          cards.push_back(xenithium::tp4::Card{st->index, &st->dev->compute(), blk});
        }
        tp4_ex = std::make_unique<xenithium::tp4::Exchange>(cards, static_cast<size_t>(maxb.slice), static_cast<size_t>(maxb.full));
        if (peer_fabric) {  // c721: the collectives of small calls over the Fabric mailboxes (no host wait, no thread barrier); prefill chunks stay host-staged
          // c721: calls of up to XEN_DS41_TP4_PEER_MAXR rows (default 4: decode, MTP verify windows of up to 4 rows, small continuation chunks) use the peer exchange; the largest collective of an R-row call is the
          // routed act, R * topk rows, so the mailbox regions are sized for that. Bigger calls (prefill chunks) stay host-staged.
          int maxr = 4;  // default 4: a verify window of up to 4 rows (MTP k <= 3) never falls back to the host exchange (its routed-act gather has 4 * topk rows)
          if (const std::string e = env_or("XEN_DS41_TP4_PEER_MAXR"); !e.empty()) maxr = std::max(1, std::min(ld::SeqState::kMaxVerify, std::atoi(e.c_str())));
          if (cfg_cli.mtp_k > 0) maxr = std::max(maxr, std::max(mcfg.dspark_block, std::max(cfg_cli.mtp_k, cfg_cli.lookup_span) + 1));  // c749/c760: the drafter runs dspark_block block rows (routed-act gather = dspark_block * topk rows), a k-draft verify window is k + 1 rows and a lookup span window span + 1: size the mailboxes for them, not by hand (c742 audit item 5)
          maxr = std::min(ld::SeqState::kMaxVerify, maxr);
          // c777: one budget for the largest collective of the selected layout (merged act gather rows, all-reduce rows); refuses to start when any exceeds the proven limit
          const xenithium::tp4::PeerBudget pb = xenithium::tp4::peer_budget(maxr, mcfg.topk, mcfg.hidden, mcfg.moe_inter, tp4_ex->ranks(), static_cast<size_t>(geom.max_bytes(maxr).full), xenithium::tp4::qwen_bits());
          const int peer_rows = pb.peer_rows;
          size_t region_need = pb.region_bytes;
          // c765: XEN_DS41_TP4_PEER_BIG=1 = prompt chunks over the peer path too (the c751 wrong data was DPC++ range rounding of the ESIMD send kernel, fixed in peer_flags.hpp):
          // the mailbox regions are sized for the largest collective of a big_rows-row call (the routed act, big_rows * topk slice rows), like Qwen sizes its mailbox for rows_max.
          // =N (N > 1) caps big_rows at N rows (a longer chunk's collectives that do not fit stay host-staged); default off = the decode budget above only.
          int big_rows = 0;
          if (const std::string e = env_or("XEN_DS41_TP4_PEER_BIG"); !e.empty() && e != "0") {
            const int v = std::atoi(e.c_str());
            if (v < 1) throw std::runtime_error("XEN_DS41_TP4_PEER_BIG must be 1 (prompt chunks up to --max-rows) or a row count N > 1");
            big_rows = v == 1 ? cfg_cli.max_rows : std::min(v, cfg_cli.max_rows);
            region_need = std::max(region_need, static_cast<size_t>(geom.max_bytes(big_rows).slice));
          }
          tp4_ex->enable_peer(*peer_fabric, peer_rows, region_need, 3.0, big_rows);
        }
        if (xenithium::tp4::qwen_layout()) tp4_ex->check_qwen_ready(mcfg.hidden);  // c726: fail at startup, not mid-layer
        for (auto &st : S) st->fwd->set_tp4(tp4_ex.get(), st->index);
        if (embed_host)
          for (auto &st : S) st->fwd->set_embed_host(static_cast<const uint16_t *>(embed_host->t->buf.data()));
        std::printf("tp4: attached to %zu stages, host exchange blocks %.1f MiB per card (pinned), ranks %d\n", S.size(),
                    static_cast<double>(xlay.total) / 1048576.0, tp4_ex->ranks());
        for (auto &st : S) print_vmem(*st, "after the TP4 exchange");
        std::fflush(stdout);
      }

      std::unique_ptr<c686::Ep4> ep4;
      if (env_or("XEN_DS41_EP4") == "1") {
        std::vector<std::string> bdfs;
        for (const auto &st : S) bdfs.push_back(st->bdf);
        ep4 = std::make_unique<c686::Ep4>(mcfg.hidden, mcfg.moe_inter, mcfg.topk, cfg_cli.max_rows, static_cast<float>(mcfg.swiglu_limit), getenv("XEN_P2P_MODE"), bdfs,
                                          [&](int r) -> sycl::queue & { return S[static_cast<size_t>(r)]->dev->compute(); },
                                          [&](int r, size_t bytes) -> void * { return S[static_cast<size_t>(r)]->budget->alloc(bytes, 256); },
                                          [&](int r, size_t bytes) -> void * { return S[static_cast<size_t>(r)]->halloc->alloc(bytes, 256); }, peer_fabric.get());
        // card r's expert table of layer L = that stage's pre-shifted IqLayer table (every stage loaded every layer)
        ep4->tab = [&S](int r, int layer) -> const c676::IqTable & { return S[static_cast<size_t>(r)]->iq.L.at(layer).tab; };
        for (auto &st : S) {
          Stage *sp = st.get();
          c686::Ep4 *ep = ep4.get();
          // plan: x / idx / w to every card, the gate/up slices, the act slices to the pinned blocks (one host wait: the input copy).
          sp->fwd->set_remote_moe(
              [sp, ep](int layer, int rows, const int32_t *, const float *, const uint16_t *, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) {
                ep->plan(sp->index, layer, rows, x_dev, idx_dev, w_dev);
              },
              // finish: the act gather, the down slices, the output gather; the routed sum lands in my on the home queue, then the
              // Forward queues the shared expert's down after it (in order), exactly as with the one-card kernels.
              [sp, ep](int rows, float *y_dev) { ep->finish(sp->index, rows, y_dev); });
          if (ep->devx) {  // c706: no host copies of picks / weights / input (the callbacks read device pointers) and a step graph that carries the donors
            sp->fwd->set_remote_dev_only(true);
            sp->fwd->set_remote_graph_support(true);
            ld::Forward::RemoteGraphHooks hk;
            hk.begin_capture = [sp, ep] { ep->begin_capture(sp->index); };
            hk.end_capture = [sp, ep] { ep->end_capture(sp->index); };
            hk.abort_capture = [sp, ep] { ep->abort_capture(sp->index); };
            hk.begin_replay = [sp, ep] { ep->begin_replay(sp->index); };
            hk.end_replay = [sp, ep] { ep->end_replay(sp->index); };
            sp->fwd->set_remote_graph_hooks(std::move(hk));
          } else if (env_or("XEN_DS41_EP4_HOST_DEVONLY") == "1") {
            sp->fwd->set_remote_dev_only(true);  // c706: the host exchange ignores the picks / weights / input copies the Forward packs and waits for: skip them (default off)
          }  // without DEVX the host exchange waits inside the token: not recordable (set_remote_graph_support stays false)
        }
        std::printf("ep4: attached to %zu stages (XEN_P2P_MODE=%s)\n", S.size(), getenv("XEN_P2P_MODE") ? getenv("XEN_P2P_MODE") : "host");
        std::fflush(stdout);
      }

      if (mtp_enabled && env_or("XEN_DS41_MTP_PRELOAD") != "0") {  // c742: every DSpark expert slice into the pool and the slab now (the drafter must never wait on a disk read)
        const auto t_pre = Clock::now();
        std::vector<std::thread> th;
        std::vector<std::string> errs(S.size());
        for (size_t si = 0; si < S.size(); ++si)
          th.emplace_back([&, si] {
            try {
              Stage &s = *S[si];
              std::vector<int32_t> ids(static_cast<size_t>(mcfg.dspark_experts));
              for (int e = 0; e < mcfg.dspark_experts; ++e) ids[static_cast<size_t>(e)] = e;
              for (int b = 0; b < mcfg.mtp_layers; ++b) {
                const int L = mcfg.layers + b;
                s.pool->ensure(L, ids.data(), mcfg.dspark_experts, *s.src);
                (void)s.cache->prepare(L, ids.data(), mcfg.dspark_experts);
              }
            } catch (const std::exception &ex) {
              errs[si] = ex.what();
            }
          });
        for (auto &t : th) t.join();
        for (size_t si = 0; si < S.size(); ++si)
          if (!errs[si].empty()) throw std::runtime_error("stage " + std::to_string(si) + ": DSpark preload: " + errs[si]);
        std::printf("mtp: DSpark experts preloaded on all cards in %.1f s\n", since(t_pre));
        std::fflush(stdout);
      }
      const double load_s = since(t_load);
      std::printf("LOAD done in %.1f s (rss %.2f GiB, avail %.2f GiB)\n", load_s, c673::proc_rss_gib(), c673::meminfo_avail_gib());
      std::fflush(stdout);
      // c762: constrained requests (B-Line's structured output / tool_choice required or named) need the token bytes: tokenizer.json of --tokenizer, else of
      // --model. Without it /health says "constraints":false and B-Line refuses such requests with a 400 (as before).
      xenithium::text::Tokenizer ctok;
      std::unique_ptr<xenithium::text::WireConstraints> wire_cs;
      {
        const std::string tdir = cfg_cli.tokenizer.empty() ? cfg_cli.model : cfg_cli.tokenizer;
        std::string terr;
        const char *cs_env = std::getenv("XEN_DS41_CONSTRAINTS");  // "0" turns constrained requests off (B-Line then answers them 400, as before c762)
        if (cs_env && std::string(cs_env) == "0") {
          std::printf("constraints: OFF (XEN_DS41_CONSTRAINTS=0)\n");
        } else if (ctok.load(tdir, terr)) {
          wire_cs = std::make_unique<xenithium::text::WireConstraints>(ctok);
          std::printf("constraints: on (tokenizer %s, %d ids)\n", tdir.c_str(), ctok.vocab_size());
        } else {
          std::printf("constraints: OFF (no tokenizer in %s: %s)\n", tdir.c_str(), terr.c_str());
        }
        std::fflush(stdout);
      }

      // ---- Core prefill & decode functions ---------------------------------------------------------------------
      auto prefill_slot = [&](int u, const GenReq &req, E::HashState &hs, std::mt19937_64 &rng, GenOut &out, xenithium::core::TokenConstraint *tc = nullptr) -> int32_t {
        hs.reset();
        for (auto &s : S) {
          s->iq.prefill_min = req.iq_prefill_off ? (1 << 30) : 32;
          s->sts[static_cast<size_t>(u)]->reset(s->dev->compute());
          s->fwd->set_tap(tapdir.empty() ? ld::TapFn{} : make_tap_writer(tapdir, true));
          s->fwd->set_profile(nullptr);
        }
        // c681: profile:true also profiles the prompt read (one PhaseProfile per stage; the queue is drained at every phase boundary, so it is slower than the plain read)
        std::vector<ld::PhaseProfile> pf_prof(S.size());
        if (req.profile)
          for (size_t i = 0; i < S.size(); ++i) S[i]->fwd->set_profile(&pf_prof[i]);
        harvest_block_times(S);
        const StageStats st0 = sum_stats(S);
        const auto tp0 = Clock::now();
        std::vector<uint8_t> hand, side;
        std::vector<float> logits;
        const int n = static_cast<int>(req.prompt_ids.size());
        // c681 chunked prefill: a prompt longer than max_rows is read in chunks of at most max_rows rows (every chunk goes through all stages before the next one starts);
        // a call of 1 row would be the decode path, so a last chunk of 1 row is avoided by shortening the one before it. The logits are the last chunk's.
        std::vector<int> chunk_rows;
        for (int left = n; left > 0;) {
          int c = std::min(left, std::max(2, req.prefill_chunk > 0 ? std::min(req.prefill_chunk, cfg_cli.max_rows) : cfg_cli.max_rows));
          if (left - c == 1) --c;
          chunk_rows.push_back(c);
          left -= c;
        }
        int off = 0;
        for (const int nk : chunk_rows) {
          for (size_t i = 0; i < S.size() && !g_stop; ++i) {
            Stage &s = *S[i];
            if (s.erows) s.fwd->set_engram(&hs, s.erows.get());
            const auto ts0 = Clock::now();
            if (!s.first) s.fwd->import_handoff(nk, hand.data());
            if (s.side_im >= 0) s.fwd->import_side(*s.sts[static_cast<size_t>(u)], nk, side);
            std::vector<float> res = s.fwd->run_stage(s.mw, *s.sts[static_cast<size_t>(u)], req.prompt_ids.data() + off, nk, s.first, s.last);
            if (!s.last) {
              hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(nk)));
              s.fwd->export_handoff(nk, hand.data());
              if (s.side_ex >= 0) s.fwd->export_side(*s.sts[static_cast<size_t>(u)], nk, side);
            } else {
              logits = std::move(res);
            }
            s.stats.t_stage_busy += since(ts0);
          }
          off += nk;
          if (g_stop) break;
        }
        out.prefill_s = since(tp0);
        if (ep4) ep4->check();  // c706: a spin timeout in the prompt read ends the request loudly
        for (auto &s : S) s->fwd->set_tap(nullptr);  // taps are for the prompt read only; decode keeps the queues clean
        if (req.profile) {
          for (auto &s : S) s->fwd->set_profile(nullptr);
          std::ostringstream ps;
          double tot = 0.0;
          for (const auto &pp : pf_prof)
            for (int k = 0; k < ld::PhaseProfile::kCount; ++k) tot += pp.sec[k];
          for (int k = 0; k < ld::PhaseProfile::kCount; ++k) {
            double sec = 0.0;
            int64_t calls = 0;
            for (const auto &pp : pf_prof) sec += pp.sec[k], calls += pp.calls[k];
            if (calls > 0) {
              char buf[160];
              std::snprintf(buf, sizeof buf, "%s=%.2fs(%.1f%%) ", ld::PhaseProfile::name(k), sec, tot > 0 ? 100.0 * sec / tot : 0.0);
              ps << buf;
            }
          }
          out.prefill_profile = ps.str();
        }
        out.prompt_tokens = n;
        harvest_block_times(S);
        if (ep4) ep4->check();  // c706
        out.prefill_stats = sum_stats(S) - st0;
        const auto sr = c762::pick(logits, tc, req.temperature, req.top_p, rng, req.top_k);  // c762: masked when the request is constrained
        dump_logits(req.dump_tag, logits, 0);
        out.first_token_id = sr.token;
        out.top5_first = sr.top5;
        out.nonfinite += sr.nonfinite;
        out.output_ids.push_back(req.force_ids.empty() ? sr.token : req.force_ids[0]);
        if (req.emit) req.emit(req.force_ids.empty() ? sr.token : req.force_ids[0]);  // c777 audit: stream the recorded (forced) token
        if (!tc && c673::sample_next_token(logits, 0.0, 1.0, rng).nonfinite > 0) {
          // already counted
        }
        return req.force_ids.empty() ? sr.token : req.force_ids[0];
      };

      auto run_single = [&](const GenReq &req) -> GenOut {
        GenOut out;
        out.id = req.id;
        E::HashState hs(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map);
        std::mt19937_64 rng(req.seed);
        const std::unique_ptr<xenithium::core::TokenConstraint> tc = req.constraint ? req.constraint->start() : nullptr;  // c762
        int32_t tok = prefill_slot(0, req, hs, rng, out, tc.get());
        if (is_stop(tok, req.stop_ids)) {
          out.finish_reason = "eos";
          return out;
        }
        if (req.max_tokens <= 1) {
          out.finish_reason = "length";
          return out;
        }

        ld::PhaseProfile prof;
        double t_hand_prof = 0.0;
        if (req.profile) {
          for (auto &s : S) s->fwd->set_profile(&prof);
        }
        harvest_block_times(S);
        const StageStats st0 = sum_stats(S);
        const uint64_t launch0 = ld::launch_stats_enabled() ? ld::launch_count() : 0;
        uint64_t graph_rec0 = 0, graph_rep0 = 0;
        if (ld::launch_stats_enabled())
          for (auto &s : S) { const auto gi = s->fwd->step_graph_info(); graph_rec0 += gi.records, graph_rep0 += gi.replays; }
        const auto td0 = Clock::now();
        std::vector<uint8_t> hand, side;
        int steps_done = 0;
        for (int step = 1; step < req.max_tokens && !g_stop; ++step) {
          if (S[0]->sts[0]->pos + 1 > cfg_cli.max_ctx) {
            out.finish_reason = "max_ctx";
            break;
          }
          std::vector<float> logits;
          for (size_t i = 0; i < S.size() && !g_stop; ++i) {
            Stage &s = *S[i];
            if (s.erows) s.fwd->set_engram(&hs, s.erows.get());
            const auto ts0 = Clock::now();
            if (!s.first) {
              const auto th = Clock::now();
              s.fwd->import_handoff(1, hand.data());
              if (req.profile) t_hand_prof += since(th);
            }
            if (s.side_im >= 0) {
              const auto th = Clock::now();
              s.fwd->import_side(*s.sts[0], 1, side);
              if (req.profile) t_hand_prof += since(th);
            }
            std::vector<float> res = s.fwd->run_stage(s.mw, *s.sts[0], &tok, 1, s.first, s.last);
            if (!s.last) {
              const auto th = Clock::now();
              hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(1)));
              s.fwd->export_handoff(1, hand.data());
              if (s.side_ex >= 0) s.fwd->export_side(*s.sts[0], 1, side);
              if (req.profile) t_hand_prof += since(th);
            } else {
              logits = std::move(res);
            }
            s.stats.t_stage_busy += since(ts0);
          }
          if (g_stop) break;
          ++steps_done;
          if (ep4) ep4->check();  // c706: a timed-out spin kernel ends the request loudly
          const auto sr = c762::pick(logits, tc.get(), req.temperature, req.top_p, rng, req.top_k);
          dump_logits(req.dump_tag, logits, step);
          tok = static_cast<size_t>(step) < req.force_ids.size() ? req.force_ids[static_cast<size_t>(step)] : sr.token;
          out.nonfinite += sr.nonfinite;
          out.output_ids.push_back(tok);
          if (req.emit) req.emit(tok);
          if (is_stop(tok, req.stop_ids)) {
            out.finish_reason = "eos";
            break;
          }
        }
        out.decode_s = since(td0);
        if (ld::launch_stats_enabled() && steps_done > 0) {
          uint64_t captured = 0, records = 0, replays = 0;
          for (auto &s : S) {
            const auto gi = s->fwd->step_graph_info();
            captured += gi.captured_kernels, records += gi.records, replays += gi.replays;
          }
          const uint64_t dl = ld::launch_count() - launch0;
          const uint64_t drec = records - graph_rec0, drep = replays - graph_rep0;
          std::fprintf(stderr, "c694 launch stats: decode_steps=%d k_launched=%llu p_step=%.2f captured_k_per_token=%llu graph_records=%llu graph_replays=%llu graph_replays_per_step=%.2f\n",
                       steps_done, static_cast<unsigned long long>(dl), static_cast<double>(dl) / steps_done,
                       static_cast<unsigned long long>(captured), static_cast<unsigned long long>(drec),
                       static_cast<unsigned long long>(drep), static_cast<double>(drep) / steps_done);
          std::fflush(stderr);
        }
        for (auto &s : S) s->fwd->set_profile(nullptr);
        harvest_block_times(S);
        out.decode_stats = sum_stats(S) - st0;

        if (req.profile && steps_done > 0) {
          std::ostringstream ps;
          double tot = t_hand_prof;
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) tot += prof.sec[i];
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) {
            if (prof.calls[i] > 0) {
              char buf[160];
              std::snprintf(buf, sizeof buf, "%s=%.2fms(%.1f%%) ", ld::PhaseProfile::name(i),
                            1e3 * prof.sec[i] / steps_done, tot > 0 ? 100.0 * prof.sec[i] / tot : 0.0);
              ps << buf;
            }
          }
          char hbuf[96];
          std::snprintf(hbuf, sizeof hbuf, "handoff=%.2fms sum=%.2fms wall=%.2fms",
                        1e3 * t_hand_prof / steps_done, 1e3 * tot / steps_done, 1e3 * out.decode_s / steps_done);
          ps << hbuf;
          out.profile_text = ps.str();
        }
        return out;
      };

      // ---- c693 TP4 request path ------------------------------------------------------------------------------------
      // One call = all four stages' Forwards invoked concurrently (the collectives need all ranks); returns the full logits
      // row by concatenating the four vocab slices in rank order. Requests are serialized: every step uses all four cards.
      // c742: run fn(stage index) on every stage at once (one thread each: the collectives need all ranks); the first error is rethrown after the join
      auto tp4_par = [&](const std::function<void(size_t)> &fn) {
        const size_t NS = S.size();
        std::vector<std::string> errs(NS);
        std::vector<std::thread> th;
        th.reserve(NS);
        for (size_t si = 0; si < NS; ++si) {
          th.emplace_back([&, si] {
            try {
              fn(si);
            } catch (const std::exception &ex) {
              errs[si] = ex.what();
              tp4_ex->abort();
            } catch (...) {
              errs[si] = "unknown exception";
              tp4_ex->abort();
            }
          });
        }
        for (auto &w : th) w.join();
        tp4_ex->clear_abort();
        for (size_t si = 0; si < NS; ++si)
          if (!errs[si].empty()) throw std::runtime_error("tp4 stage " + std::to_string(si) + ": " + errs[si]);
      };
      struct PickOut {  // c749: greedy_pick result of a call: the arg-max id of every returned row and the non-finite count
        std::vector<int32_t> tok;
        std::vector<int> nf;  // non-finite logits per row
        ld::PickNoise nz;     // c810: nz.inv_t > 0 = the cards DRAW each row's token (Gumbel-max, output position nz.pos[row]) instead of taking the argmax
      };
      int c749_mask = 0;  // c749: the current request's switches (set by run_single_tp4)
      std::string tap_all_dir;   // c809: set by run_single_tp4 while a request with tap_all runs its prompt read
      const std::string tap_all_filter = env_or("XEN_DS41_ALL_TAP_FILTER");
      std::string tap_gate_dir;  // c781: set by run_single_tp4 while a request with tap_gate runs its prompt read (empty = off)
      auto tp4_call = [&](const int32_t *ids, int n, E::HashState &hs, std::vector<ld::PhaseProfile> *pf_prof, bool profile_on,
                          bool tap_dump = false, int head_rows = 0, PickOut *pk = nullptr, int slot = 0) -> std::vector<float> {
        const size_t NS = S.size();
        if (slot < 0 || slot >= cfg_cli.slots) throw std::runtime_error("tp4_call: slot outside 0 .. slots - 1");  // c764: a sequence slot (0 = the single-user path)
        for (size_t si = 0; si < NS; ++si) {
          Stage &s = *S[si];
          s.fwd->set_c749(pk ? c749_mask : (c749_mask & ~ld::Forward::kC749Pick));  // the head pick only for calls that take it (not the prefill: its logits feed top5_first)
          s.fwd->set_pick_noise(pk && pk->nz.inv_t > 0.0f ? &pk->nz : nullptr);  // c810
          if (s.erows) s.fwd->set_engram(&hs, s.erows.get());
          s.fwd->set_head_rows(head_rows);  // c742: a verify call asks for the logits of all its rows
          if (!tap_all_dir.empty()) {  // c809: every tap of the prompt read, appended chunk after chunk (rank 0 writes)
            const std::string ad = tap_all_dir, flt = tap_all_filter;
            const bool w0 = si == 0;
            s.fwd->set_tap([ad, flt, w0](const std::string &name, const void *host, const char *dtype, int64_t rows, int64_t cols) {
              if (!w0) return;
              if (!flt.empty()) {
                bool hit = false;
                for (size_t b = 0; b <= flt.size();) {
                  size_t e = flt.find(',', b);
                  if (e == std::string::npos) e = flt.size();
                  if (e > b && name.find(flt.substr(b, e - b)) != std::string::npos) { hit = true; break; }
                  b = e + 1;
                }
                if (!hit) return;
              }
              const bool wide = std::strcmp(dtype, "f32") == 0 || std::strcmp(dtype, "i32") == 0;
              std::string safe = name;
              for (char &ch : safe)
                if (ch == '/') ch = '_';
              {
                std::ofstream f(ad + "/" + safe + ".bin", std::ios::binary | std::ios::app);
                if (f) f.write(static_cast<const char *>(host), static_cast<std::streamsize>(static_cast<size_t>(rows) * static_cast<size_t>(cols) * (wide ? 4u : 2u)));
              }
              std::ofstream o(ad + "/ORDER.txt", std::ios::app);
              if (o) o << safe << ' ' << dtype << ' ' << rows << ' ' << cols << '\n';
            });
          } else if (!tap_gate_dir.empty()) {  // c781: only the router's expert ids, appended chunk after chunk (rank 0 writes; the gate is replicated on every rank)
            const std::string gd = tap_gate_dir;
            const bool w0 = si == 0;
            s.fwd->set_tap([gd, w0](const std::string &name, const void *host, const char *dtype, int64_t rows, int64_t cols) {
              static const std::string suf = "ffn.gate/out.1";
              if (!w0 || name.size() < suf.size() || name.compare(name.size() - suf.size(), suf.size(), suf) != 0 || std::strcmp(dtype, "i32") != 0) return;
              std::string safe = name;
              for (char &ch : safe)
                if (ch == '/') ch = '_';
              std::ofstream f(gd + "/" + safe + ".bin", std::ios::binary | std::ios::app);
              if (f) f.write(static_cast<const char *>(host), static_cast<std::streamsize>(static_cast<size_t>(rows) * static_cast<size_t>(cols) * 4u));
            });
          } else {
            s.fwd->set_tap(tap_dump && !tapdir.empty() ? make_tap_writer(tapdir, si == 0) : ld::TapFn{});
          }
          if (profile_on) {
            if (!pf_prof) throw std::runtime_error("tp4: profile enabled without a profile vector");
            s.fwd->set_profile(&(*pf_prof)[si]);
          } else {
            s.fwd->set_profile(nullptr);
          }
        }
        std::vector<std::vector<float>> per(NS);
        std::vector<std::string> errs(NS);
        std::vector<double> tbusy(NS, 0.0);
        std::vector<std::thread> th;
        th.reserve(NS);
        for (size_t si = 0; si < NS; ++si) {
          th.emplace_back([&, si] {
            try {
              Stage &s = *S[si];
              const auto ts0 = Clock::now();
              per[si] = s.fwd->run_stage(s.mw, *s.sts[static_cast<size_t>(slot)], ids, n, true, true);
              tbusy[si] = since(ts0);
            } catch (const std::exception &ex) {
              errs[si] = ex.what();
              tp4_ex->abort();
            } catch (...) {
              errs[si] = "unknown exception";
              tp4_ex->abort();
            }
          });
        }
        for (auto &w : th) w.join();
        tp4_ex->clear_abort();
        for (size_t si = 0; si < NS; ++si) {
          if (!errs[si].empty()) throw std::runtime_error("tp4 stage " + std::to_string(si) + ": " + errs[si]);
          S[si]->stats.t_stage_busy += tbusy[si];
        }
        const size_t vs = static_cast<size_t>(mcfg.vocab / static_cast<int>(NS));
        const size_t hr = static_cast<size_t>(std::min(head_rows > 0 ? head_rows : 1, n));
        for (size_t si = 0; si < NS; ++si) S[si]->fwd->set_head_rows(0);
        if (pk && (c749_mask & ld::Forward::kC749Pick)) {
          if (hr > static_cast<size_t>(ld::SeqState::kMaxVerify)) throw std::runtime_error("head pick: more rows than SeqState::kMaxVerify");  // mirrors Forward (it falls back to the logits slice above this)  // c749: per row, the largest slice max wins, the lowest rank on a tie (strict >, as the host scan: first index, finite values only)
          pk->tok.assign(hr, 0);
          pk->nf.assign(hr, 0);
          for (size_t r = 0; r < hr; ++r) {
            std::vector<float> cv(NS);
            std::vector<int32_t> ci(NS);
            for (size_t si = 0; si < NS; ++si) {
              if (per[si].size() != hr * ld::Forward::kHeadPickWords) throw std::runtime_error("tp4 stage " + std::to_string(si) + ": head pick size " + std::to_string(per[si].size()));
              int32_t nf;
              ld::Forward::head_pick_decode(per[si].data() + r * ld::Forward::kHeadPickWords, cv[si], ci[si], nf);
              pk->nf[r] += nf;
            }
            const int32_t bi = c673::pick_merge(cv.data(), ci.data(), static_cast<int>(NS));
            pk->tok[r] = bi;
          }
          return {};
        }
        std::vector<float> logits(hr * static_cast<size_t>(mcfg.vocab));
        for (size_t si = 0; si < NS; ++si) {
          if (per[si].size() != hr * vs) throw std::runtime_error("tp4 stage " + std::to_string(si) + ": logits slice " + std::to_string(per[si].size()) + " != " + std::to_string(hr * vs));
          for (size_t r = 0; r < hr; ++r)
            std::copy(per[si].begin() + static_cast<long>(r * vs), per[si].begin() + static_cast<long>((r + 1) * vs), logits.begin() + static_cast<long>(r * static_cast<size_t>(mcfg.vocab) + si * vs));
        }
        return logits;
      };

      // c809 XEN_DS41_PREFIX_REUSE (default ON since v1.1.1, =0 off; per request "prefix_reuse"): the single TP4 path (slot 0, with the drafter) keeps the marks of its last PROMPT read: the small state
      // (window rings + compressor carry, ~6 MiB) at the start of the last prefill call and at the prompt's end; the pool rows below stay (append-only; decode writes above them).
      // A request whose prompt shares >= a mark's tokens with the last prompt restores the largest such mark that leaves >= 64 rows to read (a prefill call of < 64 rows takes other
      // kernels than a cold read's calls) and reads the rest: the multi-turn chat (turn 2 = turn 1 prompt + its answer + the new turn). The decode-made rows (the answer) are read again
      // as prefill rows, so the result is bit-identical to a cold read (c809 CK: every call of >= 64 rows gives the same bits whatever the grid). Another request / path = a cold read.
      // Qwen's B-Line prefix cache (batch_engine pc_: snapshots after prefill calls, cached_tokens per request) is the pattern; the step bridge (/v1/sm/snap_*) hands that engine the same snapshots.
      const bool pfx_env = env_or("XEN_DS41_PREFIX_REUSE") != "0";  // c809: default ON (v1.1.1); XEN_DS41_PREFIX_REUSE=0 or a request "prefix_reuse":false turns it off
      const int64_t pfx_min_new = std::max(2, std::atoi(env_or("XEN_DS41_PREFIX_MIN_NEW").empty() ? "64" : env_or("XEN_DS41_PREFIX_MIN_NEW").c_str()));  // rows a continuation must still read (64 = the exactness rule; lower only to measure the call-size threshold)
      struct PfxMark {
        int64_t pos = 0;
        int64_t n_src = 0;  // the prompt length of the run that made it: PF_SKIP left the rings of layers below that run's cone empty, so only a prompt at least this long may continue it
        std::vector<std::vector<uint8_t>> blob;  // per stage
      };
      struct PfxSess {
        std::vector<int32_t> hist;  // the last prompt (prefill-made rows only)
        std::vector<PfxMark> marks;
        bool ok = false;
      } pfx;
      auto pfx_take = [&](int64_t pos, int64_t n_src) {
        PfxMark m;
        m.pos = pos;
        m.n_src = n_src;
        m.blob.resize(S.size());
        for (size_t si = 0; si < S.size(); ++si) {
          m.blob[si].resize(static_cast<size_t>(S[si]->sts[0]->small_bytes()));
          S[si]->sts[0]->save_small(S[si]->dev->compute(), m.blob[si].data());
        }
        while (!pfx.marks.empty() && pfx.marks.back().pos >= pos) pfx.marks.pop_back();
        pfx.marks.push_back(std::move(m));
        if (pfx.marks.size() > 8) pfx.marks.erase(pfx.marks.begin());
      };
      E::HashState sess_hs(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map);
      auto run_single_tp4_core = [&](const GenReq &req) -> GenOut {
        GenOut out;
        if (tp4_ex) tp4_ex->begin_request();  // c721: a failed earlier request must not leave stale flags / sequence numbers behind
        out.id = req.id;
        E::HashState &hs = sess_hs;
        std::mt19937_64 rng(req.seed);
        // c762: a constrained request picks from the full host logits every step (the mask needs them): no drafter, no on-card pick
        const std::unique_ptr<xenithium::core::TokenConstraint> tc = req.constraint ? req.constraint->start() : nullptr;
        bool want_mtp = mtp_enabled && req.mtp && !tc;
        int cached = 0;  // c809: prompt tokens already in the session's KV (a restored mark); the read below starts at this position
        const bool pfx_on = (req.prefix_reuse < 0 ? pfx_env : req.prefix_reuse > 0) && !tc && req.tap_gate.empty();  // tap_all is allowed with reuse: the diagnostic taps a continuation (only its own calls appear in the dump)
        {
          const int np = static_cast<int>(req.prompt_ids.size());
          const PfxMark *best = nullptr;
          if (pfx_on && pfx.ok) {
            size_t l = 0;
            while (l < pfx.hist.size() && l < static_cast<size_t>(np) && pfx.hist[l] == req.prompt_ids[l]) ++l;
            for (const PfxMark &m : pfx.marks) {
              if (m.pos > static_cast<int64_t>(l) || np - m.pos < pfx_min_new || np < m.n_src || hs.size() < m.pos) continue;
              if (want_mtp && np - m.pos < 128 && m.pos < 4096) continue;  // the drafter's rings are seeded from the last read call
              if (!best || m.pos > best->pos) best = &m;
            }
          }
          if (best) {
            for (size_t si = 0; si < S.size(); ++si) {
              S[si]->sts[0]->load_small(S[si]->dev->compute(), best->blob[si].data());
              S[si]->sts[0]->pos = best->pos;
            }
            hs.truncate(best->pos);
            cached = static_cast<int>(best->pos);
            if (want_mtp && np - cached < 128) want_mtp = false;  // plain decode: the rings cannot be seeded from fewer than 128 rows
            pfx.marks.erase(std::remove_if(pfx.marks.begin(), pfx.marks.end(), [&](const PfxMark &m) { return m.pos > cached; }), pfx.marks.end());
          } else {
            pfx.marks.clear();
          }
          pfx.ok = false;  // set again below when this request's prompt read ends without error
        }
        out.cached_tokens = cached;
        c749_mask = tc ? (req.c749 & ~ld::Forward::kC749Pick) : req.c749;
        {  // c763: the prefill paths of this request (only where the server loaded them: XEN_DS41_PF_MOE=1 / XEN_DS41_PF_XCHG=1)
          for (auto &s : S) {
            s->iq.pft_active = req.pf < 0 ? s->iq.pft_on : ((req.pf & 1) && s->iq.pft_on);
            s->iq.pft_exact = s->iq.fast || s->iq.n_gate_iq2 > 0 || (req.pf < 0 ? pf_exact_env : (req.pf & 8) != 0);  // c784: the repacked slices only have exact kernels. c794: IQ2_XXS gate/up (iq-v2 pack) only exist in the exact grouped kernels. c763: no "pf" field -> the EXACT kernels unless XEN_DS41_PF_MOE_EXACT=0 (the DPAS ones fail KL-200)
            s->fwd->set_pf_wire((req.pf < 0 ? pf_xchg_env : ((req.pf & 2) && pf_xchg_env)) && s->iq.pft_active);  // the bf16-wire down is the grouped one: wire only with the grouped MoE
            s->fwd->set_pf_trunk(req.pf < 0 ? pf_trunk_env : ((req.pf & 4) && pf_trunk_env));
          }
          if (tp4_ex) tp4_ex->set_par_host(req.pf < 0 ? pf_xchg_env : ((req.pf & 2) && pf_xchg_env));
        }
        for (auto &s : S) {
          if (cached == 0) s->sts[0]->reset(s->dev->compute());
          s->fwd->set_tap(nullptr);
          s->fwd->set_profile(nullptr);
          if (mtp_enabled) s->fwd->mtp_tap(want_mtp);  // c742: the main-hidden taps only while a speculative request runs
        }
        if (cached == 0) hs.reset();
        const int n = static_cast<int>(req.prompt_ids.size());
        const int n_new = n - cached;  // c809: rows this request reads (all of them unless the session's KV is reused)
        std::vector<int> chunk_rows;
        for (int left = n_new; left > 0;) {
          int ch = std::min(left, std::max(2, req.prefill_chunk > 0 ? std::min(req.prefill_chunk, cfg_cli.max_rows) : cfg_cli.max_rows));
          if (left - ch == 1) --ch;
          chunk_rows.push_back(ch);
          left -= ch;
        }
        if (chunk_rows.size() > 1 && chunk_rows.back() < 64) {  // c809: a prefill call of < 64 rows takes other kernels than a cold read's calls (CK): the last call keeps >= 64 rows
          const int need = 64 - chunk_rows.back();
          if (chunk_rows[chunk_rows.size() - 2] - need >= 64) chunk_rows[chunk_rows.size() - 2] -= need, chunk_rows.back() += need;
        }
        if (want_mtp && chunk_rows.size() > 1 && chunk_rows.back() < 128) {  // c760: the last chunk must hold the drafter's whole 128-slot window: borrow rows from the one before
          const int need = 128 - chunk_rows.back();
          if (chunk_rows[chunk_rows.size() - 2] - need >= 2) chunk_rows[chunk_rows.size() - 2] -= need, chunk_rows.back() += need;
        }
        if (req.last_chunk > 1 && n_new > req.last_chunk + 1 && req.last_chunk >= req.last_rows) {  // c781: normal chunks over the first n - last_chunk rows, then ONE last chunk of last_chunk rows
          chunk_rows.clear();
          for (int left = n_new - req.last_chunk; left > 0;) {
            int ch = std::min(left, std::max(2, req.prefill_chunk > 0 ? std::min(req.prefill_chunk, cfg_cli.max_rows) : cfg_cli.max_rows));
            if (left - ch == 1) --ch;
            chunk_rows.push_back(ch);
            left -= ch;
          }
          chunk_rows.push_back(req.last_chunk);
        }
        const int lastK = std::min(req.last_rows, n_new);  // c781: the last chunk must hold at least lastK rows (take them from the chunk before it)
        if (lastK > 1 && chunk_rows.size() > 1 && chunk_rows.back() < lastK) {
          const int need = lastK - chunk_rows.back();
          chunk_rows[chunk_rows.size() - 2] -= need;
          chunk_rows.back() += need;
        }
        {  // c809: with last_rows = K the logits of the last K rows are read, so the cone ends K - 1 rows earlier (PF_SKIP left the rings of skipped layers empty for rows the first of those rows still reads: cold reads of different call grids differed, KL-2K contexts of 641 and 899 tokens). c793: the prompt's length for the PF_SKIP cone (0 = off; the c793 bit is "pf" 16, or no "pf" field with XEN_DS41_PF_SKIP=1)
          const bool skip_on = pf_skip_env && (req.pf < 0 || (req.pf & 16));
          for (auto &s : S) s->fwd->set_pf_skip_end(skip_on ? n - std::max(0, lastK - 1) : 0);
        }
        std::vector<ld::PhaseProfile> pf_prof(S.size());
        if (req.profile) {
          for (size_t i = 0; i < S.size(); ++i) S[i]->fwd->set_profile(&pf_prof[i]);
        }
        if (!req.tap_all.empty()) {  // c809
          const std::string atd = env_or("XEN_DS41_ALL_TAPDIR");
          if (atd.empty()) throw std::runtime_error("tap_all needs XEN_DS41_ALL_TAPDIR");
          tap_all_dir = atd + "/" + req.tap_all;
          std::filesystem::remove_all(tap_all_dir);
          std::filesystem::create_directories(tap_all_dir);
        }
        if (!req.tap_gate.empty()) {  // c781
          const std::string gtd = env_or("XEN_DS41_GATE_TAPDIR");
          if (gtd.empty()) throw std::runtime_error("tap_gate needs XEN_DS41_GATE_TAPDIR");
          tap_gate_dir = gtd + "/" + req.tap_gate;
          std::filesystem::remove_all(tap_gate_dir);
          std::filesystem::create_directories(tap_gate_dir);
        }
        harvest_block_times(S);
        const StageStats st0 = sum_stats(S);
        const auto tp0 = Clock::now();
        std::vector<float> logits;
        int off = cached;
        for (size_t ci = 0; ci < chunk_rows.size(); ++ci) {
          const int nk = chunk_rows[ci];
          hs.push_tokens(req.prompt_ids.data() + off, nk);
          const bool lastc = ci + 1 == chunk_rows.size();
          logits = tp4_call(req.prompt_ids.data() + off, nk, hs, &pf_prof, req.profile, off == cached, lastc && lastK > 1 ? lastK : 0);
          off += nk;
          if (pfx_on && !g_stop && (ci + 2 == chunk_rows.size() || ci + 1 == chunk_rows.size())) pfx_take(off, n);  // c809: marks at the start of the last call and at the prompt's end
          if (g_stop) break;
        }
        if (pfx_on && !g_stop) pfx.hist = req.prompt_ids, pfx.ok = true;  // c809
        for (auto &s : S) s->fwd->set_pf_skip_end(0);  // c793: decode and every later call run in full
        tap_gate_dir.clear();
        tap_all_dir.clear();
        if (lastK > 1 && logits.size() == static_cast<size_t>(lastK) * static_cast<size_t>(mcfg.vocab)) {  // c781: split the rows; the sampler below sees the LAST row only
          const size_t V = static_cast<size_t>(mcfg.vocab);
          for (int r = 0; r < lastK; ++r) {
            std::vector<float> row(logits.begin() + static_cast<long>(r * V), logits.begin() + static_cast<long>((r + 1) * V));
            out.rows_top.push_back(c673::sample_next_token(row, 0.0, 1.0, rng).top5);
          }
          logits.erase(logits.begin(), logits.begin() + static_cast<long>((lastK - 1) * V));
        }
        out.prefill_s = since(tp0);
        if (tp4_ex) tp4_ex->check_peer();  // c721: a spin timeout ends the request loudly
        if (req.profile) {
          for (auto &s : S) s->fwd->set_profile(nullptr);
          std::ostringstream ps;
          double tot = 0.0;
          for (const auto &pp : pf_prof)
            for (int k = 0; k < ld::PhaseProfile::kCount; ++k) tot += pp.sec[k];
          for (int k = 0; k < ld::PhaseProfile::kCount; ++k) {
            double sec = 0.0;
            int64_t calls = 0;
            for (const auto &pp : pf_prof) sec += pp.sec[k], calls += pp.calls[k];
            if (calls > 0) {
              char buf[160];
              std::snprintf(buf, sizeof buf, "%s=%.2fs(%.1f%%) ", ld::PhaseProfile::name(k), sec, tot > 0 ? 100.0 * sec / tot : 0.0);
              ps << buf;
            }
          }
          out.prefill_profile = ps.str();
        }
        out.prompt_tokens = n;
        harvest_block_times(S);
        out.prefill_stats = sum_stats(S) - st0;
        const auto sr = c762::pick(logits, tc.get(), req.temperature, req.top_p, rng, req.top_k);
        dump_logits(req.dump_tag, logits, 0);
        out.first_token_id = sr.token;
        out.top5_first = sr.top5;
        out.nonfinite += sr.nonfinite;
        int32_t tok = req.force_ids.empty() ? sr.token : req.force_ids[0];
        out.output_ids.push_back(tok);
        if (req.emit) req.emit(tok);
        if (is_stop(tok, req.stop_ids)) {
          out.finish_reason = "eos";
          return out;
        }
        if (req.max_tokens <= 1) {
          out.finish_reason = "length";
          return out;
        }
        // c742: speculative decode with the DSpark drafter on the TP4 trunk. Greedy output is byte-identical to the plain loop below.
        const int64_t P0 = static_cast<int64_t>(n);
        const int64_t spec_room = static_cast<int64_t>(cfg_cli.max_ctx) - P0 - std::max(mtp_k, cfg_cli.lookup_span) - 1;
        if (want_mtp && spec_room >= 2 && P0 >= 2 && (chunk_rows.size() == 1 || chunk_rows.back() >= 128)) {  // c760: a long prompt may be several chunks when the last one holds the drafter's whole 128-slot window
          const int kk = (req.mtp_k >= 1 && req.mtp_k <= mtp_k) ? req.mtp_k : mtp_k;
          const size_t NS = S.size();
          for (auto &s : S) s->fwd->mtp_reset();
          const int last_rows = chunk_rows.back();  // c760: the taps hold the LAST call's main hidden: its rows seed the rings (>= 128 of them when the prompt had several chunks)
          tp4_par([&](size_t si) { S[si]->fwd->mtp_append(S[si]->mtpw, 0, last_rows, P0 - last_rows); });  // the prompt's main hidden seeds every block's window (the last call was the prefill)
          struct SpecOps {
            std::function<std::vector<float>(const int32_t *, int)> verify_fn;
            std::function<void(int64_t, int, int, int32_t *)> draft_fn;
            std::function<void(int, int64_t)> rollback_fn;
            std::function<void(int, int, int64_t)> append_fn;
            std::function<void(const int32_t *, int, std::vector<int32_t> &, std::vector<int> &)> pick_fn;
            std::function<int(const std::vector<int32_t> &, int, int32_t *)> lookup_fn;
            bool pick = false, lk = false, gumbel = false;
            int64_t *gbase_p = nullptr;
            bool gumbel_on() const { return gumbel; }
            std::function<void(const std::vector<int32_t> &)> stream_fn;  // c810
            void stream_ids(const std::vector<int32_t> &v) { if (stream_fn) stream_fn(v); }
            void set_pick_base(int64_t b) { if (gbase_p) *gbase_p = b; }
            int lk_cap = 4;
            c673::DraftPolicy *pol = nullptr;
            c673::DraftPolicy *policy() { return pol; }
            int fkd = 0;
            int force_kd() const { return fkd; }
            // c774 draft trees
            bool tauto = false;      // c796 XEN_DS41_TREE_AUTO
            double tpred = 0.0;      // c796: predicted accepted drafts of the last auto-sized tree
            bool tree_auto() const { return tauto; }
            double tree_pred() const { return tpred; }
            int trows = 0;
            double tcut = 0.0;
            const std::vector<int32_t> *tref = nullptr;
            std::function<c673::TreeDraft(int64_t, int, int, int, double, std::vector<int32_t> *)> tree_draft_fn;
            std::function<void(const c673::TreeDraft &, std::vector<int32_t> &, std::vector<int> &)> tree_verify_fn;
            std::function<void(const c673::TreeDraft &, const std::vector<int> &, int, int64_t)> tree_rb_fn;
            int tree_rows() const { return trows; }
            double tree_cut() const { return tcut; }
            const std::vector<int32_t> *tree_ref() const { return tref; }
            c673::TreeDraft draft_tree(int64_t p, int b, int rr, int dd, double c, std::vector<int32_t> *lc) { return tree_draft_fn(p, b, rr, dd, c, lc); }
            void verify_tree(const c673::TreeDraft &t, std::vector<int32_t> &o, std::vector<int> &nf) { tree_verify_fn(t, o, nf); }
            void rollback_tree(const c673::TreeDraft &t, const std::vector<int> &ph, int kp, int64_t np) { tree_rb_fn(t, ph, kp, np); }
            size_t V = 0;
            std::vector<float> verify(const int32_t *t, int nn) { return verify_fn(t, nn); }
            void verify_pick(const int32_t *t, int nn, std::vector<int32_t> &o, std::vector<int> &nf) { pick_fn(t, nn, o, nf); }
            bool pick_on() const { return pick; }
            bool lookup_on() const { return lk; }
            int lookup_cap() const { return lk_cap; }
            int lookup(const std::vector<int32_t> &h, int m, int32_t *o) { return lookup_fn(h, m, o); }
            void draft(int64_t p, int bonus, int k, int32_t *o) { draft_fn(p, bonus, k, o); }
            void rollback(int keep, int64_t np) { rollback_fn(keep, np); }
            void append(int r0, int m, int64_t pf) { append_fn(r0, m, pf); }
            size_t vocab() { return V; }
          } ops;
          ops.V = static_cast<size_t>(mcfg.vocab);
          double t_draft = 0.0, t_verify = 0.0, t_lk = 0.0, t_push = 0.0, t_chk = 0.0;
          const bool mtp_check = req.mtp_check;
          for (auto &s : S) s->fwd->mtp_set_check(mtp_check);
          int64_t check_steps = 0;
          ops.verify_fn = [&](const int32_t *ids, int nn) -> std::vector<float> {
            const auto tv = Clock::now();
            hs.push_tokens(ids, nn);
            t_push += since(tv);
            std::vector<float> lg = tp4_call(ids, nn, hs, nullptr, false, false, nn);
            const auto tc = Clock::now();
            if (tp4_ex) tp4_ex->check_peer();
            t_chk += since(tc);
            t_verify += since(tv);
            return lg;
          };
          ops.pick = (req.c749 & ld::Forward::kC749Pick) != 0 && !mtp_check;
          // c810: full-vocab sampling (T > 0, no top_p / top_k) is drawn on the cards by Gumbel-max, so sampled requests keep chains, lookup and TREES (XEN_DS41_GUMBEL=0 turns it off: host sampling, chains only)
          int64_t gbase = 0;
          const bool gumbel_ok = req.temperature > 0.0 && (req.top_p <= 0.0 || req.top_p >= 1.0) && req.top_k == 0 && !tc && !env_on("XEN_DS41_GRAPH") && gumbel_env();
          const uint64_t gkey = 0x9E3779B97F4A7C15ull ^ (req.seed * 0xBF58476D1CE4E5B9ull + 0x94D049BB133111EBull);
          ops.gumbel = ops.pick && gumbel_ok;
          size_t emitted_n = 1;  // c810: ids[0] went out with the first token; ids[emitted_n..] have not
          if (req.emit) ops.stream_fn = [&](const std::vector<int32_t> &v) { for (; emitted_n < v.size(); ++emitted_n) req.emit(v[emitted_n]); };
          ops.gbase_p = &gbase;
          ops.pick_fn = [&](const int32_t *ids, int nn, std::vector<int32_t> &o, std::vector<int> &nf) {
            const auto tv = Clock::now();
            hs.push_tokens(ids, nn);
            t_push += since(tv);
            PickOut pk;
            if (ops.gumbel) {  // c810: row j draws output position gbase + j
              pk.nz.inv_t = static_cast<float>(1.0 / req.temperature);
              pk.nz.key = gkey;
              for (int j = 0; j < nn && j < 16; ++j) pk.nz.pos[j] = gbase + j;
            }
            tp4_call(ids, nn, hs, nullptr, false, false, nn, &pk);
            const auto tc = Clock::now();
            if (tp4_ex) tp4_ex->check_peer();
            t_chk += since(tc);
            o = std::move(pk.tok);
            nf = std::move(pk.nf);
            t_verify += since(tv);
          };
          // c749: prompt lookup (c673::PromptLookup, tools/ds41_serve/ds41_prompt_lookup.hpp: trigram index built once over the prompt; tested on the host)
          // c796 XEN_DS41_TREE_AUTO=1 (or "tree_auto": 1): greedy requests get a draft tree sized every round by the cost model (DraftPolicy::choose_tree_rows), prompt lookup
          // on unless the request says "lookup": 0 (lookup vs tree is decided per round on tokens per ms). Not with sampling, an explicit tree / adaptive / oracle, the step graph, nvfp4 KV.
          const bool tauto_req = req.tree_auto == 1 || (req.tree_auto < 0 && tree_auto_env());
          const bool tauto = tauto_req && (req.temperature <= 0.0 || ops.gumbel) && req.tree == 0 && !req.adaptive && req.tree_ref.empty() && !tree_auto_blocked() && std::max(mtp_k, cfg_cli.lookup_span) >= 3;
          ops.lk = tauto ? (!req.lookup_set || req.lookup != 0) : (req.lookup != 0);
          ops.lk_cap = (req.lookup_span >= 1 && req.lookup_span <= cfg_cli.lookup_span) ? req.lookup_span : cfg_cli.lookup_span;  // c760: a verify window of lk_cap + 1 rows (<= 13): the peer exchange is sized for max(k, span) + 1 rows at start-up
          ops.fkd = req.force_rows > 1 ? req.force_rows - 1 : 0;  // c760 bisect only
          if (ops.fkd > 0 && ops.fkd + 1 > ld::SeqState::kMaxVerify) throw std::runtime_error("force_rows above kMaxVerify");
                  c673::DraftPolicy::Cfg pcfg;
          pcfg.kmax = kk;
          pcfg.chunk = mcfg.dspark_block;
          pcfg.lookup_cap = ops.lk_cap;
          pcfg.max_rows = std::max(kk, ops.lk_cap) + 1;
          std::unique_ptr<c673::DraftPolicy> policy;
          if (req.adaptive || tauto) {
            policy = std::make_unique<c673::DraftPolicy>(pcfg);
            ops.pol = policy.get();
          }
          if (tauto) {
            ops.tauto = true;
            ops.trows = std::min(9, std::max(mtp_k, cfg_cli.lookup_span) + 1);
            ops.tcut = 0.0;
          }
          if (std::max(kk, ops.lk_cap) + 1 > ld::SeqState::kMaxVerify) throw std::runtime_error("spec: verify window above SeqState::kMaxVerify");
          auto lkp = std::make_shared<c673::PromptLookup>(ops.lk ? req.prompt_ids : std::vector<int32_t>());
          ops.lookup_fn = [lkp, &t_lk](const std::vector<int32_t> &emitted, int cap, int32_t *o) -> int { const auto tl = Clock::now(); const int r = lkp->draft(emitted, cap, o); t_lk += since(tl); return r; };
          ops.draft_fn = [&](int64_t p, int bonus, int k, int32_t *o) {
            const auto td = Clock::now();
            const int R = mcfg.dspark_block;
            // c760: depth k above the DSpark block R = chained blocks: block c starts at the last draft of block c - 1 (position p + 1 + c * R) and reads the ring of the verified
            // context (ctx_p = p), so the verified rings need no append of unverified rows. k <= R is one call, exactly the c749 path.
            for (int done = 0, bn = bonus; done < k;) {
              const int kc = std::min(R, k - done);
              const int64_t pc = p + done;
              const int64_t ctxp = done == 0 ? -1 : p;
              std::vector<std::array<int32_t, 8>> outs(NS);
              tp4_par([&](size_t si) { S[si]->fwd->mtp_draft(S[si]->mtpw, pc, bn, kc, outs[si].data(), ctxp); });
              for (size_t si = 1; si < NS; ++si)
                for (int i = 0; i < kc; ++i)
                  if (outs[si][static_cast<size_t>(i)] != outs[0][static_cast<size_t>(i)])
                    throw std::runtime_error("mtp: the cards drafted different ids (card " + std::to_string(si) + " step " + std::to_string(done + i) + ")");
              for (int i = 0; i < kc; ++i) o[done + i] = outs[0][static_cast<size_t>(i)];
              if (mtp_check) {  // the cross-card argmax against the full-vocab argmax (strict >, first index) of the concatenated slices, every step
                const size_t vs = static_cast<size_t>(mcfg.vocab) / NS;
                std::vector<std::vector<float>> dbg(NS);
                for (size_t si = 0; si < NS; ++si) dbg[si] = S[si]->fwd->mtp_debug_rows(kc);
                for (int i = 0; i < kc; ++i) {
                  float bv = -INFINITY;
                  int64_t bi = 0x7fffffff;
                  for (size_t si = 0; si < NS; ++si)
                    for (size_t v = 0; v < vs; ++v) {
                      const float x = dbg[si][static_cast<size_t>(i) * vs + v];
                      if (x > bv) bv = x, bi = static_cast<int64_t>(si * vs + v);
                    }
                  if (bi != o[done + i]) throw std::runtime_error("mtp check: step " + std::to_string(done + i) + " cross-card argmax " + std::to_string(o[done + i]) + " != full-vocab argmax " + std::to_string(bi));
                  ++check_steps;
                }
              }
              if (tp4_ex) tp4_ex->check_peer();
              bn = o[done + kc - 1];
              done += kc;
            }
            t_draft += since(td);
          };
          double t_rb = 0.0, t_ap = 0.0;
          ops.rollback_fn = [&](int keep, int64_t np) {
            const auto tr = Clock::now();
            tp4_par([&](size_t si) { S[si]->fwd->rollback(*S[si]->sts[0], keep); });
            hs.truncate(np);
            t_rb += since(tr);
          };
          ops.append_fn = [&](int r0, int m, int64_t pf) {
            const auto ta = Clock::now();
            tp4_par([&](size_t si) { S[si]->fwd->mtp_append(S[si]->mtpw, r0, m, pf); });
            if (tp4_ex) tp4_ex->check_peer();
            t_ap += since(ta);
          };
          // c774: draft trees (greedy). The lattice on all four cards (every card must return the same), best-first on the host; the tree verify feeds
          // the rows with Forward::set_tree on every stage and Engram ids along each row's path (HashState::set_tree); the walk's path is moved into place.
          if (req.tree >= 2) {
            if (req.tree > std::max(mtp_k, cfg_cli.lookup_span) + 1) throw std::runtime_error("tree: " + std::to_string(req.tree) + " rows is above the verify window the server was sized for");
            ops.trows = req.tree;
            ops.tcut = req.tree_cut;
            ops.tref = req.tree_ref.empty() ? nullptr : &req.tree_ref;
          }
          int64_t lat_check_steps = 0;  // c796
          ops.tree_draft_fn = [&](int64_t p, int bonus, int rows, int depth, double cut, std::vector<int32_t> *lchain) -> c673::TreeDraft {
            const auto td = Clock::now();
            const c673::TreeLattice lat = c673::TreeLattice::standard(std::max(1, std::min(depth, mcfg.dspark_block)));
            lat.check();
            const int E = static_cast<int>(lat.exps.size());
            std::vector<int32_t> spec(static_cast<size_t>(E) * 3);
            for (int e = 0; e < E; ++e) spec[static_cast<size_t>(3 * e)] = lat.exps[static_cast<size_t>(e)].level, spec[static_cast<size_t>(3 * e + 1)] = lat.exps[static_cast<size_t>(e)].pe, spec[static_cast<size_t>(3 * e + 2)] = lat.exps[static_cast<size_t>(e)].pk;
            std::vector<c673::LatticeOut> outs(NS);
            for (auto &o : outs) o.ids.resize(static_cast<size_t>(E) * 3), o.x.resize(static_cast<size_t>(E) * 3), o.lse.resize(static_cast<size_t>(E));
            const int dep = lat.levels;
            tp4_par([&](size_t si) { S[si]->fwd->mtp_draft_lattice(S[si]->mtpw, p, bonus, spec.data(), E, dep, outs[si].ids.data(), outs[si].x.data(), outs[si].lse.data()); });
            for (size_t si = 1; si < NS; ++si)
              if (outs[si].ids != outs[0].ids) throw std::runtime_error("tree: the cards drafted different lattices (card " + std::to_string(si) + ")");
            if (tp4_ex) tp4_ex->check_peer();
            if (mtp_check) {  // c796 gate: the lattice's top-1 chain IS the chain drafter's ids (mtp_draft reads the rings only; mtp_append writes them, later)
              const int kc = std::min(lat.levels, mcfg.dspark_block);
              std::vector<std::array<int32_t, 8>> co(NS);
              tp4_par([&](size_t si) { S[si]->fwd->mtp_draft(S[si]->mtpw, p, bonus, kc, co[si].data(), -1); });
              const std::vector<int32_t> lc1 = c673::lattice_chain(lat, outs[0], kc);
              for (int i = 0; i < kc; ++i) {
                if (i >= static_cast<int>(lc1.size()) || lc1[static_cast<size_t>(i)] != co[0][static_cast<size_t>(i)])
                  throw std::runtime_error("tree check: lattice top-1 chain differs from the chain drafter at step " + std::to_string(i) + " (" + std::to_string(i < static_cast<int>(lc1.size()) ? lc1[static_cast<size_t>(i)] : -1) + " vs " + std::to_string(co[0][static_cast<size_t>(i)]) + ")");
                ++lat_check_steps;
              }
              if (tp4_ex) tp4_ex->check_peer();
            }
            if (lchain) *lchain = c673::lattice_chain(lat, outs[0], rows - 1);
            if (ops.tauto && ops.pol) {  // c796: the cost-aware size: the best N of the lattice's path probabilities
              const std::vector<double> ps = c673::tree_node_probs(lat, outs[0]);
              rows = std::max(ops.pol->choose_tree_rows(ps, rows), ops.pol->chain_rows(c673::lattice_chain_probs(lat, outs[0], 5), rows));  // c796 round 3: a confident drafter gets its long chain
              ops.tpred = ops.pol->tree_pred(ps, rows);
              cut = 0.0;
            }
            c673::TreeDraft t = c673::build_tree(lat, outs[0], bonus, rows, cut);
            t_draft += since(td);
            return t;
          };
          std::vector<int32_t> tree_last_picks;  // c774 diagnostics
          ops.tree_verify_fn = [&](const c673::TreeDraft &t, std::vector<int32_t> &picks, std::vector<int> &nfr) {
            const auto tv = Clock::now();
            const int nn = t.n();
            const int64_t p0 = hs.size();
            hs.push_tokens(t.tok.data(), nn);
            hs.set_tree(p0, t.par.data(), nn);
            for (auto &s : S) s->fwd->set_tree(t.par.data(), nn);
            picks.assign(static_cast<size_t>(nn), 0);
            nfr.assign(static_cast<size_t>(nn), 0);
            try {
              if (ops.pick) {
                PickOut pk;
                if (ops.gumbel) {  // c810: node i draws output position gbase + depth(i)
                  pk.nz.inv_t = static_cast<float>(1.0 / req.temperature);
                  pk.nz.key = gkey;
                  int dep[16] = {};
                  for (int j = 1; j < nn && j < 16; ++j) dep[j] = dep[t.par[static_cast<size_t>(j)]] + 1;
                  for (int j = 0; j < nn && j < 16; ++j) pk.nz.pos[j] = gbase + dep[j];
                }
                tp4_call(t.tok.data(), nn, hs, nullptr, false, false, nn, &pk);
                picks = std::move(pk.tok);
                nfr = std::move(pk.nf);
              } else {
                const std::vector<float> lg = tp4_call(t.tok.data(), nn, hs, nullptr, false, false, nn);
                const size_t V = static_cast<size_t>(mcfg.vocab);
                if (lg.size() != static_cast<size_t>(nn) * V) throw std::runtime_error("tree verify: logits size");
                std::mt19937_64 r0(0);
                for (int r = 0; r < nn; ++r) {
                  const std::vector<float> row(lg.begin() + static_cast<long>(static_cast<size_t>(r) * V), lg.begin() + static_cast<long>(static_cast<size_t>(r + 1) * V));
                  const auto sr2 = c673::sample_next_token(row, 0.0, 1.0, r0);
                  picks[static_cast<size_t>(r)] = sr2.token;
                  nfr[static_cast<size_t>(r)] = sr2.nonfinite;
                }
              }
            } catch (...) {
              hs.clear_tree();
              for (auto &s : S) s->fwd->set_tree(nullptr, 0);
              throw;
            }
            if (tp4_ex) tp4_ex->check_peer();
            tree_last_picks = picks;
            t_verify += since(tv);
          };
          ops.tree_rb_fn = [&](const c673::TreeDraft &t, const std::vector<int> &path, int keep, int64_t np) {
            const auto tr = Clock::now();
            if (FILE *lf = tree_log_file()) {  // c774 diagnostics (XEN_DS41_TREE_LOG=path): one line per tree round
              std::string ln = "tree req=" + req.id + " p0=" + std::to_string(np - keep) + " n=" + std::to_string(t.n()) + " keep=" + std::to_string(keep) + " par=";
              for (int x : t.par) ln += std::to_string(x) + ",";
              ln += " tok=";
              for (int32_t x : t.tok) ln += std::to_string(x) + ",";
              ln += " picks=";
              for (int32_t x : tree_last_picks) ln += std::to_string(x) + ",";
              ln += " path=";
              for (int x : path) ln += std::to_string(x) + ",";
              std::fprintf(lf, "%s\n", ln.c_str());
              std::fflush(lf);
            }
            tp4_par([&](size_t si) { S[si]->fwd->rollback_tree(*S[si]->sts[0], path.data(), keep); });
            const int64_t p0 = np - keep;
            hs.clear_tree();
            hs.truncate(p0 + 1);
            for (int d = 1; d < keep; ++d) hs.push_tokens(&t.tok[static_cast<size_t>(path[static_cast<size_t>(d)])], 1);
            t_rb += since(tr);
          };
          harvest_block_times(S);
          const StageStats st0d = sum_stats(S);
          const auto td0 = Clock::now();
          const int max_new = static_cast<int>(std::min<int64_t>(req.max_tokens, spec_room));
          const c673::SpecResult sres = c673::spec_decode(ops, tok, P0, max_new, kk, req.temperature, req.top_p, rng, req.stop_ids, req.top_k);
          out.decode_s = since(td0);
          harvest_block_times(S);
          out.decode_stats = sum_stats(S) - st0d;
          out.output_ids = sres.ids;
          out.nonfinite += sres.nonfinite;
          out.finish_reason = sres.finish;
          if (sres.finish == "length" && max_new < req.max_tokens) out.finish_reason = "max_ctx";
          out.mtp_used = true;
          out.mtp_k_used = kk;
          out.mtp_passes = sres.passes;
          out.mtp_drafted = sres.drafted;
          out.mtp_accepted = sres.accepted;
          out.mtp_draft_s = t_draft;
          out.mtp_verify_s = t_verify;
          out.mtp_lookup_s = t_lk;
          out.mtp_push_s = t_push;
          out.mtp_check_s = t_chk;
          if (std::getenv("XEN_DS41_HOSTPROF"))  // c757: per-window-size host split of the TP4 calls of this request (stage 0 and the last stage)
            for (size_t si = 0; si < S.size(); ++si) S[si]->fwd->hostprof_report(static_cast<int>(si));
          for (auto &s2 : S) s2->fwd->stamp_report(s2->index);  // c757: the device-clock table of the stamped window size (XEN_DS41_TP4_STAMP=1, XEN_DS41_TP4_STAMP_ROWS)
          out.mtp_rollback_s = t_rb;
          out.mtp_append_s = t_ap;
          out.mtp_lookup_passes = sres.lookup_passes;
          out.tree_used = req.tree >= 2 || ops.tauto;  // c774 / c796
          out.tree_res = sres;
          for (int lkind = 0; lkind < 2; ++lkind)
            for (int nr = 0; nr < c673::SpecResult::kRows; ++nr) {
              const int rn = lkind ? sres.lk_rounds_n[nr] : sres.rounds_n[nr];
              if (rn > 0) out.mtp_by_rows.push_back({nr, rn, lkind ? sres.lk_acc_n[nr] : sres.acc_n[nr], lkind, lkind ? sres.lk_verify_s_n[nr] : sres.verify_s_n[nr]});
            }
          if (mtp_check) std::printf("mtp check: %lld drafted ids matched the full-vocab argmax\n", static_cast<long long>(check_steps));
          if (mtp_check && lat_check_steps > 0) std::printf("tree check: %lld lattice top-1 chain ids matched the chain drafter\n", static_cast<long long>(lat_check_steps));  // c796
          if (req.emit) {
            for (size_t i = emitted_n; i < sres.ids.size(); ++i) req.emit(sres.ids[i]);
          }
          return out;
        }

        std::vector<ld::PhaseProfile> dec_prof(S.size());
        if (req.profile)
          for (size_t i = 0; i < S.size(); ++i) S[i]->fwd->set_profile(&dec_prof[i]);
        harvest_block_times(S);
        const StageStats st0d = sum_stats(S);
        const uint64_t launch0 = ld::launch_stats_enabled() ? ld::launch_count() : 0;  // c721: launches of all four cards
        const auto td0 = Clock::now();
        int steps_done = 0;
        for (int step = 1; step < req.max_tokens && !g_stop; ++step) {
          if (S[0]->sts[0]->pos + 1 > cfg_cli.max_ctx) {
            out.finish_reason = "max_ctx";
            break;
          }
          hs.push_tokens(&tok, 1);
          int sr_nf = 0;
          if ((req.c749 & ld::Forward::kC749Pick) && req.temperature <= 0.0 && !req.profile && !tc && req.force_ids.empty() && req.dump_tag.empty()) {  // c749: greedy pick on the cards (not with a constraint, teacher forcing or logit dumps: those need the logits)
            PickOut pk;
            tp4_call(&tok, 1, hs, &dec_prof, false, false, 1, &pk);
            ++steps_done;
            if (tp4_ex) tp4_ex->check_peer();
            tok = pk.tok.at(0);
            sr_nf = pk.nf.at(0);
          } else {
            std::vector<float> logits1 = tp4_call(&tok, 1, hs, &dec_prof, req.profile);
            ++steps_done;
            if (tp4_ex) tp4_ex->check_peer();
            const auto sr1 = c762::pick(logits1, tc.get(), req.temperature, req.top_p, rng, req.top_k);
            dump_logits(req.dump_tag, logits1, step);
            tok = static_cast<size_t>(step) < req.force_ids.size() ? req.force_ids[static_cast<size_t>(step)] : sr1.token;
            sr_nf = sr1.nonfinite;
          }
          out.nonfinite += sr_nf;
          out.output_ids.push_back(tok);
          if (req.emit) req.emit(tok);
          if (is_stop(tok, req.stop_ids)) {
            out.finish_reason = "eos";
            break;
          }
        }
        out.decode_s = since(td0);
        for (auto &s : S) s->fwd->stamp_report(s->index);  // c721: per-phase device-clock table (XEN_DS41_TP4_STAMP=1), printed once per request
        if (ld::launch_stats_enabled() && steps_done > 0) {  // c721: sum over the 4 cards; per card = / 4
          const uint64_t dl = ld::launch_count() - launch0;
          std::fprintf(stderr, "c721 launch stats (tp4): decode_steps=%d k_launched=%llu per_step_all_cards=%.1f per_step_per_card=%.1f\n", steps_done, static_cast<unsigned long long>(dl),
                       static_cast<double>(dl) / steps_done, static_cast<double>(dl) / steps_done / static_cast<double>(S.size()));
          std::fflush(stderr);
        }
        for (auto &s : S) s->fwd->set_profile(nullptr);
        harvest_block_times(S);
        out.decode_stats = sum_stats(S) - st0d;
        if (req.profile && steps_done > 0) {
          std::ostringstream ps;
          double tot = 0.0;
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) {
            double sec = 0.0;
            for (const auto &pp : dec_prof) sec += pp.sec[i];
            sec /= static_cast<double>(S.size());
            tot += sec;
          }
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) {
            double sec = 0.0;
            int64_t calls = 0;
            for (const auto &pp : dec_prof) sec += pp.sec[i], calls += pp.calls[i];
            sec /= static_cast<double>(S.size());
            if (calls > 0) {
              char buf[160];
              std::snprintf(buf, sizeof buf, "%s=%.2fms(%.1f%%) ", ld::PhaseProfile::name(i), 1e3 * sec / steps_done,
                            tot > 0 ? 100.0 * sec / tot : 0.0);
              ps << buf;
            }
          }
          char hbuf[96];
          std::snprintf(hbuf, sizeof hbuf, "handoff=0.00ms sum=%.2fms wall=%.2fms", 1e3 * tot / steps_done, 1e3 * out.decode_s / steps_done);
          ps << hbuf;
          out.profile_text = ps.str();
        }
        return out;
      };

      auto run_single_tp4 = [&](const GenReq &req) -> GenOut { return run_single_tp4_core(req); };

      // ---- True 4-stage pipelined concurrent batch decode (1..4 users across all 4 cards simultaneously) ------
      auto run_batch = [&](const std::vector<GenReq> &reqs) -> J::Value {
        const int B = static_cast<int>(reqs.size());
        std::vector<GenOut> outs(static_cast<size_t>(B));
        std::vector<std::unique_ptr<E::HashState>> hss;
        std::vector<std::mt19937_64> rngs;
        hss.reserve(static_cast<size_t>(B));
        rngs.reserve(static_cast<size_t>(B));

        // Phase 1: Prefill each user into its dedicated SeqState slot u
        const auto t_pf_all = Clock::now();
        std::vector<int32_t> first_toks(static_cast<size_t>(B), 0);
        std::vector<bool> done_after_pf(static_cast<size_t>(B), false);
        int active_init = 0;
        for (int u = 0; u < B; ++u) {
          outs[static_cast<size_t>(u)].id = reqs[static_cast<size_t>(u)].id;
          hss.push_back(std::make_unique<E::HashState>(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map));
          rngs.emplace_back(reqs[static_cast<size_t>(u)].seed);
          first_toks[static_cast<size_t>(u)] = prefill_slot(u, reqs[static_cast<size_t>(u)], *hss.back(), rngs.back(), outs[static_cast<size_t>(u)]);
          if (is_stop(first_toks[static_cast<size_t>(u)], reqs[static_cast<size_t>(u)].stop_ids)) {
            outs[static_cast<size_t>(u)].finish_reason = "eos";
            done_after_pf[static_cast<size_t>(u)] = true;
          } else if (reqs[static_cast<size_t>(u)].max_tokens <= 1) {
            outs[static_cast<size_t>(u)].finish_reason = "length";
            done_after_pf[static_cast<size_t>(u)] = true;
          } else {
            ++active_init;
          }
        }
        const double prefill_wall_s = since(t_pf_all);

        // Phase 2: Concurrent 4-stage pipeline decode
        struct PipePkt {
          int u = 0;
          int32_t tok = 0;
          std::vector<uint8_t> hand;
          std::vector<uint8_t> side;
        };
        const size_t NS = S.size();
        std::vector<c673::StageQueue<PipePkt>> queues(NS);
        std::vector<Clock::time_point> u_t0(static_cast<size_t>(B));
        std::vector<Clock::time_point> u_t1(static_cast<size_t>(B));

        harvest_block_times(S);
        const StageStats dec_st0 = sum_stats(S);
        std::vector<double> stage_busy0(NS, 0.0);
        for (size_t s = 0; s < NS; ++s) stage_busy0[s] = S[s]->stats.t_stage_busy;

        const auto t_dec_wall0 = Clock::now();
        std::atomic<int> active{active_init};
        std::atomic<bool> pipe_err{false};
        std::mutex err_mu;
        std::string pipe_err_msg;

        if (active_init > 0) {
          std::vector<std::thread> workers;
          workers.reserve(NS);
          for (size_t si = 0; si < NS; ++si) {
            workers.emplace_back([&, si] {
              Stage &s = *S[si];
              try {
                PipePkt pkt;
                while (queues[si].pop(pkt)) {
                  if (g_stop || pipe_err.load()) break;
                  const int u = pkt.u;
                  if (s.erows) s.fwd->set_engram(hss[static_cast<size_t>(u)].get(), s.erows.get());
                  const auto ts0 = Clock::now();
                  if (!s.first) s.fwd->import_handoff(1, pkt.hand.data());
                  if (s.side_im >= 0) s.fwd->import_side(*s.sts[static_cast<size_t>(u)], 1, pkt.side);
                  std::vector<float> logits = s.fwd->run_stage(s.mw, *s.sts[static_cast<size_t>(u)], &pkt.tok, 1, s.first, s.last);
                  if (!s.last) {
                    pkt.hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(1)));
                    s.fwd->export_handoff(1, pkt.hand.data());
                    if (s.side_ex >= 0) s.fwd->export_side(*s.sts[static_cast<size_t>(u)], 1, pkt.side);
                    s.stats.t_stage_busy += since(ts0);
                    queues[si + 1].push(std::move(pkt));
                  } else {
                    s.stats.t_stage_busy += since(ts0);
                    const auto sr = c673::sample_next_token(logits, reqs[static_cast<size_t>(u)].temperature, reqs[static_cast<size_t>(u)].top_p, rngs[static_cast<size_t>(u)], reqs[static_cast<size_t>(u)].top_k);
                    outs[static_cast<size_t>(u)].nonfinite += sr.nonfinite;
                    outs[static_cast<size_t>(u)].output_ids.push_back(sr.token);
                    u_t1[static_cast<size_t>(u)] = Clock::now();
                    const bool hit_stop = is_stop(sr.token, reqs[static_cast<size_t>(u)].stop_ids);
                    const bool hit_len = static_cast<int>(outs[static_cast<size_t>(u)].output_ids.size()) >= reqs[static_cast<size_t>(u)].max_tokens;
                    const bool hit_ctx = s.sts[static_cast<size_t>(u)]->pos + 1 > cfg_cli.max_ctx;
                    if (hit_stop || hit_len || hit_ctx || g_stop) {
                      outs[static_cast<size_t>(u)].finish_reason = hit_stop ? "eos" : (hit_ctx ? "max_ctx" : "length");
                      if (active.fetch_sub(1) == 1) {
                        for (size_t k = 0; k < NS; ++k) queues[k].close();
                      }
                    } else {
                      PipePkt next;
                      next.u = u;
                      next.tok = sr.token;
                      queues[0].push(std::move(next));
                    }
                  }
                }
              } catch (const std::exception &ex) {
                if (s.cpu_lk.owns_lock()) s.cpu_lk.unlock();
                pipe_err.store(true);
                {
                  std::lock_guard<std::mutex> lk(err_mu);
                  if (pipe_err_msg.empty()) pipe_err_msg = "stage " + std::to_string(si) + ": " + ex.what();
                }
                for (size_t k = 0; k < NS; ++k) queues[k].close();
              }
            });
          }

          for (int u = 0; u < B; ++u) {
            if (!done_after_pf[static_cast<size_t>(u)]) {
              u_t0[static_cast<size_t>(u)] = Clock::now();
              u_t1[static_cast<size_t>(u)] = u_t0[static_cast<size_t>(u)];
              PipePkt p;
              p.u = u;
              p.tok = first_toks[static_cast<size_t>(u)];
              queues[0].push(std::move(p));
            }
          }
          for (auto &w : workers) w.join();
        }
        const double batch_decode_wall_s = since(t_dec_wall0);
        if (pipe_err.load()) throw std::runtime_error("pipeline error: " + pipe_err_msg);

        harvest_block_times(S);
        const StageStats dec_stats = sum_stats(S) - dec_st0;
        int total_dec_tokens = 0;
        double sum_user_tps = 0.0;
        int active_users_done = 0;
        for (int u = 0; u < B; ++u) {
          const int dn = outs[static_cast<size_t>(u)].output_ids.size() > 1 ? static_cast<int>(outs[static_cast<size_t>(u)].output_ids.size()) - 1 : 0;
          if (dn > 0) {
            outs[static_cast<size_t>(u)].decode_s = std::chrono::duration<double>(u_t1[static_cast<size_t>(u)] - u_t0[static_cast<size_t>(u)]).count();
            total_dec_tokens += dn;
            if (outs[static_cast<size_t>(u)].decode_s > 0.0) {
              sum_user_tps += dn / outs[static_cast<size_t>(u)].decode_s;
              ++active_users_done;
            }
          }
        }

        J::Value resp = J::Value::object();
        resp.set("ok", J::Value::boolean(true));
        resp.set("concurrency", J::Value::integer(B));
        resp.set("prefill_wall_s", J::Value::real(prefill_wall_s));
        resp.set("batch_decode_wall_s", J::Value::real(batch_decode_wall_s));
        resp.set("total_decode_tokens", J::Value::integer(total_dec_tokens));
        resp.set("aggregate_tok_s", J::Value::real(batch_decode_wall_s > 0.0 ? total_dec_tokens / batch_decode_wall_s : 0.0));
        resp.set("mean_per_user_tok_s", J::Value::real(active_users_done > 0 ? sum_user_tps / active_users_done : 0.0));
        resp.set("decode_stats", stats_to_json(dec_stats));
        J::Value sbusy = J::Value::array();
        for (size_t s = 0; s < NS; ++s) {
          const double dt = S[s]->stats.t_stage_busy - stage_busy0[s];
          sbusy.push(J::Value::real(batch_decode_wall_s > 0.0 ? dt / batch_decode_wall_s : 0.0));
        }
        resp.set("stage_utilization", std::move(sbusy));
        J::Value rarr = J::Value::array();
        for (const auto &o : outs) rarr.push(gen_out_to_json(o));
        resp.set("results", std::move(rarr));
        resp.set("mem", mem_snapshot_json(S));
        return resp;
      };

      // ---- c693 TP4 batch: serialized single-user steps on all four cards (TP4 uses every card for every token) ----
      auto run_batch_tp4 = [&](const std::vector<GenReq> &reqs) -> J::Value {
        const int B = static_cast<int>(reqs.size());
        std::printf("tp4: batch concurrency=%d serialized (TP4 uses all cards per request)\n", B);
        std::fflush(stdout);
        std::vector<double> busy0(S.size(), 0.0);
        for (size_t s = 0; s < S.size(); ++s) busy0[s] = S[s]->stats.t_stage_busy;
        const auto t_all = Clock::now();
        std::vector<GenOut> outs;
        outs.reserve(static_cast<size_t>(B));
        StageStats dec_sum;
        int total_dec_tokens = 0;
        double sum_user_tps = 0.0;
        int active_users_done = 0;
        double prefill_sum = 0.0, decode_wall_sum = 0.0;
        for (const GenReq &r : reqs) {
          outs.push_back(run_single_tp4(r));
          const GenOut &o = outs.back();
          prefill_sum += o.prefill_s;
          decode_wall_sum += o.decode_s;
          dec_sum.add(o.decode_stats);
          const int dn = o.output_ids.size() > 1 ? static_cast<int>(o.output_ids.size()) - 1 : 0;
          if (dn > 0) {
            total_dec_tokens += dn;
            if (o.decode_s > 0.0) {
              sum_user_tps += dn / o.decode_s;
              ++active_users_done;
            }
          }
        }
        const double wall = since(t_all);
        J::Value resp = J::Value::object();
        resp.set("ok", J::Value::boolean(true));
        resp.set("concurrency", J::Value::integer(B));
        resp.set("prefill_wall_s", J::Value::real(prefill_sum));
        resp.set("batch_decode_wall_s", J::Value::real(decode_wall_sum));
        resp.set("total_decode_tokens", J::Value::integer(total_dec_tokens));
        resp.set("aggregate_tok_s", J::Value::real(decode_wall_sum > 0.0 ? total_dec_tokens / decode_wall_sum : 0.0));
        resp.set("mean_per_user_tok_s", J::Value::real(active_users_done > 0 ? sum_user_tps / active_users_done : 0.0));
        resp.set("decode_stats", stats_to_json(dec_sum));
        J::Value sbusy = J::Value::array();
        for (size_t s = 0; s < S.size(); ++s) {
          const double dt = S[s]->stats.t_stage_busy - busy0[s];
          sbusy.push(J::Value::real(decode_wall_sum > 0.0 ? dt / decode_wall_sum : 0.0));
        }
        resp.set("stage_utilization", std::move(sbusy));
        J::Value rarr = J::Value::array();
        for (const auto &o : outs) rarr.push(gen_out_to_json(o));
        resp.set("results", std::move(rarr));
        resp.set("mem", mem_snapshot_json(S));
        resp.set("serialized_wall_s", J::Value::real(wall));
        return resp;
      };

      // ---- c764 TP4 multi-user batching (Qwen BatchEngine shape: one decode row per active slot every step) ----------------------
      // Up to min(--slots, --max-rows, 8) users share every decode step: ONE Forward::run_multi_tp4 call per step on all four cards (row r =
      // user r at its own position). Requests beyond the free slots wait and are admitted when a slot frees (continuous batching, between
      // steps). A prompt is read one prefill chunk at a time, one chunk between two decode steps, so the users already decoding keep
      // moving (prefill_first = true reads every admitted prompt before the first decode step). Each chunk, each sampled token and each
      // user's rng stream are exactly what run_single_tp4 does for that user alone (same chunk sizes, same sampler), so every user's output
      // must equal its single-user run; the MTP drafter is not used here (plain decode for every user).
      auto tp4_multi_call = [&](const std::vector<int> &slots, const std::vector<int32_t> &ids, const std::vector<E::HashState *> &hss, PickOut *pk) -> std::vector<float> {
        const size_t NS = S.size();
        const int R = static_cast<int>(slots.size());
        if (R < 1 || ids.size() != slots.size() || hss.size() != slots.size()) throw std::runtime_error("tp4_multi_call: one slot, id and history per row");
        for (size_t si = 0; si < NS; ++si) {
          Stage &s = *S[si];
          s.fwd->set_c749(pk ? c749_mask : (c749_mask & ~ld::Forward::kC749Pick));
          if (s.erows) s.fwd->set_engram(hss[0], s.erows.get());  // the table rows; the histories come per row
          s.fwd->set_head_rows(0);
          s.fwd->set_tap(ld::TapFn{});
          s.fwd->set_profile(nullptr);
          if (mtp_enabled) s.fwd->mtp_tap(false);  // the fast path leaves the MTP taps on; the multi-row step is plain decode
        }
        std::vector<std::vector<float>> per(NS);
        std::vector<double> tbusy(NS, 0.0);
        tp4_par([&](size_t si) {
          Stage &s = *S[si];
          std::vector<ld::SeqState *> sts(static_cast<size_t>(R));
          for (int r = 0; r < R; ++r) sts[static_cast<size_t>(r)] = s.sts.at(static_cast<size_t>(slots[static_cast<size_t>(r)])).get();
          const auto ts0 = Clock::now();
          per[si] = s.fwd->run_multi_tp4(s.mw, sts, hss, ids.data(), R);
          tbusy[si] = since(ts0);
        });
        for (size_t si = 0; si < NS; ++si) S[si]->stats.t_stage_busy += tbusy[si];
        const size_t vs = static_cast<size_t>(mcfg.vocab / static_cast<int>(NS));
        const size_t hr = static_cast<size_t>(R);
        if (pk && (c749_mask & ld::Forward::kC749Pick)) {  // per row: the largest slice max wins, the lowest rank on a tie (as tp4_call)
          pk->tok.assign(hr, 0);
          pk->nf.assign(hr, 0);
          for (size_t r = 0; r < hr; ++r) {
            std::vector<float> cv(NS);
            std::vector<int32_t> ci(NS);
            for (size_t si = 0; si < NS; ++si) {
              if (per[si].size() != hr * ld::Forward::kHeadPickWords) throw std::runtime_error("tp4 stage " + std::to_string(si) + ": head pick size " + std::to_string(per[si].size()));
              int32_t nf;
              ld::Forward::head_pick_decode(per[si].data() + r * ld::Forward::kHeadPickWords, cv[si], ci[si], nf);
              pk->nf[r] += nf;
            }
            pk->tok[r] = c673::pick_merge(cv.data(), ci.data(), static_cast<int>(NS));
          }
          return {};
        }
        std::vector<float> logits(hr * static_cast<size_t>(mcfg.vocab));
        for (size_t si = 0; si < NS; ++si) {
          if (per[si].size() != hr * vs) throw std::runtime_error("tp4 stage " + std::to_string(si) + ": logits slice " + std::to_string(per[si].size()) + " != " + std::to_string(hr * vs));
          for (size_t r = 0; r < hr; ++r)
            std::copy(per[si].begin() + static_cast<long>(r * vs), per[si].begin() + static_cast<long>((r + 1) * vs), logits.begin() + static_cast<long>(r * static_cast<size_t>(mcfg.vocab) + si * vs));
        }
        return logits;
      };

      auto run_batch_tp4_multi = [&](const std::vector<GenReq> &reqs, bool prefill_first) -> J::Value {
        const int B = static_cast<int>(reqs.size());
        const int NSLOT = std::min({cfg_cli.slots, cfg_cli.max_rows, static_cast<int>(ld::SeqState::kMaxVerify)});
        std::printf("tp4: multi-user batch: %d requests, %d slots, %s\n", B, NSLOT, prefill_first ? "prompts first" : "prompts interleaved with decode steps");
        std::fflush(stdout);
        struct User {
          int req = -1, slot = -1;
          std::unique_ptr<E::HashState> hs;
          std::mt19937_64 rng;
          std::vector<int> chunks;
          size_t next_chunk = 0;
          int off = 0;
          int32_t tok = -1;
          bool decoding = false, done = false;
          double pf_s = 0.0;            // seconds of this user's own prefill chunks
          Clock::time_point t_dec0, t_last;
          double worst_gap_s = 0.0;     // longest time between two of this user's tokens while decoding
          GenOut out;
        };
        if (tp4_ex) tp4_ex->begin_request();
        for (auto &s : S) {
          s->fwd->set_tap(nullptr);
          s->fwd->set_profile(nullptr);
          if (mtp_enabled) s->fwd->mtp_tap(false);
        }
        std::vector<GenOut> outs(static_cast<size_t>(B));
        std::vector<int> pending;
        for (int i = B - 1; i >= 0; --i) pending.push_back(i);  // pop_back = request order
        std::vector<int> free_slots;
        for (int sl = NSLOT - 1; sl >= 0; --sl) free_slots.push_back(sl);  // pop_back = slot 0 first
        std::vector<std::unique_ptr<User>> live;
        const int full_rows = std::min(B, NSLOT);
        std::vector<double> t_by_rows(static_cast<size_t>(NSLOT) + 1, 0.0);
        std::vector<int64_t> steps_by_rows(static_cast<size_t>(NSLOT) + 1, 0);
        int64_t dec_tokens = 0, steps = 0;
        double t_dec_steps = 0.0, t_pf_chunks = 0.0;
        const auto t_all = Clock::now();
        auto finish = [&](User &u, const char *why) {
          if (why) u.out.finish_reason = why;
          u.out.decode_s = u.decoding ? since(u.t_dec0) : 0.0;
          u.out.prefill_s = u.pf_s;
          u.done = true;
          free_slots.push_back(u.slot);
          std::printf("[c764] user %d (%s) slot %d done: %zu tokens, %s, worst gap %.1f ms\n", u.req, u.out.id.c_str(), u.slot, u.out.output_ids.size(), u.out.finish_reason.c_str(),
                      1e3 * u.worst_gap_s);
          outs[static_cast<size_t>(u.req)] = std::move(u.out);
        };
        auto admit = [&] {
          while (!free_slots.empty() && !pending.empty()) {
            auto u = std::make_unique<User>();
            u->req = pending.back();
            pending.pop_back();
            u->slot = free_slots.back();
            free_slots.pop_back();
            const GenReq &req = reqs[static_cast<size_t>(u->req)];
            u->out.id = req.id;
            u->hs = std::make_unique<E::HashState>(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map);
            u->hs->reset();
            u->rng.seed(req.seed);
            pfx.ok = false;  // c809: the multi-user path owns the slots
            for (auto &s : S) s->sts[static_cast<size_t>(u->slot)]->reset(s->dev->compute());
            const int n = static_cast<int>(req.prompt_ids.size());
            for (int left = n; left > 0;) {  // run_single_tp4's chunking, unchanged
              int ch = std::min(left, std::max(2, req.prefill_chunk > 0 ? std::min(req.prefill_chunk, cfg_cli.max_rows) : cfg_cli.max_rows));
              if (left - ch == 1) --ch;
              u->chunks.push_back(ch);
              left -= ch;
            }
            u->out.prompt_tokens = n;
            live.push_back(std::move(u));
          }
        };
        auto prefill_one_chunk = [&](User &u) {
          const GenReq &req = reqs[static_cast<size_t>(u.req)];
          const int nk = u.chunks[u.next_chunk];
          c749_mask = req.c749;
          const auto tc = Clock::now();
          u.hs->push_tokens(req.prompt_ids.data() + u.off, nk);
          const bool skip_on = pf_skip_env && (req.pf < 0 || (req.pf & 16));  // c793: this user's prompt length bounds the PF_SKIP cone of its own chunks only
          for (auto &s : S) s->fwd->set_pf_skip_end(skip_on ? static_cast<int64_t>(req.prompt_ids.size()) : 0);
          std::vector<float> lg = tp4_call(req.prompt_ids.data() + u.off, nk, *u.hs, nullptr, false, false, 0, nullptr, u.slot);
          for (auto &s : S) s->fwd->set_pf_skip_end(0);
          if (tp4_ex) tp4_ex->check_peer();
          const double dt = since(tc);
          u.pf_s += dt;
          t_pf_chunks += dt;
          u.off += nk;
          ++u.next_chunk;
          if (u.next_chunk < u.chunks.size()) return;
          const auto sr = c673::sample_next_token(lg, req.temperature, req.top_p, u.rng, req.top_k);  // run_single_tp4's first token
          u.out.first_token_id = sr.token;
          u.out.top5_first = sr.top5;
          u.out.nonfinite += sr.nonfinite;
          u.tok = sr.token;
          u.out.output_ids.push_back(u.tok);
          if (req.emit) req.emit(u.tok);
          if (is_stop(u.tok, req.stop_ids)) return finish(u, "eos");
          if (req.max_tokens <= 1) return finish(u, "length");
          u.decoding = true;
          u.t_dec0 = u.t_last = Clock::now();
        };
        admit();
        while (!g_stop) {
          // drop finished users, admit waiting requests into the freed slots
          live.erase(std::remove_if(live.begin(), live.end(), [](const std::unique_ptr<User> &u) { return u->done; }), live.end());
          admit();
          if (live.empty()) break;
          // one prefill chunk (the oldest user still reading its prompt), then one decode step for everybody decoding
          User *pf = nullptr;
          for (auto &u : live)
            if (!u->decoding && !u->done) {
              pf = u.get();
              break;
            }
          if (pf) {
            prefill_one_chunk(*pf);
            if (prefill_first) continue;  // every prompt before the first decode step
          }
          std::vector<User *> dec;
          for (auto &u : live) {
            if (!u->decoding || u->done) continue;
            if (S[0]->sts[static_cast<size_t>(u->slot)]->pos + 1 > cfg_cli.max_ctx) {
              finish(*u, "max_ctx");
              continue;
            }
            dec.push_back(u.get());
          }
          if (dec.empty()) continue;
          const int R = static_cast<int>(dec.size());
          std::vector<int> slots(static_cast<size_t>(R));
          std::vector<int32_t> ids(static_cast<size_t>(R));
          std::vector<E::HashState *> hss(static_cast<size_t>(R));
          bool pick = true;
          for (int r = 0; r < R; ++r) {
            User &u = *dec[static_cast<size_t>(r)];
            const GenReq &req = reqs[static_cast<size_t>(u.req)];
            slots[static_cast<size_t>(r)] = u.slot;
            ids[static_cast<size_t>(r)] = u.tok;
            hss[static_cast<size_t>(r)] = u.hs.get();
            u.hs->push_tokens(&u.tok, 1);
            pick = pick && (req.c749 & ld::Forward::kC749Pick) && req.temperature <= 0.0 && !req.profile;  // the head pick only when every row is greedy and asks for it
          }
          c749_mask = pick ? ld::Forward::kC749Pick : 0;
          const auto ts = Clock::now();
          PickOut pk;
          std::vector<float> lg = tp4_multi_call(slots, ids, hss, pick ? &pk : nullptr);
          if (tp4_ex) tp4_ex->check_peer();
          const double dt = since(ts);
          t_dec_steps += dt;
          t_by_rows[static_cast<size_t>(R)] += dt;
          ++steps_by_rows[static_cast<size_t>(R)];
          ++steps;
          dec_tokens += R;
          const auto now = Clock::now();
          for (int r = 0; r < R; ++r) {
            User &u = *dec[static_cast<size_t>(r)];
            const GenReq &req = reqs[static_cast<size_t>(u.req)];
            int nf = 0;
            if (pick) {
              u.tok = pk.tok.at(static_cast<size_t>(r));
              nf = pk.nf.at(static_cast<size_t>(r));
            } else {
              const size_t V = static_cast<size_t>(mcfg.vocab);
              std::vector<float> row(lg.begin() + static_cast<long>(static_cast<size_t>(r) * V), lg.begin() + static_cast<long>(static_cast<size_t>(r + 1) * V));
              const auto sr = c673::sample_next_token(row, req.temperature, req.top_p, u.rng, req.top_k);
              u.tok = sr.token;
              nf = sr.nonfinite;
            }
            u.worst_gap_s = std::max(u.worst_gap_s, std::chrono::duration<double>(now - u.t_last).count());
            u.t_last = now;
            u.out.nonfinite += nf;
            u.out.output_ids.push_back(u.tok);
            if (req.emit) req.emit(u.tok);
            if (is_stop(u.tok, req.stop_ids)) finish(u, "eos");
            else if (static_cast<int>(u.out.output_ids.size()) >= req.max_tokens) finish(u, "length");
          }
        }
        for (auto &u : live)  // g_stop: hand back what the users have
          if (!u->done) finish(*u, "stopped");
        std::printf("c764 multi-user batch: %lld decode steps (stamp table below when XEN_DS41_TP4_STAMP=1: per-phase ms per multi-user step)\n", static_cast<long long>(steps));
        std::fflush(stdout);
        for (auto &s : S) s->fwd->stamp_report(s->index);
        const double wall = since(t_all);
        J::Value resp = J::Value::object();
        resp.set("ok", J::Value::boolean(true));
        resp.set("mode", J::Value::string("tp4_multi"));
        resp.set("concurrency", J::Value::integer(B));
        resp.set("slots", J::Value::integer(NSLOT));
        resp.set("prefill_first", J::Value::boolean(prefill_first));
        resp.set("wall_s", J::Value::real(wall));
        resp.set("prefill_wall_s", J::Value::real(t_pf_chunks));
        resp.set("batch_decode_wall_s", J::Value::real(t_dec_steps));
        resp.set("decode_steps", J::Value::integer(steps));
        resp.set("total_decode_tokens", J::Value::integer(dec_tokens));
        resp.set("aggregate_tok_s", J::Value::real(t_dec_steps > 0.0 ? static_cast<double>(dec_tokens) / t_dec_steps : 0.0));
        const double tf = t_by_rows[static_cast<size_t>(full_rows)];
        const int64_t sf = steps_by_rows[static_cast<size_t>(full_rows)];
        resp.set("all_decoding_rows", J::Value::integer(full_rows));
        resp.set("all_decoding_steps", J::Value::integer(sf));
        resp.set("all_decoding_ms_per_step", J::Value::real(sf > 0 ? 1e3 * tf / static_cast<double>(sf) : 0.0));
        resp.set("all_decoding_tok_s", J::Value::real(tf > 0.0 ? static_cast<double>(sf) * full_rows / tf : 0.0));
        J::Value byr = J::Value::array();
        double sum_user_tps = 0.0;
        int nusers = 0;
        for (int r = 1; r <= NSLOT; ++r) {
          if (steps_by_rows[static_cast<size_t>(r)] == 0) continue;
          J::Value e = J::Value::object();
          e.set("rows", J::Value::integer(r));
          e.set("steps", J::Value::integer(steps_by_rows[static_cast<size_t>(r)]));
          e.set("ms_per_step", J::Value::real(1e3 * t_by_rows[static_cast<size_t>(r)] / static_cast<double>(steps_by_rows[static_cast<size_t>(r)])));
          e.set("tok_s", J::Value::real(static_cast<double>(steps_by_rows[static_cast<size_t>(r)]) * r / t_by_rows[static_cast<size_t>(r)]));
          byr.push(std::move(e));
        }
        resp.set("by_rows", std::move(byr));
        J::Value rarr = J::Value::array();
        for (const auto &o : outs) {
          const int dn = o.output_ids.size() > 1 ? static_cast<int>(o.output_ids.size()) - 1 : 0;
          if (dn > 0 && o.decode_s > 0.0) sum_user_tps += dn / o.decode_s, ++nusers;
          rarr.push(gen_out_to_json(o));
        }
        resp.set("mean_per_user_tok_s", J::Value::real(nusers > 0 ? sum_user_tps / nusers : 0.0));
        resp.set("results", std::move(rarr));
        resp.set("mem", mem_snapshot_json(S));
        return resp;
      };

      // ---- c764 step bridge: B-Line's BatchEngine (core::RemoteStepModel) owns the slots and calls these one at a time (/v1/sm/*) ----------
      // begin = a fresh slot (all four stages' SeqState + its own Engram history); prefill = tp4_call on that slot (the single-user prompt
      // call, any n <= max_rows); step = tp4_multi_call (Forward::run_multi_tp4: one row per slot, one TP4 step). Logits come back whole
      // (no head pick): the protocol picks the greedy id on the host and keeps the rows for a sampled request. TP4 only. Do not mix with
      // /v1/generate on the same server (that path uses slot 0 too).
      struct FnStepEngine final : c764::StepEngine {
        int ns = 0, mr = 0, pc = 0;
        int64_t cap = 0, V = 0;
        std::function<int64_t(int)> pos_fn;
        std::function<void(int)> begin_fn;
        std::function<void(int, const int32_t *, int, std::vector<float> &)> prefill_fn;
        std::function<void(int, const int32_t *, int, const int32_t *, int, std::vector<c764::LpRow> &, int32_t &, std::vector<float> &, int &)> lp_fn;
        std::function<void(const std::vector<int> &, const std::vector<int32_t> &, std::vector<float> &)> step_fn;
        int snap_cap = 0;  // c809
        std::function<int(int)> snap_save_fn;
        std::function<void(int, int)> snap_restore_fn;
        std::function<void(int, int, int)> snap_fork_fn;
        std::function<void(int)> snap_free_fn;
        int snap_capacity() const override { return snap_cap; }
        int snap_save(int slot) override { return snap_save_fn(slot); }
        void snap_restore(int slot, int id) override { snap_restore_fn(slot, id); }
        void snap_fork(int dst, int src, int id) override { snap_fork_fn(dst, src, id); }
        void snap_free(int id) override { snap_free_fn(id); }
        int slots() const override { return ns; }
        int64_t capacity() const override { return cap; }
        int64_t vocab() const override { return V; }
        int max_rows() const override { return mr; }
        int prefill_chunk() const override { return pc; }
        int64_t position(int slot) const override { return pos_fn(slot); }
        void begin(int slot) override { begin_fn(slot); }
        void prefill(int slot, const int32_t *ids, int n, std::vector<float> &last) override { prefill_fn(slot, ids, n, last); }
        bool prompt_logprobs() const override { return true; }  // c836
        void prefill_lp(int slot, const int32_t *ids, int n, const int32_t *targets, int top_n, std::vector<c764::LpRow> &rows, int32_t &pick,
                        std::vector<float> &last, int &nonfinite) override {
          lp_fn(slot, ids, n, targets, top_n, rows, pick, last, nonfinite);
        }
        void step(const std::vector<int> &sl, const std::vector<int32_t> &ids, std::vector<float> &out) override { step_fn(sl, ids, out); }
      };
      std::vector<std::unique_ptr<E::HashState>> sm_hs(static_cast<size_t>(cfg_cli.slots));
      FnStepEngine sm_engine;
      sm_engine.ns = cfg_cli.slots;
      sm_engine.mr = std::min({cfg_cli.slots, cfg_cli.max_rows, static_cast<int>(ld::SeqState::kMaxVerify)});
      sm_engine.pc = cfg_cli.max_rows;
      sm_engine.cap = cfg_cli.max_ctx;
      sm_engine.V = mcfg.vocab;
      sm_engine.pos_fn = [&](int slot) -> int64_t { return S[0]->sts.at(static_cast<size_t>(slot))->pos; };
      sm_engine.begin_fn = [&](int slot) {
        if (tp4_ex) tp4_ex->begin_request();
        if (slot == 0) pfx.ok = false;  // c809: the single path's session lives on slot 0 (its marks); another slot's sequence never writes slot 0's pool rows or rings
        for (auto &s : S) {
          s->sts.at(static_cast<size_t>(slot))->reset(s->dev->compute());
          s->fwd->set_tap(nullptr);
          s->fwd->set_profile(nullptr);
          if (mtp_enabled) s->fwd->mtp_tap(false);
        }
        sm_hs[static_cast<size_t>(slot)] = std::make_unique<E::HashState>(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map);
        sm_hs[static_cast<size_t>(slot)]->reset();
      };
      sm_engine.prefill_fn = [&](int slot, const int32_t *ids, int n, std::vector<float> &last) {
        E::HashState *hs = sm_hs.at(static_cast<size_t>(slot)).get();
        if (!hs) throw std::runtime_error("step bridge: prefill on slot " + std::to_string(slot) + " before begin");
        if (slot == 0) pfx.ok = false;  // c809
        c749_mask = 0;
        hs->push_tokens(ids, n);
        last = tp4_call(ids, n, *hs, nullptr, false, false, 0, nullptr, slot);
        if (tp4_ex) tp4_ex->check_peer();
      };
      // c836: prompt logprobs for the step bridge. One call reads n prompt rows in chunks of kMaxVerify (16) rows, the most the
      // Forward logits scratch holds (max(o.head_rows, kMaxVerify)); each chunk asks the head for every row's logits (head_rows = nk)
      // and the top-k logprobs are computed here over the whole vocab with c673::row_logprobs. The last row of the last chunk is
      // kept as the call's last logits (/v1/sm/prefill_logits) and its greedy pick is returned.
      sm_engine.lp_fn = [&](int slot, const int32_t *ids, int n, const int32_t *targets, int top_n, std::vector<c764::LpRow> &rows, int32_t &pick,
                            std::vector<float> &last, int &nonfinite) {
        E::HashState *hs = sm_hs.at(static_cast<size_t>(slot)).get();
        if (!hs) throw std::runtime_error("step bridge: prefill_lp on slot " + std::to_string(slot) + " before begin");
        if (slot == 0) pfx.ok = false;  // c809
        c749_mask = 0;
        const int V = mcfg.vocab;
        const int chunk = static_cast<int>(ld::SeqState::kMaxVerify);
        rows.clear();
        rows.reserve(static_cast<size_t>(n));
        last.clear();
        nonfinite = 0;
        pick = 0;
        for (int off = 0; off < n; off += chunk) {
          const int nk = std::min(chunk, n - off);
          hs->push_tokens(ids + off, nk);
          std::vector<float> lg = tp4_call(ids + off, nk, *hs, nullptr, false, false, nk, nullptr, slot);
          if (lg.size() != static_cast<size_t>(nk) * static_cast<size_t>(V))
            throw std::runtime_error("step bridge: prefill_lp: tp4_call returned " + std::to_string(lg.size()) + " logits, not " + std::to_string(nk) + " x " +
                                     std::to_string(V));
          for (int r = 0; r < nk; ++r) {
            const int32_t tg = targets ? targets[off + r] : -1;
            const c673::RowLp rl = c673::row_logprobs(lg.data() + static_cast<size_t>(r) * static_cast<size_t>(V), static_cast<size_t>(V), top_n, tg);
            c764::LpRow row;
            row.target = tg;
            row.logprob = rl.target_logprob;
            row.rank = rl.target_rank;
            row.top.reserve(rl.top.size());
            for (const auto &e : rl.top) row.top.emplace_back(e.id, e.logprob);
            rows.push_back(std::move(row));
            nonfinite += rl.nonfinite;
          }
          if (off + nk == n) {  // the last row of the whole call: kept for /v1/sm/prefill_logits and the greedy pick
            const float *row = lg.data() + static_cast<size_t>(nk - 1) * static_cast<size_t>(V);
            last.assign(row, row + V);
          }
        }
        if (!last.empty()) {
          int nf = 0;
          pick = c764::greedy_pick(last.data(), last.size(), nf);
        }
        if (tp4_ex) tp4_ex->check_peer();
      };
      sm_engine.step_fn = [&](const std::vector<int> &sl, const std::vector<int32_t> &ids, std::vector<float> &out) {
        std::vector<E::HashState *> hss(sl.size());
        for (size_t r = 0; r < sl.size(); ++r) {
          hss[r] = sm_hs.at(static_cast<size_t>(sl[r])).get();
          if (sl[r] == 0) pfx.ok = false;  // c809
          if (!hss[r]) throw std::runtime_error("step bridge: step on slot " + std::to_string(sl[r]) + " before begin");
          hss[r]->push_tokens(&ids[r], 1);
        }
        c749_mask = 0;
        out = tp4_multi_call(sl, ids, hss, nullptr);
        if (tp4_ex) tp4_ex->check_peer();
      };
      // c809 prefix cache for the step bridge (B-Line's BatchEngine decides what to cache and match; Qwen's StepModel snapshot contract): a snapshot = the slot's small state
      // (window rings + compressor carry, ~6 MiB over the 4 stages) + its position. The pool rows are append-only, so a slot restored to a snapshot's position needs only that state
      // (and its Engram history truncated to the position). snap_fork copies the pool rows below the position to another slot. XEN_DS41_SNAP_CAP = number of snapshots (default 0 = off).
      struct Snap {
        bool used = false;
        int64_t pos = 0;
        std::vector<std::vector<uint8_t>> blob;  // per stage
      };
      std::vector<Snap> snaps;
      {
        const int cap = env_or("XEN_DS41_SNAP_CAP").empty() ? 96 : std::max(0, std::atoi(env_or("XEN_DS41_SNAP_CAP").c_str()));  // c809: default 96 snapshots (~20 MiB each of host memory); 0 = no step-bridge prefix cache
        snaps.resize(static_cast<size_t>(cap));
        sm_engine.snap_cap = cap;
        if (cap > 0) std::printf("c809: step-bridge prefix cache on: %d snapshots of %.2f MiB (host memory)\n", cap,
                                 [&] { double b = 0; for (auto &st : S) b += static_cast<double>(st->sts[0]->small_bytes()); return b / 1048576.0; }());
      }
      sm_engine.snap_save_fn = [&](int slot) -> int {
        for (size_t i = 0; i < snaps.size(); ++i) {
          if (snaps[i].used) continue;
          Snap &sn = snaps[i];
          sn.blob.resize(S.size());
          for (size_t si = 0; si < S.size(); ++si) {
            auto &st = *S[si]->sts.at(static_cast<size_t>(slot));
            sn.blob[si].resize(static_cast<size_t>(st.small_bytes()));
            st.save_small(S[si]->dev->compute(), sn.blob[si].data());
          }
          sn.pos = S[0]->sts.at(static_cast<size_t>(slot))->pos;
          sn.used = true;
          return static_cast<int>(i);
        }
        return -1;
      };
      sm_engine.snap_restore_fn = [&](int slot, int id) {
        Snap &sn = snaps.at(static_cast<size_t>(id));
        if (!sn.used) throw std::runtime_error("snap_restore: snapshot " + std::to_string(id) + " is free");
        if (slot == 0) pfx.ok = false;  // c809
        E::HashState *hs = sm_hs.at(static_cast<size_t>(slot)).get();
        if (!hs || hs->size() < sn.pos) throw std::runtime_error("snap_restore: the slot's history is shorter than the snapshot");
        for (size_t si = 0; si < S.size(); ++si) {
          auto &st = *S[si]->sts.at(static_cast<size_t>(slot));
          st.load_small(S[si]->dev->compute(), sn.blob[si].data());
          st.pos = sn.pos;
        }
        hs->truncate(sn.pos);
      };
      sm_engine.snap_fork_fn = [&](int dst, int src, int id) {
        Snap &sn = snaps.at(static_cast<size_t>(id));
        if (!sn.used) throw std::runtime_error("snap_fork: snapshot " + std::to_string(id) + " is free");
        if (dst == 0) pfx.ok = false;  // c809
        E::HashState *hsrc = sm_hs.at(static_cast<size_t>(src)).get();
        if (!hsrc || hsrc->size() < sn.pos) throw std::runtime_error("snap_fork: the source's history is shorter than the snapshot");
        for (size_t si = 0; si < S.size(); ++si) {
          auto &dd = *S[si]->sts.at(static_cast<size_t>(dst));
          dd.copy_pool_rows(S[si]->dev->compute(), *S[si]->sts.at(static_cast<size_t>(src)), sn.pos);
          dd.load_small(S[si]->dev->compute(), sn.blob[si].data());
          dd.pos = sn.pos;
        }
        sm_hs[static_cast<size_t>(dst)] = std::make_unique<E::HashState>(*hsrc);
        sm_hs[static_cast<size_t>(dst)]->truncate(sn.pos);
      };
      sm_engine.snap_free_fn = [&](int id) {
        Snap &sn = snaps.at(static_cast<size_t>(id));
        sn.used = false;
        sn.blob.clear();
        sn.blob.shrink_to_fit();
      };
      c764::StepServer sm_server(sm_engine);

      // ---- Bind loopback HTTP server 127.0.0.1:<port> ----------------------------------------------------------
      const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
      if (srv < 0) throw std::runtime_error("socket() failed");
      int one = 1;
      ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(static_cast<uint16_t>(cfg_cli.port));
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof addr) < 0) {
        ::close(srv);
        throw std::runtime_error("bind(127.0.0.1:" + std::to_string(cfg_cli.port) + ") failed");
      }
      if (::listen(srv, 16) < 0) {
        ::close(srv);
        throw std::runtime_error("listen() failed");
      }

      std::printf("READY listening on 127.0.0.1:%d (pid=%d, stages=%d, slots=%d, ctx=%lld, max_rows=%d)\n",
                  cfg_cli.port, static_cast<int>(::getpid()), cfg_cli.stages, cfg_cli.slots,
                  static_cast<long long>(cfg_cli.max_ctx), cfg_cli.max_rows);
      std::fflush(stdout);

      while (!g_stop) {
        pollfd pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0) continue;
        const int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        struct FdCloser { int fd; ~FdCloser() { if (fd >= 0) ::close(fd); } } closer{cli};

        timeval tv{};
        tv.tv_sec = 30;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);

        std::string raw;
        c673::HttpRequest req;
        int parse_rc = 0;
        char buf[16384];
        while (parse_rc == 0 && !g_stop) {
          const ssize_t n = ::recv(cli, buf, sizeof buf, 0);
          if (n <= 0) { parse_rc = -1; break; }
          raw.append(buf, static_cast<size_t>(n));
          parse_rc = c673::parse_http_request(raw, req);
        }
        if (parse_rc != 1) {
          send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"bad http request\"}"));
          continue;
        }

        try {
          if (c764::StepServer::is_route(req.path)) {  // c764 step bridge
            int st = 200;
            std::string ctype, body;
            if (!use_tp4) {
              st = 400;
              body = "{\"ok\":false,\"error\":\"the step bridge needs XEN_DS41_TP4=1\"}";
              ctype = "application/json";
            } else {
              sm_server.handle(req.method, req.path, req.body, st, ctype, body);
            }
            const char *stxt = st == 200 ? "OK" : st == 400 ? "Bad Request" : st == 404 ? "Not Found" : st == 405 ? "Method Not Allowed" : "Internal Server Error";
            if (st == 500) std::fprintf(stderr, "[error] %s: %s\n", req.path.c_str(), body.c_str());
            send_all(cli, "HTTP/1.1 " + std::to_string(st) + " " + stxt + "\r\nContent-Type: " + ctype + "\r\nContent-Length: " + std::to_string(body.size()) +
                              "\r\nConnection: close\r\n\r\n" + body);
          } else if (req.method == "GET" && req.path == "/health") {
            J::Value h = J::Value::object();
            h.set("ok", J::Value::boolean(true));
            h.set("loaded", J::Value::boolean(true));
            h.set("pid", J::Value::integer(::getpid()));
            h.set("load_s", J::Value::real(load_s));
            h.set("uptime_s", J::Value::real(since(t_boot)));
            h.set("stages", J::Value::integer(cfg_cli.stages));
            h.set("slots", J::Value::integer(cfg_cli.slots));
            h.set("max_ctx", J::Value::integer(cfg_cli.max_ctx));
            h.set("max_rows", J::Value::integer(cfg_cli.max_rows));
            h.set("cpu_experts", J::Value::string(cpu ? "avx2" : "off"));
            h.set("cpu_threads", J::Value::integer(cpu ? cpu->threads() : 0));
            h.set("mtp_k", J::Value::integer(mtp_k));
            h.set("mtp_enabled", J::Value::boolean(mtp_enabled));
            h.set("constraints", J::Value::boolean(wire_cs != nullptr));  // c762: B-Line sends constrained requests only when true
            h.set("prompt_logprobs", J::Value::boolean(true));  // c836: the step bridge can return prompt_logprobs (top-k logprobs of every prompt row)
            J::Value st_arr = J::Value::array();
            for (const auto &s : S) {
              J::Value o = J::Value::object();
              o.set("stage", J::Value::integer(s->index));
              o.set("bdf", J::Value::string(s->bdf));
              o.set("layers", J::Value::string(std::to_string(s->layers.front()) + "-" + std::to_string(s->layers.back())));
              o.set("trunk_gib", J::Value::real(s->trunk_gib));
              o.set("scratch_gib", J::Value::real(s->scratch_gib));
              o.set("seq_total_gib", J::Value::real(s->seq_total_gib));
              o.set("slab_slots", J::Value::integer(s->slab_slots));
              o.set("slab_gib", J::Value::real(s->slab_gib));
              o.set("vram_live_gib", J::Value::real(s->live_gib));
              o.set("vram_budget_gib", J::Value::real(cfg_cli.card_gib));
              o.set("layers_on_card", J::Value::integer(s->iq.layers_dev));
              o.set("layers_spilled_to_host", J::Value::integer(s->iq.layers_host));
              o.set("pool_cap_gib", J::Value::real(s->pool_cap_gib));
              o.set("resident_experts", J::Value::integer(s->slab_slots));
              o.set("pooled_experts", J::Value::integer(0));
              st_arr.push(std::move(o));
            }
            h.set("stage_info", std::move(st_arr));
            h.set("cumulative_stats", stats_to_json(sum_stats(S)));
            h.set("mem", mem_snapshot_json(S));
            send_all(cli, c673::build_http_response(200, "OK", J::dump(h)));
          } else if (req.method == "POST" && req.path == "/v1/shutdown") {
            std::printf("[req] /v1/shutdown: stopping\n");  // c764
            std::fflush(stdout);
            g_stop = true;
            send_all(cli, c673::build_http_response(200, "OK", "{\"ok\":true,\"stopping\":true}"));
            break;
          } else if (req.method == "POST" && req.path == "/v1/generate") {
            J::Value body;
            std::string jerr;
            if (!J::parse(req.body, body, &jerr)) {
              send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"invalid json\"}"));
              continue;
            }
            GenReq greq;
            bool gen_ok = parse_gen_req(body, greq, jerr, cfg_cli.max_ctx, static_cast<int>(cfg_cli.max_ctx));
            if (const J::Value *cv = body.get("constraint"); gen_ok && cv && !cv->is_null()) {  // c762: compiled here, cached by its text
              const J::Value *wv = cv->is_object() ? cv->get("vocab") : nullptr;
              if (!wire_cs) jerr = "this engine has no tokenizer (--tokenizer / tokenizer.json in --model) or XEN_DS41_CONSTRAINTS=0: constrained requests are off", gen_ok = false;
              else if (!cv->is_object()) jerr = "constraint: expected a JSON object (the wire form B-Line sends)", gen_ok = false;
              else if (!wv || !wv->is_int() || static_cast<int64_t>(wv->num) != static_cast<int64_t>(mcfg.vocab))
                jerr = "constraint: its vocabulary size is not the model's (" + std::to_string(static_cast<long long>(mcfg.vocab)) + ")", gen_ok = false;
              else if (!(greq.constraint = wire_cs->get(*cv, jerr))) gen_ok = false;
            }
            if (!gen_ok) {
              J::Value er = J::Value::object();
              er.set("ok", J::Value::boolean(false));
              er.set("error", J::Value::string(jerr));
              send_all(cli, c673::build_http_response(400, "Bad Request", J::dump(er)));
              continue;
            }
            std::printf("[req] /v1/generate id=%s prompt=%zu max_tok=%d temp=%.2f top_p=%.2f%s\n",
                        greq.id.c_str(), greq.prompt_ids.size(), greq.max_tokens, greq.temperature, greq.top_p, greq.constraint ? " constrained" : "");
            std::fflush(stdout);
            // c681: "stream": true answers application/x-ndjson, one {"ids":[t]} line per token as it is picked, then one last line {"done":true,...} (the usual
            // document without output_ids); without it the reply is the one JSON document as before. A client that went away only makes the sends fail (MSG_NOSIGNAL).
            const J::Value *stv = body.get("stream");
            const bool stream = stv && stv->is_bool() && stv->b;
            if (stream) {
              send_all(cli, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n");
              greq.emit = [&cli](int32_t t) { send_all(cli, "{\"ids\":[" + std::to_string(t) + "]}\n"); };
            }
            const GenOut gout = use_tp4 ? run_single_tp4(greq) : run_single(greq);
            J::Value resp = gen_out_to_json(gout);
            resp.set("ok", J::Value::boolean(true));
            resp.set("mem", mem_snapshot_json(S));
            if (ecache) {  // c761
              const auto es = ecache->stats();
              J::Value ej = J::Value::object();
              ej.set("lookups", J::Value::integer(static_cast<int64_t>(es.lookups)));
              ej.set("hits", J::Value::integer(static_cast<int64_t>(es.hits)));
              ej.set("waits", J::Value::integer(static_cast<int64_t>(es.waits)));
              ej.set("misses", J::Value::integer(static_cast<int64_t>(es.misses)));
              ej.set("disk_rows", J::Value::integer(static_cast<int64_t>(es.disk_reads)));
              ej.set("evictions", J::Value::integer(static_cast<int64_t>(es.evictions)));
              ej.set("gathers", J::Value::integer(static_cast<int64_t>(es.gathers)));
              ej.set("gather_ms_mean", J::Value::real(es.gather_ms));
              ej.set("gather_ms_max", J::Value::real(es.max_gather_ms));
              resp.set("engram_cache", std::move(ej));
            }
            std::printf("[done] id=%s pf=%d tok (%.2fs = %.1f tok/s) dec=%d tok (%.2fs = %.2f tok/s) hit=%.1f%% fin=%s\n",
                        gout.id.c_str(), gout.prompt_tokens, gout.prefill_s,
                        gout.prefill_s > 0 ? gout.prompt_tokens / gout.prefill_s : 0.0,
                        gout.output_ids.size() > 1 ? static_cast<int>(gout.output_ids.size()) - 1 : 0,
                        gout.decode_s,
                        (gout.output_ids.size() > 1 && gout.decode_s > 0) ? (gout.output_ids.size() - 1) / gout.decode_s : 0.0,
                        (gout.decode_stats.vram_hits + gout.decode_stats.slab_fills + gout.decode_stats.cpu_misses) > 0
                            ? 100.0 * gout.decode_stats.vram_hits / (gout.decode_stats.vram_hits + gout.decode_stats.slab_fills + gout.decode_stats.cpu_misses)
                            : 0.0,
                        gout.finish_reason.c_str());
            if (ecache) std::printf("engram cache: %s\n", ecache->stats_line().c_str());  // c761 (cumulative since start)
            std::fflush(stdout);
            if (stream) {
              resp.erase("output_ids");
              resp.set("done", J::Value::boolean(true));
              send_all(cli, J::dump(resp) + "\n");
            } else {
              send_all(cli, c673::build_http_response(200, "OK", J::dump(resp)));
            }
          } else if (req.method == "POST" && req.path == "/v1/generate_batch") {
            J::Value body;
            std::string jerr;
            if (!J::parse(req.body, body, &jerr) || !body.is_object()) {
              send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"invalid json\"}"));
              continue;
            }
            const J::Value *rarr = body.get_array("requests");
            // c764: "tp4_multi": true (or XEN_DS41_TP4_MULTI=1 as the default) batches the users' decode rows into one TP4 step (run_batch_tp4_multi);
            // false keeps the serialized path. "prefill_first": true reads every admitted prompt before the first decode step.
            bool tp4_multi = use_tp4 && env_or("XEN_DS41_TP4_MULTI") == "1";
            if (const J::Value *mv = body.get("tp4_multi"); mv && mv->is_bool()) tp4_multi = use_tp4 && mv->b;
            const J::Value *pfv = body.get("prefill_first");
            const bool prefill_first = pfv && pfv->is_bool() && pfv->b;
            const int max_reqs = tp4_multi ? 64 : cfg_cli.slots;  // tp4_multi admits waiting requests as slots free
            if (!rarr || rarr->arr.empty() || static_cast<int>(rarr->arr.size()) > max_reqs) {
              send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"requests count must be 1..slots (1..64 with tp4_multi)\"}"));
              continue;
            }
            std::vector<GenReq> greqs;
            greqs.reserve(rarr->arr.size());
            bool ok_req = true;
            for (const J::Value &it : rarr->arr) {
              GenReq gr;
              if (!parse_gen_req(it, gr, jerr, cfg_cli.max_ctx, static_cast<int>(cfg_cli.max_ctx))) {
                ok_req = false;
                break;
              }
              if (const J::Value *cv = it.get("constraint"); cv && !cv->is_null()) {  // c762: constraints are applied on /v1/generate only
                jerr = "constraint: not supported on /v1/generate_batch (use /v1/generate)";
                ok_req = false;
                break;
              }
              greqs.push_back(std::move(gr));
            }
            if (!ok_req) {
              J::Value er = J::Value::object();
              er.set("ok", J::Value::boolean(false));
              er.set("error", J::Value::string(jerr));
              send_all(cli, c673::build_http_response(400, "Bad Request", J::dump(er)));
              continue;
            }
            std::printf("[req] /v1/generate_batch concurrency=%zu\n", greqs.size());
            std::fflush(stdout);
            J::Value resp = use_tp4 ? (tp4_multi ? run_batch_tp4_multi(greqs, prefill_first) : run_batch_tp4(greqs)) : run_batch(greqs);
            std::printf("[done] batch concurrency=%zu agg=%.2f tok/s per_user=%.2f tok/s wall=%.2fs\n",
                        greqs.size(), resp.get("aggregate_tok_s")->num, resp.get("mean_per_user_tok_s")->num,
                        resp.get("batch_decode_wall_s")->num);
            std::fflush(stdout);
            send_all(cli, c673::build_http_response(200, "OK", J::dump(resp)));
          } else {
            send_all(cli, c673::build_http_response(404, "Not Found", "{\"ok\":false,\"error\":\"unknown route\"}"));
          }
        } catch (const std::exception &ex) {
          std::fprintf(stderr, "[error] request %s failed: %s\n", req.path.c_str(), ex.what());
          J::Value er = J::Value::object();
          er.set("ok", J::Value::boolean(false));
          er.set("error", J::Value::string(ex.what()));
          send_all(cli, c673::build_http_response(500, "Internal Server Error", J::dump(er)));
        }
      }

      print_stop_sender();  // c764
      ::close(srv);
      for (auto &s : S) s->dev->compute().wait();
    } catch (const ld::InPlaceForbidden &e) {
      std::fprintf(stderr, "xenithium-ds41-1214: exit 4 InPlaceForbidden: %s\n", e.what());
      exit_code = 4;
    } catch (const ld::PoolFull &e) {
      std::fprintf(stderr, "xenithium-ds41-1214: exit 4 PoolFull: %s\n", e.what());
      exit_code = 4;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "xenithium-ds41-1214: exit 5 error: %s\n", e.what());
      exit_code = 5;
    }

    for (auto &s : S) {
      try { s->dev->compute().wait(); } catch (...) {}
      try { s->dev->sycl_copy().wait(); } catch (...) {}
    }
    for (auto &s : S) {
      s->sts.clear();
      s->fwd.reset();
      s->mtpw = ld::MtpWeights();  // c742
      s->src.reset();
      s->cache.reset();
      s->pool.reset();
      for (void *p : s->iq.owned) s->budget->release(p);
      s->iq.owned.clear();
      for (auto &pr : s->iq.owned_by) if (pr.second) pr.second->release(pr.first);
      s->iq.owned_by.clear();
      s->mw = ld::ModelWeights();
      leaked += s->budget->live();
    }
  }

  for (xenithium::Device &d : devs) {
    try { d.compute().wait(); } catch (...) {}
    try { d.sycl_copy().wait(); } catch (...) {}
  }
  if (!cfg_cli.pid_file.empty()) {
    std::error_code ec;
    fs::remove(cfg_cli.pid_file, ec);
  }
  std::printf("EXIT clean: queues drained, buffers freed (live after free: %llu bytes%s), uptime %.1f s, rc=%d\n",
              static_cast<unsigned long long>(leaked), leaked ? " LEAK" : "", since(t_boot), exit_code);
  std::fflush(stdout);
  return exit_code;
}
