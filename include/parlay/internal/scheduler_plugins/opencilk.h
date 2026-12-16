#ifndef PARLAY_INTERNAL_SCHEDULER_PLUGINS_OPENCILK_H_
#define PARLAY_INTERNAL_SCHEDULER_PLUGINS_OPENCILK_H_

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <chrono>
#include <type_traits>

#include <cilk/cilk.h>
#include <cilk/cilk_api.h>

namespace parlay {

// IWYU pragma: private, include "../../parallel.h"

inline size_t num_workers() { return __cilkrts_get_nworkers(); }

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

inline size_t worker_id() { return __cilkrts_get_worker_number(); }

#pragma clang diagnostic pop

template <typename Lf, typename Rf>
inline void par_do(Lf&& left, Rf&& right, bool) {
  static_assert(std::is_invocable_v<Lf&&>);
  static_assert(std::is_invocable_v<Rf&&>);
  cilk_spawn std::forward<Rf>(right)();
  std::forward<Lf>(left)();
  cilk_sync;
}

// Benchmarking fork (pbbsbench-always-cilk-for 4567737, extended for the default-settings runs, Dec 2026). The
// parallel_for policy is chosen at compile time:
//
//   (default, neither macro) every parallel_for is a cilk_for; the caller's granularity is ignored, so the runtime
//       grainsize (CILK_GRAINSIZE) and the compile-time coarsening factor apply to all loops. This is 4567737 exactly.
//
//   PARLAY_CILK_PASS_GRAIN  compile-time granularity parallel_for<Grain>(...), Grain != 0: a cilk_for with
//       '#pragma cilk grainsize(Grain)' (the compiler's strip-mining / grainsize). Otherwise the run-time
//       granularity: 0: a plain cilk_for (as above: the compiler may coarsen it, the runtime picks
//       the grainsize). granularity g > 0: g goes to the runtime as the loop's grainsize, by calling the cilk_for ABI
//       entry point __cilkrts_cilk_for_64 directly, the call the compiler emits for a cilk_for (a cilk_for cannot
//       take a run-time grainsize: '#pragma cilk grainsize(g)' and '= g' need an integral constant expression, checked
//       before inlining). No compile-time coarsening for those loops; the runtime's chunk is g (LF) or g/2..g (DC).
//       Ranges of at most g iterations run serially, as in the stock plugin.
//
//   PARLAY_CILK_PARLAY_FOR  Parlay's own parallel_for (parallel.h + fork_join_scheduler::parfor in scheduler.h) on the
//       Cilk scheduler: granularity 0 is measured (get_granularity: run 1, 2, 4, ... iterations serially until one
//       batch takes >= 1 us, at least n / (128 P) iterations), then a divide-and-conquer recursion split at 9/16 with
//       par_do = cilk_spawn, serial below the granularity. No cilk_for.

#if defined(PARLAY_CILK_PASS_GRAIN) && defined(PARLAY_CILK_PARLAY_FOR)
#error "PARLAY_CILK_PASS_GRAIN and PARLAY_CILK_PARLAY_FOR are exclusive"
#endif

#if defined(PARLAY_CILK_PASS_GRAIN)
}  // namespace parlay
extern "C" void __cilkrts_cilk_for_64(void (*body)(void *, uint64_t, uint64_t), void *data, uint64_t count,
                                      unsigned int grain);
namespace parlay {
namespace internal {
template <typename F>
struct cilk_for_pass_ctx { size_t start; F* f; };
template <typename F>
void cilk_for_pass_body(void* data, uint64_t lo, uint64_t hi) {
  auto* c = static_cast<cilk_for_pass_ctx<F>*>(data);
  for (uint64_t i = lo; i < hi; i++) (*c->f)(c->start + i);
}
// the cilk_for ABI call the compiler emits for a cilk_for, with grainsize g (end > start)
template <typename F>
inline void cilk_for_runtime(size_t start, size_t end, F& f, unsigned int g) {
  cilk_for_pass_ctx<F> ctx{start, &f};
  __cilkrts_cilk_for_64(&cilk_for_pass_body<F>, &ctx, end - start, g);
}
}  // namespace internal

template <long Grain, typename F>
inline void parallel_for(size_t start, size_t end, F&& f, long granularity, bool) {
  static_assert(std::is_invocable_v<F&, size_t>);
  static_assert(Grain >= 0);
  if constexpr (Grain == 1) {
    // Not '#pragma cilk grainsize(Grain)': clang's template instantiation turns a loop hint with value 0 or 1 into
    // 'unroll disable' (TreeTransform of LoopHintAttr, SemaTemplateInstantiate.cpp), dropping the grainsize. And
    // not a literal '#pragma cilk grainsize(1)' cilk_for either: with -cilk-use-runtime-cilkfor that miscompiles
    // sliced_for (segfault in parlay::tokens, both runtimes). Grainsize 1 means no strip-mining and a runtime
    // grain of 1, which is this call.
    if (end > start) internal::cilk_for_runtime(start, end, f, 1u);
  } else if constexpr (Grain != 0) {
    #pragma cilk grainsize(Grain)
    cilk_for (size_t i=start; i<end; i++) f(i);
  } else if (granularity == 0) {
    cilk_for (size_t i=start; i<end; i++) f(i);
  } else if (end <= start) {
    return;
  } else if ((end - start) <= static_cast<size_t>(granularity)) {
    for (size_t i=start; i < end; i++) f(i);
  } else {
    internal::cilk_for_runtime(start, end, f,
                               static_cast<unsigned int>(std::min<unsigned long>(granularity, 0xffffffffUL)));
  }
}

#elif defined(PARLAY_CILK_PARLAY_FOR)
namespace internal {
template <typename F>
size_t cilk_parlay_get_granularity(size_t start, size_t end, F& f) {   // scheduler.h get_granularity
  size_t done = 0;
  size_t sz = 1;
  unsigned long long int ticks = 0;
  do {
    sz = std::min(sz, end - (start + done));
    auto tstart = std::chrono::steady_clock::now();
    for (size_t i = 0; i < sz; i++) f(start + done + i);
    auto tstop = std::chrono::steady_clock::now();
    ticks = static_cast<unsigned long long int>(std::chrono::duration_cast<
              std::chrono::nanoseconds>(tstop - tstart).count());
    done += sz;
    sz *= 2;
  } while (ticks < 1000 && done < (end - start));
  return done;
}
template <typename F>
void cilk_parlay_parfor_(size_t start, size_t end, F& f, size_t granularity) {   // scheduler.h parfor_
  if ((end - start) <= granularity)
    for (size_t i = start; i < end; i++) f(i);
  else {
    size_t n = end - start;
    size_t mid = (start + (9 * (n + 1)) / 16);
    cilk_spawn cilk_parlay_parfor_(start, mid, f, granularity);
    cilk_parlay_parfor_(mid, end, f, granularity);
    cilk_sync;
  }
}
}  // namespace internal

template <long Grain, typename F>
inline void parallel_for(size_t start, size_t end, F&& f, long granularity, bool) {   // parallel.h parallel_for
  static_assert(std::is_invocable_v<F&, size_t>);
  if constexpr (Grain != 0) granularity = Grain;
  if (start + 1 == end) {
    f(start);
  } else if ((end - start) <= static_cast<size_t>(granularity)) {
    for (size_t i = start; i < end; i++) f(i);
  } else if (end > start) {
    size_t g = static_cast<size_t>(granularity);
    if (g == 0) {                                                                        // scheduler.h parfor
      size_t done = internal::cilk_parlay_get_granularity(start, end, f);
      g = std::max(done, (end - start) / static_cast<size_t>(128 * num_workers()));
      start += done;
    }
    if (start < end) internal::cilk_parlay_parfor_(start, end, f, g);
  }
}

#else
template <long, typename F>
inline void parallel_for(size_t start, size_t end, F&& f, long, bool) {
  static_assert(std::is_invocable_v<F&, size_t>);
  cilk_for (size_t i=start; i<end; i++) f(i);
}
#endif

template <typename... Fs>
void execute_with_scheduler(Fs...) {
  struct Illegal {};
  static_assert((std::is_same_v<Illegal, Fs> && ...), "parlay::execute_with_scheduler is only available in the Parlay scheduler and is not compatible with OpenCilk");
}

}  // namespace parlay

#endif  // PARLAY_INTERNAL_SCHEDULER_PLUGINS_OPENCILK_H_
