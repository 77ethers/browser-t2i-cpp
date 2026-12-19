#pragma once

#include "bt2i/types.hpp"

#if BT2I_NATIVE
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

namespace bt2i {

// Callback signature for parallel_for: runs indices [begin, end) on thread `tid`.
using TaskFn = void (*)(uint32_t tid, uint32_t begin, uint32_t end, void* ctx);

#if BT2I_WASM && defined(__wasm_atomics__)

// Freestanding Wasm32 lock-free barrier thread pool backed by SharedArrayBuffer
// and memory.atomic.wait32 / memory.atomic.notify.
// NOTE: Worker 0 is the Coordinator Worker (never the browser UI main thread,
// because browsers forbid Atomics.wait on the main thread).
struct ThreadPool {
    BT2I_ALIGN64 int32_t job_gen;
    BT2I_ALIGN64 int32_t done_count;
    BT2I_ALIGN64 int32_t stop_flag;
    BT2I_ALIGN64 int32_t active_threads; // Total threads including coordinator (1..MAX_THREADS)
    BT2I_ALIGN64 int32_t ready_workers;  // Number of spawned helper workers currently parked

    TaskFn   cur_fn;
    void*    cur_ctx;
    uint32_t cur_total;
    uint32_t cur_grain;
    uint32_t cur_chunks_per_worker;
    uint32_t cur_active;

    BT2I_ALIGN64 uint32_t next_item;

    void init(uint32_t num_threads) {
        if (num_threads < 1) num_threads = 1;
        if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
        __atomic_store_n(&job_gen, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&done_count, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&stop_flag, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&active_threads, static_cast<int32_t>(num_threads), __ATOMIC_RELEASE);
        __atomic_store_n(&ready_workers, 0, __ATOMIC_RELAXED);
        cur_fn = nullptr;
        cur_ctx = nullptr;
        cur_total = 0;
        cur_grain = 1;
        cur_active = 1;
    }

    void set_num_threads(uint32_t num_threads) {
        if (num_threads < 1) num_threads = 1;
        if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
        __atomic_store_n(&active_threads, static_cast<int32_t>(num_threads), __ATOMIC_RELEASE);
    }

    uint32_t num_threads() const {
        return static_cast<uint32_t>(__atomic_load_n(&active_threads, __ATOMIC_ACQUIRE));
    }

    uint32_t num_ready_workers() const {
        return static_cast<uint32_t>(__atomic_load_n(&ready_workers, __ATOMIC_ACQUIRE));
    }

    void request_stop() {
        __atomic_store_n(&stop_flag, 1, __ATOMIC_RELEASE);
        __atomic_add_fetch(&job_gen, 1, __ATOMIC_ACQ_REL);
        __builtin_wasm_memory_atomic_notify(&job_gen, MAX_THREADS);
    }

    BT2I_INLINE void exec_slice(uint32_t tid, uint32_t total, uint32_t nworkers, TaskFn fn, void* ctx) {
        if (tid >= nworkers) return;
        // Balanced contiguous partition for L1/L2 cache locality
        uint32_t base = total / nworkers;
        uint32_t rem  = total % nworkers;
        uint32_t begin = tid * base + (tid < rem ? tid : rem);
        uint32_t count = base + (tid < rem ? 1u : 0u);
        if (count > 0) {
            fn(tid, begin, begin + count, ctx);
        }
    }

    void worker_loop(uint32_t tid) {
        if (tid == 0 || tid >= MAX_THREADS) return;
        __atomic_add_fetch(&ready_workers, 1, __ATOMIC_RELEASE);
        __builtin_wasm_memory_atomic_notify(&ready_workers, 1);

        int32_t seen_gen = __atomic_load_n(&job_gen, __ATOMIC_ACQUIRE);
        while (true) {
            int32_t cur_gen = __atomic_load_n(&job_gen, __ATOMIC_ACQUIRE);
            while (cur_gen == seen_gen) {
                if (__atomic_load_n(&stop_flag, __ATOMIC_ACQUIRE) != 0) return;
                __builtin_wasm_memory_atomic_wait32(&job_gen, seen_gen, -1);
                cur_gen = __atomic_load_n(&job_gen, __ATOMIC_ACQUIRE);
            }
            seen_gen = cur_gen;
            if (__atomic_load_n(&stop_flag, __ATOMIC_ACQUIRE) != 0) return;

            uint32_t nworkers = cur_active;
            if (tid < nworkers && cur_fn) {
                exec_slice(tid, cur_total, nworkers, cur_fn, cur_ctx);
                int32_t done = __atomic_add_fetch(&done_count, 1, __ATOMIC_ACQ_REL);
                if (static_cast<uint32_t>(done) == nworkers) {
                    __builtin_wasm_memory_atomic_notify(&done_count, 1);
                }
            }
        }
    }

    void parallel_for(uint32_t total, uint32_t min_per_thread, TaskFn fn, void* ctx) {
        if (total == 0 || !fn) return;
        uint32_t avail = static_cast<uint32_t>(__atomic_load_n(&ready_workers, __ATOMIC_ACQUIRE)) + 1u;
        uint32_t req = num_threads();
        uint32_t nw = req < avail ? req : avail;
        uint32_t max_useful = (total + min_per_thread - 1u) / (min_per_thread ? min_per_thread : 1u);
        if (max_useful < 1) max_useful = 1;
        if (nw > max_useful) nw = max_useful;

        if (nw <= 1) {
            fn(0, 0, total, ctx);
            return;
        }

        cur_fn = fn;
        cur_ctx = ctx;
        cur_total = total;
        cur_active = nw;
        __atomic_store_n(&done_count, 0, __ATOMIC_RELEASE);

        // Publish job and wake ALL parked workers so tids 1..nw-1 never stay stranded
        __atomic_add_fetch(&job_gen, 1, __ATOMIC_ACQ_REL);
        __builtin_wasm_memory_atomic_notify(&job_gen, MAX_THREADS);

        // Coordinator executes slice 0
        exec_slice(0, total, nw, fn, ctx);
        int32_t done = __atomic_add_fetch(&done_count, 1, __ATOMIC_ACQ_REL);
        if (static_cast<uint32_t>(done) < nw) {
            // Brief spin to avoid futex syscall on short kernels, then atomic wait
            for (int spin = 0; spin < 2000; ++spin) {
                done = __atomic_load_n(&done_count, __ATOMIC_ACQUIRE);
                if (static_cast<uint32_t>(done) >= nw) break;
            }
            while (static_cast<uint32_t>(done) < nw) {
                __builtin_wasm_memory_atomic_wait32(&done_count, done, -1);
                done = __atomic_load_n(&done_count, __ATOMIC_ACQUIRE);
            }
        }
    }

    template <typename T> struct RemoveRef { using type = T; };
    template <typename T> struct RemoveRef<T&> { using type = T; };
    template <typename T> struct RemoveRef<T&&> { using type = T; };

    template <typename F>
    BT2I_INLINE void for_each(uint32_t total, uint32_t min_per_thread, F&& body) {
        using FnT = typename RemoveRef<F>::type;
        auto thunk = [](uint32_t tid, uint32_t b, uint32_t e, void* c) {
            (*static_cast<FnT*>(c))(tid, b, e);
        };
        parallel_for(total, min_per_thread, thunk, const_cast<FnT*>(&body));
    }
};

#elif BT2I_WASM

// Single-thread freestanding Wasm32 fallback (no atomics / SharedArrayBuffer required).
struct ThreadPool {
    void init(uint32_t) {}
    void set_num_threads(uint32_t) {}
    uint32_t num_threads() const { return 1u; }
    uint32_t num_ready_workers() const { return 0u; }
    void request_stop() {}
    void worker_loop(uint32_t) {}

    void parallel_for(uint32_t total, uint32_t, TaskFn fn, void* ctx) {
        if (total > 0 && fn) {
            fn(0, 0, total, ctx);
        }
    }

    template <typename T> struct RemoveRef { using type = T; };
    template <typename T> struct RemoveRef<T&> { using type = T; };
    template <typename T> struct RemoveRef<T&&> { using type = T; };

    template <typename F>
    BT2I_INLINE void for_each(uint32_t total, uint32_t min_per_thread, F&& body) {
        using FnT = typename RemoveRef<F>::type;
        auto thunk = [](uint32_t tid, uint32_t b, uint32_t e, void* c) {
            (*static_cast<FnT*>(c))(tid, b, e);
        };
        parallel_for(total, min_per_thread, thunk, const_cast<FnT*>(&body));
    }
};

#else // BT2I_NATIVE

struct ThreadPool {
    std::atomic<uint64_t> job_gen{0};
    std::atomic<uint32_t> done_count{0};
    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> active_threads{1};
    uint32_t spawned = 0;
    std::thread workers[MAX_THREADS];
    std::mutex mtx;
    std::condition_variable cv_job;
    std::condition_variable cv_done;

    TaskFn cur_fn = nullptr;
    void* cur_ctx = nullptr;
    uint32_t cur_total = 0;
    uint32_t cur_active = 1;

    ~ThreadPool() { shutdown(); }

    void init(uint32_t num_threads) {
        shutdown();
        if (num_threads < 1) num_threads = 1;
        if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
        stop_flag.store(false, std::memory_order_relaxed);
        job_gen.store(0, std::memory_order_relaxed);
        done_count.store(0, std::memory_order_relaxed);
        active_threads.store(num_threads, std::memory_order_relaxed);
        spawned = num_threads - 1;
        for (uint32_t t = 1; t < num_threads; ++t) {
            workers[t] = std::thread([this, t]() { this->worker_loop(t); });
        }
    }

    void shutdown() {
        if (spawned == 0) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_flag.store(true, std::memory_order_release);
            job_gen.fetch_add(1, std::memory_order_release);
        }
        cv_job.notify_all();
        for (uint32_t t = 1; t <= spawned; ++t) {
            if (workers[t].joinable()) workers[t].join();
        }
        spawned = 0;
    }

    void set_num_threads(uint32_t num_threads) {
        if (num_threads < 1) num_threads = 1;
        if (num_threads > spawned + 1) init(num_threads);
        else active_threads.store(num_threads, std::memory_order_release);
    }

    uint32_t num_threads() const { return active_threads.load(std::memory_order_acquire); }

    static void exec_slice(uint32_t tid, uint32_t total, uint32_t nworkers, TaskFn fn, void* ctx) {
        if (tid >= nworkers) return;
        uint32_t base = total / nworkers;
        uint32_t rem  = total % nworkers;
        uint32_t begin = tid * base + (tid < rem ? tid : rem);
        uint32_t count = base + (tid < rem ? 1u : 0u);
        if (count > 0) fn(tid, begin, begin + count, ctx);
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen = 0;
        while (true) {
            uint64_t gen;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_job.wait(lk, [&]() {
                    return stop_flag.load(std::memory_order_acquire) ||
                           job_gen.load(std::memory_order_acquire) != seen;
                });
                if (stop_flag.load(std::memory_order_acquire)) return;
                gen = job_gen.load(std::memory_order_acquire);
            }
            seen = gen;
            uint32_t nw = cur_active;
            if (tid < nw && cur_fn) {
                exec_slice(tid, cur_total, nw, cur_fn, cur_ctx);
                if (done_count.fetch_add(1, std::memory_order_acq_rel) + 1 == nw) {
                    std::lock_guard<std::mutex> lk(mtx);
                    cv_done.notify_one();
                }
            }
        }
    }

    void parallel_for(uint32_t total, uint32_t min_per_thread, TaskFn fn, void* ctx) {
        if (total == 0 || !fn) return;
        uint32_t nw = active_threads.load(std::memory_order_acquire);
        uint32_t max_useful = (total + min_per_thread - 1u) / (min_per_thread ? min_per_thread : 1u);
        if (max_useful < 1) max_useful = 1;
        if (nw > max_useful) nw = max_useful;
        if (nw > spawned + 1) nw = spawned + 1;
        if (nw <= 1) {
            fn(0, 0, total, ctx);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_fn = fn;
            cur_ctx = ctx;
            cur_total = total;
            cur_active = nw;
            done_count.store(0, std::memory_order_release);
            job_gen.fetch_add(1, std::memory_order_release);
        }
        cv_job.notify_all();
        exec_slice(0, total, nw, fn, ctx);
        uint32_t done = done_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (done < nw) {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return done_count.load(std::memory_order_acquire) >= nw; });
        }
    }

    template <typename T> struct RemoveRef { using type = T; };
    template <typename T> struct RemoveRef<T&> { using type = T; };
    template <typename T> struct RemoveRef<T&&> { using type = T; };

    template <typename F>
    BT2I_INLINE void for_each(uint32_t total, uint32_t min_per_thread, F&& body) {
        using FnT = typename RemoveRef<F>::type;
        auto thunk = [](uint32_t tid, uint32_t b, uint32_t e, void* c) {
            (*static_cast<FnT*>(c))(tid, b, e);
        };
        parallel_for(total, min_per_thread, thunk, const_cast<FnT*>(&body));
    }
};

#endif

} // namespace bt2i
