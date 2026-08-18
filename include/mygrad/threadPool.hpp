#pragma once

#include <atomic>
#include <vector>
#include <thread>
#include <queue>
#include <mutex>
#include <functional>
#include <condition_variable>
#include <exception>

namespace mygrad {

class ThreadPool {
    std::vector<std::thread> threads;
    std::queue<std::function<void()>> jobs;
    std::mutex jobsMutex;
    std::condition_variable jobsAvailable;

    std::mutex doneMutex;
    std::condition_variable allDone;
    std::atomic<size_t> jobsRemaining;

    std::exception_ptr firstException;
    std::mutex exceptionMutex;

    bool terminate = false;
    ThreadPool();
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    
    static ThreadPool& get();

    static void threadLoop();

public:
    static void push(std::function<void()>);
    // waitUntilDone is a global barrier: it waits for every job in the pool,
    // not only the ones this caller pushed. That is correct only because the
    // pool is driven one caller at a time and jobs never push more jobs; two
    // concurrent drivers would deadlock on each other's work.
    static void waitUntilDone();
    static size_t size() { return get().threads.size(); };

};

} // namespace mygrad