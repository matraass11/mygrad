#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "mygrad/threadPool.hpp"

using namespace mygrad;

// This is what makes the two ctest invocations differ: the 1-thread run asserts a
// pool of exactly one, the other only that a pool came up at all.
TEST_CASE("the thread pool takes its size from MYGRAD_NUM_THREADS", "[threadPool]") {
    const char* requestedThreads = std::getenv("MYGRAD_NUM_THREADS");
    char* firstUnparsedCharacter = nullptr;
    const unsigned long requested = requestedThreads ? std::strtoul(requestedThreads, &firstUnparsedCharacter, 10) : 0;
    const bool requestIsUsable = requestedThreads and *requestedThreads
                                 and *firstUnparsedCharacter == '\0' and requested > 0;

    if (requestIsUsable) {
        REQUIRE(ThreadPool::size() == requested);
    }
    else { // anything unusable, including unset, means automatic sizing
        REQUIRE(ThreadPool::size() >= 1);
    }
}

TEST_CASE("a throwing job is rethrown from waitUntilDone and does not poison the pool", "[threadPool]") {
    ThreadPool::push([] { throw std::runtime_error("boom"); });
    bool threw = false;
    try {
        ThreadPool::waitUntilDone();
    } catch (const std::runtime_error& e) {
        threw = true;
        REQUIRE(std::string(e.what()) == "boom");
    }
    REQUIRE(threw);

    // the pool stays usable, and a clean wait does not resurface the handled
    // exception
    std::atomic<int> ran = 0;
    ThreadPool::push([&ran] { ran++; });
    ThreadPool::waitUntilDone();
    REQUIRE(ran == 1);
}
