# Sanitizer builds (ticket 019). Off unless MYGRAD_SANITIZER names one:
#
#   cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DMYGRAD_BUILD_TESTS=ON \
#         -DMYGRAD_SANITIZER=thread
#
# Applied globally with add_compile_options/add_link_options, which is the
# opposite of what cmake/warnings.cmake does and deliberately so: a sanitizer
# reports on the whole process, and a translation unit built without the flag
# is a blind spot rather than merely an unwarned one. That includes the fetched
# Catch2, whose main() owns the stack every report is rooted in.
#
# add_compile_options only reaches this directory and below, so an example
# build tree -- which pulls this project in with add_subdirectory from its own
# root -- keeps its own targets uninstrumented. The sanitizer jobs build the
# library and the tests, which is what this covers.
set(MYGRAD_SANITIZER "" CACHE STRING "build with a sanitizer: address, thread, or empty")
set_property(CACHE MYGRAD_SANITIZER PROPERTY STRINGS "" address thread)

if(MYGRAD_SANITIZER)
    if(MYGRAD_SANITIZER STREQUAL "address")
        # UBSan defaults to printing and carrying on, which exits 0 and would
        # make a job green while it is reporting undefined behaviour.
        # -fno-sanitize-recover turns every finding into an abort.
        set(mygradSanitizerFlags -fsanitize=address,undefined -fno-sanitize-recover=all)
    elseif(MYGRAD_SANITIZER STREQUAL "thread")
        # ASan and TSan cannot share a binary; this is why there are two jobs.
        set(mygradSanitizerFlags -fsanitize=thread)
    else()
        message(FATAL_ERROR "MYGRAD_SANITIZER must be address, thread or empty, not ${MYGRAD_SANITIZER}")
    endif()

    # -O1 over the Debug default of -O0: the runtime checks in Tensor::at are
    # what Debug is here for, but an unoptimised sanitized build of the
    # gradient suite is slow enough to matter on a shared runner.
    add_compile_options(${mygradSanitizerFlags} -fno-omit-frame-pointer -g -O1)
    add_link_options(${mygradSanitizerFlags})
endif()
