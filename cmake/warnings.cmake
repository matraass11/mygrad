# Warning flags, applied per target rather than with add_compile_options: both
# examples pull this project in with add_subdirectory, and a global flag would
# also land on their vendored stb headers and on Catch2.
#
# -Werror is CI-only and off by default. A consumer building this with a newer
# compiler than the one it was written against must not have their build fail
# on a warning that did not exist yet.
option(MYGRAD_WARNINGS_AS_ERRORS "treat warnings as errors (CI only)" OFF)

function(mygrad_set_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
        if(MYGRAD_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
        return()
    endif()

    target_compile_options(${target} PRIVATE -Wall -Wextra)

    # gcc's -Wshadow also fires on `Foo(T x) : x(x)`, the constructor-parameter
    # idiom this codebase uses in roughly twenty places; clang deliberately
    # leaves that out of -Wshadow. Renaming those parameters would be churn with
    # no defect behind it -- the same reasoning that keeps -Wconversion off here
    # -- so gcc gets -Wshadow=local for the local-shadows-local half, and the
    # clang half of the CI matrix keeps covering shadowed members.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(${target} PRIVATE -Wshadow=local)
    else()
        target_compile_options(${target} PRIVATE -Wshadow)
    endif()

    if(MYGRAD_WARNINGS_AS_ERRORS)
        target_compile_options(${target} PRIVATE -Werror)
    endif()
endfunction()
