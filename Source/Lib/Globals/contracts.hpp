#pragma once

#if defined(NYAV2_HAS_CONTRACTS) && !defined(__clang__)
#define NY_PRE(...) pre(__VA_ARGS__)
#define NY_POST(...) post(__VA_ARGS__)
#define NY_ASSERT(...) contract_assert(__VA_ARGS__)
#else
#define NY_PRE(...)
#define NY_POST(...)
#define NY_ASSERT(...) static_cast<void>(0)
#endif
