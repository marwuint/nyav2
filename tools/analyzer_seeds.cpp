// One defect for each checker in `ANALYZER_CHECKERS` (tools/lint.py). `lint.py analyze` first
// analyzes this file and fails when a checker stays silent, so a renamed or broken checker
// cannot turn the real run into a pass. Never compiled or linked.
#include <cstdint>
#include <cstring>
#include <list>

// alpha.cplusplus.DeleteWithNonVirtualDtor
struct Base {
    ~Base() {}
    virtual void f() {}
};
struct Derived : Base {
    int x;
};
void delete_through_base(Derived* d) {
    Base* b = d;
    delete b;
}

// alpha.core.Conversion
unsigned sign_loss() {
    int i = -1;
    unsigned u = i;
    return u;
}

// alpha.core.PointerArithm
void arithmetic_on_a_scalar() {
    int x = 0;
    int* p = &x;
    p += 3;
    *p = 1;
}

// alpha.core.StoreToImmutable
void store_to_const() {
    const int k = 3;
    *const_cast<int*>(&k) = 4;
}

// alpha.core.TestAfterDivZero
int divide_then_test(int a, int b) {
    int r = a / b;
    if (b == 0) {
        return 0;
    }
    return r;
}

// alpha.cplusplus.InvalidatedIterator
int use_after_list_assign(std::list<int>& l1, const std::list<int>& l2) {
    auto i0 = l1.cbegin();
    l1 = l2;
    return *i0;
}

// alpha.security.ReturnPtrRange
int* return_past_the_array() {
    static int a[4];
    return a + 100;
}

// alpha.unix.cstring.BufferOverlap
void overlapping_copy(char* p) {
    std::memcpy(p, p + 1, 8);
}

// alpha.unix.cstring.OutOfBounds
void copy_too_much() {
    char a[4];
    char b[16] = {};
    std::memcpy(a, b, 16);
}
