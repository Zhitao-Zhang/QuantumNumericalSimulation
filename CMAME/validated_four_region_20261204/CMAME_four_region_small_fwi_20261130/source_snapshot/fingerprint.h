#ifndef CMAME_FINGERPRINT_H
#define CMAME_FINGERPRINT_H
#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
namespace cmame {
// Deterministic provenance identifier, NOT a cryptographic integrity signature.
inline std::string fingerprint(const std::string& canonical)
{
    std::uint64_t h = UINT64_C(14695981039346656037);
    for (unsigned char c : canonical) { h ^= c; h *= UINT64_C(1099511628211); }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "fnv1a64:" << std::hex << std::setw(16) << std::setfill('0') << h;
    return out.str();
}
inline std::ostringstream canonical_stream()
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    return out;
}
}
#endif
