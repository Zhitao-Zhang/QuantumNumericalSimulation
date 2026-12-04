#ifndef CMAME_SEISMOGRAM_IO_H
#define CMAME_SEISMOGRAM_IO_H
#include <string>
namespace cmame {
struct ForwardResult;
struct ShotResult;
class ForwardError;
void ensure_directory(const std::string& path);
void reserve_output_directory(const std::string& path);
void write_shot_csv(const ShotResult& shot, const std::string& directory);
// Writes manifest.json last. Only status=complete is valid for downstream use.
void write_forward_result(const ForwardResult& result, const std::string& directory);
void write_failure_marker(const std::string& directory, const std::string& message,
                          const std::string& model, const std::string& build,
                          const ForwardError* failure = nullptr) noexcept;
}
#endif
