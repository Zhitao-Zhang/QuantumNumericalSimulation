#include "forward_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Row = std::array<double, 6>;
cmame::RunConfig acquisition();

std::vector<Row> read_observation(const std::string& path)
{
    std::ifstream input(path.c_str());
    if (!input) throw std::runtime_error("cannot open observation CSV: " + path);
    std::string line;
    if (!std::getline(input, line) ||
        line != "time_s,source_value,R0_vx,R0_vz,R1_vx,R1_vz,R2_vx,R2_vz")
        throw std::runtime_error("observation header differs from frozen six-channel contract");

    const auto frozen_source = acquisition().shots.front().source;
    std::vector<Row> rows;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        std::stringstream stream(line);
        std::string field;
        std::array<double, 8> values{};
        for (int i = 0; i < 8; ++i) {
            if (!std::getline(stream, field, ','))
                throw std::runtime_error("malformed observation row");
            char* end = nullptr; errno = 0; const double parsed = std::strtod(field.c_str(), &end);
            if (end != field.c_str() + field.size() || !std::isfinite(parsed))
                throw std::runtime_error("invalid observation number at index=" + std::to_string(i));
            values[static_cast<std::size_t>(i)] = parsed;
        }
        if (std::getline(stream, field) && !field.empty())
            throw std::runtime_error("observation row has extra columns");
        if (!std::isfinite(values[0]) || !std::isfinite(values[1]))
            throw std::runtime_error("non-finite observation time/source");
        const int index = static_cast<int>(rows.size());
        if (std::fabs(values[0] - index * femcfg::dt) > 1e-12)
            throw std::runtime_error("observation time axis differs from compiled dt");
        const double expected_source = 1.0e8 * cmame::source_wavelet(values[0], frozen_source);
        if (std::fabs(values[1] - expected_source) >
            1e-12 * std::max(1.0, std::fabs(expected_source)))
            throw std::runtime_error("observation source samples differ from frozen C2 Ricker source");
        Row row{};
        for (int c = 0; c < 6; ++c) {
            row[static_cast<std::size_t>(c)] = values[static_cast<std::size_t>(c + 2)];
            if (!std::isfinite(row[static_cast<std::size_t>(c)]))
                throw std::runtime_error("non-finite observation sample");
        }
        rows.push_back(row);
    }
    if (rows.size() != static_cast<std::size_t>(femcfg::Ntime))
        throw std::runtime_error("observation sample count differs from compiled NT");
    return rows;
}

cmame::RunConfig acquisition()
{
    cmame::RunConfig config;
    config.top_boundary = cmame::TopBoundary::FreeSurface;
    cmame::ShotConfig shot;
    shot.source.id = "S";
    shot.source.type = cmame::SourceType::ForceZ;
    shot.source.x = 120.0;
    shot.source.z = 80.0;
    shot.source.amplitude = 1.0e8;
    shot.source.f0 = 50.0;
    shot.source.t0 = 0.024;
    shot.source.startup = cmame::SourceStartup::C2;
    shot.source.startup_duration_s = 0.02;
    const double locations[3][2] = {{260.0, 80.0}, {300.0, 140.0}, {200.0, 0.0}};
    for (int j = 0; j < 3; ++j) {
        cmame::ReceiverConfig receiver;
        receiver.id = "R" + std::to_string(j);
        receiver.x = locations[j][0];
        receiver.z = locations[j][1];
        receiver.components = {cmame::Component::Vx, cmame::Component::Vz};
        shot.receivers.push_back(receiver);
    }
    config.shots.push_back(shot);
    return config;
}

femmat::ModelInput model_for_theta(double theta)
{
    if (!std::isfinite(theta) || theta < -0.1 || theta > 0.1)
        throw std::invalid_argument("theta must be within [-0.1, 0.1]");
    femmat::ModelInput model;
    model.vp.assign(model.layout.cell_count(), 3000.0);
    model.vs.assign(model.layout.cell_count(), 1700.0);
    model.rho.assign(model.layout.cell_count(), 2200.0);
    std::vector<int> active_cells;
    for (int iz = 0; iz < femcfg::NcellZ; ++iz) {
        for (int ix = 0; ix < femcfg::NcellX; ++ix) {
            const double x = (ix + 0.5) * femcfg::dx;
            const double z = (iz + 0.5) * femcfg::dz;
            if (x >= 180.0 && x < 240.0 && z >= 60.0 && z < 140.0)
                active_cells.push_back(ix + iz * femcfg::NcellX);
        }
    }
    model.validate();
    femmat::ParameterMap map(model, active_cells, true);
    return map.apply_vp(std::vector<double>(active_cells.size(), 3000.0 * (1.0 + theta)));
}

double objective(const cmame::ShotResult& prediction, const std::vector<Row>& observation,
                 double denominator)
{
    if (prediction.time.size() != observation.size() || prediction.channels.size() != 6)
        throw std::runtime_error("prediction dimensions differ from observation");
    if (prediction.samples.size() != observation.size() * 6)
        throw std::runtime_error("prediction sample dimensions differ from observation");
    for (std::size_t it = 0; it < observation.size(); ++it) {
        if (std::fabs(prediction.time[it] - it * femcfg::dt) > 1e-12)
            throw std::runtime_error("prediction time axis differs from observation");
    }
    const cmame::Component expected_components[6] = {
        cmame::Component::Vx, cmame::Component::Vz,
        cmame::Component::Vx, cmame::Component::Vz,
        cmame::Component::Vx, cmame::Component::Vz};
    const char* expected_ids[6] = {"R0", "R0", "R1", "R1", "R2", "R2"};
    const double expected_x[6] = {260.0, 260.0, 300.0, 300.0, 200.0, 200.0};
    const double expected_z[6] = {80.0, 80.0, 140.0, 140.0, 0.0, 0.0};
    for (int c = 0; c < 6; ++c) {
        const cmame::ChannelInfo& channel = prediction.channels[static_cast<std::size_t>(c)];
        if (channel.receiver_id != expected_ids[c] || channel.component != expected_components[c] ||
            std::fabs(channel.x - expected_x[c]) > 1e-12 ||
            std::fabs(channel.z - expected_z[c]) > 1e-12)
            throw std::runtime_error("prediction channel contract differs from observation");
    }
    long double numerator = 0.0;
    for (std::size_t it = 0; it < observation.size(); ++it) {
        for (int c = 0; c < 6; ++c) {
            const double difference = prediction.samples[it * 6 + static_cast<std::size_t>(c)]
                                    - observation[it][static_cast<std::size_t>(c)];
            numerator += static_cast<long double>(difference) * difference;
        }
    }
    return 0.5 * static_cast<double>(numerator) / denominator;
}

void write_string(std::ostream& output, const std::string& value)
{
    output << '"';
    for (const char character : value) {
        if (character == '"' || character == '\\') output << '\\';
        output << character;
    }
    output << '"';
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 4) {
        std::cerr << "usage: fwi_theta_driver observation.csv output.json theta [theta ...]\n";
        return 2;
    }
    try {
        if (std::fabs((femcfg::Nx - 1) * femcfg::dx - 360.0) > 1e-10 ||
            std::fabs((femcfg::Nz - 1) * femcfg::dz - 220.0) > 1e-10 ||
            std::fabs(femcfg::dt - 0.0001) > 1e-15 || femcfg::Ntime != 2601 ||
            std::fabs(femcfg::mass_blend - 0.5) > 1e-15 || femcfg::NABS != 180 ||
            std::fabs(femcfg::NABS * femcfg::dx - 60.0) > 1e-10 ||
            std::fabs(femcfg::NABS * femcfg::dz - 60.0) > 1e-10)
            throw std::invalid_argument("build differs from frozen FWI grid/time contract");

        const std::vector<Row> observation = read_observation(argv[1]);
        long double denominator = 0.0;
        for (const Row& row : observation)
            for (double sample : row) denominator += static_cast<long double>(sample) * sample;
        if (!(denominator > 0.0) || !std::isfinite(static_cast<double>(denominator)))
            throw std::runtime_error("observation norm is not positive and finite");

        const cmame::RunConfig config = acquisition();
        cmame::ForwardOptions options;
        options.write_output = false;
        options.solver_tol = 1e-11;
        options.solver_max_iter = 4000;
        options.expected_dt = femcfg::dt;
        options.expected_nt = femcfg::Ntime;

        std::vector<double> theta;
        for (int i = 3; i < argc; ++i) {
            std::size_t parsed = 0;
            const double value = std::stod(argv[i], &parsed);
            if (parsed != std::string(argv[i]).size() || !std::isfinite(value))
                throw std::invalid_argument("theta is not a finite number");
            theta.push_back(value);
        }
        {
            std::ifstream existing(argv[2]);
            if (existing.good()) throw std::runtime_error("refusing to overwrite output JSON");
        }
        std::ofstream output(argv[2]);
        if (!output) throw std::runtime_error("cannot create output JSON: " + std::string(argv[2]));
        output << std::setprecision(17) << "{\n  \"status\": \"complete\",\n"
               << "  \"build\": {\"build_id\": ";
        // Build identity is emitted with each target batch for provenance.
        write_string(output, cmame::build_info().build_id);
        output << ", \"nx\": " << femcfg::Nx
               << ", \"nz\": " << femcfg::Nz << ", \"dx_m\": " << femcfg::dx
               << ", \"dz_m\": " << femcfg::dz << ", \"dt_s\": " << femcfg::dt
               << ", \"nt\": " << femcfg::Ntime << "},\n"
               << "  \"objective\": \"0.5 * sum six raw channels / sum observation squares\",\n"
               << "  \"records\": [\n";
        for (std::size_t i = 0; i < theta.size(); ++i) {
            const femmat::ModelInput model = model_for_theta(theta[i]);
            const cmame::ForwardResult result = cmame::evaluate(model, config, options);
            if (result.shots.size() != 1) throw std::runtime_error("unexpected shot count");
            const cmame::ShotResult& shot = result.shots.front();
            const double value = objective(shot, observation, static_cast<double>(denominator));
            if (!std::isfinite(value) || value < 0.0)
                throw std::runtime_error("objective is not finite and nonnegative");
            if (i != 0) output << ",\n";
            output << "    {\"theta\": " << theta[i] << ", \"J\": " << value
                   << ", \"relative_raw_l2\": " << std::sqrt(2.0 * value)
                   << ", \"true_residual_max\": " << shot.max_relative_residual
                   << ", \"iterations\": " << shot.total_iterations
                   << ", \"total_seconds\": " << result.total_seconds
                   << ", \"model_fingerprint\": ";
            write_string(output, result.model_fingerprint);
            output << ", \"acquisition_fingerprint\": ";
            write_string(output, result.acquisition_fingerprint);
            output << ", \"system_fingerprint\": ";
            write_string(output, result.system_fingerprint);
            output << "}";
        }
        output << "\n  ]\n}\n";
        if (!output) throw std::runtime_error("cannot finish output JSON");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
