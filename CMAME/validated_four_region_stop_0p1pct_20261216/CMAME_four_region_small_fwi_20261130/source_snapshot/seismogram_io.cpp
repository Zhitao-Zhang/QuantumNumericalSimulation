#include "seismogram_io.h"
#include "forward_api.h"
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace cmame {
namespace {
std::string quoted(const std::string& value)
{
    std::ostringstream s;
    s << '"';
    for (unsigned char c:value) {
        if (c=='"' || c=='\\') s << '\\' << c;
        else if (c<32) s << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else s << c;
    }
    s << '"';
    return s.str();
}
void finish(std::ofstream& out,const std::string& path)
{
    out.flush();
    if (!out) throw std::runtime_error("I/O write failure: "+path);
    out.close();
    if (!out) throw std::runtime_error("I/O close failure: "+path);
}
const char* unit(Component c)
{
    if (c==Component::Ux || c==Component::Uz) return "m";
    if (c==Component::Vx || c==Component::Vz) return "m/s";
    return "Pa";
}
}

void ensure_directory(const std::string& path)
{
    if (path.empty()) throw std::invalid_argument("empty directory path");
    std::string current=path.front()=='/'?"/":"";
    std::size_t start=path.front()=='/'?1:0;
    while (start<=path.size()) {
        const auto slash=path.find('/',start);
        const auto part=path.substr(start,slash-start);
        if (!part.empty()) {
            if (!current.empty() && current.back()!='/') current+='/';
            current+=part;
            if (::mkdir(current.c_str(),0775)!=0) {
                struct stat st;
                if (errno!=EEXIST || ::stat(current.c_str(),&st)!=0 || !S_ISDIR(st.st_mode))
                    throw std::runtime_error("cannot create directory: "+current);
            }
        }
        if (slash==std::string::npos) break;
        start=slash+1;
    }
}

void reserve_output_directory(const std::string& input)
{
    if (input.empty()) throw std::invalid_argument("write_output requires a fresh output_dir");
    std::string path=input;
    while (path.size()>1 && path.back()=='/') path.pop_back();
    const auto slash=path.find_last_of('/');
    if (slash!=std::string::npos) ensure_directory(slash==0?"/":path.substr(0,slash));
    if (::mkdir(path.c_str(),0775)!=0)
        throw std::runtime_error("refusing existing or inaccessible output directory: "+path);
}

void write_shot_csv(const ShotResult& result,const std::string& directory)
{
    ensure_directory(directory);
    const auto path=directory+"/seismograms.csv";
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write "+path);
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << "time_s,source_value";
    for (const auto& ch:result.channels) out << ',' << ch.receiver_id << '_' << to_string(ch.component);
    out << '\n';
    if (result.source_values.size()!=result.time.size() ||
        result.samples.size()!=result.time.size()*result.channels.size())
        throw std::invalid_argument("invalid ShotResult dimensions");
    for (std::size_t t=0;t<result.time.size();++t) {
        out << result.time[t] << ',' << result.source_values[t];
        for (std::size_t c=0;c<result.channels.size();++c) out << ',' << result.samples[t*result.channels.size()+c];
        out << '\n';
    }
    finish(out,path);
}

void write_forward_result(const ForwardResult& r,const std::string& directory)
{
    for (const auto& s:r.shots) write_shot_csv(s,directory+"/"+s.shot_id);
    const auto meta_path=directory+"/metadata.txt";
    std::ofstream meta(meta_path);
    if (!meta) throw std::runtime_error("cannot write metadata");
    meta.imbue(std::locale::classic());
    meta << std::setprecision(17)
         << "format_version 2\nmodel_fingerprint " << r.model_fingerprint
         << "\nbuild_id " << r.build.build_id << "\nnx " << r.build.nx << "\nnz " << r.build.nz
         << "\ndx_m " << r.build.dx << "\ndz_m " << r.build.dz
         << "\ndt_s " << r.build.dt << "\nnt " << r.build.nt
         << "\nend_time_s " << r.build.end_time
         << "\ntop_boundary " << to_string(r.acquisition.top_boundary)
         << "\ncoordinate_convention x_right_z_down\npressure_convention -(sxx+szz)/2\n"
         << "record_layout per_shot_time_channel\nsee_manifest manifest.json\n";
    finish(meta,meta_path);

    const auto temp=directory+"/manifest.json.tmp";
    std::ofstream out(temp);
    if (!out) throw std::runtime_error("cannot write manifest");
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    const auto& b=r.build;
    out << "{\n  \"schema_version\": 2, \"status\": \"complete\",\n"
        << "  \"model_fingerprint\": " << quoted(r.model_fingerprint) << ",\n"
        << "  \"acquisition_fingerprint\": " << quoted(r.acquisition_fingerprint) << ",\n"
        << "  \"system_fingerprint\": " << quoted(r.system_fingerprint) << ",\n"
        << "  \"evaluation_fingerprint\": " << quoted(r.evaluation_fingerprint) << ",\n"
        << "  \"fingerprint_algorithm\": \"FNV1a64 canonical text; non-cryptographic\",\n"
        << "  \"build\": {\"id\": " << quoted(b.build_id) << ", \"compiler\": " << quoted(b.compiler)
        << ", \"nx\": " << b.nx << ", \"nz\": " << b.nz << ", \"dx_m\": " << b.dx
        << ", \"dz_m\": " << b.dz << ", \"nt\": " << b.nt << ", \"dt_s\": " << b.dt
        << ", \"end_time_s\": " << b.end_time << ", \"beta\": " << b.beta << ", \"gamma\": " << b.gamma
        << ", \"mass_blend\": " << b.mass_blend << ", \"nabs\": " << b.nabs
        << ", \"pml_vref_m_s\": " << b.pml_vref << ", \"pml_rc\": " << b.pml_rc
        << ", \"diagonal_pattern\": " << quoted(b.diagonal_pattern) << "},\n"
        << "  \"top_boundary\": " << quoted(to_string(r.acquisition.top_boundary)) << ",\n"
        << "  \"side_bottom_boundary\": " << quoted(b.nabs>0?"absorbing":"traction_free_no_PML") << ",\n"
        << "  \"coordinates\": \"x_right_z_down_m\", \"material_layout\": \"cell_x_fast_z_down\",\n"
        << "  \"pressure_convention\": \"-(sxx+szz)/2; not hydrophone pressure\",\n"
        << "  \"solver\": {\"name\": \"BiCGSTAB(Jacobi)\", \"tol\": " << r.options.solver_tol
        << ", \"max_iter\": " << r.options.solver_max_iter << "},\n"
        << "  \"initial_acceleration\": " << quoted(to_string(r.options.initial_acceleration)) << ",\n"
        << "  \"allow_pml_receivers\": " << (r.options.allow_pml_receivers?"true":"false")
        << ", \"raw_unfiltered\": true,\n"
        << "  \"assembly_seconds\": " << r.assembly_seconds
        << ", \"compute_total_seconds\": " << r.total_seconds << ",\n  \"shots\": [\n";
    for (std::size_t i=0;i<r.shots.size();++i) {
        const auto& shot=r.shots[i]; const auto& src=r.acquisition.shots[i].source;
        if (i) out << ",\n";
        out << "    {\"id\": " << quoted(shot.shot_id)
            << ", \"file\": " << quoted(shot.shot_id+"/seismograms.csv")
            << ", \"layout\": \"time_channel\", \"nsamples\": " << shot.time.size()
            << ", \"nchannels\": " << shot.channels.size()
            << ", \"source\": {\"type\": " << quoted(to_string(src.type))
            << ", \"x_m\": " << src.x << ", \"z_m\": " << src.z
            << ", \"amplitude\": " << src.amplitude
            << ", \"amplitude_unit\": " << quoted(src.type==SourceType::IsotropicMoment?"N (2D moment per out-of-plane thickness)":"N/m (2D line force)")
            << ", \"wavelet\": \"Ricker\", \"f0_hz\": " << src.f0
            << ", \"t0_s\": " << (src.t0<0.0?1.2/src.f0:src.t0)
            << ", \"startup\": " << quoted(to_string(src.startup))
            << ", \"startup_duration_s\": " << src.startup_duration_s
            << ", \"smooth_radius_nodes\": " << src.smooth_radius
            << ", \"smooth_sigma_nodes\": " << src.smooth_sigma << "},"
            << " \"diagnostics\": {\"total_iterations\": " << shot.total_iterations
            << ", \"max_iterations\": " << shot.max_iterations
            << ", \"max_true_relative_residual\": " << shot.max_relative_residual
            << ", \"propagation_seconds\": " << shot.propagation_seconds << "},"
            << " \"initial_state\": {\"mode\": " << quoted(to_string(shot.initial_state.mode))
            << ", \"solve_performed\": " << (shot.initial_state.solve_performed?"true":"false")
            << ", \"iterations\": " << shot.initial_state.iterations
            << ", \"force_norm\": " << shot.initial_state.force_norm
            << ", \"acceleration_norm\": " << shot.initial_state.acceleration_norm
            << ", \"true_relative_residual\": " << shot.initial_state.true_relative_residual
            << ", \"seconds\": " << shot.initial_state.seconds << "},\n      \"channels\": [";
        for (std::size_t j=0;j<shot.channels.size();++j) {
            const auto& c=shot.channels[j];
            if (j) out << ',';
            out << "{\"csv_column\": " << j+2 << ", \"receiver_id\": " << quoted(c.receiver_id)
                << ", \"component\": " << quoted(to_string(c.component))
                << ", \"unit\": " << quoted(unit(c.component))
                << ", \"x_m\": " << c.x << ", \"z_m\": " << c.z << '}';
        }
        out << "]}";
    }
    out << "\n  ]\n}\n";
    finish(out,temp);
    if (::rename(temp.c_str(),(directory+"/manifest.json").c_str())!=0)
        throw std::runtime_error("cannot publish complete manifest");
}

void write_failure_marker(const std::string& directory,const std::string& message,
                          const std::string& model,const std::string& build,
                          const ForwardError* failure) noexcept
{
    try {
        std::ofstream out(directory+"/FAILED.json");
        out << "{\"status\":\"failed\",\"error\":" << quoted(message)
            << ",\"model_fingerprint\":" << quoted(model) << ",\"build_id\":" << quoted(build);
        if (failure) {
            out << ",\"code\":" << quoted(failure->code)
                << ",\"shot_id\":" << quoted(failure->shot_id)
                << ",\"time_step\":" << failure->time_step
                << ",\"iterations\":" << failure->iterations << ",\"relative_residual\":";
            if (std::isfinite(failure->relative_residual))
                out << std::setprecision(17) << failure->relative_residual;
            else out << "null";
        }
        out << "}\n";
    } catch (...) {} // Original numerical/I/O exception remains authoritative.
}
}
