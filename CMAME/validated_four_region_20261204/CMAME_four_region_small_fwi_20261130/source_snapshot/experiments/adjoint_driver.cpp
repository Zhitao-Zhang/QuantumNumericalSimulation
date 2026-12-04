#define main preserved_scalar_main
#include "fwi_theta_driver.cpp"
#undef main
#include "adjoint_vp.h"
#include "tangent_vp.h"
#include "seismogram_io.h"

namespace {
int region(int cell)
{
    const double x=(cell%femcfg::NcellX+0.5)*femcfg::dx;
    const double z=(cell/femcfg::NcellX+0.5)*femcfg::dz;
    if (x<180 || x>=240 || z<60 || z>=140) return -1;
    return (x>=210?1:0)+(z>=100?2:0);
}
std::array<double,4> parameters(const char* text)
{
    std::array<double,4> p;
    std::stringstream input(text);
    std::string field;
    for (double& x:p) {
        if (!std::getline(input,field,',')) throw std::invalid_argument("need four parameters");
        char* end = nullptr; errno = 0; x = std::strtod(field.c_str(), &end);
        if (end != field.c_str() + field.size() || !std::isfinite(x)) throw std::invalid_argument("invalid parameter");
    }
    if (std::getline(input,field)) throw std::invalid_argument("too many parameters");
    return p;
}
void write_waveform(const cmame::ShotResult& shot,const std::string& path)
{
    cmame::ensure_directory(path); cmame::write_shot_csv(shot,path);
}
}

int main(int argc,char** argv)
{
    if (argc!=6) { std::cerr<<"usage: driver obs.csv fresh_dir forward|tangent|adjoint|objective theta4 direction4\n"; return 2; }
    try {
        if (std::fabs(femcfg::NcellX*femcfg::dx-360.0)>1e-10 ||
            std::fabs(femcfg::NcellZ*femcfg::dz-220.0)>1e-10 ||
            std::fabs(femcfg::NABS*femcfg::dx-60.0)>1e-10 ||
            std::fabs(femcfg::NABS*femcfg::dz-60.0)>1e-10 ||
            femcfg::Ntime!=2601 || femcfg::dt!=0.0001 || femcfg::mass_blend!=0.5 ||
            femcfg::nm_beta!=0.25 || femcfg::nm_gamma!=0.5)
            throw std::runtime_error("not frozen physical domain/PML/time/mass contract");
        // Keep all source/receiver and parameter boundaries aligned when refining.
        const double coordinates[]={0,60,80,100,120,140,180,200,210,240,260,300,400};
        for (double x:coordinates) {
            if (std::fabs(x/femcfg::dx-std::round(x/femcfg::dx))>1e-9 ||
                std::fabs(x/femcfg::dz-std::round(x/femcfg::dz))>1e-9)
                throw std::runtime_error("grid shifts a fixed acquisition/region boundary");
        }
        const auto theta=parameters(argv[4]),p=parameters(argv[5]);
        const auto obs=read_observation(argv[1]);
        auto model=model_for_theta(0);
        std::vector<int> active;
        std::vector<double> direction(model.vp.size(),0),observation;
        std::array<int,4> counts{};
        for (std::size_t i=0;i<model.vp.size();++i) {
            const int r=region(static_cast<int>(i));
            if (r<0) continue;
            if (theta[r]<-0.1 || theta[r]>0.1) throw std::invalid_argument("theta outside bounds");
            active.push_back(static_cast<int>(i)); ++counts[r];
            model.vp[i]=3000*(1+theta[r]); direction[i]=3000*p[r];
        }
        model.validate();
        for (const auto& row:obs) for (double x:row) observation.push_back(x);
        long double den=0;
        for (double x:observation) den+=static_cast<long double>(x)*x;
        const auto config=acquisition();
        cmame::ForwardOptions options;
        options.initial_acceleration=cmame::InitialAccelerationMode::MassEquilibrium;
        options.solver_tol=1e-11; options.solver_max_iter=4000;
        options.expected_dt=femcfg::dt; options.expected_nt=femcfg::Ntime;
        const std::string mode=argv[3],base=argv[2];
        cmame::reserve_output_directory(base);
        cmame::ShotResult prediction,tangent;
        cmame::AdjointResult adj;
        if (mode=="forward") {
            prediction=cmame::evaluate(model,config,options).shots.front();
        } else if (mode=="tangent") {
            const auto result=cmame::evaluate_vp_tangent(model,direction,config,options);
            prediction=result.prediction; tangent=result.derivative;
            write_waveform(tangent,base+"/tangent");
        } else if (mode=="adjoint" || mode=="objective") {
            std::vector<std::vector<double>> duals(mode=="adjoint"?2:0,std::vector<double>(observation.size()));
            unsigned state=20261008;
            for (int it=0;it<femcfg::Ntime;++it) for (int c=0;c<6;++c) {
                const std::size_t i=it*6+c;
                state=1664525u*state+1013904223u;
                if (mode=="adjoint") {
                    duals[0][i]=static_cast<double>(state)/4294967296.0-0.5;
                    duals[1][i]=it>=900?std::sin(0.037*it+0.61*c):0;
                }
            }
            adj=cmame::evaluate_vp_adjoint(model,active,config,duals,observation,options);
            prediction=adj.prediction;
            for (std::size_t q=0;q<duals.size();++q) {
                auto shot=prediction; shot.source_values.assign(femcfg::Ntime,0); shot.samples=duals[q];
                write_waveform(shot,base+"/dual"+std::to_string(q));
            }
            std::ofstream cells(base+"/cell_gradients.csv");
            cells<<std::setprecision(17)<<"cell,x_m,z_m,region,"<<(mode=="adjoint"?"dual0,dual1,objective":"objective")<<"\n";
            for (std::size_t i=0;i<model.vp.size();++i) {
                cells<<i<<','<<(i%femcfg::NcellX+0.5)*femcfg::dx<<','
                     <<(i/femcfg::NcellX+0.5)*femcfg::dz<<','<<region(static_cast<int>(i));
                for (const auto& gradient:adj.cell_gradients) cells<<','<<gradient[i];
                cells<<'\n';
            }
            if (!cells) throw std::runtime_error("cell gradient write failed");
        } else throw std::invalid_argument("unknown mode");
        write_waveform(prediction,base+"/prediction");
        const double j=objective(prediction,obs,static_cast<double>(den));
        long double directional=0;
        if (mode=="tangent") for (std::size_t i=0;i<observation.size();++i)
            directional+=(prediction.samples[i]-observation[i])*tangent.samples[i]/den;
        std::ofstream out(base+"/metrics.json");
        out<<std::setprecision(17)<<"{\"status\":\"complete\",\"mode\":\""<<mode<<"\",\"theta\":[";
        for (int r=0;r<4;++r) out<<(r?",":"")<<theta[r];
        out<<"],\"direction\":[";
        for (int r=0;r<4;++r) out<<(r?",":"")<<p[r];
        out<<"],\"region_cell_counts\":[";
        for (int r=0;r<4;++r) out<<(r?",":"")<<counts[r];
        out<<"],\"nx\":"<<femcfg::Nx<<",\"nz\":"<<femcfg::Nz
           <<",\"dx\":"<<femcfg::dx<<",\"dz\":"<<femcfg::dz<<",\"nabs\":"<<femcfg::NABS
           <<",\"nt\":"<<femcfg::Ntime<<",\"dt\":"<<femcfg::dt
           <<",\"initial_acceleration\":\"mass_equilibrium\",\"source_startup\":\"c2\",\"startup_duration_s\":0.02"
           <<",\"initial_residual\":"<<prediction.initial_state.true_relative_residual
           <<",\"J\":"<<j<<",\"tangent_objective_derivative\":"<<static_cast<double>(directional)
           <<",\"forward_residual\":"<<prediction.max_relative_residual
           <<",\"tangent_residual\":"<<tangent.max_relative_residual
           <<",\"build_id\":\""<<cmame::build_info().build_id<<"\",\"compiler\":\""<<cmame::build_info().compiler
           <<"\",\"model_fingerprint\":\""<<cmame::model_fingerprint(model)
           <<"\",\"acquisition_fingerprint\":\""<<cmame::acquisition_fingerprint(config)<<"\"";
        if (mode=="adjoint" || mode=="objective") {
            out<<",\"tape_bytes\":"<<adj.tape_bytes<<",\"adjoint_residuals\":[";
            for (std::size_t q=0;q<adj.reverse_metrics.size();++q)
                out<<(q?",":"")<<adj.reverse_metrics[q].max_relative_residual;
            out<<"],\"region_gradients\":[";
            for (std::size_t q=0;q<adj.cell_gradients.size();++q) {
                std::array<long double,4> g{};
                for (int i:active) g[region(i)]+=3000*static_cast<long double>(adj.cell_gradients[q][i]);
                out<<(q?",":"")<<'[';
                for (int r=0;r<4;++r) out<<(r?",":"")<<static_cast<double>(g[r]);
                out<<']';
            }
            out<<"],\"primitive_errors\":{";
            bool comma=false;
            for (const auto& e:adj.primitive_errors) {
                out<<(comma?",":"")<<'"'<<e.first<<"\":"<<e.second; comma=true;
            }
            out<<'}';
        }
        out<<"}\n";
        if (!out) throw std::runtime_error("metrics write failed");
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
