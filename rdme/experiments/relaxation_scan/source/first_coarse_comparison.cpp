#define main original_paper_main
#include "paper_driver_large.cpp"
#undef main
#include <sstream>

// Keep the frozen paper hierarchy and fine cycle. Only its first recursive
// solve is replaced: A repeats coarse W-cycles, retaining the current coarse
// iterate, until the true L1 residual meets a relative target. The fine cycle
// zeros that iterate before each coarse solve, just as normal V/W cycles do.
// Instrumented V/W use their original visit counts and arithmetic; self-tests
// compare them byte for byte with the uninstrumented implementation.
namespace first_coarse_experiment {
struct Check {
  int outer=0,visits=0;
  double rhs_l1=0.,residual_l1=0.,relative=0.,check_s=0.,solve_s=0.;
  bool target_met=false;
};
struct InnerFailure : std::runtime_error {using std::runtime_error::runtime_error;};
struct Monitor {
  char mode='W';double rtol=1e-8;int max_visits=1000,outer=0;
  Clock::time_point deadline;
  Vec residual;
  std::vector<Check> checks;
  void reset(char m,double tolerance,int maximum,Clock::time_point end){mode=m;rtol=tolerance;max_visits=maximum;deadline=end;checks.clear();outer=0;}
  void operator()(const Level& c,const Vec& rhs,Vec& x){
    Check check;check.outer=outer;auto check_start=Clock::now();check.rhs_l1=norm1(rhs);check.residual_l1=check.rhs_l1;check.relative=check.rhs_l1?1.:0.;check.check_s=seconds(check_start);
    if(residual.size()!=rhs.size())residual=Vec(rhs.size(),0.);
    auto measure=[&](){auto start=Clock::now();check.residual_l1=c.A.residual_norm(rhs,x,residual);check.relative=check.rhs_l1?check.residual_l1/check.rhs_l1:check.residual_l1;check.target_met=check.residual_l1<=rtol*check.rhs_l1;check.check_s+=seconds(start);};
    auto start=Clock::now();
    if(mode=='A'){
      if(!check.rhs_l1){check.target_met=true;checks.push_back(check);return;}
      while(true){
        if(Clock::now()>deadline){check.solve_s=seconds(start);checks.push_back(check);throw InnerFailure("accurate coarse solve timed out");}
        c.cycle(rhs,x);++check.visits;measure();
        if(check.target_met)break;
        if(!std::isfinite(check.residual_l1)||check.visits>=max_visits){check.solve_s=seconds(start);checks.push_back(check);throw InnerFailure("accurate coarse solve did not reach its true residual target");}
      }
    }else{
      const int visits=c.coarse?(mode=='W'?2:1):1;
      for(int i=0;i<visits;++i){c.cycle(rhs,x);++check.visits;}
      measure();
    }
    check.solve_s=seconds(start);checks.push_back(check);
  }
};
void configure(Level& fine,char mode){
  for(Level* p=&fine;p;p=p->coarse.get())p->p.cycles=mode=='V'?1:2;
}
void number(double value){if(std::isfinite(value))std::cout<<value;else std::cout<<"null";}
void self_test(){
  for(int cells:{2,4,8}){
    Parameters p;p.cells=cells;p.cap=4;p.initial=4;p.smoother="block-ilu";p.sweeps=1;p.omega=1.;
    Level fine(p);Monitor monitor;fine.coarse_solver_override=[&](const Level&c,const Vec&b,Vec&x){monitor(c,b,x);};
    Vec b(fine.rows()),original(fine.rows());for(Index i=0;i<fine.rows();++i){b[i]=std::cos(.13*i);original[i]=std::sin(.37*i);}
    for(char mode:{'V','W'}){
      configure(fine,mode);Vec reference=original,actual=original;
      fine.coarse_solver_override={};fine.cycle(b,reference);
      monitor.reset(mode,1e-8,1000,Clock::now()+std::chrono::seconds(30));
      fine.coarse_solver_override=[&](const Level&c,const Vec&g,Vec&e){monitor(c,g,e);};fine.cycle(b,actual);
      if(std::memcmp(reference.data(),actual.data(),actual.size()*sizeof(double)))throw std::runtime_error("diagnostic hook changed a baseline cycle");
      if(monitor.checks.size()!=1||monitor.checks[0].visits!=(fine.coarse->coarse?(mode=='W'?2:1):1))throw std::runtime_error("wrong first-coarse visit count");
    }
    configure(fine,'A');const Level& c=*fine.coarse;Direct direct(c.A);
    Vec rhs(c.rows()),x(c.rows(),0.),exact(c.rows()),r(c.rows());for(Index i=0;i<c.rows();++i)rhs[i]=std::sin(.27*i)+.1*std::cos(.71*i);
    monitor.reset('A',1e-8,1000,Clock::now()+std::chrono::seconds(30));monitor(c,rhs,x);direct.apply(rhs,exact);
    const double direct_residual=c.A.residual_norm(rhs,exact,r);double difference=0.;for(Index i=0;i<c.rows();++i)difference+=std::abs(x[i]-exact[i]);
    if(!monitor.checks.back().target_met||difference>(monitor.checks.back().residual_l1+direct_residual)/p.shift+1e-10*std::max(1.,norm1(exact)))throw std::runtime_error("accurate coarse solve disagrees with sparse direct reference");
    std::fill(rhs.begin(),rhs.end(),0.);std::fill(x.begin(),x.end(),0.);monitor.reset('A',1e-8,1000,Clock::now()+std::chrono::seconds(30));monitor(c,rhs,x);
    if(monitor.checks.back().visits||norm1(x))throw std::runtime_error("zero coarse RHS handling failed");
    std::cout<<"PASS cells="<<cells<<" V/W cycles byte-identical; accurate first-coarse solve agrees with KLU; zero RHS handled\n";
  }
}
}

int main(int argc,char**argv){using namespace first_coarse_experiment;try{
  if(argc==2&&std::string(argv[1])=="--self-test"){self_test();return 0;}
  if(argc<4)throw std::runtime_error("first_coarse_comparison VOXELS CAP INITIAL [--pre-sweeps N --post-sweeps N --omega W --inner-rtol R --inner-max-visits N]");
  Parameters p;p.cells=std::stoi(argv[1]);p.cap=std::stoi(argv[2]);p.initial=std::stoi(argv[3]);p.shift=.05;p.diffusion=1;p.smoother="block-ilu";p.sweeps=1;p.pre_sweeps=1;p.post_sweeps=1;p.initial_centers=true;p.smoother_threads=1;
  double inner_rtol=1e-8;int inner_max=1000;
  for(int i=4;i<argc;++i){std::string key=argv[i];if(i+1>=argc)throw std::runtime_error("missing value for "+key);std::string value=argv[++i];if(key=="--pre-sweeps")p.pre_sweeps=std::stoi(value);else if(key=="--post-sweeps")p.post_sweeps=std::stoi(value);else if(key=="--omega")p.omega=std::stod(value);else if(key=="--inner-rtol")inner_rtol=std::stod(value);else if(key=="--inner-max-visits")inner_max=std::stoi(value);else throw std::runtime_error("unknown option "+key);}
  if(p.cells<2||(p.cells&(p.cells-1))||p.cap<0||p.initial<0||p.initial>p.cap||p.pre_sweeps<0||p.post_sweeps<0||p.pre_sweeps+p.post_sweeps==0||!(p.omega>0&&p.omega<2)||!(inner_rtol>0&&inner_rtol<1)||inner_max<1)throw std::runtime_error("invalid coarse comparison parameters");
  auto setup_start=Clock::now();Level fine(p);double setup_s=seconds(setup_start);Monitor monitor;monitor.residual=Vec(fine.coarse->rows(),0.);fine.coarse_solver_override=[&](const Level&c,const Vec&b,Vec&x){monitor(c,b,x);};
  Vec initial(fine.rows(),0.),b(fine.rows()),x(fine.rows()),residual(fine.rows()),reference;double reference_bound=0.;std::vector<int> counts(p.cells,0);for(int k=0;k<p.initial;++k)++counts[((2*k+1)*p.cells)/(2*p.initial)];initial[fine.space.rank(counts,p.initial)]=1.;for(Index i=0;i<fine.rows();++i)b[i]=p.shift*initial[i];
  std::cout<<std::setprecision(17)<<"{\"ready\":true,\"coarse_comparison_protocol\":1,\"states\":"<<fine.rows()<<",\"first_coarse_states\":"<<fine.coarse->rows()<<",\"setup_s\":"<<setup_s<<",\"pre_sweeps\":"<<p.pre_sweeps<<",\"post_sweeps\":"<<p.post_sweeps<<",\"omega\":"<<p.omega<<",\"inner_rtol\":"<<inner_rtol<<"}\n"<<std::flush;
  std::string id,mode_string;int maximum;double timeout;
  while(std::cin>>id>>mode_string>>maximum>>timeout){
    if(mode_string.size()!=1||std::string("VWA").find(mode_string[0])==std::string::npos||maximum<1||!(timeout>0)||!std::isfinite(timeout))throw std::runtime_error("invalid comparison request");
    const char mode=mode_string[0];configure(fine,mode);x=initial;auto start=Clock::now();auto deadline=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout));monitor.reset(mode,inner_rtol,inner_max,deadline);
    double error=fine.residual_error(b,x,residual);int iterations=0;bool timedout=false,inner_failed=false;std::string failure;std::vector<std::array<double,3>> history;
    while(true){history.push_back({double(iterations),error,seconds(start)});if(error<1e-9||!std::isfinite(error)||error>1e8||iterations>=maximum)break;if(Clock::now()>deadline){timedout=true;break;}monitor.outer=iterations+1;try{fine.cycle(b,x);}catch(const InnerFailure&e){inner_failed=true;timedout=Clock::now()>deadline;failure=e.what();error=fine.residual_error(b,x,residual);history.push_back({double(iterations),error,seconds(start)});break;}++iterations;error=fine.residual_error(b,x,residual);}
    const double solve_s=seconds(start);const bool converged=error<1e-9&&!inner_failed;double difference=std::numeric_limits<double>::quiet_NaN(),agreement=difference;
    if(converged&&mode=='W'&&(reference.size()==0)){reference=x;reference_bound=error;}
    if(converged&&!(reference.size()==0)){difference=0.;for(Index i=0;i<fine.rows();++i)difference+=std::abs(x[i]-reference[i]);agreement=error+reference_bound;if(difference>agreement+1e-12)throw std::runtime_error("fine solution disagrees with reference beyond combined algebraic bounds");}
    std::uint64_t fingerprint=1469598103934665603ULL;for(double v:x){std::uint64_t bits;std::memcpy(&bits,&v,8);fingerprint=(fingerprint^bits)*1099511628211ULL;}
    std::uint64_t total_visits=0;double max_relative=0.,checks_s=0.,coarse_solve_s=0.;bool targets=true;for(const auto&check:monitor.checks){total_visits+=check.visits;max_relative=std::max(max_relative,check.relative);checks_s+=check.check_s;coarse_solve_s+=check.solve_s;targets=targets&&check.target_met;}
    rusage usage{};getrusage(RUSAGE_SELF,&usage);std::uint64_t rss=usage.ru_maxrss;
#ifndef __APPLE__
    rss*=1024;
#endif
    std::cout<<"{\"id\":\""<<id<<"\",\"mode\":\""<<mode<<"\",\"iterations\":"<<iterations<<",\"converged\":"<<(converged?"true":"false")<<",\"timedout\":"<<(timedout?"true":"false")<<",\"inner_failed\":"<<(inner_failed?"true":"false")<<",\"failure\":\""<<failure<<"\",\"solve_s\":"<<solve_s<<",\"error_bound\":";number(error);std::cout<<",\"l1_difference\":";number(difference);std::cout<<",\"agreement_bound\":";number(agreement);std::cout<<",\"fingerprint\":\""<<fingerprint<<"\",\"first_coarse_visits\":"<<total_visits<<",\"coarse_checks_s\":"<<checks_s<<",\"coarse_solve_s\":"<<coarse_solve_s<<",\"coarse_max_relative_residual\":";number(max_relative);std::cout<<",\"coarse_targets_met\":"<<(targets?"true":"false")<<",\"rss_bytes\":"<<rss<<",\"history\":[";
    for(std::size_t i=0;i<history.size();++i){if(i)std::cout<<',';std::cout<<'[';number(history[i][0]);std::cout<<',';number(history[i][1]);std::cout<<',';number(history[i][2]);std::cout<<']';}std::cout<<"],\"coarse_history\":[";
    for(std::size_t i=0;i<monitor.checks.size();++i){const auto&c=monitor.checks[i];if(i)std::cout<<',';std::cout<<"{\"outer\":"<<c.outer<<",\"visits\":"<<c.visits<<",\"rhs_l1\":";number(c.rhs_l1);std::cout<<",\"residual_l1\":";number(c.residual_l1);std::cout<<",\"relative\":";number(c.relative);std::cout<<",\"target_met\":"<<(c.target_met?"true":"false")<<'}';}std::cout<<"]}\n"<<std::flush;
  }
  return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
