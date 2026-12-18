#define main previous_paper_main
#include "paper_driver_large.cpp"
#undef main
#include <sstream>

void configure(Level &level,int pre,int post,int visits,double omega) {
  for(Level *p=&level;p;p=p->coarse.get()){
    p->p.sweeps=std::max(1,std::max(pre,post));p->p.pre_sweeps=pre;p->p.post_sweeps=post;p->p.cycles=visits;p->p.omega=omega;
  }
}
void number(double x){if(std::isfinite(x))std::cout<<x;else std::cout<<"null";}
int main(int argc,char**argv){try{
 if(argc<4)throw std::runtime_error("batch_scan VOXELS CAP INITIAL [--smoother-threads N] [--parallel-min-rows N]");Parameters p;p.cells=std::stoi(argv[1]);p.cap=std::stoi(argv[2]);p.initial=std::stoi(argv[3]);p.shift=.05;p.diffusion=1;p.smoother="block-ilu";p.sweeps=1;p.cycles=2;p.initial_centers=true;
 for(int i=4;i<argc;++i){
  const std::string arg=argv[i];if(i+1>=argc)throw std::runtime_error("missing value for "+arg);
  if(arg=="--smoother-threads")p.smoother_threads=std::stoi(argv[++i]);
  else if(arg=="--parallel-min-rows")p.parallel_min_rows=parse_parallel_min_rows(argv[++i]);
  else throw std::runtime_error("unknown batch option "+arg);
 }
 if(p.parallel_min_rows<1)throw std::runtime_error("parallel minimum rows must be positive");
 const int supplied_threads=verify_smoother_threads(p.smoother_threads);
 auto start=Clock::now();Level level(p);double setup=seconds(start);Vec initial(level.rows(),0.),b(level.rows(),0.),x(level.rows()),residual(level.rows()),reference;double reference_bound=0;
 std::vector<int> n(p.cells,0);for(int k=0;k<p.initial;++k)++n[((2*k+1)*p.cells)/(2*p.initial)];initial[level.space.rank(n,p.initial)]=1.;for(Index i=0;i<level.rows();++i)b[i]=p.shift*initial[i];
 std::cout<<std::setprecision(17)<<"{\"ready\":true,\"batch_protocol\":2,\"states\":"<<level.rows()<<",\"smoother_threads\":"<<p.smoother_threads<<",\"supplied_threads\":"<<supplied_threads<<",\"parallel_blocks\":"<<level.parallel_blocks()<<",\"storage_bytes\":"<<level.bytes()<<",\"setup_s\":"<<setup<<"}\n"<<std::flush;
 Vec error_initial(level.rows()),inverse_sqrt_pi(level.rows()),zero(level.rows(),0.);
 std::vector<double> logfactorial(p.cap+1);for(int k=0;k<=p.cap;++k)logfactorial[k]=std::lgamma(k+1.);
 std::vector<std::size_t> sector_size(p.cap+1);for(auto total:level.population)++sector_size[total];
 auto hash=[](std::uint64_t v){v^=v>>30;v*=0xbf58476d1ce4e5b9ULL;v^=v>>27;v*=0x94d049bb133111ebULL;return v^(v>>31);};
 level.space.each([&](Index i,const std::vector<int>&counts,int total){double logpi=logfactorial[total]-total*std::log(double(p.cells));for(int n:counts)logpi-=logfactorial[n];double root=std::exp(.5*logpi);inverse_sqrt_pi[i]=1/root;double u=double(hash(i+1729)>>11)*0x1.0p-53-.5;error_initial[i]=root*u/std::sqrt(double(sector_size[total]));});
 auto error_norm=[&](const Vec&v){long double norm=0;for(Index i=0;i<level.rows();++i){double z=v[i]*inverse_sqrt_pi[i];norm+=(long double)z*z;}return std::sqrt(double(norm));};
 double initial_norm=error_norm(error_initial);for(double&v:error_initial)v/=initial_norm;
 std::string line;
 while(std::getline(std::cin,line)){
  std::istringstream input(line);std::vector<std::string> fields;std::string field;
  while(input>>field)fields.push_back(field);
  if(fields.empty())continue;
  if(fields.size()!=6 && fields.size()!=7)throw std::runtime_error("expected id pre post cycle weight limit timeout (or legacy id nu cycle weight limit timeout)");
  const bool legacy=fields.size()==6;const std::string id=fields[0];
  const int pre=std::stoi(fields[1]),post=legacy?pre:std::stoi(fields[2]);
  const int offset=legacy?0:1,visits=std::stoi(fields[2+offset]),hundredth=std::stoi(fields[3+offset]),limit=std::stoi(fields[4+offset]);
  const double timeout=std::stod(fields[5+offset]);
  if(pre<0||pre>3||post<0||post>3||pre+post==0||visits<1||visits>2||hundredth<1||hundredth>=200||limit<1||!(timeout>0)||!std::isfinite(timeout))throw std::runtime_error("invalid scan request");
  double omega=hundredth/100.;configure(level,pre,post,visits,omega);bool error_probe=id.rfind("error_",0)==0;const Vec&rhs=error_probe?zero:b;x=error_probe?error_initial:initial;
  start=Clock::now();double error=error_probe?error_norm(x):level.residual_error(rhs,x,residual);int iterations=0;bool timedout=false;std::vector<std::array<double,3>> history;
  while(true){history.push_back({double(iterations),error,seconds(start)});if((!error_probe&&error<1e-9)||error==0||!std::isfinite(error)||error>1e8||iterations>=limit)break;if(seconds(start)>timeout){timedout=true;break;}level.cycle(rhs,x);++iterations;error=error_probe?error_norm(x):level.residual_error(rhs,x,residual);}
  double solve=seconds(start),mass=std::accumulate(x.begin(),x.end(),0.);bool converged=!error_probe&&error<1e-9;double difference=std::numeric_limits<double>::quiet_NaN(),bound=difference;
  if(converged&&pre==1&&post==1&&visits==2&&hundredth==100&&(reference.size()==0)){reference=x;reference_bound=error;}
  if(converged&&!(reference.size()==0)){difference=0;for(Index i=0;i<level.rows();++i)difference+=std::abs(x[i]-reference[i]);bound=error+reference_bound;if(difference>bound+1e-12)throw std::runtime_error("solution disagreement exceeds residual bound");}
  std::uint64_t fingerprint=1469598103934665603ULL;for(double v:x){std::uint64_t bits;std::memcpy(&bits,&v,8);fingerprint=(fingerprint^bits)*1099511628211ULL;}
  rusage use{};getrusage(RUSAGE_SELF,&use);
  std::uint64_t rss_bytes=use.ru_maxrss;
#ifndef __APPLE__
  rss_bytes*=1024;
#endif
  std::cout<<"{\"id\":\""<<id<<"\",\"sweeps\":";if(pre==post)std::cout<<pre;else std::cout<<"null";std::cout<<",\"pre_sweeps\":"<<pre<<",\"post_sweeps\":"<<post<<",\"cycles\":"<<visits<<",\"smoother_threads\":"<<p.smoother_threads<<",\"observed_smoother_threads\":"<<level.observed_smoother_threads()<<",\"parallel_blocks\":"<<level.parallel_blocks()<<",\"omega\":"<<omega<<",\"iterations\":"<<iterations<<",\"error_bound\":";number(error_probe?std::numeric_limits<double>::quiet_NaN():error);std::cout<<",\"metric_kind\":\""<<(error_probe?"weighted_random_error":"l1_residual_bound")<<"\",\"metric_value\":";number(error);std::cout<<",\"converged\":"<<(converged?"true":"false")<<",\"timedout\":"<<(timedout?"true":"false")<<",\"solve_s\":"<<solve<<",\"mass\":";number(mass);std::cout<<",\"min_probability\":";number(*std::min_element(x.begin(),x.end()));std::cout<<",\"l1_difference\":";number(difference);std::cout<<",\"agreement_bound\":";number(bound);std::cout<<",\"rss_bytes\":"<<rss_bytes<<",\"fingerprint\":\""<<fingerprint<<"\",\"history\":[";
  for(std::size_t i=0;i<history.size();++i){if(i)std::cout<<',';std::cout<<'[';number(history[i][0]);std::cout<<',';number(history[i][1]);std::cout<<',';number(history[i][2]);std::cout<<']';}std::cout<<"]}\n"<<std::flush;
 }
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
