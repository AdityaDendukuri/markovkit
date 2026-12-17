#define main rdme_sweep_main
#include "sweep_driver.cpp"
#undef main
int main() {
 Matrix a;a.ptr={0,2,5,7};a.column={0,1,0,1,2,1,2};a.diagonal={0,3,6};a.value={4.,-1.,-1.,5.,-2.,-2.,6.};
 double m[3][3]={{4,-1,0},{-1,5,-2},{0,-2,6}};Vec b{1.,2.,3.};double maximum=0.;
 for(double omega:{.5,.8,1.})for(bool reverse:{false,true}) {
  Vec actual{.2,-.5,.3},expected=actual,scratch(3);
  for(int sweep=0;sweep<2;++sweep) {
   Vec old=expected;
   for(int visit=0;visit<3;++visit){int i=reverse?2-visit:visit;double r=b[i];for(int j=0;j<3;++j)if(j!=i)r-=m[i][j]*expected[j];expected[i]=r/m[i][i];}
   for(int i=0;i<3;++i)expected[i]=old[i]+omega*(expected[i]-old[i]);
  }
  a.smooth(b,actual,2,reverse,false,scratch,omega);
  for(int i=0;i<3;++i)maximum=std::max(maximum,std::abs(actual[i]-expected[i]));
 }
 if(maximum>1e-13)throw std::runtime_error("whole-sweep damping differs from reference");
 std::cout<<"whole_sweep_max_error,"<<maximum<<'\n';
}
