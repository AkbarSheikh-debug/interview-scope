#include <memx/accl/MxAcclMT.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cmath>
#include <vector>
int main(int argc,char** argv) {
try {
 if(argc<3) return 10;
 MX::Runtime::MxAcclMT accl(std::filesystem::path(argv[1]),{0},{true,true},false,{20,250,false,16,21},{false,0},"127.0.0.1",10000,false);
 auto m=accl.get_model_info(0);
 if(m.num_in_featuremaps!=1 || m.num_out_featuremaps!=12 || m.in_featuremap_sizes[0]!=640*640*3) return 11;
 std::cout<<"MX3 shared device=0 chips="<<accl.get_dfp_num_chips()<<" input="<<m.in_featuremap_sizes[0]<<"\n";
 const std::vector<std::string> expected_names{"258","260","262","264","266","268","270","272","274","276","278","280"};
 const std::vector<size_t> expected_sizes{6400,1600,400,25600,6400,1600,6400,1600,400,64000,16000,4000};
 if(m.output_layer_names!=expected_names || m.out_featuremap_sizes!=expected_sizes) return 16;
 std::vector<std::vector<float>> all(m.num_out_featuremaps); std::vector<float*> outputs;
 for(size_t k=0;k<all.size();k++){all[k].resize(m.out_featuremap_sizes[k]);outputs.push_back(all[k].data());std::cout<<m.output_layer_names[k]<<" "<<all[k].size()<<"\n";}
 for(int id=2;id<argc;id++){
  std::ifstream i(argv[id],std::ios::binary); std::vector<unsigned char> bgr(640*640*3);
  if(!i.read(reinterpret_cast<char*>(bgr.data()),bgr.size())||i.peek()!=EOF) return 12;
  std::vector<float> in(640*640*3);
  for(int c=0;c<3;c++)for(int j=0;j<640*640;j++)in[c*640*640+j]=bgr[3*j+c];
  std::vector<float*> inputs{in.data()};
  if(!accl.send_input(inputs,0,0,3000)||!accl.receive_output(outputs,0,0,3000)) return 13;
  for(size_t k=0;k<all.size();k++){std::ofstream dst(std::string(argv[id])+"."+std::to_string(k)+".mx3.f32",std::ios::binary);dst.write(reinterpret_cast<const char*>(all[k].data()),all[k].size()*sizeof(float));if(!dst)return 14;for(float f:all[k])if(!std::isfinite(f))return 15;}
  std::cout<<argv[id]<<": 12 finite outputs\n";
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 20;}
}
