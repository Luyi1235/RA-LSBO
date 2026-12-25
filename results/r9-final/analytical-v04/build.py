from pathlib import Path
import subprocess as sp
sp.run(['sha256sum','-c','frozen.sha256'],check=True)
# Share the exact screening prefix up to the start of cruise. The optimizer
# receives one Boolean only. No post-climb energy, time or status is computed.
s=Path('frozen/engine.cpp').read_text()
s=s[:s.index('  // No time forecast in online mode.')] + '''
  o[0]=10;
 }
};
extern "C" void screen(const double* u,int n,int* fam,int* ok){
 for(int i=0;i<n;i++){
   double out[width]={};
   Flight(u+15*i,fam[i],out,0,128,125.,.025).run();
   if(out[0]==-9) Flight(u+15*i,fam[i],out,0,0,15.625,.025).run();
   ok[i]=(out[0]==10);
 }
}
'''
sp.run(['g++','-std=c++17','-O3','-shared','-fPIC','-x','c++','-','-o','screen.so'],input=s.encode(),check=True)
sp.run(['g++','-std=c++17','-O3','-shared','-fPIC','frozen/engine.cpp','-o','frozen/engine.so'],check=True)
