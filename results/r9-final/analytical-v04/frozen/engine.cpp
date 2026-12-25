// C++17. SI; shaft/electrical power kW, terminal energy kWh.
// Static inputs only. No prediction of future leg times at the interface.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
using std::max; using std::min; using std::sqrt; using std::pow;
#ifndef GROUND_REFINE
#define GROUND_REFINE 1
#endif
#ifndef ROLL_LIMIT
#define ROLL_LIMIT 241.
#endif
#ifndef OBSTACLE_LIMIT
#define OBSTACLE_LIMIT 448.
#endif
constexpr double pi=3.141592653589793,g=9.80665,L=160934.4,limit=47.,Vnom=460.8,aux=1.5;
constexpr int fields=20, width=fields+10*6;
double rho(double h){return 1.225*pow(1-2.25577e-5*h,4.25588);}
double sq(double x){return x*x;}
double clip(double x,double a,double b){return max(a,min(x,b));}
struct Plane {
 double AR,S,lam,tc,tw,scale,span,fc,wa,kw,ref,pc,cl,cdp,clL,b,D,A,y,cover,m,W,area,e,vs,vc,va;
 double stations[4]{},chords[4]{},flapfrac;
 double strip(double lo,double hi) const {
   return 4*max(0.,hi-lo)/(b*(1+lam))*(1-(1-lam)*(lo+hi)/b);
 }
 // Finite downstream induction at quarter chord, continuity-based wake contraction.
 // Incidence term scales as V*w, flap term as w^2. Integrate increments over area.
 void blowing(double v,double a,double &clean,double &flap)const{
   clean=flap=0;
   if((flags&1)||a<=0)return;
   for(int i=0;i<N/2;i++){
     const double h=.25*chords[i],rr=.5*D;
     const double w=v+a*(1+h/sqrt(h*h+rr*rr));
     const double radius=rr*sqrt((v+a)/w);
     const double lo=max(.7,stations[i]-radius),hi=min(b/2,stations[i]+radius);
     const double dq=(w-v)*(w+v); // dimensional, well-defined at V=0
     clean+=v*(w-v)*strip(lo,hi);
     flap+=dq*strip(lo,min(.375*b,hi))/flapfrac;
   }
 }
 double liftcap(double v,double r,double a,bool flaps)const{
    double w,d;blowing(v,a,w,d);
    return .5*r*S*(cl*(v*v+w)+(flaps?(clL-cl)*(v*v+d):0));
 }
 int f,N,flags;
 bool fits;
 Plane(const double *u,int f_,int flags_): f(f_),flags(flags_){
  AR=7.5+7*u[0]; S=10.2+7.6*u[1]; lam=.35+.55*u[2]; tc=.09+.07*u[3]; tw=-1+5*u[4];
  scale=.8+.45*u[5]; span=.65+.30*u[6]; kw=100+40*u[9]; ref=46+30*u[10];pc=.8+.2*u[11];
  int air=int(u[12]*5),fl=int(u[13]*3);
  fc=fl? .15+.17*u[7]:0; wa=u[14]>=.5?.03+.09*u[8]:0;
  double cls[]={1.32,1.4,1.48,1.56,1.64}, cds[]={.0068,.0075,.0083,.0092,.0104};
  cl=cls[air]; cdp=cds[air]; clL=cl+fc*(fl==2?3:1.9);
  N=f<2?2:2*f;b=sqrt(AR*S);
  // Match total disk loading at equal rated power and scale. Flag 32 replays bay sizing only.
  // Distributed disks must also fit in the allocated lateral bay.
  const double bay=span*(b-1.4)/(1.10*N);
  D=1.524*scale*sqrt((kw/120.)*(2./N));
  if(flags&32)D=N>2?min(1.905,bay)*scale/1.25:1.524*scale;
  if(flags&64)D=1.524*scale*sqrt(2./N);
  A=N*pi*sq(D)/4;
  double inner=.7, clear=(b-1.4)/2;
  fits=D<=1.905 && (f<2? 2.2*D<=b-1.4: 1.1*N*D<=span*(b-1.4)+1e-9);
  // Trapezoidal wing. Integrate disk projections over the semi-wing.
  // Twin: inboard. Tip: half-disk. DEP: evenly spaced in available band.
  flapfrac=strip(inner,.375*b);
  double coverage=0, meanY=0;
  for(int i=0;i<N/2;i++){
   double station=f==1? b/2 : (f==0? .35*b/2 : inner+(i+.5)*span*clear/(N/2));
   double lo=max(inner,station-D/2),hi=min(b/2,station+D/2);
   double chord=2*S/(b*(1+lam))*(1-(1-lam)*(lo+hi)/b);
   stations[i]=station;chords[i]=2*S/(b*(1+lam))*(1-2*station*(1-lam)/b);
   coverage+=2*max(0.,hi-lo)*chord/S;
   meanY+=station*2/b/(N/2);
   if(f==0 && station-D/2<inner)fits=false;
  }
  y=meanY; cover=flags&1?0:coverage;
  double mp=.72*kw+6*N+2.5*N*y*y+2.*A;
  // Mass of load-sensitive spar proportional to net root bending.
  // 115 kg reference calibrated for the inboard twin with a 110 kg installation.
  double wing0=115*pow(S/14,.8)*pow(AR/11,.55)*pow(.125/tc,.30)*(1+.03*sq((lam-.5)/.4));
  double base=420+390+160+mp+35*fc+60*wa;
  double liftArm=4/(3*pi), Mref=1200*liftArm-110*.35;
  double mw=wing0;
  if(!(flags&2)){
   // solve mw=wing0*(0.5+0.5*((base+mw)*liftArm-mp*y)/Mref)
   mw=wing0*(.5+.5*(base*liftArm-mp*y)/Mref)/(1-.5*wing0*liftArm/Mref);
  }
  m=base+mw;W=m*g;
  vs=sqrt(2*W/(rho(0)*S*clL)); vc=1.23*sqrt(2*W/(rho(1500)*S*cl));va=1.30*vs;
  // Geometrically similar nacelle frontal area ~ motor volume^(2/3).
  double nac=(flags&4)? .005*N : .010*(N/2.)*pow(kw/N/60,2./3);
  area=.176+S*(cdp+.0012*sq((tc-.12)/.04)+.012*wa+.0018*fc)+nac+.006*A;
  e=.84-.065*sq((lam-.5)/.4)-.045*sq((tw-1.5)/2.5);
 }
 double vi(double v,double r,double p)const{
  double z=p*860/(2*r*A);
  double a=min(std::cbrt(z),z/max(1.,v*v));
  for(int k=0;k<5;k++)a-=(a*sq(v+a)-z)/((v+a)*(v+3*a));
  return a;
 }
 double ground_accel(double v,double vlo,double r)const{
    const double a=vi(v,r,kw), thrust=kw*860/(v+a);
    // Smooth increase in lift utilization during rotation, zero to full ground unloading.
    double u=clip((v/vlo-.85)/.15,0.,1.);u=u*u*(3-2*u);
    const double cap=liftcap(v,r,a,true);
    const double Lg=min(W,cap*(.30+u*(1./sq(1.15)-.30)));
    const double q=.5*r*v*v;
    const double extra=.5*r*cover*(sq(v+a)-v*v);
    const double flap=fc>0?.085:0.;
    const double parasitic=q*(area+flap*S)+extra*S*(cdp+.0012*sq((tc-.12)/.04)+.0018*fc+flap);
    const double induced=sq(Lg)/((q+extra)*S*pi*AR*e*(1+wa));
    return (thrust-parasitic-induced-.025*(W-Lg))/m;
 }
 double drag(double v,double r,double a,bool flaps,bool cruise,double load=1.)const{
  flaps=flaps && fc>0;
  double q=.5*r*v*v;
  double wing=S*(cdp+.0012*sq((tc-.12)/.04)+.0018*fc+(flaps?.085*fc:0));
  double extra=cover*(sq(1+a/v)-1);
  // Two zones: loading proportional to local dynamic pressure.
  double spread=cover*(1-cover)*sq((sq(1+a/v)-1)/(1+extra));
  double di=sq(load*W)/(q*S*pi*AR*e*(1+wa));
  // No generic tip bonus. Flag 8 isolates the old constant-credit assumption.
  double relief=(f==1 && cruise && (flags&8))?.075:0;
  return q*(area+(flaps?.085*fc*S:0)+wing*extra)+di*(1-relief)*(1+spread);
 }
 double net(double v,double r,double p,bool flap=false,bool cruise=false)const{
  double a=vi(v,r,p);
  return p*860/(v+a)-drag(v,r,a,flap,cruise);
 }
 double trim(double v,double r,bool cruise)const{
  double l=0,h=kw*1.3;
  for(int i=0;i<24;i++){ double p=(l+h)*.5;if(net(v,r,p,false,cruise)>0)h=p;else l=p;}
  return (h+l)*.5;
 }
};
struct State{double t=0, E=0, z=1, v=0, x=0;};
struct Rate{double a,I,P;};
struct Flight {
 Plane p; State q;
 double *o, R, hstep; int mode,flags; int first=0; bool extend;
 double ampCruise=0,downX=1350/.05,appX=150/std::tan(3*pi/180);
 Flight(const double *u,int f,double *out,int mode_,int flags_,double step,double resist):
 p(u,f,flags_),o(out),R(resist*128/50),hstep(step),mode(mode_),flags(flags_){extend=mode!=0;}
 double ocv(double z)const{
   // Piecewise linear cell OCV proxy; constant resistance at reference temperature.
   return 128*(z>.8?3.96+1.2*(z-.8):z>.5?3.65+(.31/.3)*(z-.5):
            z>.18?3.32+(.33/.32)*(z-.18):3.+(.32/.18)*max(0.,z));
 }
 double current(double z,double kW)const{
   double a=ocv(z);return 2000*kW/(a+sqrt(max(0.,a*a-4000*R*kW)));
 }
 double terminal(double z,double i)const{return i*(ocv(z)-i*R)*.001;}
 double maxP(double z)const{
  double bound=std::min(500.,max(0.,(ocv(z)-320)/R));
  return max(0.,min(p.kw,.94*(terminal(z,bound)-aux)));
 }
 // mode 0 = online. 1 = repeat terminal SOC after reserve crossing.
 // mode 2 = stiff nominal DC supply after that same checkpoint.
 // mode 3 = integrate past dispatch reserve only while battery equations remain valid.
 double available(double z,double currentCmd) const{
   if((flags&16)||(first&&mode==2))return min(p.kw,.94*(Vnom*currentCmd*.001-aux));
   return max(0.,min(maxP(z),.94*(terminal(z,currentCmd)-aux)));
 }
 void record(int j){
  double *s=o+fields+6*(j-1);
  s[0]=q.x; s[1]=q.t; s[2]=q.E; s[3]=q.z; s[4]=q.v;s[5]=lastI;
 }
 double lastI=0;
 bool checkpoint(int j){
  // Request a finer replay before classifying this endpoint. Never
  // trigger refinement on a simulated suffix beyond a dispatch stop.
  if(!first && (flags&128) && std::abs(q.E-limit)<=.03){o[0]=-9;return false;}
  record(j);o[1]=j;
  if(!first && q.E>limit){first=j;o[2]=j;}
  if(first && !extend && j<10){o[0]=1;return false;}
  if(j==10){o[0]=first?2:3; o[3]=q.t/60;o[4]=q.E;}
  return true;
 }
 bool fail(int code){o[0]=code;return false;}
 bool frozen()const{return first&&(mode==1||mode==2);}
 bool hold(double t,double dx,double v,double shaft){
   double el=shaft/.94+aux;
   double i=current(q.z,el); i=current(q.z-.5*t*i/540000,el);
   double z=q.z-i*t/540000;
   if(z<0||i>500||ocv(z)-i*R<320)return fail(-8);
   q.z=z;q.t+=t;q.x+=dx;q.v=v;q.E+=el*t/3600;lastI=i;return true;
 }
 Rate force(double v,double z,double r,double grade,int leg)const{
   bool cruise=leg<=8;
   double sinG=grade/sqrt(1+grade*grade),pcmd;
   double brake=0;
   if(cruise){
      pcmd=available(z,ampCruise);
      // Low speed protection: add power below 1.2 clean stall. Never exceed pack or rating.
      double guard=1.20*sqrt(2*p.W/(r*p.S*p.cl));
      if(v<guard) pcmd+=clip((guard-v)/(guard*.05),0.,1.)*(maxP(z)-pcmd);
   }
   else{
    // Speed governor with airbrake drag on descent/approach. No regeneration.
    double set=leg==9?min(p.ref,max(48.,p.vc)):p.va;
    double a=clip((set-v)/15.,-1.2,1.2);
    double T=p.drag(v,r,0,leg==10,false)-p.W*sinG+p.m*a;
    brake=max(0.,-T);
    pcmd=min(maxP(z),max(0.,T)*(v+sqrt(v*v+2*max(0.,T)/(r*p.A)))/1720);
   }
   double el=pcmd/.94+aux;
   double i=current(z,el);
   return {(p.net(v,r,pcmd,leg==10,cruise)+p.W*sinG-brake)/p.m,i,el};
 }
 bool advance(int j,double len,double startH,double grad){
  // Integrate specific kinetic energy, time, charge and energy along x by midpoint.
  double sec=sqrt(1+grad*grad);
  int steps=int(std::ceil(len/hstep));
  double dx=len/steps,ds=dx*sec;
  for(int n=0;n<steps;n++){
   double r=rho(startH-grad*(n+.5)*dx);
   auto a=force(q.v,q.z,r,grad,j);
   double vm=sqrt(max(0.,q.v*q.v+ds*a.a));
   if(vm<10)return fail(-7);
   double zm=q.z-(frozen()?0:.5*ds*a.I/(q.v*540000));
   auto b=force(vm,zm,r,grad,j);
   double dt=ds/vm, z=q.z-(frozen()?0:dt*b.I/540000);
   if(z<0||b.I>500.0001||ocv(zm)-b.I*R<319.99999)return fail(-8);
   q.v=sqrt(max(0.,q.v*q.v+2*ds*b.a));
   if(q.v<sqrt(2*p.W/(r*p.S*(j==10?p.clL:p.cl))))return fail(-7);
   q.z=z;q.t+=dt;q.E+=b.P*dt/3600;q.x+=dx;lastI=b.I;
  }
  return checkpoint(j);
 }
 void run(){
  o[0]=0;o[1]=o[2]=0;o[5]=p.m;o[6]=p.cover;o[13]=p.D;o[14]=p.A;o[7]=p.vs;o[8]=p.ref;
  if(!p.fits){fail(-1);return;}
  if(p.m>1360.78){fail(-2);return;}
  if(p.vs>31){fail(-3);return;} // keep power-off stall test independent
  if(p.ref<p.vc){fail(-5);return;}
  const double r=rho(0);
  // Solve cap at liftoff for a 1.15 equivalent speed margin.
  double low=0,high=p.vs*1.15;
  for(int j=0;j<27;j++){
    const double v=.5*(low+high);
    if(p.liftcap(v,r,p.vi(v,r,p.kw),true)<p.W*1.15*1.15)low=v;
    else high=v;
  }
  const double vlo=high;
  o[16]=p.liftcap(vlo,r,p.vi(vlo,r,p.kw),true)/p.W;
  if(std::abs(o[16]-1.15*1.15)>1.e-5){fail(-10);return;}
  // Integrate dt=dv/a and dx=v*dt using two panels and Gauss-Legendre quadrature.
  double tg=0,xg=0;
  constexpr double nodes[]={.9602898564975363,.7966664774136267,.525532409916329,.1834346424956498};
  constexpr double weights[]={.1012285362903763,.2223810344533745,.3137066458778873,.362683783378362};
  constexpr int ng=GROUND_REFINE;
  for(int k=0;k<2;k++){
    double step=vlo*(k?.15:.85)/ng;
    for(int i=0;i<ng;i++)for(int j=0;j<4;j++)for(double side:{-1.,1.}){
      double v=(k?.85*vlo:0)+(i+.5+.5*side*nodes[j])*step;
      double acc=p.ground_accel(v,vlo,r);
      if(acc<=0){fail(-4);return;}
      double dt=.5*weights[j]*step/acc;
      tg+=dt;xg+=v*dt;
    }
  }
  o[9]=xg;o[10]=vlo;
  if(xg>ROLL_LIMIT){fail(-4);return;}
  double preq=p.trim(p.ref,rho(1500),true);
  o[11]=preq;
  if(preq>p.kw){fail(-6);return;}
  ampCruise=(preq/.94+aux)*1000/Vnom;
  if(!hold(tg,xg,vlo,p.kw)||!checkpoint(1))return;
  // Screen height: circular pull-up followed by straight climb at rated power.
  // Prescribed path, airspeed from work-energy, lift demand includes normal acceleration.
  const double Rturn=vlo*vlo/(.15*g), H=15.24;
  const double grad=.80*p.net(vlo,r,p.kw,true)/p.W;
  if(grad<=0 || grad>=1){fail(-11);return;}
  const double angle=min(std::asin(grad),std::acos(1-H/Rturn));
  double arcH=Rturn*(1-std::cos(angle)), tc=0, dx50=0, v2=vlo*vlo;
  for(int arc=1;arc>=0;--arc){
    const double len=arc?Rturn*angle:max(0.,(H-arcH)/std::sin(angle));
    int n=int(std::ceil(len*GROUND_REFINE/5.));
    if(!n)continue;
    double ds=len/n;
    for(int j=0;j<n;j++){
      double th=arc?(j+.5)*ds/Rturn:angle, sn=std::sin(th),cs=std::cos(th);
      double alt=arc?Rturn*(1-cs):arcH+(j+.5)*ds*sn;
      double air=rho(alt),vm=sqrt(v2);
      double acc=0;
      for(int it=0;it<2;it++){
        double a=p.vi(vm,air,p.kw),nl=cs+(arc?vm*vm/(Rturn*g):0.);
        if(p.liftcap(vm,air,a,true)<nl*p.W){fail(-12);return;}
        acc=(p.kw*860/(vm+a)-p.drag(vm,air,a,true,false,nl))/p.m-g*sn;
        if(v2+2*ds*acc<=0){fail(-11);return;}
        if(!it)vm=sqrt(v2+ds*acc);
      }
      v2+=2*ds*acc; tc+=ds/vm;dx50+=ds*cs;
    }
  }
  o[17]=xg+dx50;o[18]=sqrt(v2);o[19]=tg;
  if(o[17]>OBSTACLE_LIMIT){fail(-11);return;}
  if(!hold(tc,dx50,sqrt(v2),p.kw))return;
  // Piecewise linear speed-versus-height. Resolve energy balance as the
  // aircraft accelerates, with takeoff flap retained until the first gate.
  for(int j=2;j<=3;j++){
   double vend=j==2?p.vc:p.ref,pc=p.pc*p.kw,v0=q.v, start=j==2?H:750., height=j==2?750.-H:750.,dv=(vend-v0)/height;
   int m=int(std::ceil(height/(hstep/5)));
   double dh=height/m,t0=q.t-(j==2?tc:0.);
   for(int k=0;k<m;k++){
    double v=v0+(k+.5)*dh*dv,rh=rho(start+(k+.5)*dh);
    double excess=p.net(v,rh,pc,j==2)*v;
    double roc=excess/(p.m*(g+v*dv));
    if(roc<=0||roc>=v){fail(-5);return;}
    if(p.liftcap(v,rh,p.vi(v,rh,pc),j==2)<p.W){fail(-5);return;}
    double dt=dh/roc;
    if(q.t-t0+dt>750./1.5){fail(-5);return;} // no positive later time can recover mean climb rate
    if(!hold(dt,dt*sqrt(v*v-roc*roc),v0+(k+1)*dh*dv,pc))return;
   }
   if(750./(q.t-t0)<1.5){fail(-5);return;}
   if(!checkpoint(j))return;
  }
  double c=(L-downX-appX-q.x)/5;
  if(c<=0){fail(-5);return;}
  // No time forecast in online mode.
  if(extend)o[12]=q.t+5*c/p.ref+std::hypot(downX,1350)/min(p.ref,max(48.,p.vc))+std::hypot(appX,150)/p.va;
  for(int j=4;j<=8;j++)if(!advance(j,c,1500,0))return;
  if(!advance(9,downX,1500,.05))return;
  advance(10,appX,150,150/appX);
 }
};
extern "C" void simulate(const double* u,int n,int f,double *out,int mode,int flags,double step,double res){
 #pragma omp parallel for schedule(static) if(n>=1000)
 for(int i=0;i<n;i++){
   double *r=out+i*width;
   Flight(u+15*i,f,r,mode,flags,step,res).run();
   if(r[0]==-9){
    std::fill(r,r+width,NAN);
    Flight(u+15*i,f,r,mode,flags&127,15.625,res).run();
    r[15]=1;
   }else r[15]=0;
 }
}
