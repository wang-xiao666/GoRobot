#version 430
// Orthographic inspection cameras and an optional elevated product view.
uniform vec3 tip, bore, toolAxis, boreAxis;
uniform float radius, lead, turns, light, field, centerZ, side;
uniform int hero, samples;
out vec4 color;
const float tau=6.2831853;
float hash(vec2 p) {
    vec3 q=fract(p.xyx*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
mat3 basis(vec3 z){
    vec3 y=normalize(cross(z,vec3(1,0,0)));
    return transpose(mat3(cross(y,z),y,z));
}
mat3 M,B;
float cylinder(float r,float h,float bevel){
    vec2 q=vec2(r,h)+bevel;
    return min(max(q.x,q.y),0.)+length(max(q,0.))-bevel;
}
float thread(vec3 p,float spin){
    float t=p.z/lead-atan(p.y,p.x)/tau-spin;
    return clamp(abs(fract(t+.5)-.5)*2.8-.15,0.,1.)*.49*lead;
}
// Distances are conservative near the thread flanks. y selects the material.
vec2 scene(vec3 x){
    vec3 a=M*(x-tip), b=B*(x-bore);
    float r=length(a.xy), s=length(b.xy);
    float d=cylinder(r-radius-5.,abs(a.z-33.)-15.,.55);
    float mat=2.;
    float nose=cylinder(r-radius-3.,abs(a.z-17.8)-.85,.25);
    if(nose<d){d=nose; mat=1.;}
    float shaft=cylinder(r-radius,abs(a.z-9.)-9.,.52);
    if(lead>0. && shaft<3.) shaft=(shaft+thread(a,turns))*.54;
    if(shaft<d){d=shaft;mat=0.;}
    float chuck=cylinder(r-15.,abs(a.z-54.)-5.95,.65);
    chuck=max(chuck,.43-abs(a.z-56.));
    if(chuck<d){d=chuck;mat=3.;}
    float housing=cylinder(r-17.,60.-a.z,.9);
    if(housing<d){d=housing;mat=4.;}
    float outer=cylinder(s-radius-9.,abs(b.z+16.5)-16.5,.5);
    float inner=radius+(lead>0.?.34:.48)-s+max(0.,b.z+1.);
    if(lead>0. && abs(inner)<3. && outer<.1) inner=(inner-thread(b,0.))*.54;
    float fixture=max(outer,inner);
    if(fixture<d){d=fixture;mat=5.;}
    float seat=cylinder(s-24.,abs(b.z+35.5)-2.5,.55);
    if(seat<d){d=seat;mat=6.;}
    vec3 q=abs(b+vec3(0.,0.,46.))-vec3(41.,40.,7.);
    float base=length(max(q,0.))+min(0.,max(max(q.x,q.y),q.z))-1.;
    if(base<d){d=base;mat=7.;}
    if(x.z+54.<d){d=x.z+54.;mat=8.;}
    return vec2(d,mat);
}
vec3 normal(vec3 x){
    vec2 e=vec2(.012,-.012);
    return normalize(e.xyy*scene(x+e.xyy).x+e.yyx*scene(x+e.yyx).x+
                     e.yxy*scene(x+e.yxy).x+e.xxx*scene(x+e.xxx).x);
}
float band(float v,float c,float w,float soft){
    return 1.-smoothstep(w,w+soft,abs(v-c));
}
vec3 studio(vec3 r,float rough){
    float u=atan(r.y,r.x)+light*.35;
    float z=r.z;
    vec3 col=mix(vec3(.085,.108,.14),vec3(.58,.64,.74),smoothstep(-.32,.93,z));
    col*=.36+.64*smoothstep(-.25,.1,z);
    col+=vec3(1.,.89,.73)*band(sin(u+1.3),0.,.12,rough)*3.3*smoothstep(-.6,.2,z);
    col+=vec3(.82,.93,1.)*band(sin(u-.55),0.,.31,rough)*band(z,.44,.38,rough)*2.8;
    col*=1.-.86*band(sin(u-.03),0.,.16,rough);
    col+=vec3(2.2)*band(z,.83,.035,rough*.45);
    return col;
}
vec3 backdrop(vec3 p){
    float x=p.x+p.y+light*10., y=p.z;
    vec3 c=mix(vec3(.055,.081,.116),vec3(.36,.405,.46),smoothstep(-52.,55.,y));
    c*=1.-.46*band(sin(.046*x),0.,.26,.55);
    c+=vec3(.72,.78,.87)*band(y,45.,2.,6.)*smoothstep(-20.,18.,x);
    c+=vec3(.4,.24,.12)*band(x,-41.,3.,8.)*band(y,7.,8.,11.);
    c*=1.-.58*band(y,-12.,5.,7.);
    return c;
}
vec3 ray(vec3 ro,vec3 rd) {
    float t=0.;
    vec2 hit;
    for(int i=0;i<120;i++){
        hit=scene(ro+t*rd);
        if(hit.x<.009 || t>210.)break;
        t+=hit.x;
    }
    if(t>210. || hit.x>.012)return backdrop(ro+rd*110.);
    vec3 x=ro+t*rd,n=normal(x),p=M*(x-tip),b=B*(x-bore);
    vec3 l=normalize(vec3(.42+.3*light,-.55,1.));
    float ao=1.;
    for(int i=1;i<=4;i++){
        float h=float(i*i)*.65;
        ao-=.17*clamp(1.-scene(x+h*n).x/h,0.,1.);
    }
    float shade=1.;
    float travel=.17;
    for(int i=0;i<16;i++){
        float h=scene(x+.04*n+l*travel).x;
        shade=min(shade,4.*h/travel);
        travel+=clamp(h,.18,9.);
        if(travel>60.||h<.02)break;
    }
    float key=max(0.,dot(n,l))*max(0.,shade);
    float f=pow(1.-clamp(dot(n,-rd),0.,1.),4.);
    float a=atan(p.y,p.x)+turns*tau;
    float g=hit.y<5.?p.z:b.z;
    float grain=hash(vec2(floor(g*27.),0.))-.5;
    float noise=hash(floor(x.xy*45.+x.z*37.))-.5;
    float rough=.14+grain*.05;
    vec3 albedo=vec3(.49,.54,.60);
    float metal=.92;
    if(hit.y==1.||hit.y==6.)albedo=vec3(.3,.32,.36);
    if(hit.y==2.){
        albedo=vec3(.145,.178,.22);
        if(band(p.z,22.,1.48,.02)+band(p.z,41.,1.48,.02)>.5)
            return vec3(.009,.55,.78)*(.61+.39*key)*ao;
        if(abs(p.z-31.5)<5.) {
            float knurl=sin(a*64.+p.z*3.)*sin(a*64.-p.z*3.);
            albedo*=.6+.35*knurl;
            rough=.38;
        }
        if(abs(abs(p.z-31.5)-5.5)<.28)albedo*=.1;
        if(cos(a)>.991 && abs(p.z-31.5)<3.9)albedo=vec3(.94);
    }
    if(hit.y==3.) {
        if(cos(a*12.)>.56&&p.z<54.)albedo*=.24;
    }
    if(hit.y==4.||hit.y==7.){
        albedo=vec3(.043,.061,.083);
        metal=.39;
        rough=.45;
    }
    if(hit.y==5.){
        if(length(b.xy)>radius+8.8){
            if(abs(b.z+6.)<1.5||abs(b.z+26.)<1.5)
                return vec3(1.,.286,.006)*(.65+.35*key)*ao;
            if(abs(abs(b.z+16.)-5.6)<.36)albedo*=.22;
            if(abs(b.z+16.)<4.8)albedo*=.62;
        }else if(b.z>-.1){
            grain=hash(vec2(floor(length(b.xy)*28.),0.))-.5;
        }else albedo*=.42;
    }
    if(hit.y==8.){
        albedo=vec3(.18,.2,.225);
        if(abs(fract(x.x/30.)-.5)<.04)albedo*=.24;
        rough=.6;
        metal=.2;
    }
    vec3 env=studio(reflect(rd,n),rough);
    vec3 c=albedo*(.38+key*1.2)*(1.-metal*.91)+env*mix(vec3(.045),albedo,metal)*(.75+.25*shade);
    c+=f*env*.28;
    return max(c*ao*(1.+.16*grain+.09*noise),0.);
}
void main(){
    vec3 eye=gl_FragCoord.x<side?vec3(0,-1,0):vec3(1,0,0);
    if(hero==1)eye=normalize(vec3(.54,-1.,.38));
    vec3 right=normalize(cross(vec3(0,0,1),eye));
    vec3 up=cross(eye,right);
    vec2 uv=(gl_FragCoord.xy/side-vec2(.5))*vec2(1,-1);
    if(hero==0&&gl_FragCoord.x>side)uv.x-=1.;
    M=basis(toolAxis);
    B=basis(boreAxis);
    vec3 c=vec3(0);
    for(int i=0;i<samples;i++){
        vec2 delta=(vec2(fract(float(i)*.75487766),fract(float(i)*.5698403))-.5)/side;
        vec3 target=vec3(0,0,centerZ)+field*((uv.x+delta.x)*right+(uv.y+delta.y)*up);
        c+=ray(target+eye*110.,-eye);
    }
    c/=float(samples);
    c*=1.-.44*dot(uv,uv);
    c=c*(2.51*c+.03)/(c*(2.43*c+.59)+.14);
    color=vec4(pow(clamp(c,0.,1.),vec3(.4545)),1.);
}
