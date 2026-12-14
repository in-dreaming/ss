// Transport the previous elastic state with the animated rig. Keep the solver's relative motion within costume-specific radii.
@group(0) @binding(0) var<storage,read_write> pos:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> vel:array<vec4f>;
@group(0) @binding(2) var<storage,read> oldGuide:array<vec4f>;
@group(0) @binding(3) var<storage,read> guide:array<vec4f>;
@group(0) @binding(4) var<storage,read> params:array<vec4f>; // max excursion, carrier fraction, memory, velocity decay
@compute @workgroup_size(64) fn transport(@builtin(global_invocation_id) g:vec3u) {
 let i=g.x;if(i>=arrayLength(&params)){return;}
 let p=pos[i];let v=vel[i];let opt=params[i];
 let previous=oldGuide[i].xyz;let anchor=guide[i].xyz;
 let delta=anchor-previous;
 var rel=(p.xyz-previous)*opt.z-delta*(1.0-opt.y);
 rel*=min(1.0,opt.x/max(1e-7,length(rel)));
 pos[i]=vec4f(anchor+rel,p.w);
 vel[i]=vec4f(v.xyz*opt.w,v.w);
}
