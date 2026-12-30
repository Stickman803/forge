import ctypes as C, os, sys
d=C.WinDLL("atiadlxx.dll")
M=C.CFUNCTYPE(C.c_void_p,C.c_int); keep=[]
def al(n):
    b=C.create_string_buffer(n); keep.append(b); return C.addressof(b)
cb=M(al); ctx=C.c_void_p()
print("create",d.ADL2_Main_Control_Create(cb,1,C.byref(ctx)))
class AI(C.Structure): _fields_=[("sz",C.c_int),("idx",C.c_int),("udid",C.c_char*256),("bus",C.c_int),("dev",C.c_int),("fn",C.c_int),("ven",C.c_int),("name",C.c_char*256),("disp",C.c_char*256),("present",C.c_int),("exist",C.c_int),("p1",C.c_char*256),("p2",C.c_char*256),("pnp",C.c_char*256),("os",C.c_int)]
class Comb(C.Structure): _fields_=[("n",C.c_int),("l",C.c_int*3)]
class Info(C.Structure): _fields_=[("err",C.c_int),("state",C.c_int),("sup",C.c_int)]
n=C.c_int(); d.ADL2_Adapter_NumberOfAdapters_Get(ctx,C.byref(n))
A=(AI*n.value)(); d.ADL2_Adapter_AdapterInfo_Get(ctx,A,C.sizeof(A)); seen=set()
for f in ("ADL2_Adapter_Crossfire_Caps","ADL2_Adapter_Crossfire_Get","ADL2_Adapter_Crossfire_Set","ADL2_Adapter_CrossfireX2_Get","ADL2_Adapter_MGPUSupport_Get","ADL2_MGPU_Support_Get"):
    print(f, hasattr(d,f))
for a in A:
    if a.bus in seen or a.ven not in (1002,0x1002): continue
    seen.add(a.bus); pref=C.c_int(); nc=C.c_int(); pc=C.POINTER(Comb)()
    rc=d.ADL2_Adapter_Crossfire_Caps(ctx,a.idx,C.byref(pref),C.byref(nc),C.byref(pc))
    print("bus",a.bus,a.name.decode(),"idx",a.idx,"caps rc",rc,"preferred",pref.value,"combos",nc.value)
    for i in range(nc.value if rc==0 else 0):
        c=pc[i]; inf=Info(); r2=d.ADL2_Adapter_Crossfire_Get(ctx,a.idx,C.byref(c),C.byref(inf)); print("   combo",c.n,list(c.l),"get rc",r2,"err",hex(inf.err),"state",inf.state,"supported",inf.sup)
if len(sys.argv)>1:
    m=[a for a in A if a.bus==int(os.environ.get("FORGE_HUB_BUS","3"))][0]
    if sys.argv[1]=="on":
        pref=C.c_int(); nc=C.c_int(); pc=C.POINTER(Comb)(); d.ADL2_Adapter_Crossfire_Caps(ctx,m.idx,C.byref(pref),C.byref(nc),C.byref(pc))
        import time; t0=time.time(); r=d.ADL2_Adapter_Crossfire_Set(ctx,m.idx,C.byref(pc[0])); print("SET on rc",r,"%.1fs"%(time.time()-t0),flush=True)
    else: print("SET off rc",d.ADL2_Adapter_Crossfire_Set(ctx,m.idx,None),flush=True)
d.ADL2_Main_Control_Destroy(ctx)
