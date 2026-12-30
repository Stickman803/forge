import ctypes as C
cl=C.WinDLL("OpenCL.dll"); n=C.c_uint(); cl.clGetPlatformIDs(0,None,C.byref(n)); P=(C.c_void_p*n.value)(); cl.clGetPlatformIDs(n,P,None)
def info(f,o,k):
    s=C.c_size_t(); f(C.c_void_p(o),k,0,None,C.byref(s)); b=C.create_string_buffer(s.value+1); f(C.c_void_p(o),k,s,b,None); return b.raw[:s.value]
for p in P:
    nm=info(cl.clGetPlatformInfo,p,0x902).strip(b"\0").decode(); print("PLATFORM",nm, info(cl.clGetPlatformInfo,p,0x901)[:60])
    if "AMD" not in nm: continue
    m=C.c_uint(); cl.clGetDeviceIDs(C.c_void_p(p),4,0,None,C.byref(m)); D=(C.c_void_p*m.value)(); cl.clGetDeviceIDs(C.c_void_p(p),4,m,D,None)
    for d in D:
        ext=info(cl.clGetDeviceInfo,d,0x1030).decode(errors="ignore").split()
        print(info(cl.clGetDeviceInfo,d,0x102B).strip(b"\0"), info(cl.clGetDeviceInfo,d,0x4038).strip(b"\0"), "amd ext:",[e for e in ext if "amd" in e], "BUSADDR", any("bus_addressable" in e for e in ext)); s=C.c_uint(); r=cl.clGetDeviceInfo(C.c_void_p(d),0x4088,4,C.byref(s),None); print("    handle",hex(d),"NUM_P2P rc",r,s.value); L=(C.c_void_p*8)(); z=C.c_size_t(); r=cl.clGetDeviceInfo(C.c_void_p(d),0x4089,64,L,C.byref(z)); print("    P2P list rc",r,[hex(x) for x in L[:z.value//8] if x])
    print("p2p fn", bool(C.cast(cl.clGetExtensionFunctionAddressForPlatform,C.c_void_p)))
    g=cl.clGetExtensionFunctionAddressForPlatform; g.restype=C.c_void_p
    for f in (b"clEnqueueMakeBuffersResidentAMD",b"clEnqueueWaitSignalAMD",b"clEnqueueWriteSignalAMD",b"clEnqueueCopyBufferP2PAMD"): print(f.decode(), g(C.c_void_p(p),f))
