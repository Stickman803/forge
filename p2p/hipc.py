import ctypes,os,sys
D=sys.argv[1]; os.add_dll_directory(D); os.environ["PATH"]=D+";"+os.environ["PATH"]
h=ctypes.CDLL(os.path.join(D,"amdhip64_7.dll")); n=ctypes.c_int(-5)
print("init",h.hipInit(0),"count rc",h.hipGetDeviceCount(ctypes.byref(n)),"n",n.value)
for i in range(max(n.value,0)):
    b=ctypes.create_string_buffer(64); h.hipDeviceGetPCIBusId(b,64,i); nm=ctypes.create_string_buffer(128); h.hipDeviceGetName(nm,128,i); print(i,b.value.decode(),nm.value.decode())
for a in range(max(n.value,0)):
    for c in range(n.value):
        if a!=c:
            x=ctypes.c_int(-1); r=h.hipDeviceCanAccessPeer(ctypes.byref(x),a,c); print(a,c,"rc",r,"can",x.value)
