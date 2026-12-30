import ctypes as C
class G(C.Structure): _fields_=[("a",C.c_uint32),("b",C.c_uint16),("c",C.c_uint16),("d",C.c_uint8*8)]
def g(s):
    import uuid; return G.from_buffer_copy(uuid.UUID(s).bytes_le)
def vt(o,i,*t): return C.WINFUNCTYPE(C.c_long,C.c_void_p,*t)(C.cast(C.cast(o,C.POINTER(C.c_void_p))[0],C.POINTER(C.c_void_p))[i])
class D(C.Structure): _fields_=[("desc",C.c_wchar*128),("ven",C.c_uint),("dev",C.c_uint),("sub",C.c_uint),("rev",C.c_uint),("vram",C.c_size_t),("sys",C.c_size_t),("sh",C.c_size_t),("luid",C.c_int64),("fl",C.c_uint)]
f=C.c_void_p(); print("factory",C.windll.dxgi.CreateDXGIFactory1(C.byref(g("770aae78-f26f-4dba-a829-253c83d1b387")),C.byref(f)))
i=0
while True:
    a=C.c_void_p()
    if vt(f,12,C.c_uint,C.POINTER(C.c_void_p))(f,i,C.byref(a))!=0: break
    d=D(); vt(a,10,C.POINTER(D))(a,C.byref(d)); dev=C.c_void_p()
    if d.ven==0x1002:
        hr=C.windll.d3d12.D3D12CreateDevice(a,0xb000,C.byref(g("189819f1-1db6-4b57-be54-1821339b85f7")),C.byref(dev))
        if hr==0:
            o=(C.c_int*15)(); h2=vt(dev,13,C.c_int,C.c_void_p,C.c_uint)(dev,0,o,60)
            print(i,d.desc,"vram",d.vram>>20,"nodes",vt(dev,7)(dev),"crossNodeTier",o[11],"crossAdapterRowMajor",o[12],"hr",h2); vt(dev,2)(dev)
        else: print(i,d.desc,"d3d12 hr",hex(hr&0xffffffff))
    i+=1
