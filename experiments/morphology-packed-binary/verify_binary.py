"""Check complete byte and packed masks, including the final word's padding."""
import ctypes
import itertools
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

if cv.__version__ != "5.1.0":
    raise RuntimeError("Expected OpenCV 5.1.0")
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
lib=ctypes.CDLL(str(Path(__file__).with_name("libbinary_v2.so")))
byte_api, bit_api = lib.binary_v2, lib.binary_v2_packed
for fn in (byte_api,bit_api):
    fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p]+[ctypes.c_int]*5
    fn.restype=ctypes.c_int
sizes=(3,5,7,9,11,15,21,31)
kernels={k:cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)) for k in sizes}
count=0
def check(src,k,op,t):
    global count
    h,w=src.shape
    thresholded=src if t==-1 else cv.threshold(src,t,255,cv.THRESH_BINARY)[1]
    ref=cv.morphologyEx(thresholded,op,kernels[k])
    bytes_with_guards=np.full(w*h+2,37,np.uint8)
    packed_with_guards=np.full((w+63)//64*h+2,0xdeadbeef,np.uint64)
    answer=bytes_with_guards[1:-1].reshape(h,w)
    bits=packed_with_guards[1:-1].reshape(h,-1)
    for fn,arr in ((byte_api,answer),(bit_api,bits)):
        if fn(src.ctypes.data,arr.ctypes.data,w,h,k,op,t):
            raise AssertionError((w,h,k,op,t,"return status"))
    expected=np.zeros((h,bits.shape[1]*64),np.uint8)
    expected[:,:w]=ref!=0
    extracted=np.unpackbits(bits.astype("<u8",copy=False).view(np.uint8),axis=1,bitorder="little")
    if not np.array_equal(extracted,expected) or not np.array_equal(answer,ref):
        raise AssertionError((w,h,k,op,t,"output mismatch"))
    if (np.any(bytes_with_guards[[0,-1]]!=37)
        or np.any(packed_with_guards[[0,-1]]!=0xdeadbeef)):
        raise AssertionError("guard overwritten")
    count+=1

# All 512 masks on a 3x3 raster, including phase-specific neutral borders.
for pattern in range(512):
    src=np.fromiter((255*((pattern>>i)&1) for i in range(9)),np.uint8).reshape(3,3)
    for k,op in itertools.product((3,7,31),range(4)):
        check(src,k,op,-1)
rng=np.random.default_rng(443872)
for w,h in [(1,19),(71,1),(9,13),(31,31),(32,15),(33,31),(63,15),(64,17),(65,15),
            (95,48),(127,71),(128,64),(129,63),(231,87)]:
    yy,xx=np.indices((h,w))
    sources=[
        (rng.integers(0,256,(h,w),np.uint8),t) for t in (0,93,127,248,254,255)]
    for density in (0.005,0.05,0.5,0.95,0.995):
        sources.append(((rng.random((h,w))<density).astype(np.uint8)*255,-1))
    edge=np.zeros((h,w),np.uint8)
    edge[:,:min(w,10)]=255
    edge[-min(h,12):,:]=255
    for image in (edge,255-edge,(((xx//11+yy//9)%2)*255).astype(np.uint8),
                  np.full((h,w),255,np.uint8),np.zeros((h,w),np.uint8)):
        sources.append((image,-1))
    for (src,t),k,op in itertools.product(sources,sizes,range(4)):
        check(src,k,op,t)
for parameters in ((0,1,3,2,127),(1,1,13,2,127),(1,1,3,4,127),(1,1,3,2,256)):
    opaque = np.empty(16,np.uint8)
    for fn in (byte_api, bit_api):
        if fn(opaque.ctypes.data,opaque.ctypes.data,*parameters)!=-1:
            raise AssertionError(("bad parameter accepted",parameters))
print(f"{count} stock differential cases passed for each of the byte and packed ABIs ({2*count} total mask comparisons); zero tail, endpoint guards, and invalid parameter returns checked")
