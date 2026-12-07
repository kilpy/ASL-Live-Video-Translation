"""List macOS camera names in OpenCV's AVFoundation device order."""
import ctypes
import ctypes.util
import sys


def camera_devices():
    """Return ``(unique_id, name)`` pairs without opening a camera.

    OpenCV's AVFoundation backend concatenates video and muxed devices in this order.
    """
    if sys.platform != "darwin":
        return []
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    av = ctypes.CDLL(ctypes.util.find_library("AVFoundation"))
    ctypes.CDLL(ctypes.util.find_library("Foundation"))
    objc.objc_getClass.argtypes, objc.objc_getClass.restype = [ctypes.c_char_p], ctypes.c_void_p
    objc.sel_registerName.argtypes, objc.sel_registerName.restype = [ctypes.c_char_p], ctypes.c_void_p
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value

    def send(receiver, selector, result, argtypes=(), args=()):
        method = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(address)
        return method(receiver, objc.sel_registerName(selector.encode()), *args)

    pool = send(objc.objc_getClass(b"NSAutoreleasePool"), "alloc", ctypes.c_void_p)
    pool = send(pool, "init", ctypes.c_void_p)
    try:
        device_class = objc.objc_getClass(b"AVCaptureDevice")
        out = []
        for media in ("AVMediaTypeVideo", "AVMediaTypeMuxed"):
            media_type = ctypes.c_void_p.in_dll(av, media).value
            devices = send(device_class, "devicesWithMediaType:", ctypes.c_void_p,
                           (ctypes.c_void_p,), (media_type,))
            count = send(devices, "count", ctypes.c_ulong)
            for index in range(count):
                device = send(devices, "objectAtIndex:", ctypes.c_void_p,
                              (ctypes.c_ulong,), (index,))
                values = []
                for key in ("uniqueID", "localizedName"):
                    string = send(device, key, ctypes.c_void_p)
                    encoded = send(string, "UTF8String", ctypes.c_char_p)
                    values.append(encoded.decode("utf-8") if encoded else "")
                out.append(tuple(values))
        return out
    finally:
        send(pool, "drain", None)


def camera_index(camera):
    """Resolve a stable device identifier immediately before opening it."""
    if isinstance(camera, int):
        return camera
    for index, (identifier, _) in enumerate(camera_devices()):
        if identifier == camera:
            return index
    raise RuntimeError("Selected camera is no longer available; refresh the camera list")
