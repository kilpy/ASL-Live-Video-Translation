"""List macOS camera names in OpenCV's AVFoundation device order."""
import ctypes
import ctypes.util
import sys


def opencv_camera_order(devices):
    """Match the macOS backend's NSString unique-ID ordering."""
    return sorted(devices, key=lambda device: device[0].encode("utf-16-be"))


def camera_inventory():
    """Return ordered ``(unique_id, name)`` pairs and the system default device ID.

    OpenCV's macOS AVFoundation backend combines video and muxed devices, then sorts
    them by unique ID before using the requested camera index.
    """
    if sys.platform != "darwin":
        return [], None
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
        video_type = ctypes.c_void_p.in_dll(av, "AVMediaTypeVideo").value
        default = send(device_class, "defaultDeviceWithMediaType:", ctypes.c_void_p,
                       (ctypes.c_void_p,), (video_type,))
        unique_id = send(default, "uniqueID", ctypes.c_void_p) if default else None
        encoded = send(unique_id, "UTF8String", ctypes.c_char_p) if unique_id else None
        return opencv_camera_order(out), encoded.decode("utf-8") if encoded else None
    finally:
        send(pool, "drain", None)


def camera_devices():
    """List camera IDs and names in OpenCV's macOS index order without opening them."""
    return camera_inventory()[0]


def camera_index(camera):
    """Resolve a stable device identifier immediately before opening it."""
    if isinstance(camera, int):
        return camera
    for index, (identifier, _) in enumerate(camera_devices()):
        if identifier == camera:
            return index
    raise RuntimeError("Selected camera is no longer available; refresh the camera list")
