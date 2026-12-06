"""Protect the author's read-only Windows raw-data drive in maintenance writers."""
import os
from pathlib import Path, PureWindowsPath
import sys


RAW_VOLUME = r'\\?\Volume{4b9fd86d-a280-4fe3-a728-923bad054295}' + '\\'


def require_writable_storage(path):
    """Reject D:, its physical volume, and aliases that resolve onto either."""
    def reject():
        raise ValueError(f'Protected raw-data drive is read-only: {path}')

    def protected_name(value):
        name = str(value).replace('/', '\\').casefold()
        drive = PureWindowsPath(name).drive
        return (drive in ('d:', r'\\?\d:', r'\\.\d:') or
                drive.endswith(r'\d$') or
                name.startswith(RAW_VOLUME.rstrip('\\').casefold()))

    if protected_name(path):
        reject()
    mac_mount = Path('/Volumes/paper raw data HDD')
    if sys.platform == 'darwin' and (Path(path).is_relative_to(mac_mount) or
                                     Path(path).resolve().is_relative_to(mac_mount)):
        reject()
    if os.name != 'nt' and not (sys.platform == 'darwin' and mac_mount.is_mount()):
        return
    actual = Path(path).resolve()
    if protected_name(actual):
        reject()
    # stat on the nearest existing ancestor covers mounted folders, junctions
    # and destinations a producer has yet to create.
    while not actual.exists() and actual != actual.parent:
        actual = actual.parent
    # The enrolled internal PC disk can be identified directly, even when
    # inspecting the protected disk itself is outside the task scope.
    if os.name == 'nt' and actual.drive.casefold() == 'f:':
        import ctypes
        from classical_conditioning.pc_working_storage import PC_VOLUME_GUID, _volume_guid

        mount = ctypes.create_unicode_buffer(32768)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        if not kernel.GetVolumePathNameW(str(actual), mount, len(mount)):
            raise ctypes.WinError(ctypes.get_last_error())
        if _volume_guid(mount.value) == PC_VOLUME_GUID:
            raw_device = ctypes.create_unicode_buffer(32768)
            d_device = ctypes.create_unicode_buffer(32768)
            raw_name = RAW_VOLUME[4:].rstrip('\\')
            # Query the DOS namespace without opening either protected path.
            if (kernel.QueryDosDeviceW(raw_name, raw_device, len(raw_device))
                    and kernel.QueryDosDeviceW('D:', d_device, len(d_device))
                    and raw_device.value == d_device.value):
                return
    device = actual.stat().st_dev
    protected_roots = ('D:/', RAW_VOLUME) if os.name == 'nt' else (mac_mount,)
    for protected in protected_roots:
        try:
            protected_device = os.stat(protected).st_dev
        except FileNotFoundError:
            continue
        if device == protected_device:
            reject()
