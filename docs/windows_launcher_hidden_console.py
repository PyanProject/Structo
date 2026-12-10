"""Code fragment for the external Windows demo launcher (INFRA-01)."""

import subprocess
from copy import copy


def hidden_console_options(creationflags=0, startupinfo=None):
    """Give the console process and its descendants a hidden console to inherit."""
    startup = subprocess.STARTUPINFO() if startupinfo is None else copy(startupinfo)
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    creationflags &= ~(subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW)
    return {
        "creationflags": creationflags | subprocess.CREATE_NEW_CONSOLE,
        "startupinfo": startup,
    }
