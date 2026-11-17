"""
install_shortcut.py - create the NPU Chat icon and put "NPU Chat" shortcuts on the Desktop and in the Start menu.

    python install_shortcut.py
"""
import os
import subprocess
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ICON = os.path.join(HERE, "npu_chat.ico")
APP = os.path.join(HERE, "npu_chat_app.py")


def make_icon():
    S = 256
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, S - 8, S - 8], radius=56, fill="#2a78d6")
    # chat bubble with a tail
    d.rounded_rectangle([46, 58, 210, 170], radius=36, fill="white")
    d.polygon([(78, 160), (70, 206), (120, 166)], fill="white")
    # three dots
    for cx in (88, 128, 168):
        d.ellipse([cx - 13, 101, cx + 13, 127], fill="#2a78d6")
    img.save(ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def make_shortcuts(exe=None):
    """Point the shortcuts at the packaged exe if given, otherwise at pythonw + npu_chat_app.py."""
    if exe:
        target, args, workdir, icon = exe, "", os.path.dirname(exe), exe
    else:
        target = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        args, workdir, icon = f'"{APP}"', HERE, ICON
    env = dict(os.environ, SC_TARGET=target, SC_ARGS=args, SC_DIR=workdir, SC_ICON=icon)
    ps = r"""
$shell = New-Object -ComObject WScript.Shell
$places = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))
foreach ($p in $places) {
    $lnk = $shell.CreateShortcut((Join-Path $p 'NPU Chat.lnk'))
    $lnk.TargetPath = $env:SC_TARGET
    $lnk.Arguments = $env:SC_ARGS
    $lnk.WorkingDirectory = $env:SC_DIR
    $lnk.IconLocation = "$($env:SC_ICON),0"
    $lnk.Description = 'Chat with a local AI model on the Intel NPU'
    $lnk.Save()
    Write-Output "Created: $(Join-Path $p 'NPU Chat.lnk')"
}
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=env, check=True)


if __name__ == "__main__":
    make_icon()
    make_shortcuts()
