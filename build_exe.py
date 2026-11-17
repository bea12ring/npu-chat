"""
build_exe.py - package the desktop app as "NPU Chat.exe" with PyInstaller and install it.

    pip install pyinstaller
    python build_exe.py              # build, install to %LOCALAPPDATA%\\Programs\\NPU Chat, update shortcuts
    python build_exe.py --no-install # build only (output in .\\dist\\NPU Chat)

The model (~2 GB) is not bundled; the app downloads it to %LOCALAPPDATA%\\npu_models on first run.
"""
import argparse
import os
import shutil
import sys
import tempfile

import PyInstaller.__main__

import install_shortcut

HERE = os.path.dirname(os.path.abspath(__file__))
APP_NAME = "NPU Chat"
INSTALL_ROOT = os.path.join(os.environ["LOCALAPPDATA"], "Programs")


def build(dist):
    install_shortcut.make_icon()
    work = tempfile.mkdtemp(prefix="npuchat_build_")
    sep = os.pathsep
    PyInstaller.__main__.run([
        os.path.join(HERE, "npu_chat_app.py"),
        "--name", APP_NAME,
        "--windowed",            # no console window
        "--onedir",              # starts much faster than --onefile for ~300 MB of AI libraries
        "--noconfirm", "--clean",
        "--icon", install_shortcut.ICON,
        "--add-data", f"{os.path.join(HERE, 'chat_ui.html')}{sep}.",
        "--add-data", f"{install_shortcut.ICON}{sep}.",
        "--paths", HERE,
        "--hidden-import", "npu_chat",
        "--collect-all", "openvino",
        "--collect-all", "openvino_genai",
        "--collect-all", "openvino_tokenizers",
        "--collect-all", "webview",
        "--distpath", dist,
        "--workpath", work,
        "--specpath", work,
    ])
    shutil.rmtree(work, ignore_errors=True)
    return os.path.join(dist, APP_NAME, APP_NAME + ".exe")


def main():
    ap = argparse.ArgumentParser(description="Build and install NPU Chat.exe")
    ap.add_argument("--no-install", action="store_true", help="build into .\\dist only")
    args = ap.parse_args()

    dist = os.path.join(HERE, "dist") if args.no_install else INSTALL_ROOT
    exe = build(dist)
    if not os.path.exists(exe):
        sys.exit("Build failed - see the PyInstaller output above.")
    print("Built:", exe)
    if not args.no_install:
        install_shortcut.make_shortcuts(exe)


if __name__ == "__main__":
    main()
