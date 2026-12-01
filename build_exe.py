"""
build_exe.py - package the desktop app as "NPU Chat.exe" with PyInstaller and install it.

    pip install pyinstaller
    python build_exe.py              # build, install to %LOCALAPPDATA%\\Programs\\NPU Chat, update shortcuts
    python build_exe.py --no-install # build only (output in .\\dist\\NPU Chat)
    python build_exe.py --zip        # also write .\\dist\\NPU-Chat-<version>-windows-x64.zip for a release

Code signing (optional) - set ONE of these before building and the exe is signed + timestamped:
    NPUCHAT_SIGN_PFX=C:\\path\\cert.pfx  and  NPUCHAT_SIGN_PFX_PASSWORD=...   (certificate file)
    NPUCHAT_SIGN_THUMBPRINT=<thumbprint>                                    (certificate in your user store)
    NPUCHAT_SIGN_TIMESTAMP=<url>   optional, default http://timestamp.digicert.com

The model (~2 GB) is not bundled; the app downloads it to %LOCALAPPDATA%\\npu_models on first run.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import PyInstaller.__main__

import install_shortcut

HERE = os.path.dirname(os.path.abspath(__file__))
APP_NAME = "NPU Chat"
VERSION = "1.0.1"
INSTALL_ROOT = os.path.join(os.environ["LOCALAPPDATA"], "Programs")

# The window uses pywebview -> pythonnet -> .NET Framework. Files unzipped from a download carry
# Windows' "from the internet" mark, and .NET then refuses to load the bundled Python.Runtime.dll
# ("Failed to resolve Python.Runtime.Loader.Initialize"). This config opts the app's own bundled
# assemblies back in, as Microsoft documents for loadFromRemoteSources.
EXE_CONFIG = """<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <startup useLegacyV2RuntimeActivationPolicy="true">
    <supportedRuntime version="v4.0" sku=".NETFramework,Version=v4.7.2"/>
  </startup>
  <runtime>
    <!-- let .NET load this app's own bundled DLLs even when Windows marks them as downloaded -->
    <loadFromRemoteSources enabled="true"/>
  </runtime>
</configuration>
"""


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
        # pulled in indirectly but never used by the app (Jedi alone is ~6,500 files)
        *[a for mod in ("IPython", "jedi", "parso", "prompt_toolkit", "tkinter", "matplotlib", "PIL", "pytest")
          for a in ("--exclude-module", mod)],
        "--distpath", dist,
        "--workpath", work,
        "--specpath", work,
    ])
    shutil.rmtree(work, ignore_errors=True)
    exe = os.path.join(dist, APP_NAME, APP_NAME + ".exe")
    if os.path.exists(exe):
        with open(exe + ".config", "w", encoding="utf-8") as f:
            f.write(EXE_CONFIG)
    return exe


def sign(exe):
    """Authenticode-sign the exe if a certificate is configured; returns True when signed."""
    pfx, thumb = os.environ.get("NPUCHAT_SIGN_PFX"), os.environ.get("NPUCHAT_SIGN_THUMBPRINT")
    if not (pfx or thumb):
        print("Not signed: no NPUCHAT_SIGN_PFX / NPUCHAT_SIGN_THUMBPRINT set (Windows SmartScreen will warn).")
        return False
    ps = r"""
$ErrorActionPreference = 'Stop'
if ($env:NPUCHAT_SIGN_PFX) {
    $pw = ConvertTo-SecureString -String $env:NPUCHAT_SIGN_PFX_PASSWORD -AsPlainText -Force
    $cert = Get-PfxCertificate -FilePath $env:NPUCHAT_SIGN_PFX -Password $pw
} else {
    $cert = Get-ChildItem Cert:\CurrentUser\My, Cert:\LocalMachine\My -CodeSigningCert |
            Where-Object Thumbprint -eq $env:NPUCHAT_SIGN_THUMBPRINT | Select-Object -First 1
}
if (-not $cert) { throw 'Code-signing certificate not found.' }
$ts = if ($env:NPUCHAT_SIGN_TIMESTAMP) { $env:NPUCHAT_SIGN_TIMESTAMP } else { 'http://timestamp.digicert.com' }
$r = Set-AuthenticodeSignature -FilePath $env:SIGN_TARGET -Certificate $cert -HashAlgorithm SHA256 -TimestampServer $ts
"Signature: $($r.Status) - $($r.StatusMessage) - $($cert.Subject)"
"""
    env = dict(os.environ, SIGN_TARGET=exe)
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=env, capture_output=True, text=True)
    print(res.stdout.strip() or res.stderr.strip())
    return res.returncode == 0


def make_zip(app_dir):
    out_dir = os.path.join(HERE, "dist")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"NPU-Chat-{VERSION}-windows-x64")
    zip_path = shutil.make_archive(base, "zip", root_dir=os.path.dirname(app_dir),
                                   base_dir=os.path.basename(app_dir))
    print(f"Zip: {zip_path} ({os.path.getsize(zip_path) / 1e6:.0f} MB)")
    return zip_path


def main():
    ap = argparse.ArgumentParser(description="Build and install NPU Chat.exe")
    ap.add_argument("--no-install", action="store_true", help="build into .\\dist only")
    ap.add_argument("--zip", action="store_true", help="also create a release zip in .\\dist")
    args = ap.parse_args()

    dist = os.path.join(HERE, "dist") if args.no_install else INSTALL_ROOT
    exe = build(dist)
    if not os.path.exists(exe):
        sys.exit("Build failed - see the PyInstaller output above.")
    print("Built:", exe)
    sign(exe)
    if args.zip:
        make_zip(os.path.dirname(exe))
    if not args.no_install:
        install_shortcut.make_shortcuts(exe)


if __name__ == "__main__":
    main()
