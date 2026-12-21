# -*- mode: python ; coding: utf-8 -*-
# Build with:
#   C:\Users\max\miniconda3\envs\label\python.exe -m PyInstaller packaging\zajx_mocap_annotation.spec --noconfirm
import os
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

# Conda keeps runtime DLLs that Python extension modules depend on in
# <env>/Library/bin, which PyInstaller's binary analysis does not search by
# default. Bundle them explicitly: _ctypes needs ffi-8.dll (used by DPAPI key
# encryption); the others avoid latent failures for lzma/bz2/expat imports.
binaries = []
conda_bin = os.path.join(sys.prefix, "Library", "bin")
for dll_name in ("ffi-8.dll", "liblzma.dll", "libbz2.dll", "libexpat.dll"):
    dll_path = os.path.join(conda_bin, dll_name)
    if os.path.isfile(dll_path):
        binaries.append((dll_path, "."))

datas = []
skeletons_dir = os.path.join(ROOT, "zajx_mocap_annotation", "config", "skeletons")
for name in sorted(os.listdir(skeletons_dir)):
    if name.endswith((".json", ".md")):
        datas.append((os.path.join(skeletons_dir, name), os.path.join("zajx_mocap_annotation", "config", "skeletons")))

providers_dir = os.path.join(ROOT, "zajx_mocap_annotation", "mcrec", "providers")
for name in sorted(os.listdir(providers_dir)):
    if name.endswith(".py"):
        datas.append((os.path.join(providers_dir, name), os.path.join("zajx_mocap_annotation", "mcrec", "providers")))

assets_dir = os.path.join(ROOT, "assets")
for name in ("logo.png", "logo-64.png", "logo.ico"):
    asset = os.path.join(assets_dir, name)
    if os.path.isfile(asset):
        datas.append((asset, "assets"))

vendor_dir = os.path.join(ROOT, "packaging", "vendor")
if os.path.isdir(vendor_dir):
    for name in sorted(os.listdir(vendor_dir)):
        if name.endswith(".zip"):
            datas.append((os.path.join(vendor_dir, name), "packaging/vendor"))

a = Analysis(
    [os.path.join(ROOT, "packaging", "zajx_mocap_annotation_launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch", "torchvision", "torchaudio", "ultralytics", "transformers",
        "safetensors", "scipy", "matplotlib", "pandas", "sklearn", "IPython",
        "tkinter", "PyQt5", "PyQt6",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="ZAJX-Mocap-Annotation",
    icon=os.path.join(ROOT, "assets", "logo.ico"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
