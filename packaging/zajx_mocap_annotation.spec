# -*- mode: python ; coding: utf-8 -*-
# Build with:
#   C:\Users\max\miniconda3\envs\label\python.exe -m PyInstaller packaging\zajx_mocap_annotation.spec --noconfirm
import os

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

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
    binaries=[],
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
