# vLLM from the upstream CUDA wheels, pinned by vllm/uv.lock.
{
  lib,
  callPackage,
  callPackages,
  stdenv,
  python313,
  symlinkJoin,
  ninja,
  zlib,
  git,
  cudaPackages,
  withDriver,
  pyproject-nix,
  uv2nix,
}:
let
  workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ../vllm; };

  # Wheels find libtorch, cuBLAS and similar libraries in sibling wheels at run
  # time, so autoPatchelf cannot see them. LD_LIBRARY_PATH below supplies them.
  relaxPatchelf =
    _final: prev:
    lib.mapAttrs (
      _name: drv:
      if lib.isDerivation drv && drv ? overrideAttrs then
        drv.overrideAttrs (old: {
          autoPatchelfIgnoreMissingDeps = true;
          buildInputs = (old.buildInputs or [ ]) ++ [
            stdenv.cc.cc.lib
            zlib
          ];
        })
      else
        drv
    ) (lib.getAttrs (map (p: p.name) lockedWheels) prev);

  lock = fromTOML (builtins.readFile ../vllm/uv.lock);
  lockedWheels = lib.filter (p: p ? wheels && p.wheels != [ ]) lock.package;

  wheelSet = (callPackage pyproject-nix.build.packages { python = python313; }).overrideScope (
    lib.composeManyExtensions [
      (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
      relaxPatchelf
    ]
  );

  torchEnv = wheelSet.mkVirtualEnv "torch-build-env" { torch = [ ]; };
  cudaExt = callPackage ./vllm-cuda-ext.nix {
    inherit cudaPackages torchEnv;
    torchLibs = libPath "${torchEnv}/${python313.sitePackages}";
  };

  pythonSet = wheelSet.overrideScope (
    _final: prev: {
      vllm = prev.vllm.overrideAttrs (old: {
        postInstall = (old.postInstall or "") + ''
          for so in ${cudaExt}/*.so; do
            target=$out/${python313.sitePackages}/vllm/$(basename "$so")
            test -f "$target"
            install -m755 "$so" "$target"
          done
        '';
      });
    }
  );

  # flashinfer-python and torch-c-dlpack-ext both ship a stray top-level
  # build_backend.py, which nothing imports at run time.
  env = (pythonSet.mkVirtualEnv "vllm-env-0.36.0" workspace.deps.default).overrideAttrs {
    venvIgnoreCollisions = [ "*/build_backend.py" ];
  };
  site = "${env}/${python313.sitePackages}";

  # FlashInfer and DeepGEMM compile kernels at run time and expect a complete
  # toolkit under CUDA_HOME. Same layout as the nixpkgs vllm package: nvcc reads
  # nvcc.profile next to its own binary, so both are copied and extended.
  cudaHome = symlinkJoin {
    name = "cuda-jit-toolkit";
    paths = lib.concatMap (p: map (o: p.${o}) (lib.remove "static" p.outputs)) (
      with cudaPackages;
      [
        cccl
        cuda_crt
        cuda_cudart
        cuda_cuobjdump
        cuda_nvcc
        cuda_nvml_dev
        cuda_nvrtc
        libcublas
        libcurand
        nvtx
      ]
    );
    postBuild = ''
      ln -s lib $out/lib64
      rm $out/bin/nvcc $out/bin/nvcc.profile
      cp ${lib.getBin cudaPackages.cuda_nvcc}/bin/nvcc $out/bin/nvcc
      cp ${lib.getBin cudaPackages.cuda_nvcc}/bin/nvcc.profile $out/bin/nvcc.profile
      chmod u+w $out/bin/nvcc.profile
      echo 'INCLUDES += "-I$(TOP)/include" $(_SPACE_)' >> $out/bin/nvcc.profile
    '';
  };

  libPath =
    site:
    lib.concatStringsSep ":" (
      map (d: "${site}/${d}") [
        "torch/lib"
        "nvidia/cu13/lib"
        "nvidia/cudnn/lib"
        "nvidia/nccl/lib"
        "nvidia/cusparselt/lib"
      ]
      ++ [
        (lib.makeLibraryPath [
          stdenv.cc.cc.lib
          zlib
        ])
      ]
    );
in
withDriver {
  package = env;
  binaries = [
    "vllm"
    "python"
    "flashinfer"
  ];
  wrapperArgs = [
    "--set"
    "CUDA_HOME"
    "${cudaHome}"
    "--prefix"
    "PATH"
    ":"
    (lib.makeBinPath [
      cudaHome
      cudaPackages.backendStdenv.cc
      ninja
      git
    ])
    "--prefix"
    "LD_LIBRARY_PATH"
    ":"
    (libPath site)
  ];
}
