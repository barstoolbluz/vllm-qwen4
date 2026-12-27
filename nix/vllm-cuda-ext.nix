# Rebuild vLLM's two main CUDA extension modules for the RTX 5090.
#
# The upstream wheel ships the Marlin kernels as CUDA 13.2 PTX, which driver
# 590 (CUDA 13.1) rejects with cudaErrorUnsupportedPtxVersion. Compiling the
# same sources with a CUDA 13.1 toolkit gives PTX that the driver accepts.
# Remove this file and its use in vllm.nix once the driver is R595 or newer.
{
  lib,
  fetchFromGitHub,
  cmake,
  ninja,
  cudaPackages,
  # Python environment that holds the same torch wheel vLLM runs with.
  torchEnv,
  torchLibs,
}:
let
  cutlass = fetchFromGitHub {
    owner = "NVIDIA";
    repo = "cutlass";
    # CUTLASS_REVISION v4.7.1 in vLLM's CMakeLists.txt
    rev = "cb4247394dd82148787aed73e5dc7cef33cbf862";
    hash = "sha256-z/jASQGRj9fYwgyJKvzWgowG7j2zNKb3xeFUzYwwLQA=";
  };
  targets = [
    "_C_stable_libtorch"
    "_moe_C_stable_libtorch"
  ];
in
cudaPackages.backendStdenv.mkDerivation {
  pname = "vllm-cuda-ext";
  version = "0.36.0";

  src = fetchFromGitHub {
    owner = "vllm-project";
    repo = "vllm";
    rev = "770a0d5eab903ce8c34f7fd24334cb190dabae94";
    hash = "sha256-bEnujlCd2zo7pWM+cDkr5QJxYsIH4Z8zEdTtTn9XcyE=";
  };

  # The external projects are separate modules, kept as the wheel ships them.
  # DeepGEMM is included only for an SM100 kernel that is not built here.
  postPatch = ''
    sed -i '/include(cmake\/external_projects\//d' CMakeLists.txt
  '';

  nativeBuildInputs = [
    cmake
    ninja
    cudaPackages.cuda_nvcc
    torchEnv
  ];
  buildInputs = with cudaPackages; [
    cccl
    cuda_cudart
    cuda_nvml_dev
    cuda_nvrtc
    nvtx
    libcublas
    libcufft
    libcurand
    libcusolver
    libcusparse
  ];

  env = {
    TORCH_CUDA_ARCH_LIST = "12.0";
    VLLM_CUTLASS_SRC_DIR = "${cutlass}";
    CUDA_HOME = "${lib.getBin cudaPackages.cuda_nvcc}";
  };
  preConfigure = ''
    export LD_LIBRARY_PATH=${torchLibs}
  '';
  cmakeFlags = [
    (lib.cmakeFeature "CMAKE_BUILD_TYPE" "Release")
    (lib.cmakeFeature "VLLM_TARGET_DEVICE" "cuda")
    (lib.cmakeFeature "VLLM_PYTHON_EXECUTABLE" "${torchEnv}/bin/python")
    (lib.cmakeFeature "CMAKE_CUDA_COMPILER" "${lib.getExe cudaPackages.cuda_nvcc}")
  ];
  ninjaFlags = targets;

  installPhase = ''
    runHook preInstall
    for t in ${toString targets}; do install -Dm755 "$t".abi3.so -t $out; done
    runHook postInstall
  '';
  # torch and the CUDA libraries come from the vLLM environment at run time.
  dontPatchELF = true;
  dontAutoPatchelf = true;
}
