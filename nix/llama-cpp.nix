{
  llama-cpp,
  fetchFromGitHub,
  lib,
  cudaPackages,
  withDriver,
}:
let
  build = "13722";
  rev = "358311e5fea241d3d7ab045218a7d758f88ca475";
  package =
    (llama-cpp.override {
      cudaSupport = true;
      inherit cudaPackages;
    }).overrideAttrs
      (old: {
        version = "0-b${build}";
        src = fetchFromGitHub {
          owner = "ggml-org";
          repo = "llama.cpp";
          inherit rev;
          hash = "sha256-r94G67oTLkhLUU2H/rcH1WdpbJ+O6i33YEH1vbHkDf0=";
        };
        npmDepsHash = "sha256-DTRhawes52okfj8z8F5fhrU7KeAOUoxyAcb1xaaRyiw=";
        # nixpkgs builds every CPU variant and selects one at run time, so the
        # Zen 4 AVX-512 kernels are used without -march=native.
        cmakeFlags = old.cmakeFlags ++ [
          (lib.cmakeFeature "LLAMA_BUILD_NUMBER" build)
          (lib.cmakeFeature "LLAMA_BUILD_COMMIT" (builtins.substring 0 7 rev))
        ];
      });
in
withDriver {
  inherit package;
  binaries = [
    "llama-server"
    "llama-bench"
    "llama-cli"
  ];
}
