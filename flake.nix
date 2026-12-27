{
  description = "Qwen4-35B-A3B on one RTX 5090: CUDA llama.cpp and vLLM";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/cdaea047fcab9e534ffff5011e32872ec500665d";
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
    }:
    let
      # Where model files are stored. Edit this, or set QWEN4_MODELS_DIR at run time.
      modelsDir = "/mnt/scratch/models";

      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          # RTX 5090 = Blackwell, SM 12.0. One target keeps builds short.
          cudaCapabilities = [ "12.0" ];
        };
      };
      # Matches the installed driver (590.x = CUDA 13.1).
      cudaPackages = pkgs.cudaPackages_13_1;

      withDriver = pkgs.callPackage ./nix/with-driver.nix { };
      llama-cpp = pkgs.callPackage ./nix/llama-cpp.nix { inherit cudaPackages withDriver; };
      vllm = pkgs.callPackage ./nix/vllm.nix {
        inherit
          cudaPackages
          withDriver
          pyproject-nix
          uv2nix
          ;
      };
      setModelsDir = ''
        export QWEN4_MODELS_DIR="''${QWEN4_MODELS_DIR:-${modelsDir}}"
      '';
      fetch-models = pkgs.writeShellApplication {
        name = "fetch-models";
        runtimeInputs = with pkgs; [
          curl
          jq
          coreutils
          findutils
        ];
        text = setModelsDir + builtins.readFile ./scripts/fetch-models.sh;
      };
      serve-vllm = pkgs.writeShellApplication {
        name = "serve-vllm";
        runtimeInputs = [ vllm ];
        text = setModelsDir + builtins.readFile ./scripts/serve-vllm.sh;
      };
      serve-llama = pkgs.writeShellApplication {
        name = "serve-llama";
        runtimeInputs = [ llama-cpp ];
        text = setModelsDir + builtins.readFile ./scripts/serve-llama.sh;
      };
    in
    {
      packages.${system} = {
        inherit
          llama-cpp
          vllm
          fetch-models
          serve-vllm
          serve-llama
          ;
        default = serve-vllm;
      };

      devShells.${system}.default = pkgs.mkShellNoCC {
        packages = [
          llama-cpp
          vllm
          fetch-models
          pkgs.uv
          pkgs.jq
        ];
        # Prompt text for bench/: the pinned llama.cpp source tree.
        QWEN4_CORPUS = llama-cpp.unwrapped.src;
        shellHook = setModelsDir;
      };

      formatter.${system} = pkgs.nixfmt;
    };
}
