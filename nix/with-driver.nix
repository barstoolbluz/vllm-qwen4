# Wrap a package's binaries so they find the host NVIDIA driver.
#
# NixOS exposes the driver in /run/opengl-driver/lib. Other distributions keep
# it next to the system glibc, and that directory must not enter
# LD_LIBRARY_PATH. So link only the driver libraries into a private directory.
{
  lib,
  runCommand,
  makeWrapper,
  writeText,
}:
let
  setup = writeText "nvidia-driver-libs.sh" ''
    if [ ! -e /run/opengl-driver/lib/libcuda.so.1 ]; then
      _drv="''${XDG_CACHE_HOME:-$HOME/.cache}/qwen4-5090/driver-libs"
      mkdir -p "$_drv"
      for _dir in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
        if [ -e "$_dir/libcuda.so.1" ]; then
          for _lib in "$_dir"/libcuda.so* "$_dir"/libcudadebugger.so* "$_dir"/libnvidia-*.so*; do
            if [ -e "$_lib" ]; then ln -sfn "$_lib" "$_drv/''${_lib##*/}"; fi
          done
          break
        fi
      done
      export LD_LIBRARY_PATH="$_drv''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      unset _drv _dir _lib
    fi
  '';
in
{
  package,
  binaries,
  wrapperArgs ? [ ],
}:
runCommand "${package.name}-wrapped"
  {
    nativeBuildInputs = [ makeWrapper ];
    passthru.unwrapped = package;
    meta.mainProgram = lib.head binaries;
  }
  ''
    mkdir -p $out/bin
    for b in ${lib.escapeShellArgs binaries}; do
      makeWrapper ${package}/bin/$b $out/bin/$b \
        ${lib.escapeShellArgs wrapperArgs} \
        --run "source ${setup}"
    done
  ''
