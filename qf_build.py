"""Build the QF V7 llama.cpp variant: exact b13045 + qf-v7-b13045.patch, Windows x64 + CUDA 12.9 (SM86)."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

COMMIT = '330e9e8999127091dbaf64e88a8831b853c6ae54'
ROOT = Path(__file__).resolve().parent
PATCH = 'qf-v7-b13045.patch'
PATCH_SHA256 = '1c180207d0d22bf5ee87d01ff9b8feb404fcc1562a7241457d0681aa4bb83ea2'
TARGETS = ['llama-server', 'llama-cli', 'llama-bench', 'llama-perplexity', 'ggml-cpu', 'ggml-cuda']
DIST_EXES = ['llama-server.exe', 'llama-cli.exe', 'llama-bench.exe', 'llama-perplexity.exe']
DIST_ENGINE = ['llama.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll']
DIST_CUDA = ['cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll']


class BuildError(RuntimeError):
    pass


def command(argv, *, env=None, cwd=None, capture=False, log=None):
    argv = list(map(str, argv))
    print('+', subprocess.list2cmdline(argv), flush=True)
    try:
        result = subprocess.run(argv, env=env, cwd=cwd, check=False, stdout=subprocess.PIPE if capture else None,
                                stderr=subprocess.STDOUT if capture else None)
    except FileNotFoundError as e:
        raise BuildError(f'Tool not found: {argv[0]}') from e
    out = result.stdout.decode(errors='replace') if capture else ''
    if log is not None and capture:
        log.write_text(out,encoding='utf-8')
    if result.returncode != 0:
        raise BuildError(f'Command exited {result.returncode}: {argv[0]} {argv[1:]}\n{out}')
    return out


def git(repo, *args, capture=False):
    return command(['git', '-C', repo, *args], capture=capture)


def validate_source(source):
    if not source.is_dir():
        raise BuildError(f'Expected a full local Git checkout: {source}')
    top = Path(git(source, 'rev-parse', '--show-toplevel', capture=True).strip()).resolve()
    if top != source:
        raise BuildError(f'Point --source at the checkout root: {top}')
    head = git(source, 'rev-parse', 'HEAD', capture=True).strip()
    if head != COMMIT:
        raise BuildError(f'Expected b13045 {COMMIT}, got {head}. Do not reuse a patched tree.')
    status = git(source, '--no-optional-locks', 'status', '--porcelain=v1', '--untracked-files=all',
                 capture=True)
    if status.strip():
        raise BuildError(f'Source checkout is not clean; use a clean checkout.\n{status}')


def prepare(source, area):
    # Source HEAD/working files are never touched: patch a private shared clone.
    data = (ROOT / PATCH).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != PATCH_SHA256:
        raise BuildError(f'{PATCH} does not match the released SHA-256')
    private = area / 'src'
    command(['git', 'clone', '--shared', '--no-checkout', '--', source, private])
    private_hooks = area / 'hooks-disabled'
    private_hooks.mkdir()
    git(private, '-c', 'core.autocrlf=false', '-c', 'core.eol=lf', '-c',
        f'core.hooksPath={private_hooks}', 'checkout', '--detach', COMMIT)
    patch = area / PATCH
    patch.write_bytes(data)
    git(private, 'apply', '--check', patch)
    git(private, 'apply', patch)
    git(private, 'diff', '--check')
    return private, [{'patch': PATCH, 'sha256': PATCH_SHA256}]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def toolchain(args, area):
    if sys.platform != 'win32':
        raise BuildError('Full build requires Windows x64; use --dry-run for portable patch checking.')
    env = os.environ.copy()
    pfx = Path(env.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)'))
    pf = Path(env.get('PROGRAMFILES', r'C:\Program Files'))
    vswhere = pfx / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if not args.vs and not vswhere.is_file():
        raise BuildError('VS 2022 with C++ workload is required; vswhere.exe missing (or pass --vs).')
    if args.vs:
        vs = args.vs
    else:
        vs = Path(command([vswhere, '-latest', '-products', '*', '-version', '[17.0,18.0)',
                           '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                           '-property', 'installationPath'], capture=True).strip())
    vcvars = vs / 'VC/Auxiliary/Build/vcvars64.bat'
    if not vcvars.is_file():
        raise BuildError('VS 2022 x64 C++ tools not found. Install C++ workload/MSVC 14.44 or pass --vs.')
    if not re.fullmatch(r'14\.4[0-9](?:\.\d+)?', args.vcvars_version):
        raise BuildError('Pin a CUDA 12.9 supported VS 2022 14.4x toolset, e.g. 14.44.')
    cmd_script = area / 'get_msvc_env.cmd'
    # Path via inherited variable avoids ANSI re-encoding a potentially non-ASCII install directory.
    env['QF_BUILD_VCVARS'] = str(vcvars)
    cmd_script.write_bytes(
        ('@call "%QF_BUILD_VCVARS%" -vcvars_ver=' + args.vcvars_version +
         ' >nul || exit /b 1\r\n@set\r\n').encode('ascii'))
    raw = subprocess.run([env.get('COMSPEC', 'cmd.exe'), '/d', '/u', '/c', 'call', str(cmd_script)],
                         env=env, check=False, stdout=subprocess.PIPE)
    if raw.returncode:
        raise BuildError(f'vcvars64.bat failed; install MSVC {args.vcvars_version} and Windows SDK.')
    for line in raw.stdout.decode('utf-16-le', errors='replace').splitlines():
        if '=' in line and not line.startswith('='):
            key, val = line.split('=', 1)
            env[key.upper()] = val
    if env.get('VSCMD_ARG_TGT_ARCH', '').lower() not in ('x64', 'amd64'):
        raise BuildError('VS environment did not activate x64.')
    if not env.get('VCTOOLSVERSION', '').startswith(args.vcvars_version):
        raise BuildError('MSVC toolset version in the VS environment did not match the requested family.')
    for ambient in ('CL', '_CL_', 'CFLAGS', 'CXXFLAGS', 'CUDAFLAGS', 'CUDACXX', 'CUDAHOSTCXX',
                    'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS'):
        env.pop(ambient, None)

    cuda = (args.cuda or (pf/'NVIDIA GPU Computing Toolkit/CUDA/v12.9')).resolve()
    bundled_nvml = ROOT/'compat'
    nvml_candidates = [cuda/'include', cuda/'targets/x86_64-windows/include', bundled_nvml]
    if args.nvml_include:
        nvml_include = args.nvml_include.resolve()
        if not (nvml_include/'nvml.h').is_file():
            raise BuildError(f'Explicit NVML include has no nvml.h: {nvml_include}')
    else:
        nvml_include = next((p for p in nvml_candidates if (p/'nvml.h').is_file()), None)
        if not nvml_include:
            raise BuildError('No NVIDIA nvml.h or kit compat/nvml.h found.')
    print('NVML include (dynamic driver API only):', nvml_include, flush=True)
    std_vs = vs/'Common7/IDE/CommonExtensions/Microsoft/CMake'
    pref = [cuda/'bin', pf/'LLVM/bin', std_vs/'CMake/bin', std_vs/'Ninja',
            vs/'VC/Tools/Llvm/x64/bin', vs/'VC/Tools/Llvm/bin']
    env['PATH'] = os.pathsep.join([str(p) for p in pref if p.is_dir()] + [env.get('PATH', '')])
    env['CUDA_PATH'] = str(cuda)
    env['CUDA_PATH_V12_9'] = str(cuda)
    def locate(name, explicit=None):
        opt = str(explicit) if explicit else shutil.which(name, path=env['PATH'])
        if not opt or not Path(opt).is_file():
            raise BuildError(f'{name} not found in toolchain PATH ({opt}).')
        return Path(opt).resolve()
    nvcc = locate('nvcc.exe', cuda/'bin/nvcc.exe')
    cl = locate('cl.exe')
    dumpbin = locate('dumpbin.exe')
    if '14.4' not in str(cl) or 'hostx64' not in str(cl).lower() or cl.parent.name.lower() != 'x64':
        raise BuildError(f'Expected x64-hosted MSVC 14.4x cl.exe from VS 2022: {cl}')
    clang = locate('clang-cl.exe', args.clang_cl)
    cmake = locate('cmake.exe')
    ninja = locate('ninja.exe')
    nvcc_version = command([nvcc,'--version'], env=env,capture=True)
    if not re.search(r'\brelease 12\.9\b', nvcc_version):
        raise BuildError(f'Expected CUDA 12.9 nvcc: {nvcc}')
    clang_version = command([clang,'--version'],env=env,capture=True)
    if 'clang version' not in clang_version or 'x86_64' not in clang_version:
        raise BuildError(f'Expected x64 clang-cl: {clang}')
    cmake_version = command([cmake,'--version'],env=env,capture=True)
    ninja_version = command([ninja,'--version'],env=env,capture=True)
    versions = {'nvml_header_sha256':sha(nvml_include/'nvml.h'), 'msvc_toolset': env['VCTOOLSVERSION'], 'windows_sdk': env.get('WINDOWSSDKVERSION'),
                'clang': clang_version.strip(), 'nvcc': nvcc_version.strip(),
                'cmake': cmake_version.strip(), 'ninja': ninja_version.strip()}
    return env, {'nvcc': nvcc, 'cl': cl, 'clang': clang, 'cmake': cmake, 'ninja': ninja, 'cuda': cuda,
                 'dumpbin': dumpbin, 'vs': vs, 'nvml_include':nvml_include}, versions


def cmake_value(value):
    # nvcc receives ccbin through a CMake cache value, where backslashes in
    # Windows paths can be consumed. Leave non-path flag strings alone.
    return value.as_posix() if isinstance(value, Path) else value


def build(source, area, args, env, tools):
    bld = area / 'cmake'
    defs = {
        'CMAKE_BUILD_TYPE': 'Release', 'CMAKE_MAKE_PROGRAM': tools['ninja'],
        'CMAKE_C_COMPILER': tools['clang'], 'CMAKE_CXX_COMPILER': tools['clang'],
        'CMAKE_CUDA_COMPILER': tools['nvcc'], 'CMAKE_CUDA_HOST_COMPILER': tools['cl'],
        'CUDAToolkit_ROOT': tools['cuda'], 'CMAKE_CUDA_ARCHITECTURES': '86',
        'CMAKE_CUDA_FLAGS': '-I"' + tools['nvml_include'].as_posix() + '"',
        'BUILD_SHARED_LIBS': 'ON', 'GGML_BACKEND_DL': 'ON', 'GGML_CPU_ALL_VARIANTS': 'OFF',
        'GGML_NATIVE': 'OFF', 'GGML_OPENMP': 'ON', 'GGML_AVX': 'ON', 'GGML_AVX2': 'ON',
        'GGML_BMI2': 'ON', 'GGML_FMA': 'ON', 'GGML_F16C': 'ON', 'GGML_AVX512': 'ON',
        'GGML_AVX512_VBMI': 'ON', 'GGML_AVX512_VNNI': 'ON',
        'GGML_CUDA': 'ON', 'GGML_CUDA_GRAPHS': 'ON', 'GGML_CUDA_FA_ALL_QUANTS': 'OFF',
        'LLAMA_BUILD_TESTS': 'OFF', 'LLAMA_BUILD_EXAMPLES': 'OFF', 'LLAMA_BUILD_TOOLS': 'ON',
        'LLAMA_BUILD_SERVER': 'ON', 'LLAMA_OPENSSL': 'OFF',
        'CMAKE_C_FLAGS': '/Z7 /DQF_IQ512', 'CMAKE_CXX_FLAGS': '/Z7 /EHsc',
    }
    if args.nvtx_include:
        nvtx = args.nvtx_include.resolve()
        header = nvtx/'nvtx3/nvToolsExt.h'
        if not header.is_file():
            raise BuildError(f'NVTX include must contain nvtx3/nvToolsExt.h: {nvtx}')
        defs['CMAKE_CUDA_FLAGS'] += ' -I"' + nvtx.as_posix() + '"'
    command([tools['cmake'], '-S', source.as_posix(), '-B', bld.as_posix(), '-G', 'Ninja',
             *(f'-D{k}={cmake_value(v)}' for k,v in defs.items())], env=env)
    cache = (bld/'CMakeCache.txt').read_text(errors='replace')
    if not re.search(r'^GGML_OPENMP_ENABLED:INTERNAL=ON$', cache, re.M):
        raise BuildError('OpenMP was not enabled. Install matching LLVM OpenMP headers/libs and retry; '
                         'silently falling back would change the CPU benchmark baseline.')
    command([tools['cmake'], '--build', bld, '--config', 'Release', '-j', args.jobs, '--target',
             *TARGETS], env=env)
    raw_bin = bld/'bin'
    dest = area/'bin'
    dest.mkdir()
    for name in DIST_EXES + DIST_ENGINE:
        path = raw_bin/name
        if not path.is_file():
            raise BuildError(f'Expected freshly built coherent executable/backend: {path}')
    for p in raw_bin.iterdir():
        if p.is_file() and p.suffix.lower() in ('.dll', '.exe', '.pdb'):
            shutil.copy2(p, dest/p.name)
    for name in DIST_CUDA:
        candidates = [tools['cuda']/sub/name for sub in ('bin','bin/x64','lib','lib/x64')]
        dll = next((p for p in candidates if p.is_file()),None)
        if not dll:
            raise BuildError(f'CUDA 12.9 redistribution dependency missing: {name}')
        shutil.copy2(dll, dest/name)
    deps = {}
    for p in dest.iterdir():
        if p.suffix.lower() in ('.dll','.exe'):
            dump = command([tools['dumpbin'],'/DEPENDENTS',p], env=env, capture=True)
            deps[p.name] = re.findall(r'^\s+([A-Za-z0-9_.-]+\.dll)\s*$',dump,re.M|re.I)
    (area/'dependents.json').write_text(json.dumps(deps,indent=2)+'\n', encoding='utf-8')
    llvm = tools['clang'].parent
    omp_names = {n for names in deps.values() for n in names if n.lower().startswith('libomp')}
    vc = tools['vs']/'VC/Redist/MSVC'
    for name in omp_names:
        probes = [llvm/name, llvm.parent/'lib'/name]
        match = re.search(r'^OpenMP_libomp_LIBRARY:FILEPATH=(.+)$',cache,re.M)
        if match:
            lib = Path(match.group(1))
            probes.extend([lib.parent/name, lib.parent.parent.parent/'bin/Hostx64/x64'/name])
        if vc.is_dir():
            probes.extend(sorted(vc.glob(f'*/x64/*/{name}'),reverse=True))
        if args.openmp_runtime:
            explicit = args.openmp_runtime.resolve()
            if explicit.name.casefold() == name.casefold():
                probes.insert(0, explicit)
        matching = next((p for p in probes if p.is_file()),None)
        if not matching:
            raise BuildError(f'OpenMP runtime {name} required by the new binaries. Install matching '
                             'LLVM/Visual C++ OpenMP runtime, then retry; do not use an older system copy.')
        shutil.copy2(matching, dest/name)
    # Smoke-test without an SDK/build PATH accidentally satisfying missing local dependencies.
    # The system MSVC x64 Redistributable is still an explicit machine prerequisite.
    smoke_env = env.copy()
    for key in ('GGML_BACKEND_PATH', 'LLAMA_ARG_DEVICE', 'CUDA_VISIBLE_DEVICES'):
        smoke_env.pop(key,None)
    win = Path(env.get('SYSTEMROOT',r'C:\Windows'))
    smoke_env['PATH'] = os.pathsep.join(map(str,[dest,win/'System32',win]))
    for name in ('llama-cli.exe','llama-server.exe'):
        command([dest/name,'--version'], env=smoke_env, cwd=dest)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='full clean local Git checkout of exact b13045')
    parser.add_argument('--out', type=Path, default=ROOT/'builds', help='parent of a unique timestamped build directory')
    parser.add_argument('--vs', type=Path, help='VS 2022 installation directory; otherwise vswhere')
    parser.add_argument('--cuda', type=Path, help='CUDA 12.9 installation directory')
    parser.add_argument('--openmp-runtime', type=Path,
                        help='explicit matching libomp .dll (e.g. the copy used by your baseline)')
    parser.add_argument('--nvtx-include', type=Path,
                        help='optional official NVIDIA include directory containing nvtx3/nvToolsExt.h')
    parser.add_argument('--nvml-include', type=Path, help='directory containing official NVIDIA nvml.h (optional)')
    parser.add_argument('--clang-cl', type=Path, help='explicit x64 clang-cl.exe')
    parser.add_argument('--vcvars-version', default='14.44')
    parser.add_argument('--jobs', type=int, default=8, choices=range(1,9), metavar='1..8')
    parser.add_argument('--dry-run', action='store_true', help='prepare/check patches in a disposable clone; no build')
    args = parser.parse_args(argv)
    src, out = args.source.resolve(), args.out.resolve()
    validate_source(src)
    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix='qf-build-check-') as tmp:
            _, hashes = prepare(src, Path(tmp))
        print(json.dumps({'variant':'v7', 'commit':COMMIT, 'patches':hashes,
                          'status':'PATCH_CHECK_OK; BUILD_NOT_ATTEMPTED'}, indent=2))
        return
    if sys.platform != 'win32':
        raise BuildError('Full build requires Windows x64; use --dry-run.')
    if out == src or src in out.parents:
        raise BuildError('Output must not be inside the source checkout.')
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S')
    area = out/f'v7-{stamp}-{uuid.uuid4().hex[:8]}'
    area.mkdir(parents=True)
    print('Independent build directory:', area, flush=True)
    private, hashes = prepare(src, area)
    env, tools, versions = toolchain(args, area)
    dest = build(private, area, args, env, tools)
    libs = {}
    for name in ('ggml.lib','ggml-base.lib'):
        candidates = sorted(p for p in (area/'cmake').rglob(name) if p.is_file())
        if len(candidates) != 1:
            raise BuildError(f'Expected exactly one freshly built {name}; found: {candidates}')
        lib = candidates[0]
        libs[name] = {'path':lib.relative_to(area).as_posix(), 'sha256':sha(lib)}
    (area/'build_manifest.json').write_text(json.dumps({'variant':'v7', 'commit':COMMIT,
        'patches':hashes, 'tools':{k:str(v) for k,v in tools.items()}, 'versions':versions,
        'cmake_cache_sha256':sha(area/'cmake/CMakeCache.txt'), 'ggml_import_libs':libs,
        'binaries':{x.name:sha(x) for x in dest.iterdir() if x.suffix.lower() in ('.exe','.dll')},
        'status':'BUILD_OK; GPU_AND_MODEL_GATES_NOT_RUN'}, indent=2)+'\n', encoding='utf-8')
    print(f'BUILD_OK: {dest}\nGPU and model quality/performance gates are separate.')


if __name__=='__main__':
    try:
        main()
    except (BuildError, OSError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        raise SystemExit(1)
