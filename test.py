"""Native host and CUDA probes bound to one fresh QF V7 build directory (see qf_build.py)."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qf_build import BuildError, COMMIT, DIST_CUDA, DIST_ENGINE, DIST_EXES, command, sha, toolchain


def checked_file(area, relative, digest):
    f = (area/relative).resolve()
    if area not in f.parents or not f.is_file() or sha(f) != digest:
        raise BuildError(f'Build file missing, outside build or does not match its manifest: {f}')
    return f


def parse_assignment(value):
    if not re.fullmatch(r'QF_[A-Z0-9_]+=[^\r\n]*', value):
        raise argparse.ArgumentTypeError('Expected QF_NAME=value (empty value clears)')
    return value.split('=',1)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path,required=True,help='unique <variant>-<date>-<id> root with build_manifest.json')
    p.add_argument('--host-test',action='append',type=Path,default=[],
                   help='header-only MSVC C++ probe with no backend/CUDA library linkage; repeatable')
    p.add_argument('--module-test',action='append',type=Path,default=[],
                   help='compiled MSVC C++ probe (repeatable; links exact ggml and ggml-base)')
    p.add_argument('--cuda-test',action='append',type=Path,default=[],
                   help='compiled standalone CUDA probe source (repeatable; includes exact patched headers)')
    p.add_argument('--probe-arg',action='append',default=[],
                   help='argument passed to each executable probe (repeatable; omit for defaults)')
    p.add_argument('--device-regex', default=r'CUDA0[^\r\n]*RTX\s+3060',help='require expected GPU from --list-devices')
    p.add_argument('--set',type=parse_assignment,action='append',default=[],metavar='QF_NAME=VALUE')
    p.add_argument('--smoke-only',action='store_true')
    a=p.parse_args(argv)
    if sys.platform!='win32':
        raise BuildError('Native probe runner requires Windows; CUDA modes also need a CUDA device.')
    area=a.build.resolve()
    m=json.loads((area/'build_manifest.json').read_text('utf-8'))
    if m.get('commit')!=COMMIT or not m.get('status','').startswith('BUILD_OK;'):
        raise BuildError('Expected successful kit build at exact b13045.')
    dest=area/'bin'
    binaries=m['binaries']
    required = set(DIST_EXES+DIST_ENGINE+DIST_CUDA)
    if not required.issubset(binaries):
        raise BuildError(f'Build manifest omitted bundles: {sorted(required-set(binaries))}')
    for name,digest in binaries.items():
        checked_file(dest,name,digest)
    paths={name:checked_file(area,entry['path'],entry['sha256']) for name,entry in m['ggml_import_libs'].items()}
    if set(paths)!={'ggml.lib','ggml-base.lib'}:
        raise BuildError('Expected ggml.lib and ggml-base.lib from the same build manifest.')
    source=area/'src'
    run_area=area/'probes'/(dt.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    run_area.mkdir(parents=True)
    # Avoid all inherited experimental/profiler flags and loader/device overrides by default.
    test_env={k:v for k,v in os.environ.items()
              if not k.upper().startswith(('QF_', 'GGML_CUDA_', 'LLAMA_ARG_'))}
    for name in ('GGML_BACKEND_PATH','CUDA_VISIBLE_DEVICES'):
        test_env.pop(name,None)
    system=Path(test_env.get('SYSTEMROOT',r'C:\Windows'))
    test_env['PATH']=os.pathsep.join(map(str,[dest,system/'System32',system]))
    for name,val in a.set:
        if val:
            test_env[name]=val
        else:
            test_env.pop(name,None)
    (run_area/'controls.json').write_text(json.dumps({k:v for k,v in test_env.items() if k.startswith('QF_')},
                                                     indent=2)+'\n',encoding='utf-8')
    host_only = bool(a.host_test and not (a.module_test or a.cuda_test or a.smoke_only))
    if not host_only:
        listed=command([dest/'llama-cli.exe','--list-devices'],env=test_env,cwd=dest,capture=True,log=run_area/'devices.log')
        print(listed,end='')
        if not re.search(a.device_regex,listed,re.I):
            raise BuildError(f'Expected CUDA device from fresh bundle: {a.device_regex}')
        if a.smoke_only or not (a.host_test or a.module_test or a.cuda_test):
            print('CUDA_DEVICE_SMOKE_OK; no numerical probes run')
            return

    config=SimpleNamespace(vs=Path(m['tools']['vs']),cuda=Path(m['tools']['cuda']),
                           clang_cl=Path(m['tools']['clang']),nvml_include=Path(m['tools']['nvml_include']),
                           vcvars_version=m['versions']['msvc_toolset'].rstrip('\\/'))
    build_env,tools,current_versions=toolchain(config,run_area)
    for key in ('msvc_toolset','windows_sdk','clang','nvcc','nvml_header_sha256'):
        if current_versions[key]!=m['versions'][key]:
            raise BuildError(f'Toolchain changed since this build: {key}')
    for name in ('cl','nvcc'):
        if tools[name]!=Path(m['tools'][name]):
            raise BuildError(f'Tool path changed since this build: {name}')

    def launch(exe):
        out=command([exe,*a.probe_arg],env=test_env,cwd=dest,capture=True,log=run_area/(exe.stem+'.log'))
        print(out,end='')
    include=source/'ggml/include'
    cuda=tools['cuda']
    cuda_headers=next((p for p in (cuda/'include',cuda/'targets/x86_64-windows/include')
                       if (p/'cuda_runtime_api.h').is_file()),None)
    cudart=next((p for p in (cuda/'lib/x64/cudart.lib',cuda/'lib/cudart.lib',
                             cuda/'targets/x86_64-windows/lib/cudart.lib') if p.is_file()),None)
    if a.host_test and not cuda_headers:
        raise BuildError('CUDA 12.9 headers are needed for header-only transition probes.')
    host_includes = ['/I'+str(p) for p in (include, source/'ggml/src', source/'ggml/src/ggml-cuda',
                                         source/'src', source/'include', cuda_headers) if p is not None]
    for idx,test in enumerate(a.host_test,1):
        test=test.resolve()
        exe=run_area/f'{idx:02d}_host_{test.stem}.exe'
        command([tools['cl'],'/nologo','/std:c++17','/O2','/MD','/EHsc',*host_includes,
                 '/Fo'+str(exe.with_suffix('.obj')),'/Fe'+str(exe),test],env=build_env,cwd=run_area)
        launch(exe)
    if a.module_test and (not cuda_headers or not cudart):
        raise BuildError('CUDA 12.9 runtime headers and cudart.lib needed for module probes.')
    for idx,test in enumerate(a.module_test,1):
        test=test.resolve()
        exe=run_area/f'{idx:02d}_module_{test.stem}.exe'
        command([tools['cl'],'/nologo','/std:c++17','/O2','/MD','/EHsc','/DGGML_SHARED',
                 *host_includes,'/Fo'+str(exe.with_suffix('.obj')), '/Fe'+str(exe),test,
                 '/link',paths['ggml.lib'],paths['ggml-base.lib'],cudart],env=build_env,cwd=run_area)
        launch(exe)
    for idx,test in enumerate(a.cuda_test,1):
        test=test.resolve()
        exe=run_area/f'{idx:02d}_cuda_{test.stem}.exe'
        inc=source/'ggml/src'
        command([tools['nvcc'],'-std=c++17','-O2','-arch=sm_86','--use_fast_math','--extended-lambda',
                 '-ccbin',tools['cl'],'-DGGML_SHARED','-I',include,'-I',inc,'-I',inc/'ggml-cuda','-I',tools['nvml_include'],
                 test,'-o',exe,paths['ggml-base.lib']],env=build_env,cwd=run_area)
        launch(exe)
    print(f'PROBES_EXITED_ZERO: {run_area}\nThese probes are not model-quality or benchmark gates.')


if __name__=='__main__':
    try:
        main()
    except (BuildError, OSError, ValueError, KeyError) as e:
        print(f'ERROR: {e}',file=sys.stderr)
        raise SystemExit(1)
