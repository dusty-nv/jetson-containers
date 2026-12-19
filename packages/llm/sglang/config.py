from jetson_containers import IS_SBSA, update_dependencies
from packages.llm.sglang.version import SGLANG_REF, SGL_KERNEL_VERSION

def sglang(version, version_spec=None, ref=None, requires=None, depends=None, default=False):
    pkg = package.copy()

    if requires:
        pkg['requires'] = requires

    if not version_spec:
        version_spec = version

    if depends:
        pkg['depends'] = update_dependencies(pkg['depends'], depends)

    pkg['name'] = f'sglang:{version}'

    pkg['build_args'] = {
        'SGLANG_VERSION': version,
        'SGLANG_VERSION_SPEC': version_spec,
        'SGLANG_REF': ref or '',
        'IS_SBSA': IS_SBSA
    }

    builder = pkg.copy()

    builder['name'] = f'sglang:{version}-builder'
    builder['build_args'] = {**pkg['build_args'], **{'FORCE_BUILD': 'on'}}

    if default:
        pkg['alias'] = 'sglang'
        builder['alias'] = 'sglang:builder'

    return pkg, builder

package = [
    # These are the versions pinned by SGLang's python/pyproject.toml at SGLANG_REF. Keep them in
    # sync: pip would otherwise swap torch in a later stage and break everything compiled before.
    sglang('main', ref=SGLANG_REF, default=True, depends=[
        'pytorch:2.15',
        'torchvision:0.29.2',
        'torchaudio:2.11.1',
        'torchcodec:0.17.0-pytorch:2.15',
        'triton:3.8.0',
        'transformers:5.19.0',
        'flashinfer:0.7.7',
        f'sgl-kernel:{SGL_KERNEL_VERSION}',
        # Qwen4 sparse attention decodes with it below sm_90, SGLang's own kernels only work on sm_90+
        'flash-attention',
    ]),
]
