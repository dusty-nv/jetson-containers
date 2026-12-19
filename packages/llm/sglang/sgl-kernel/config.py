from jetson_containers import CUDA_ARCHITECTURES, CUDA_VERSION, update_dependencies
from packages.llm.sglang.version import SGLANG_REF, SGL_KERNEL_VERSION


def sgl_kernel(version, ref, depends=None, default=False):
    pkg = package.copy()

    if depends:
        pkg['depends'] = update_dependencies(pkg['depends'], depends)

    pkg['name'] = f'sgl-kernel:{version}'

    pkg['build_args'] = {
        'SGL_KERNEL_VERSION': version,
        'SGLANG_REF': ref,
        'CUDA_VERSION': CUDA_VERSION,
        'SGL_KERNEL_CUDA_ARCHS': ' '.join([str(x) for x in CUDA_ARCHITECTURES]),
    }

    if default:
        pkg['alias'] = 'sgl-kernel'

    return pkg

package = [
    sgl_kernel(SGL_KERNEL_VERSION, ref=SGLANG_REF, depends=['pytorch:2.15'], default=True),
]
