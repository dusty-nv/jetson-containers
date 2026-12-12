#!/usr/bin/env bash

set -euo pipefail

echo "=== cuDSS CUDA Version Compatibility Test ==="

# Check what CUDA version is actually installed
echo "1. System CUDA Version:"
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version | grep -E "V[0-9]+\.[0-9]+"
else
    echo "nvcc not found"
fi

# Check CUDA library versions
echo -e "\n2. CUDA Library Versions:"
if [[ -d "/usr/local/cuda/lib64" ]]; then
    echo "CUDA 13.x libraries:"
    ls -la /usr/local/cuda/lib64/libcublas* | head -5
fi

# Check what cuDSS library expects
echo -e "\n3. cuDSS Library Dependencies:"
# Look the library up in the loader cache instead of hardcoding its SONAME
# (libcudss.so.0 with cuDSS 0.x, libcudss.so.1 with cuDSS 1.x)
CUDSS_LIB=$(ldconfig -p | awk '/[[:space:]]libcudss\.so\.[0-9]+ / && !found { print $NF; found = 1 }')
if [[ -z "$CUDSS_LIB" ]]; then
    echo "❌ libcudss.so.* is missing!"
    exit 1
fi
echo "cuDSS library found:"
ls -la "$CUDSS_LIB"

echo -e "\ncuDSS library dependencies:"
ldd "$CUDSS_LIB" | grep cublas || echo "No cublas dependency found"

echo -e "\ncuDSS library symbols (cublas functions):"
nm -D "$CUDSS_LIB" | grep cublas | head -5 || echo "No cublas symbols found"

# Build and run a program that calls cuDSS
echo -e "\n4. Test Linking with cuDSS:"
cat > /tmp/test_cudss.cpp << 'EOF'
#include <cstdio>
#include <cudss.h>

int main() {
    int major = 0, minor = 0, patch = 0;
    cudssGetProperty(MAJOR_VERSION, &major);
    cudssGetProperty(MINOR_VERSION, &minor);
    cudssGetProperty(PATCH_LEVEL, &patch);
    printf("cuDSS runtime version: %d.%d.%d\n", major, minor, patch);

    cudssHandle_t handle;
    cudssStatus_t status = cudssCreate(&handle);
    if (status != CUDSS_STATUS_SUCCESS) {
        fprintf(stderr, "cudssCreate failed with status %d\n", (int)status);
        return 1;
    }
    cudssDestroy(handle);
    printf("cuDSS handle created and destroyed\n");
    return 0;
}
EOF

echo "Compiling test program with cuDSS..."
if g++ -o /tmp/test_cudss /tmp/test_cudss.cpp -I/usr/local/cuda/include -lcudss 2>&1 && /tmp/test_cudss; then
    echo "✅ cuDSS test program built and ran successfully"
else
    echo "❌ Linking with or running cuDSS failed"
    exit 1
fi

# Check if we can find CUDA 12.x libraries anywhere
echo -e "\n5. Searching for CUDA 12.x Libraries:"
find /usr -name "libcublas.so.12*" 2>/dev/null | head -5 || echo "No CUDA 12.x libraries found"

# Check package manager for cuDSS
echo -e "\n6. cuDSS Package Information:"
if command -v dpkg >/dev/null 2>&1; then
    dpkg -l | grep -i cudss || echo "No cuDSS packages found via dpkg"
fi

echo -e "\n=== Test Complete ==="
