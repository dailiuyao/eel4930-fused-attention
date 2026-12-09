// registry.cu - the list of versions and kernels, in one place.
#include "common.h"
#include "kernels.h"

std::vector<const Version*> all_versions() { return {&kV0, &kV1, &kV2, &kV3, &kV4, &kV5, &kV6}; }

std::vector<KernelDesc> kernel_descs(int d) {
  std::vector<KernelDesc> out;
  unfused_kernel_descs(out);
  fused_kernel_descs(d, out);
  return out;
}

int max_head_dim() { return 128; }
