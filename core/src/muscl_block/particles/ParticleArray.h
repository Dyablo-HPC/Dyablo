#pragma once

#include "shared/kokkos_shared.h"

namespace dyablo{

using ParticleArray = Kokkos::View<real_t**>;
// TODO use field manager
enum TracerVar{
  PX, PY, PZ,
  VX, VY, VZ,
  M,
  TRACER_VAR_COUNT
};

} // namespace dyablo