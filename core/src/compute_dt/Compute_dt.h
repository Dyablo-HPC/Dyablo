#pragma once

#include "compute_dt/Compute_dt_base.h"

namespace dyablo {


class Compute_dt_legacy;
class Compute_dt_generic;
class Compute_dt_fixed;
class Compute_dt_particles;

} //namespace dyablo 


template<>
inline bool dyablo::Compute_dtFactory::init()
{
  DECLARE_REGISTERED(dyablo::Compute_dt_legacy);
  DECLARE_REGISTERED(dyablo::Compute_dt_generic);
  DECLARE_REGISTERED(dyablo::Compute_dt_fixed);
  DECLARE_REGISTERED(dyablo::Compute_dt_particles);

  return true;
}