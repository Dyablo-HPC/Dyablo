#pragma once

#include "ParticleUpdate_base.h"

namespace dyablo {


class ParticleUpdate_tracers;
class ParticleUpdate_PIC_move;
class ParticleUpdate_PIC_density;
class ParticleUpdate_CIC_move;
class ParticleUpdate_CIC_density;

} //namespace dyablo 


template<>
inline bool dyablo::ParticleUpdateFactory::init()
{
  DECLARE_REGISTERED(dyablo::ParticleUpdate_tracers);
  DECLARE_REGISTERED(dyablo::ParticleUpdate_PIC_move);
  DECLARE_REGISTERED(dyablo::ParticleUpdate_PIC_density);
  DECLARE_REGISTERED(dyablo::ParticleUpdate_CIC_move);
  DECLARE_REGISTERED(dyablo::ParticleUpdate_CIC_density);

  return true;
}
