#pragma once

#include "radiative_transfer/RadUpdate_base.h"

namespace dyablo {

 template<typename State> class RadUpdate_euler_M1;

} //namespace dyablo 


template<>
inline bool dyablo::RadUpdateFactory::init()
{
  DECLARE_REGISTERED(dyablo::RadUpdate_euler_M1<dyablo::RadState>);

  return true;
}
