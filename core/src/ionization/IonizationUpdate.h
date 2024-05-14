#pragma once

#include "IonizationUpdate_base.h"
#include "states/State_forward.h"

namespace dyablo {

 template<typename State> class IonizationUpdate_M1;

} //namespace dyablo 


template<>
inline bool dyablo::IonizationUpdateFactory::init()
{
  DECLARE_REGISTERED(dyablo::IonizationUpdate_M1<dyablo::RadState>);

  return true;
}
