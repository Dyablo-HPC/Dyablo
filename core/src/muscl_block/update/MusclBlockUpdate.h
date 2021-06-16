#pragma once

#include "MusclBlockUpdate_base.h"

namespace dyablo {
namespace muscl_block {

class MusclBlockUpdate_legacy;
class MusclBlockUpdate_generic;
class MusclBlockUpdate_raw_legacy;
class MusclBlockUpdate_raw_tmppredstate;

} //namespace dyablo 
} //namespace muscl_block

template<>
inline bool dyablo::muscl_block::MusclBlockUpdateFactory::init()
{
  DECLARE_REGISTERED(dyablo::muscl_block::MusclBlockUpdate_legacy);
  DECLARE_REGISTERED(dyablo::muscl_block::MusclBlockUpdate_generic);
  DECLARE_REGISTERED(dyablo::muscl_block::MusclBlockUpdate_raw_legacy);
  DECLARE_REGISTERED(dyablo::muscl_block::MusclBlockUpdate_raw_tmppredstate);

  return true;
}