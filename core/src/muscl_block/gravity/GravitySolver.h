#pragma once

#include "muscl_block/gravity/GravitySolver_base.h"

namespace dyablo {
namespace muscl_block {

class GravitySolver_constant;
class GravitySolver_cg;

} //namespace dyablo 
} //namespace muscl_block

template<>
void dyablo::muscl_block::GravitySolverFactory::init()
{
  DECLARE_REGISTERED(dyablo::muscl_block::GravitySolver_constant);
  DECLARE_REGISTERED(dyablo::muscl_block::GravitySolver_cg);
}

