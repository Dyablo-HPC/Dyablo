/**
 * \file InitBlast.cpp
 * \author Pierre Kestener
 */

#include "shared/init/AnalyticalBlast.h"
#include "muscl_block/init/InitAnalyticalMusclBlock.h"

namespace dyablo {
namespace muscl_block {

void init_blast(SolverHydroMusclBlock *psolver)
{
  dyablo::init_blast<InitAnalyticalMusclBlock>(psolver);
}

} // namespace muscl_block

} // namespace dyablo
