/**
 * \file InitBlast.cpp
 * \author Pierre Kestener
 */

#include "shared/init/AnalyticalBlast.h"
#include "muscl/init/InitAnalyticalMuscl.h"

namespace dyablo {
namespace muscl {

// =======================================================
// =======================================================
/**
 * Hydrodynamical blast Test.
 * http://www.astro.princeton.edu/~jstone/Athena/tests/blast/blast.html
 */
void init_blast(SolverHydroMuscl *psolver)
{
  dyablo::init_blast<InitAnalyticalMuscl>(psolver);
} // init_blast

} // namespace muscl

} // namespace dyablo
